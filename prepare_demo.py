"""Prepare pinned DRAW2 models and the default 14,711 artwork reference set."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import NamedTemporaryFile

import requests

from verify_ygo import file_sha256
from ygo_catalog import YgoApiClient, API_URL, atomic_write, load_catalog
from ygo_recognition import YgoRecognizer

ARTWORK_FULL = {
    'relative_dir': 'data/artwork-full',
    'archive_name': 'tablelens-artwork-14711.tar',
    'sha256': '4df75a51e15b899c356c48ddfc505028ff9e730113d9b929181e69e63d0e9a4d',
    'expected_cards': 14711,
    # Draft release asset URL (writers-only). Tag-named URLs 404 while draft.
    'url': ('https://github.com/Auuming/realtime-card-detection/releases/download/'
            'untagged-fca3a887353f0d27023a/tablelens-artwork-14711.tar'),
}


def fetch_pinned(session, url, destination, expected, timeout=120):
    if destination.is_file() and file_sha256(destination) == expected:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with session.get(url, stream=True, timeout=timeout) as response:
                response.raise_for_status()
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
            stream.close()
            if file_sha256(temporary) != expected:
                raise ValueError(f'Checksum mismatch for {destination.name}')
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def artwork_full_ready(data_dir: Path, expected: int) -> bool:
    catalog_path = data_dir / 'catalog.json'
    ids_path = data_dir / 'index_gradient_art_ids.json'
    index_path = data_dir / 'index_gradient_art.npy'
    images_dir = data_dir / 'images'
    if not (catalog_path.is_file() and ids_path.is_file() and index_path.is_file() and images_dir.is_dir()):
        return False
    catalog = json.loads(catalog_path.read_text())
    ids = json.loads(ids_path.read_text())
    if len(catalog) != expected or len(ids) != expected:
        return False
    image_count = sum(1 for path in images_dir.glob('*.jpg'))
    return image_count == expected


def ensure_artwork_full(session, root: Path, force: bool = False) -> Path:
    data_dir = root / ARTWORK_FULL['relative_dir']
    expected = ARTWORK_FULL['expected_cards']
    if artwork_full_ready(data_dir, expected) and not force:
        print(f'Verified artwork set ({expected} cards) at {data_dir}', flush=True)
        return data_dir
    archive = root / 'data' / ARTWORK_FULL['archive_name']
    print(f'Downloading {ARTWORK_FULL["archive_name"]} (~1.4 GiB)...', flush=True)
    fetch_pinned(session, ARTWORK_FULL['url'], archive, ARTWORK_FULL['sha256'], timeout=600)
    print(f'Verified {archive.name}', flush=True)
    staging = root / 'data' / '.artwork-full-extract'
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    with tarfile.open(archive, 'r') as tar:
        tar.extractall(path=staging, filter='data')
    extracted = staging / 'artwork-full'
    if not extracted.is_dir():
        raise ValueError('Archive did not contain artwork-full/')
    if data_dir.exists():
        shutil.rmtree(data_dir)
    extracted.replace(data_dir)
    shutil.rmtree(staging, ignore_errors=True)
    if not artwork_full_ready(data_dir, expected):
        raise ValueError(f'Extracted artwork set is incomplete; expected {expected} cards')
    print(f'Ready artwork set ({expected} cards) at {data_dir}', flush=True)
    return data_dir


def prepare_legacy_subset(session, root: Path, refresh_metadata: bool) -> None:
    data_dir = root / 'data/ygo-demo'
    reference_ids = json.loads((root / 'validation/demo_reference_ids.json').read_text())
    cards = load_catalog(str(data_dir))
    client = YgoApiClient(session)
    if len(cards) < 10000 or refresh_metadata:
        fetched = client.fetch_cards()
        cards = {card.card_id: card for card in fetched}
    missing = set(reference_ids) - cards.keys()
    if missing:
        raise ValueError(f'Metadata missing {len(missing)} reference IDs; refusing a different subset')
    for position, card_id in enumerate(reference_ids):
        card = cards[card_id]
        relative = Path('images') / f'{card_id}.jpg'
        destination = data_dir / relative
        if not destination.is_file():
            cached = next((d / relative for d in [root / 'data/artwork-full',
                                                  root / 'data/ygo-experimental',
                                                  root / 'data/ygo']
                           if (d / relative).is_file()), None)
            if cached:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cached, destination)
            elif card.image_url:
                atomic_write(destination, client.get(card.image_url).content)
            else:
                raise ValueError(f'No image for reference {card_id}')
        card.image_path = relative.as_posix()
        if position % 100 == 0:
            print(f'References {position + 1}/{len(reference_ids)}', flush=True)
    atomic_write(data_dir / 'catalog.json', json.dumps([asdict(c) for c in cards.values()],
                                                     ensure_ascii=False, indent=2).encode())
    recognizer = YgoRecognizer(str(data_dir), 'gradient_art', min_score=.35, min_margin=.08)
    if not recognizer.is_ready() or recognizer._card_ids != reference_ids:
        recognizer.cards = {i: recognizer.cards[i] for i in reference_ids}
        recognizer.build_index()
    if recognizer._card_ids != reference_ids:
        raise ValueError('Unusable reference images prevented the required index from being built')
    specification = json.loads((root / 'validation/draw2_assets.json').read_text())
    manifest = {'metadata_api': API_URL, 'prepared_at_utc': datetime.now(timezone.utc).isoformat(),
                'metadata_cards': len(cards), 'reference_cards': len(reference_ids),
                'catalog_sha256': file_sha256(data_dir / 'catalog.json'),
                'index_sha256': file_sha256(data_dir / 'index_gradient_art.npy'),
                'ids_sha256': file_sha256(data_dir / 'index_gradient_art_ids.json'),
                'models': specification}
    atomic_write(data_dir / 'demo_manifest.json', json.dumps(manifest, indent=2).encode())
    print('Legacy 1,004-card subset ready at data/ygo-demo', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models-only', action='store_true')
    p.add_argument('--legacy-subset', action='store_true',
                   help='Also prepare the pinned 1,004-card data/ygo-demo benchmark set')
    p.add_argument('--refresh-metadata', action='store_true',
                   help='Refresh YGOPRODeck metadata when preparing --legacy-subset')
    p.add_argument('--force-artwork', action='store_true',
                   help='Re-download and replace data/artwork-full even if it looks complete')
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    specification = json.loads((root / 'validation/draw2_assets.json').read_text())
    model_dir = root / 'data/draw2'
    with requests.Session() as session:
        for name, metadata in specification['files'].items():
            url = f"https://huggingface.co/{specification['repo']}/resolve/{specification['revision']}/{name}"
            fetch_pinned(session, url, model_dir / name, metadata['sha256'])
            print(f'Verified {name}', flush=True)
        atomic_write(model_dir / 'manifest.json', json.dumps(specification, indent=2).encode())
        if args.models_only:
            return
        ensure_artwork_full(session, root, force=args.force_artwork)
        if args.legacy_subset:
            prepare_legacy_subset(session, root, args.refresh_metadata)
        print('Ready. Run: python run_demo.py --video /path/to/duel.mp4')


if __name__ == '__main__':
    main()
