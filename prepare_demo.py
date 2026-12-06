"""Prepare pinned public DRAW2 models and a reproducible reference-ID subset."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import requests

from verify_ygo import file_sha256
from ygo_catalog import YgoApiClient, API_URL, atomic_write, load_catalog
from ygo_recognition import YgoRecognizer


def fetch_pinned(session, url, destination, expected):
    if destination.is_file() and file_sha256(destination) == expected:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with session.get(url, stream=True, timeout=120) as response:
                response.raise_for_status()
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
            stream.close()
            if file_sha256(temporary) != expected:
                raise ValueError(f'Checksum mismatch for {destination.name}')
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models-only', action='store_true')
    p.add_argument('--refresh-metadata', action='store_true')
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    specification = json.loads((root / 'validation/draw2_assets.json').read_text())
    model_dir = root / 'data/draw2'
    data_dir = root / 'data/ygo-demo'
    with requests.Session() as session:
        for name, metadata in specification['files'].items():
            url = f"https://huggingface.co/{specification['repo']}/resolve/{specification['revision']}/{name}"
            fetch_pinned(session, url, model_dir / name, metadata['sha256'])
            print(f'Verified {name}', flush=True)
        atomic_write(model_dir / 'manifest.json', json.dumps(specification, indent=2).encode())
        if args.models_only:
            return
        reference_ids = json.loads((root / 'validation/demo_reference_ids.json').read_text())
        cards = load_catalog(str(data_dir))
        client = YgoApiClient(session)
        if len(cards) < 10000 or args.refresh_metadata:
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
                cached = next((d / relative for d in [root / 'data/ygo-experimental', root / 'data/ygo']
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
        # Build only the fixed, published subset even when other images are cached.
        if not recognizer.is_ready() or recognizer._card_ids != reference_ids:
            recognizer.cards = {i: recognizer.cards[i] for i in reference_ids}
            recognizer.build_index()
        if recognizer._card_ids != reference_ids:
            raise ValueError('Unusable reference images prevented the required index from being built')
        manifest = {'metadata_api': API_URL, 'prepared_at_utc': datetime.now(timezone.utc).isoformat(),
                    'metadata_cards': len(cards), 'reference_cards': len(reference_ids),
                    'catalog_sha256': file_sha256(data_dir / 'catalog.json'),
                    'index_sha256': file_sha256(data_dir / 'index_gradient_art.npy'),
                    'ids_sha256': file_sha256(data_dir / 'index_gradient_art_ids.json'),
                    'models': specification}
        atomic_write(data_dir / 'demo_manifest.json', json.dumps(manifest, indent=2).encode())
        print('Ready. Run: python run_demo.py --video /path/to/duel.mp4')


if __name__ == '__main__':
    main()
