"""Launch the real-footage preset. Assets are prepared with prepare_demo.py."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', type=Path)
    p.add_argument('--headless', action='store_true')
    p.add_argument('--output-dir', default='data/demo-check')
    p.add_argument('--field-region', type=float, nargs=4)
    p.add_argument('--every-seconds', type=float, default=2)
    p.add_argument('--max-frames', type=int, default=30)
    p.add_argument('--legacy-subset', action='store_true',
                   help='Use the pinned 1,004-card data/ygo-demo set instead of artwork-full')
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    from verify_ygo import file_sha256
    from ygo_recognition import create_ygo_recognizer
    import json
    specification = json.loads((root / 'validation/draw2_assets.json').read_text())
    for name, expected in specification['files'].items():
        path = root / 'data/draw2' / name
        if not path.is_file() or file_sha256(path) != expected['sha256']:
            p.error(f'Missing or changed model asset {name}. Run: python prepare_demo.py')
    if args.legacy_subset:
        data_dir = root / 'data/ygo-demo'
        relative_data_dir = 'data/ygo-demo'
        recognizer = create_ygo_recognizer(str(data_dir), 'draw2_hybrid',
                                           min_score=.35, min_margin=.08,
                                           draw2_dir=str(root / 'data/draw2'))
        reference_ids = json.loads((root / 'validation/demo_reference_ids.json').read_text())
        if not recognizer.is_ready() or recognizer.gradient._card_ids != reference_ids:
            p.error('Missing legacy reference catalog/index. Run: python prepare_demo.py --legacy-subset')
    else:
        data_dir = root / 'data/artwork-full'
        relative_data_dir = 'data/artwork-full'
        recognizer = create_ygo_recognizer(str(data_dir), 'draw2_hybrid',
                                           min_score=.35, min_margin=.08,
                                           draw2_dir=str(root / 'data/draw2'))
        ids_path = data_dir / 'index_gradient_art_ids.json'
        if (not recognizer.is_ready() or not ids_path.is_file()
                or len(json.loads(ids_path.read_text())) != 14711):
            p.error('Missing 14,711 artwork set. Run: python prepare_demo.py')
    video = args.video.resolve() if args.video else None
    if args.headless and not video:
        p.error('--headless requires --video')
    shared = ['--backbone', 'draw2_hybrid', '--draw2-dir', 'data/draw2',
              '--model', 'data/draw2/ygo_yolo.pt', '--detector-size', '1920',
              '--detector-confidence', '.25', '--max-card-area-fraction', '.15']
    if args.field_region:
        shared += ['--field-region', *map(str, args.field_region)]
    if args.headless:
        command = ['verify_ygo.py', '--data-dir', relative_data_dir, '--min-score', '.35',
                   '--min-margin', '.08', '--max-width', '1920', '--source-kind', 'real',
                   '--output-dir', str(Path(args.output_dir).resolve()),
                   '--every-seconds', str(args.every_seconds), '--max-frames', str(args.max_frames)]
    else:
        command = ['app.py', '--game', 'ygo', '--auto-scan', '--ygo-data-dir', relative_data_dir,
                   '--ygo-min-score', '.35', '--ygo-min-margin', '.08', '--max-frame-width', '1920']
    if video:
        command += ['--video', str(video)]
    raise SystemExit(subprocess.call([sys.executable, *command, *shared], cwd=root))


if __name__ == '__main__':
    main()
