# Run the real-footage preset

This branch provides a working recorded-video and webcam scanner using DRAW2 oriented detection, its quantized card classifier, and local reference checks. Physical cards are unnecessary for video testing. Published models supply the learned detection and classification; this branch integrates and evaluates them.

## Setup

Use a virtual environment and a Python installation with Tk support for the desktop view. The exercised environment is Apple M2, Python 3.14.10, Tk 9.1, OpenCV 5.1, PyTorch 2.15 and ONNX Runtime 1.32, on CPU.

```sh
python -m pip install -r requirements-demo.txt
python prepare_demo.py
python run_demo.py --video /absolute/path/to/duel.mp4
```

On Windows, run those commands through `.venv\Scripts\python.exe`; on macOS use `.venv/bin/python`. First setup downloads approximately 118 MB of models plus the reference images. It reuses cached images from `data/ygo` or `data/ygo-experimental`. The model revision and checksums are pinned. Model preparation checks hashes; the launcher refuses mismatched model assets or an incomplete reference subset.

Prepared assets contain 14,711 metadata records in the current snapshot, 13,659 classifier labels, and 1,004 cached reference images for the artwork/geometry fallback. These are different coverage measures. A classifier label without local metadata is rejected. The fallback only covers its reference subset. Refresh metadata explicitly with `python prepare_demo.py --refresh-metadata`; restriction status is a cached snapshot.

## Use

The desktop opens a video with Auto-Scan enabled. Open Camera / stream with source `0` for a webcam. Multiple regions are processed independently. The sidebar shows region, identified, and unknown counts. Pause and seek work, including recognition of a paused frame. IDs expire or clear when geometry/appearance no longer match, and seeking resets the association.

The preset preserves up to 1920-pixel source width and runs the detector at 1920. This favors accuracy on a desktop CPU; identification updates asynchronously rather than every displayed video frame. It does not claim 30-FPS recognition.

For broadcast footage, restrict the scan to the physical table to exclude reference sidebars:

```sh
python run_demo.py --video /path/to/duel.mp4 --field-region .22 .26 .77 .89
```

The four numbers are normalized left/top/right/bottom coordinates. Choose them for your own recording. A card larger than 15% of the processed image is excluded to avoid full-screen reference overlays. A close-up single-card view needs the configurable `app.py` / `verify_ygo.py` entry points with a larger area cap.

For a GUI-free inspection:

```sh
python run_demo.py --headless --video /path/to/duel.mp4 --output-dir data/my-demo --every-seconds 2 --max-frames 30
```

This saves clean crops, annotated frames and a prediction/timing report. Unlabeled video inspection does not measure accuracy. Recognition runs locally after setup. Displayed match scores are not probabilities of correctness.

## Verify and interpret results

Run `python -m unittest discover -v`. The measured validation and its limitations are in [DEMO_RESULTS.md](DEMO_RESULTS.md). Reproduce the labeled evaluation with:

```sh
python evaluate_real_video.py --labels validation/demo_validation_labels.json --videos-dir /path/to/source-clips --data-dir data/ygo-demo --detector yolo --model data/draw2/ygo_yolo.pt --detector-size 1920 --detector-confidence .25 --max-card-area-fraction .15 --backbone draw2_hybrid --draw2-dir data/draw2 --min-score .35 --min-margin .08 --output-dir data/labeled-demo-check
```

The manifest records source URLs, clip offsets, transcodes, manual polygons, ignored regions and tuning history. Local source videos must match the report hashes for exact reproduction. Labels use box IoU >= .5. Covered cards, deck contents and decorative markers are outside the labeled scope.

This counts visible regions; it cannot infer the number of cards hidden in a deck. Real camera testing under your own lighting is still needed before relying on it for an assessed demonstration. See [external attribution](../THIRD_PARTY_NOTICES.md).
