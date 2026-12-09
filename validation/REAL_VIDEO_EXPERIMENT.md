# Labeled real-video experiment — 7 December 2026

## Dataset and evidence limits

`real_video_labels.json` contains 22 manually drawn face-up card quadrilaterals
in seven frames from two public recordings. Evaluation is restricted to the
documented player-field regions. Covered cards, decks, backs, and decorative
tokens have explicit ignore regions. Frame zero's Pot of Duality is hand-covered
and excluded after visual reinspection under the fully-visible-card policy.

Six crops have a visually verified identity: three observations each of Pot of
Duality and Red-Eyes Dark Dragoon. Other card IDs are null and are excluded from
ID accuracy. These are two identities, not six independent cards. Coordinates
and artwork matches were made by the assistant and have not been independently
reviewed. Both recordings were inspected before this experiment, so the second
recording is a cross-recording check, not a blind final test.

The casual-duel frames are development data. The tournament frames are never
exported by `prepare_video_training.py` and never used by
`calibrate_real_video.py`. Tests enforce those boundaries.

## Recognition change

Add opt-in `gradient_art`: grayscale artwork gradients, stored in a separate
index, using the standard YGO artwork region. It is a classical visual descriptor,
not a newly trained neural model. It reduces sensitivity to the text box and
illumination; it is still sensitive to geometry, artwork, and card layout.

Add a distinct-identity score-margin check. `rank_candidates` exposes rejected
nearest candidates for calibration; normal `recognize` applies the thresholds.
DINOv2 remains the default, with its existing score and margin defaults.

Development-only grid selection chose score **0.28** and margin **0.04**, maximizing
correct crop IDs subject to zero observed wrong/background accepts. That point
uses only three known development crops and 12 background crops. Its small sample
does not establish a population false-accept guarantee.

| Measure | Original DINOv2 | Experimental gradient matcher |
| --- | ---: | ---: |
| Correct manually cropped development IDs | 0/3 | 3/3 |
| Correct manually cropped cross-recording IDs | 0/3 | 3/3 |
| False accepts on development background crops | 8/12 | 0/12 |
| False accepts on cross-recording background crops | 0/9 | 0/9 |
| Correct known IDs through original YOLO, full tournament frames | 0/3 | 3/3 |

The last row measures detection plus identification at native resolution.
The original YOLO locates all 16 labeled tournament card boxes at box IoU ≥ 0.5;
the matcher change recovers the three verified Dragoon observations. Labels for
the remaining identities were not established, so accepted predictions for those
cards are not claimed to be correct.

## Detector experiment: not selected

Fine-tuned the original YOLO26n checkpoint on three development field crops plus
nine negative background crops. The final development frame and its three
negative crops form a four-image validation set. This validation shares the same
recording and is not independent. Training requested 40 epochs, CPU, seed 7,
freeze=10, AdamW lr=0.001, image size 640, batch 2, rotation/scale/color
augmentation, and no mosaic/mixup. Actual arguments, dataset hashes, checkpoint
hash, and training CSV are retained in this chat's outputs.

With identical player-field cropping, the pilot improves development localization
from **0/6 to 3/6** labeled targets, but regresses on the other recording from
**16/16 to 0/16**. It is overfit and is **not promoted or installed as `data/best.pt`**.
The validation mAP from this tiny pilot must not be presented as real-gameplay
performance.

The experimental contour-proposal path improves raw proposal recall on the
development recording but produces many extra boxes and fails to improve known
end-to-end IDs there. It remains an explicit evaluator experiment, not the GUI
detector default.

The casual-duel detector still misses cards, so this is a recognition improvement
and a reproducible evaluation setup, not a general gameplay solution.

## Reproduce

Supply local copies of the clips named in the label manifest. Their approximate
source ranges and URLs are in that manifest; video bytes are not committed.

```sh
python ygo_recognition.py --build-index --data-dir data/ygo --backbone gradient_art
python evaluate_real_video.py --videos-dir path/to/clips --data-dir data/ygo --detector yolo --model data/best.pt --backbone gradient_art --min-score 0.28 --min-margin 0.04 --output-dir data/labeled-gradient
python calibrate_real_video.py --report data/labeled-gradient/report.json --output data/gradient-calibration.json
python prepare_video_training.py --videos-dir path/to/clips --output-dir data/new-detector-pilot
python -m unittest discover -v
```

The pilot used JPEG frame exports. The preparation script reads video frames
directly, so repeated training can differ slightly because of JPEG compression.
It is an equivalent preparation recipe, not a byte-identical dataset claim.
Future detector training should add many more independently labeled sessions,
card identities, sleeve types, playmats, and camera angles.

## Try the matcher in the app

After building its separate index in the chosen catalog directory:

```sh
python app.py --game ygo --model data/best.pt --backbone gradient_art --ygo-data-dir data/ygo --ygo-min-score 0.28 --ygo-min-margin 0.04 --max-frame-width 1920 --auto-scan
```

The app's default behavior remains unchanged. The explicit native-resolution
setting matches this experiment; latency and CPU load may differ from the
1100-pixel default. The current local Python environment lacks `_tkinter`, so
headless execution and syntax were checked but the GUI was not exercised.

The trial used the separately expanded 1,004-card catalog. This checkout also
exposes that local catalog as ignored `data/ygo-experimental`; use
`--ygo-data-dir data/ygo-experimental` to use the exact prepared experimental
assets. Other machines must prepare their own catalog/index and verify hashes.
