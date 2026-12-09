# Recorded gameplay check — 7 December 2026

The pipeline passes the earlier reference-image smoke checks but has **not passed
real gameplay validation**. These short recordings expose misses and false
acceptances. The counts below are diagnostic outputs, not accuracy or mAP.

## Recording A — overhead broadcast

Source: https://www.youtube.com/watch?v=LD8OVw9tqnw, approximately 05:00–06:00.
Sampled 12 frames at five-second intervals. The downloaded clip is 1920 × 1080.

The original YOLO checkpoint produced 79 card-region predictions at native
resolution; the recognizer accepted only two, both labeled Charmer Quartet in
Bloom. Most visible face-up cards were rejected. Cropping to one player field
and inspecting a clean manual crop did not resolve the recognition problem.
The visible fusion-card artwork can be compared with the catalog's Red-Eyes
Dark Dragoon reference, but the footage is too blurred for reliable matching.
This does not establish a population accuracy rate or a detector recall figure.

## Recording B — casual physical-card duel

Source: https://www.youtube.com/watch?v=zarmUlfdNjg, approximately 02:00–02:30.
Sampled six frames at five-second intervals, retaining native resolution.
The recording includes hands, sleeves, sideways cards, and illustrated playmats.

| Configuration | Region predictions | Accepted labels |
| --- | ---: | ---: |
| Original Discord YOLO checkpoint + original 1,000-card catalog | 6 | 0 |
| OpenCV contour baseline + original catalog | 12 | 0 |
| Review-package YOLO checkpoint + original catalog | 21 | 4 |
| Review-package YOLO checkpoint + expanded 1,004-card catalog | 21 | 4 |

These are repeated observations across frames, not unique cards. All four
accepted review-checkpoint crops visibly cover large portions of a playmat;
the predicted labels are not valid identifications of individual cards. More
boxes or accepted labels do not demonstrate an improvement.

The separate expanded catalog adds Dark Magical Circle, Magician Navigation,
Eternal Soul, and Apprentice Illusion Magician through individual exact-name
API queries and rebuilds DINOv2 embeddings. The original shared catalog remains
unchanged. The expansion did not resolve the observed failure.

The review checkpoint came from `TableLens-review-full.zip`, build
`2026-12-07-beta-c73933e6fd` (source commit
`a463dda7e08639e27961f2dcee151bf3298815ae`). It is a separate asset comparison,
not a merge of that package's code or a replacement of the original checkpoint.

## Fixes and reproducibility

- Draw review overlays on a separate frame so one card's annotations cannot
  contaminate a later overlapping crop. A regression test covers this case.
- Add `--max-width`, per-frame dimensions, accepted/rejected counts,
  `--source-kind`, and `--source-url` to `verify_ygo.py`.
- Record video and catalog/index/checkpoint SHA-256 values for future runs.
- All 19 offline tests pass, including decoded-video and crop-integrity tests.

Example native-resolution command (use a local recording):

```sh
python verify_ygo.py --video path/to/gameplay.mp4 --model data/best.pt --max-width 1920 --every-seconds 5 --max-frames 12 --source-kind real --source-url URL --output-dir data/gameplay-review
```

Annotated frames, crops, and JSON reports are saved in this chat's outputs;
downloaded recordings and model/catalog experiments remain local, ignored assets.
The public recordings are not committed or redistributed with the source code.

## Next work justified by these observations

1. Label visible face-up cards, backs, and background false positives in real
   recordings. Keep distinct recording sessions for validation and testing.
2. Improve the detector's handling of rotated cards, hands, and playmat artwork;
   compare against the contour baseline on the same labeled frames.
3. Evaluate recognition on clean, manually verified card crops separately from
   detector crops, with confirmed catalog artwork coverage and known unknowns.
4. Select acceptance thresholds on validation footage. Do not lower thresholds
   to turn rejected crops into labels or claim synthetic results as camera accuracy.

Physical cards are not required for these video-based steps. The eventual camera
setup still needs its own validation before the live presentation.
