# Held-out real footage (detector augmentation lane)

Labels live in `validation/real_video_labels.json` (shared schema with the auto-scan validation lane).

- **Held-out evaluation split:** frames marked `cross-recording` in the manifest (`paris` source). Never used for synthetic identity splits or augmentation tuning.
- **Development split:** `theme` frames may inform augmentation design but are not reported as final holdout metrics.
- **Scope:** fully visible, stationary, face-up cards inside each frame's `region`. Partial occlusion, backs, and ignore polygons follow the manifest `scope` string.
- **Video bytes** are not committed. Supply local copies of `gameplay-theme.mp4` and `gameplay-paris.mp4` (see manifest `sources` URLs).

Detector-only holdout evaluation: `evaluate_detector_holdout.py`.