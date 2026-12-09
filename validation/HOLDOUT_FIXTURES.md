# Pinned holdout fixtures (lane B)

All paths are under gitignored `data/artifacts/`. Metrics JSON: `data/artifacts/metrics/holdout-all-versions.json`.

## 1. Identity val (fixed bytes)

- **Source:** V0 baseline `train.py generate` val split (`count=400`, `seed=42`, `data/ygo-demo`).
- **Pinned copy:** `data/artifacts/holdout-fixed/identity-val/` (80 images).
- **Purpose:** Same GT boxes for every checkpoint; compares detectors without regeneration drift.

## 2. Glare challenge (shared synthetic)

- **Generator:** `holdout_fixtures.py glare-challenge` — held-out identities (`split_seed=42`), **100% localized glare**, `scene_seed=4242`, 80 scenes.
- **Path:** `data/artifacts/holdout-fixed/glare-challenge/`
- **Limitation:** Still synthetic 960×720 scenes; **no real tabletop photos** in any run (`--backgrounds` not used).

## 3. Exploratory public clip (not frame-aligned holdout)

- **File:** Lane A `data/lane-a/theme-later-public.mp4` (YouTube theme excerpt; different bytes/frames than `validation/real_video_labels.json` benchmarks).
- **Script:** `explore_public_clip.py` — detection counts only, no labeled TP/FP.
- **Reports:** `data/artifacts/exploratory/theme-later-*.json`