# Detector augmentation experiment log (lane B)

Mother thread: `2d1c3a0a-ae3a-4038-bec0-f6686263947e`  
Worktree branch: `comvision/augmentation-v1` (V0/V1), then `comvision/augmentation-v2`, `comvision/augmentation-v3`.

Artifacts (`data/`, weights, videos) stay **gitignored**; this file records commits, inputs, commands, and measured results only.

---

## Demo asset bundle (2026-12-09)

| Field | Value |
| --- | --- |
| Archive | `/Users/kaiartty/.t3/comvision-assets/tablelens-demo-data.zip` |
| SHA-256 | `84decdadb8472963136700367fd4a61e0367f8d21cae2652b1309b563ee12128` (verified) |
| Extract (lane-local) | `data/draw2/`, `data/ygo-demo/` under this worktree only |
| Card images used for synth | `data/ygo-demo/images/` (**52** files; 1,004-card demo subset per `demo_manifest.json`) |
| Not in ZIP | `data/best.pt`, any `gameplay-*.mp4` |

Pinned DRAW2 detector hash (`demo_manifest.json` / `data/draw2/manifest.json`): `ygo_yolo.pt` SHA-256 `037e71a818fc76c65b63d9d81addb28dae306e1b2754151385b18d3555de9cb7` (verified after extract).

### DRAW2 `ygo_yolo.pt` vs TableLens deployed `data/best.pt`

**Not interchangeable for lane B V0.** Inspect with Ultralytics on this machine:

| Checkpoint | Role | Architecture | Class | V0 lock-file eval |
| --- | --- | --- | --- | --- |
| `data/best.pt` (missing) | TableLens Yu-Gi-Oh! quickstart / REAL_VIDEO experiment baseline | YOLO26n axis-aligned + OpenCV corner refine in app | `card` | **Primary V0 YOLO baseline** (`imgsz=640`, `conf=0.35` in `evaluate_detector_holdout.py`) |
| `data/draw2/ygo_yolo.pt` (from ZIP) | DRAW2 demo / auto-scan preset (see auto-scan lane `validation/DEMO_GUIDE.md`) | **OBB** (`task=obb`, `OBBModel`) | `item` | **Separate optional report** only with demo args (`imgsz=1920`, `conf=0.25`, `max_card_area_fraction=0.15`) |

Do **not** silently substitute DRAW2 weights for `best.pt` when reporting TableLens V0 or augmentation regression gates.

---

## Approved V2 labeling policy (recorded first)

Applies to **face-up** synthetic cards when hand/overlap occlusion is enabled (V2+):

| Condition | YOLO label |
| --- | --- |
| ≥ **70%** of projected card area visible **and** ≥ **3** corners unobstructed | Full axis-aligned box from the **projected card quadrilateral** (train split) |
| Only edge or **one** corner visible | Write box under `labels_fp_eval/` only (false-positive evaluation; **not** mixed into train labels) |
| Otherwise | No box (unknown / skip) |

Recognition may remain **unknown** on occluded crops; this policy governs **detector** supervision only.

Implementation: `augmentation_policy.py`, generator `augmentation_generate.py --version v2|v3`.

---

## V0 — baseline detector on held-out real footage

**Goal:** Measure the **existing** detector (YOLO checkpoint when available; else contour baseline) on **cross-recording** labeled frames without new augmentation training.

| Field | Value |
| --- | --- |
| Base commit | `733be51` (branch `comvision/augmentation-v1`) |
| Labels | `validation/real_video_labels.json` (22 quads / 7 frames; holdout split `cross-recording`) |
| Holdout scope | `validation/HOLDOUT_SCOPE.md` |
| Eval script | `evaluate_detector_holdout.py` |
| Frozen train params (for later retrains) | `validation/TRAIN_PARAMS.lock.json` |

**Commands (local):**

```sh
# Contour baseline (no checkpoint required)
python evaluate_detector_holdout.py \
  --videos-dir /path/to/clips \
  --split cross-recording \
  --output data/artifacts/v0/contour_holdout.json

# Original YOLO checkpoint (when present locally)
python evaluate_detector_holdout.py \
  --videos-dir /path/to/clips \
  --model data/best.pt \
  --split cross-recording \
  --output data/artifacts/v0/yolo_holdout.json
```

**Held-out footage sources (documented, not local):** `validation/real_video_labels.json` → `gameplay-theme.mp4` ([YouTube zarmUlfdNjg](https://www.youtube.com/watch?v=zarmUlfdNjg) ~120s), `gameplay-paris.mp4` ([YouTube LD8OVw9tqnw](https://www.youtube.com/watch?v=LD8OVw9tqnw) ~300s). User must download/transcode locally; ZIP does not include clips. Recursive search under `$HOME` (2026-12-09): **0** `gameplay-*.mp4`.

**Results (this machine, 2026-12-09):**

| Run | Blocker / outcome |
| --- | --- |
| `data/best.pt` | **Still missing** (not in demo ZIP) |
| `gameplay-*.mp4` | **Still missing** locally |
| `data/draw2/ygo_yolo.pt` | Present from ZIP; loaded (`task=obb`, class `item`) — **not counted as V0 TableLens baseline** |
| Unit checks | `python -m unittest test_augmentation.py test_vision.py -v` — **6/6 passed** |

**Limitation:** V0 numeric holdout TP/FP/FN **not fabricated**. Needs `best.pt` + labeled clips for TableLens baseline; DRAW2 eval is a distinct demo track.

### V0 local pilot checkpoint (YOLO11n — **not** legacy `best.pt`)

Trained a **lane-local pilot** from the **baseline** `train.py generate` path (not `augmentation_generate.py`) to prove we can produce a loadable detector without touching `data/best.pt`. This is **YOLO11n** (`yolo11n.pt` init), **not** shipped **YOLO26n** `best.pt` — do not claim equivalence.

| Field | Value |
| --- | --- |
| Card catalog | `data/ygo-demo/images` (**1689** identities) |
| Generator | `train.py generate` (80/20 identity holdout for train vs val pools) |
| Smoke data | `data/artifacts/v0-pilot/synthetic-smoke` — 40 train / 10 val, `seed=42` |
| Pilot data | `data/artifacts/v0-pilot/synthetic-pilot` — 400 train / 80 val, `seed=42` |
| Base weights | `yolo11n.pt` (Ultralytics download) |
| Device | `mps` (Apple Silicon) |
| Train seed | `42` |
| Smoke train | 3 epochs → `data/artifacts/v0-pilot/checkpoints/smoke-yolo11n-best.pt` |
| Pilot train | 20 epochs (bounded; lock file says 60 for full runs) → **`data/artifacts/v0-pilot/checkpoints/pilot-yolo11n-best.pt`** |
| Checkpoint SHA-256 | `21a6292a70bb711b7a0d33c5a9d255853ca690b3a101d9af39c0f19a21b52893` |

**Commands:**

```sh
python train.py generate --output data/artifacts/v0-pilot/synthetic-smoke \
  --count 40 --ygo-dir data/ygo-demo --seed 42

python train.py train --data data/artifacts/v0-pilot/synthetic-smoke/dataset.yaml \
  --epochs 3 --batch 4 --imgsz 640 --device mps \
  --project data/artifacts/v0-pilot/runs --name smoke --seed 42

python train.py generate --output data/artifacts/v0-pilot/synthetic-pilot \
  --count 400 --ygo-dir data/ygo-demo --seed 42

python train.py train --data data/artifacts/v0-pilot/synthetic-pilot/dataset.yaml \
  --epochs 20 --batch 4 --imgsz 640 --device mps \
  --project data/artifacts/v0-pilot/runs --name pilot-yolo11n --seed 42

python evaluate_yolo_labels.py --model data/artifacts/v0-pilot/checkpoints/pilot-yolo11n-best.pt \
  --dataset data/artifacts/v0-pilot/synthetic-pilot --split val --conf 0.25 \
  --output data/artifacts/v0-pilot/metrics-pilot-val.json
```

**Verification fixture:** synthetic **val** split uses **held-out card identities** (generator design). Not real duel footage.

| Metric | Smoke val (10 img) | Pilot val (80 img) | Ultralytics val (pilot) |
| --- | --- | --- | --- |
| Box P/R @ IoU≥0.5, conf=0.25 | 0.879 / 1.0 | **1.0 / 1.0** (274 TP, 0 FP, 0 FN) | mAP50≈1.0, mAP50-95≈1.0 (in-distribution synthetic) |
| `vision.detect_cards` | 6/6 on `000001.jpg` | loads OK | class name `card` |

**Generator / tooling notes (V0 correctness):**

- Lane V0 policy maps to **`train.py generate`** (grid non-overlap, axis-aligned YOLO labels, optional `--backgrounds`). **`augmentation_generate.py` is V1+**, not V0.
- Fixed CLI gaps: `--seed` on generate; `--project` / `--name` / `--seed` on train; `project` path **`.resolve()`** so runs stay in this worktree (first smoke run briefly wrote under another repo when project was relative).
- Real-footage holdout still blocked (no MP4s). Pilot metrics are **optimistic** (synthetic val); real-gameplay eval still required.

---

## Matched V1–V3 pilot progression (vs V0 YOLO11n pilot)

**Common training contract** (matched to V0 pilot; lock file allows 60 epochs for production):

| Parameter | Value |
| --- | --- |
| Init weights | `yolo11n.pt` (fresh each run; **not** fine-tune from V0 pilot) |
| Catalog | `data/ygo-demo` |
| Train scenes | `count=400`, `seed=42` |
| Val scenes per generator | `max(10, count//5)=80` (generator-native val; **not** used for cross-version compare) |
| Epochs | **20** (bounded pilot; lock file `epochs=60`) |
| `imgsz` / `batch` | 640 / 4 |
| Device | **mps** |
| Train `seed` | 42 |
| Real tabletop `--backgrounds` | **None** (solid random / procedural only — documented gap) |

**Generator differences:**

| Version | Branch | Generator | Train-specific aug |
| --- | --- | --- | --- |
| V0 pilot | `comvision/augmentation-v1` | `train.py generate` | perspective grid, light blur/brightness |
| V1 | `comvision/augmentation-v1` | `augmentation_generate.py v1` | + localized glare (p≈0.55), hard negatives, empty frames |
| V2 | `comvision/augmentation-v2` | `v2` | + hand occlusion, overlap; V2 label policy (no `fp_eval` boxes at this scale) |
| V3 | `comvision/augmentation-v3` | `v3` | + directional motion blur subset |

**Checkpoints (gitignored):**

| Model | Path | SHA-256 |
| --- | --- | --- |
| V0 pilot | `data/artifacts/v0-pilot/checkpoints/pilot-yolo11n-best.pt` | `21a6292a…` |
| V1 | `data/artifacts/v1/checkpoints/v1-yolo11n-best.pt` | `7b958acd…` |
| V2 | `data/artifacts/v2/checkpoints/v2-yolo11n-best.pt` | `adc7c7ab0371ce325913795c14cc0a930970fcbe09e56e5b0455f45ac10a5378` |
| V3 | `data/artifacts/v3/checkpoints/v3-yolo11n-best.pt` | `f3586db9a2918288f5845c7451cd8c1f74c8251f05747dc2c22a5eead64c83f5` |

**Fixed holdouts** (see `validation/HOLDOUT_FIXTURES.md`):

- `data/artifacts/holdout-fixed/identity-val/` — pinned V0 val bytes  
- `data/artifacts/holdout-fixed/glare-challenge/` — 80 glare scenes, `split_seed=42`, `scene_seed=4242`  
- Matrix JSON: `data/artifacts/metrics/holdout-all-versions.json`

### Synthetic holdout results (@ conf=0.25, IoU≥0.5)

| Model | Identity val P/R | Glare challenge P/R |
| --- | --- | --- |
| V0 pilot | 1.0 / 1.0 (274/274) | 1.0 / 1.0 (213/213) |
| V1 | 1.0 / 1.0 | 1.0 / 1.0 |
| V2 | 1.0 / 1.0 | 1.0 / 1.0 |
| V3 | 1.0 / 1.0 | 1.0 / 1.0 |

**Limitation:** Pinned synthetic fixtures are **in-distribution** for these small YOLO11n pilots; they do **not** separate V0–V3 (all saturate).

### Exploratory public clip (Lane A; **not** `real_video_labels` holdout)

Lane A excerpt: `theme-later-public.mp4` ([theme URL](https://www.youtube.com/watch?v=zarmUlfdNjg) ~4:00+, different transcode than original benchmark clips). `explore_public_clip.py` — detection counts every 90 frames:

| Model | Detections per sample (8 frames) |
| --- | --- |
| V0 pilot | six on each sample (stable ~6) |
| V1 | 0–1 (mostly **0**; sharp drop vs V0) |
| V2 | 2–3 |
| V3 | 0–1 (late frames **0**) |

JSON: `data/artifacts/exploratory/theme-later-v{0_pilot,v1,v2,v3}.json`

### Integration recommendation (updated)

- **Do not promote V1–V3** over **V0 pilot** on deployment evidence: exploratory real clip shows **V1/V3 regression** vs V0 despite perfect synthetic holdouts.
- **Still blocked:** original frame-aligned `gameplay-theme.mp4` / `gameplay-paris.mp4`, `data/best.pt` (YOLO26n), real tabletop background photos, full 60-epoch lock-file runs, V2 `labels_fp_eval` density at production counts.
- **Next:** real labeled holdout + playmat `--backgrounds`; consider training from V0 pilot weights or mixing baseline+synth ratio before accepting V1 glare.

---

## V1 — localized sleeve glare + real backgrounds + negatives

**Status:** Matched pilot **complete** on `comvision/augmentation-v1` (`data/artifacts/v1/`).

---

## V2 — hand occlusion + overlapping cards

**Status:** Matched pilot **complete** on `comvision/augmentation-v2` (`data/artifacts/v2/`).

## V3 — directional motion blur

**Status:** Matched pilot **complete** on `comvision/augmentation-v3` (`data/artifacts/v3/`).

---

## YouTube WC holdout (9 Dec 2026)

New source **hoVruRQLncY** (not in existing manifests). Labels: `validation/youtube_wc_holdout_labels.json`; report: `validation/YOUTUBE_WC_HOLDOUT_REPORT.md`. Legacy comparator: `data/artifacts/legacy-comparator/best.pt` from `TableLens-review-full.zip` (see report — metadata shows `yolo11n`/`epochs=60`, not verified YOLO26/65ep Discord file). **V0–V3 pilots unchanged**; all comparators **0% recall** on 13 hand-labeled field cards at conf 0.25.

---

## Changelog

| Date | Branch | Head | Note |
| --- | --- | --- | --- |
| 2026-12-09 | `comvision/augmentation-v1` | `a9ba8d7` | Log created; V2 policy recorded; V0/V1 scaffolding; tests green |
| 2026-12-09 | `comvision/augmentation-v2` | `efa33d0` | Lane branch for V2 hand/overlap training runs |
| 2026-12-09 | `comvision/augmentation-v3` | `f710ec5` | Lane branch for V3 motion-blur training runs |
| 2026-12-09 | `comvision/augmentation-v1` | `7b0f920` | Demo ZIP extracted; V1–V3 smoke; DRAW2≠best.pt documented |