# Detector augmentation experiment log (lane B)

Mother thread: `2d1c3a0a-ae3a-4038-bec0-f6686263947e`  
Worktree branch: `comvision/augmentation-v1` (V0/V1), then `comvision/augmentation-v2`, `comvision/augmentation-v3`.

Artifacts (`data/`, weights, videos) stay **gitignored**; this file records commits, inputs, commands, and measured results only.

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
| Base commit | `a9ba8d7` (branch `comvision/augmentation-v1`) |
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

**Results (this machine, 2026-12-09):**

| Run | Blocker / outcome |
| --- | --- |
| `data/best.pt` | **Not present** under workspace or shallow home search |
| `gameplay-*.mp4` | **Not present** locally |
| Unit checks | `python -m unittest test_augmentation.py test_vision.py -v` — **6/6 passed** (2026-12-09, `.venv-validation` from auto-scan lane) |

**Limitation:** V0 numeric holdout TP/FP/FN **not fabricated**. Re-run commands when clips and `data/best.pt` are available.

---

## V1 — localized sleeve glare + real backgrounds + negatives

**Branch:** `comvision/augmentation-v1`  
**Adds:** localized glare on card surface, optional `--backgrounds` tabletop/playmat photos, empty frames (no cards), card-like hard negatives.

**Generator:**

```sh
python augmentation_generate.py --version v1 \
  --output data/artifacts/v1/synthetic \
  --count 2000 \
  --backgrounds /path/to/playmat-photos \
  --seed 42
```

**Train (same hyperparameters as lock file):**

```sh
python train.py train --data data/artifacts/v1/synthetic/dataset.yaml --device cpu --epochs 60 --batch 4 --imgsz 640
```

**Results (this machine, 2026-12-09):**

| Step | Outcome |
| --- | --- |
| Generate | **Blocked** — no `data/ygo/images` catalog in worktree |
| Train | **Not run** (depends on generated YAML) |

---

## V2 — hand occlusion + overlapping cards

**Branch:** `comvision/augmentation-v2` (after V1 merges or forks from V1 head)  
**Adds:** procedural hand patches, denser placement, V2 label policy + `labels_fp_eval/`.

**Generator:**

```sh
python augmentation_generate.py --version v2 \
  --output data/artifacts/v2/synthetic \
  --count 2000 --backgrounds /path/to/playmat-photos
```

**Regression gate:** After retrain, compare `evaluate_detector_holdout.py` on **fully visible stationary** targets (manifest scope) vs V0 metrics; report misses, false positives, and regressions separately for holdout split.

---

## V3 — directional motion blur

**Branch:** `comvision/augmentation-v3` (after V2)  
**Adds:** oriented motion blur kernel on subset of frames (`augmentation_generate.py --version v3`).

---

## Integration recommendation (data-driven)

| Stage | Promote when |
| --- | --- |
| V1 | Holdout recall/precision ≥ V0 YOLO (or contour if no weights) **and** FP rate on hard-negative frames does not increase on holdout |
| V2 | Fully-visible stationary holdout **does not regress** vs V1; FP eval set documents occlusion FPs without polluting train mAP |
| V3 | Same stationary holdout guardrail; motion blur improves synthetic val only if holdout neutral |

**Current recommendation:** **Stay on V0 checkpoint** until local V0 holdout numbers exist; proceed V1→V2→V3 only with measured holdout reports per stage.

---

## Changelog

| Date | Branch | Head | Note |
| --- | --- | --- | --- |
| 2026-12-09 | `comvision/augmentation-v1` | `09f55a8` | Log created; V2 policy recorded; V0/V1 scaffolding; tests green |
| 2026-12-09 | `comvision/augmentation-v2` | `efa33d0` | Lane branch for V2 hand/overlap training runs |
| 2026-12-09 | `comvision/augmentation-v3` | `f710ec5` | Lane branch for V3 motion-blur training runs |