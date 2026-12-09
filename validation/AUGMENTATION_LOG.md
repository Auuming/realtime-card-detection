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

**V1 paired run:** **Practical** on same machine — `augmentation_generate.py --ygo-dir data/ygo-demo` smoke already green; next step is full-count V1 synth + retrain with frozen lock params and compare pilot val **plus** real holdout when clips exist.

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

**Smoke (2026-12-09, demo catalog):**

```sh
python augmentation_generate.py --version v1 --output data/artifacts/smoke/v1 \
  --count 8 --ygo-dir data/ygo-demo --seed 42
# likewise v2, v3 → data/artifacts/smoke/v{1,2,3}/
```

| Version | Train images | `train_stats` (train split) | Notes |
| --- | ---: | --- | --- |
| v1 | 8 | 25 labels, 1 negative frame | `dataset.yaml` + `augmentation_meta.json` OK |
| v2 | 8 | 8 train labels, 0 `fp_eval` (light occlusion at n=8) | `labels_fp_eval/` dirs created |
| v3 | 8 | 19 train labels, 0 negatives | motion blur on subset |

Full **count=2000** generate/train **not run** (time/compute); smoke proves pipeline on `ygo-demo`.

| Step | Outcome |
| --- | --- |
| Generate (full) | Pending — smoke only |
| Train | **Not run** |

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
| 2026-12-09 | `comvision/augmentation-v1` | `a9ba8d7` | Log created; V2 policy recorded; V0/V1 scaffolding; tests green |
| 2026-12-09 | `comvision/augmentation-v2` | `efa33d0` | Lane branch for V2 hand/overlap training runs |
| 2026-12-09 | `comvision/augmentation-v3` | `f710ec5` | Lane branch for V3 motion-blur training runs |
| 2026-12-09 | `comvision/augmentation-v1` | `7b0f920` | Demo ZIP extracted; V1–V3 smoke; DRAW2≠best.pt documented |