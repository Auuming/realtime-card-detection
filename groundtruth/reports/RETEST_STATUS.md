# TableLens B0–B4 retest (local harness)

Reference commit: `1bc68958392716fdff282181fdc769b3befda47d` (`codex/baseline-comparison-paper-review`).

## Recovered assets (hash-verified vs historical `report.json`)

| Asset | Local path |
| --- | --- |
| Detector `ygo_yolo.pt` | `/Users/kaiartty/Downloads/TableLens-B0-B4-Retest/data/draw2` → auto-scan worktree |
| Classifier ONNX + labels | same `data/draw2/onnx/*` |
| B0 gallery (demo index) | `/Users/kaiartty/Downloads/TableLens-B0-B4-Retest/data/ygo-demo` |
| B1–B4 gallery (14711 IDs) | `/Users/kaiartty/Downloads/TableLens-B0-B4-Retest/data/artwork-full` |
| Labels manifest | `/Users/kaiartty/Downloads/TableLens-B0-B4-Retest/validation/demo_validation_labels.json` (SHA matches historical) |
| Historical report (crop reference) | `/Users/kaiartty/Downloads/TableLens-B0-B4-Retest/historical_report_1bc6895.json` |

## Missing at search time (2026-12-11)

No local file on disk matched the five historical video SHA-256 values from `1bc6895` (recursive scan under `~/chula`, `~/Downloads`, `~/.t3`, `/private/tmp`). No `cases/` tree with 206 lossless PNGs was found.

Fresh public excerpts are being retrieved with `download_manifest_clips.sh` (see `clip_download.log`). **These are not equivalent** to the December benchmark bytes until SHA and per-crop pixel hashes match `historical_report_1bc6895.json`.

## Run commands (after `videos/` is complete)

```sh
PY=/Users/kaiartty/Downloads/TableLens-Before-69f9316/.venv/bin/python
ROOT=/Users/kaiartty/Downloads/TableLens-B0-B4-Retest
cd "$ROOT"
"$PY" compare_baselines_b0_b4.py \
  --videos-dir "$ROOT/videos" \
  --output-dir "$ROOT/runs/b0-b4-$(date +%Y%m%d-%H%M%S)" \
  --historical-report "$ROOT/historical_report_1bc6895.json" \
  --repeats 3
"$PY" extract_metrics.py "$ROOT/runs/<run>/report.json"
```

## Variant definitions (frozen thresholds)

- **B0** `classifier`: `data/ygo-demo`, neural gate 0.5 / 0.2 only.
- **B1** `artwork`: `data/artwork-full`, adds artwork fallback/veto.
- **B2** `geometry`: adds ORB geometry (catalog `image_path` references).
- **B3** `full`: adds 12% + 8% inner consensus.
- **B4** `full_retry`: B3 plus 12% + 5% crop retry (`draw2_crop_retry`).

No git commits, no Canva edits; experimental worktrees untouched.