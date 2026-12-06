# Controlled baseline comparison: B0–B3

This experiment implements **one baseline plus three cumulative adjustments**. It freezes the detector and recognition inputs rather than mixing measurements from earlier experiments.

| Variant | Neural classifier + gate | Artwork fallback / disagreement veto | ORB geometry verification | Inner-crop consensus |
| --- | --- | --- | --- | --- |
| B0 `classifier` | Yes | No | No | No |
| B1 `artwork` | Yes | Yes | No | No |
| B2 `geometry` | Yes | Yes | Yes | No |
| B3 `full` | Yes | Yes | Yes | Yes |

B3 preserves the production decision order: strong neural acceptance, crop consensus, geometry fallback, then artwork acceptance. It does not change the default desktop demo. These are inference-time component additions; no new weights are trained here.

Read the [Thai measured interpretation](comparison_th.md), [summary CSV](summary.csv), [per-query CSV](case_predictions.csv), [paired changes](paired_changes.json), and [complete raw report](report.json). Figures are provided as PNG/SVG for slides. Input pixels are hash-checked after every variant, and repeat outputs are checked for identity/method consistency.

## Reproduce

Install the demo dependencies and prepare the existing fixed model/gallery assets, as documented in the main README. Supply local source clips matching the label manifest and hashes. The clips and model binaries are not included in Git.

```sh
python -m pip install -r requirements-demo.txt
python prepare_demo.py
python compare_baselines.py --videos-dir /path/to/clips --output-dir data/comparison-run --repeats 3
python summarize_comparison.py --report data/comparison-run/report.json --output-dir data/comparison-run
```

Use a fresh output directory: the experiment refuses to overwrite a completed report. Clean crops are saved as lossless PNGs under `cases/` in the output directory and are reused for every variant. Raw predictions are not cached across variants or repetitions. The summary exporter can regenerate the numerical figures without source video; its recovered-example panel additionally needs those local `cases/` files.

## Protocol and scope

The evaluated set contains 25 manually labeled frames, 85 visible target regions, 48 identity-verified appearances (11 unique IDs), 37 identity-unverified appearances and 56 selected background crops. Detector queries additionally include ignored regions, producing 102 detector crops. The total recognition workload is 206 unique queries per variant, each measured three times. Accuracy uses the first repetition only; repeated runs do not increase the statistical sample size.

Weights, catalog, gallery, thresholds, ROI, crop pixels and labels are fixed. The neural gate is score .5 / margin .2; the gradient-only gate is .35 / .08. B0 inherits this conservative production gate; it is not a separately optimized best-possible classifier. This is a controlled ablation, not a claim to outperform a fully tuned classifier or to reproduce papers.

The classifier does not contain ID `14965712` in its vocabulary. Artwork references can extend that coverage. Therefore both the full operational set (48 appearances) and the common classifier-supported subset (44 appearances) are reported. Do not attribute all gains to feature quality while hiding a vocabulary difference.

Development footage was used to build/tune the earlier demo. Two temporal-check frames are from the same camera and nearby time. Upstream model-training overlap with public footage is unknown. Manual labels and their recorded corrections have not been independently reviewed. There is no threshold search in this comparison, but these measurements are still not a blind, cross-camera generalization benchmark.

Timing is serial CPU recognition per crop, excluding detector/decode/render/GUI. One initial detector inference and two initial recognition queries per variant warm the system. Variant order rotates across three repetitions and query order is shuffled with a fixed seed; the first variant does not occupy every order position equally over three rounds. Timing is local and can be influenced by cache, temperature and other machine activity. Do not present the reciprocal of this number as GUI FPS.

Shared detector localization at a fixed IoU threshold is not detector mAP. Banlist metadata is a cached lookup, and no independently labeled banlist-accuracy score is claimed. Selected background rejection also does not establish performance on unseen card identities.

The complete report records runtime versions, thread settings, source hashes, pixel hashes, all case predictions, all per-case timing samples and implementation hashes. Those hashes identify the exact code that generated the run.

## Related material

[Five-paper review in Thai](../../research/related_work_th.md) · [Three image-processing examples](../../research/image_processing_th.md) · [Four-person criteria mapping](../../research/criteria_4_persons_th.md)
