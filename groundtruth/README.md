# groundtruth

Local bundle of evaluation ground-truth and related retest artifacts for TableLens.

## Layout

- labels/ — annotation manifests (boxes, card IDs, splits, video source names)
- reports/ — historical benchmark report + B0–B4 retest metrics/hash checks
- reviews/ — quick visual review stills from reconstructed retest
- SUMMARY.json — compact counts derived from labels/demo_validation_labels.json

## Key numbers (from demo_validation_labels.json)

- Frames: 25
- Video sources in manifest: 5 (theme, paris, modern, fourth, theme-later)
- Labeled card regions: 85 (slide "85")
- Verified appearances: 48 (slide "48")
- Unverified regions: 37
- Negative regions: 56
- Unique verified IDs: 11

## Notes

- 85/85 on slides means the detector matched all labeled GT boxes at IoU >= 0.50, not ID accuracy.
- ID accuracy uses the 48 verified appearances.
- Files here are copies for convenience; canonical in-repo paths remain under validation/.
- Retest reports under reports/ are from the reconstructed 14,711-ref run; video/crop hashes may not match historical.
