# Real-footage demo results

The final preset detects multiple visible Yu-Gi-Oh! cards in recorded physical duels. In this small manual set it found all 85 labeled regions and correctly identified 47 of 48 verified card appearances, rejecting one as unknown. It accepted no wrong IDs among the verified appearances and rejected all 56 selected background crops.

| Set | Frames | Regions found | Extra regions | Correct verified IDs | Wrong verified IDs | Background false accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| development | 23 | 72/72 | 0 | 39/40 | 0 | 0/52 |
| temporal_check | 2 | 13/13 | 0 | 8/8 | 0 | 0/4 |

These are observations across 25 frames from four public recordings, including repeated cards and nearby frames, with 11 distinct verified identities. They are not 85 independent cards or a broad accuracy certification. There are 37 identity-unverified target appearances; their accepted IDs are not counted as correct. Across all target regions only 64/85 received an accepted identity; detection coverage and identity coverage are different.

The additional two temporal-check frames were inspected after settings froze, from the same camera and nearby time as development footage. They are not an independent camera/domain test. Upstream pretrained-model training overlap is unknown. Assistant-created polygons and identities have not been independently reviewed. The manifest preserves tuning history and annotation corrections: three fourth-recording identities required reference-artwork review, and one final polygon had a coordinate transcription error corrected after native-frame inspection. No inference setting changed during that final coordinate correction.

## What changed

- Integrated the public DRAW2 oriented detector and quantized ViT classifier, credited separately from our code.
- Preserved rotated card corners and native input detail. The final accuracy preset uses 1920 detector size, confidence .25, and a .15 maximum card-area fraction.
- Added guarded artwork layout search, distributed ORB geometry verification, and two-view crop consensus. Strong neural acceptance remains .5 score / .2 gap; gradient-only acceptance remains .35 / .08. Scores are not calibrated correctness probabilities.
- Expanded local metadata to 14,711 entries while retaining a fixed 1,004-reference fallback index. The classifier has 13,659 labels; those counts do not imply equivalent accuracy or universal support.
- Fixed asynchronous GUI results following the wrong card when detection order changes. Association requires spatial overlap and matching appearance; stale IDs clear. Seeking resets the generation. Paused frames can be scanned.
- Added pinned, checksum-verified model setup and one-command GUI/headless launchers. Runtime recognition uses prepared local assets.

## Limits

The labeled scope covers fully visible face-up card tops in specified regions. Backs, covered cards, deck contents and decorative markers are ignored. Broadcast reference overlays are excluded from evaluation and should be outside the scan region in a demo. The system counts regions, identified cards and unknowns; it cannot count hidden cards in a deck. Glare, motion, language/art variants, newly released cards and a different camera still need testing. The remaining verified unknown was Bond Between Teacher and Student in the fourth recording.

The chosen acceptance thresholds meet our preliminary target on this set: at least 90% localization precision/recall and fewer than 5% wrong accepted IDs on verified cards. The evidence supports a controlled recorded-footage demo. It does not establish a population error rate below 5%; the sample is too small and correlated.

## Verification

38 offline regression tests pass, covering geometry, background rejection, ambiguous/global out-of-catalog identities, crop consensus and stale GUI associations, in addition to the earlier catalog/video tests. Pinned assets were verified through the preparation command. The actual desktop app was exercised with playback, pause, seek, recognition and resume. The headless launcher was exercised over a full minute of sampled footage. Timing and GUI observations accompany the exported report.

The machine used CPU on Apple M2 with Python 3.14.10, Tk 9.1, OpenCV 5.1.0, PyTorch 2.15.0 and ONNX Runtime 1.32.0. Detection and identity updates run asynchronously; this is not a 30-FPS recognition claim.

Sources, clip offsets, labels, model hashes and configuration are in `demo_validation_labels.json` and the evaluation `report.json`. Public source videos and model binaries are not committed. See DEMO_GUIDE.md for setup and THIRD_PARTY_NOTICES.md for model attribution.

Measured final headless timing on the full-minute sample: median detection 396 ms and median serial field sweep 1600 ms, excluding initial warmup, decode and GUI rendering. The GUI test logged detection updates around 436–549 ms at this preset. These are local CPU measurements, not a guaranteed rate on other hardware.
