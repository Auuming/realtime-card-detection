# Auto-Scan validation — 2026-12-09

- Lane `comvision/auto-scan-validation`. Tested head and log parent `fae2f5297b36d3f418aaa1b29d199a5f8f1b2a0a` (Auuming's Pending/Unknown change). Demo base `657c13f`. Local `main` merge base `ac0d3fb947ffb1947a8c7ef24bdeb3b30a91968c`.
- Reviewed the split in `app.py` and the association rules in `field_tracking.py`. The worktree and original checkout were read independently. The committed change is this log.

## Recorded gameplay availability

The manifests name `gameplay-theme.mp4`, `gameplay-paris.mp4`, `gameplay-modern-cfr.mp4`, `gameplay-fourth-cfr.mp4`, and `gameplay-theme-later-cfr.mp4`. Searched the assigned worktree, the original checkout (`~/chula/course/comvision/projects/realtime-card-detection`), T3 worktrees, the course directory, home and temporary directories by file name or extension. Found no matching clips, `ygo_yolo.pt`, or `best.pt`, and neither checkout contained prepared `data/draw2` and `data/ygo-demo` directories. The previous measurements in `DEMO_RESULTS.md` document a different run. Real-footage replay, production detector and matcher timing, and recognition accuracy are blocked on the inputs.

## Automated tests

```sh
PYTHONDONTWRITEBYTECODE=1 rtk /tmp/realtime-card-ygo-cached/bin/python -m unittest discover -v
uv venv --python /tmp/realtime-card-ygo-cached/bin/python .venv-validation
uv pip install --python .venv-validation/bin/python 'opencv-python==5.0.0.93' pillow requests ijson
PYTHONDONTWRITEBYTECODE=1 rtk .venv-validation/bin/python -m unittest discover -q
```

The first discovery run passed 22 tests and reported 2 module import errors due to missing Pillow. The lane-local environment resolved that dependency. Full discovery passed **39/39**, including the existing status test, which checks that a completed no-match produces Unknown, a recognition exception returns Pending, and an Unknown follows its region when boxes reorder. The missing-video diagnostic came from the expected negative test.

## Instrumented observations on generated video

Command `PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 rtk .venv-validation/bin/python -u .venv-validation/replay.py`. The temporary probe created an MP4 with OpenCV `mp4v`, 640×360 at 8 FPS, six 16-frame stages. Each card was a seeded patterned rectangle, 100×142 pixels at y=100. Stage positions (left edge) were A45/B440, A75/B440, B75/A440, A440, empty, and unmatched green at 250. The probe exercised the actual `App.start`, `tick`, detection and scan workers, capture and seek. It used contour detection (`model=None`), a color-based matcher stub (red returns A, blue returns B, green returns no match), a 20 ms tick loop and mocked Tk widgets. Times are from one arm64 local run with Python 3.12.14 and OpenCV 5.0.0.93.

| Check | Observed result |
| --- | --- |
| Continuous playback | Two regions started Pending, then resolved to A/B on decoded frame 7. The final unmatched card appeared Pending on frame 80 and became Unknown on frame 83. |
| Continuous move | A moved 30 px. Its name followed the new box after detection. The old-position name remained visible for about 25 ms at the transition. |
| Continuous swap | At frame 32 the cards exchanged slots. The old names stayed on both slots through frame 37, including ticks where the latest detection snapshot equaled the displayed frame. Corrected at frame 38 after the next scan, about **783 ms** after the swap was displayed. |
| Continuous leave | At frames 48 and 64, the removed regions still had their old names for about 27 ms and 26 ms, then cleared when the next detector result applied. |
| Paused seek | Held frames 0 and 80 for 1.4 s each, with exactly one scan per fixed snapshot. Frame 0 went from two Pending to two identified. At frame 80 the sidebar still showed the prior two identified until detection refreshed, then one Pending and finally one Unknown. The decoded frame index stayed fixed. |

| Worker time | Continuous median (range) | Paused median (range) |
| --- | --- | --- |
| Detection per frame | 2.27 ms (0.33–4.65), 96 calls | 1.47 ms (1.26–1.67), 2 calls |
| Recognition including crop warp per batch | 1.89 ms (1.24–4.54), 10 batches of 1–2 cards | 0.84 ms (0.43–1.24), 2 batches of 2 and 1 cards |

These worker timings exclude scheduling and rendering. The app schedules Auto-Scan on a 1 s interval. These results describe the test matcher and contour path only.

A separate inline Python probe called `remap_results` on two fixed polygons whose swapped card textures differed in color but converted to identical grayscale. The grayscale signature similarity was 1.0 in both slots, so the immediate remap returned old IDs `[A, B]` after the true swap to `[B, A]`. The real-video impact depends on how often different cards reach the association similarity gate.

Code inspection also found that a paused recognition exception remains Pending. The pause guard prevents automatic retry of the same detection snapshot after submission, and the status initially reports the recognition error. The probe did not exercise rendered Tk labels or manual click details.

## Next step

Locate the recorded clips and matching prepared DRAW2 weights, classifier and catalog/index. Replay continuously and paused at the same frame, measure detection, recognition and display lag separately, and label a real move, swap and removal. Check the sidebar during seek and verify that plausible look-alike swaps clear or correct the old names. Webcam and physical cards are deferred until the team meets.
