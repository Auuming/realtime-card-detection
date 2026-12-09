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

## Follow-up with verified DRAW2 assets

Follow-up base `b3c83721a77b8af25b51d76e0fbc60434572dbcf`. Tested implementation remains `fae2f5297b36d3f418aaa1b29d199a5f8f1b2a0a`. Verified the supplied ZIP at `~/.t3/comvision-assets/tablelens-demo-data.zip` with `shasum -a 256`. Result `84decdadb8472963136700367fd4a61e0367f8d21cae2652b1309b563ee12128`. Confirmed `data/` is ignored and extracted only `data/draw2/*` and `data/ygo-demo/*` there. The ZIP contains no videos or legacy `best.pt`. The demo launcher passed its pinned model checksum and reference ID checks. Loaded 14,711 catalog records and 1,004 indexed references. The full suite passed **39/39** again with Ultralytics 8.4.228, PyTorch 2.15.0, ONNX Runtime 1.32.0 and OpenCV 5.0.0.93.

### Recorded gameplay with production models

All four public watch URLs in the demo manifest responded with HTTP 200 through YouTube's oEmbed endpoint, and `yt-dlp --simulate` resolved all four source IDs. Retrieved one public excerpt in the lane only, using `yt-dlp 2026.12.6 --download-sections '*4:00-4:35'` and the imageio-ffmpeg 0.8.2 binary. It was the [theme recording](https://www.youtube.com/watch?v=zarmUlfdNjg&t=240s), with 1920×1080 decoded frames, OpenCV ~29.97 FPS, SHA-256 `928961a57f12dc96eac454019a5b81c6cfa2478970a84bf20ea5b6c317b4625e`. This newly retrieved excerpt has its own frame numbering and bytes. The original five local benchmark clips and their exact frame alignment remain unavailable. The other public sources were checked for availability only.

Commands from the lane root, using the lane-local `YOLO_CONFIG_DIR="$PWD/data/lane-a/ultralytics"`:

```sh
PYTHONDONTWRITEBYTECODE=1 rtk .venv-validation/bin/python -m unittest discover -q
PYTHONDONTWRITEBYTECODE=1 rtk .venv-validation/bin/python run_demo.py --headless --video data/lane-a/theme-later-public.mp4 --output-dir data/lane-a/headless-real --every-seconds 5 --max-frames 7
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 rtk .venv-validation/bin/python -u .venv-validation/real_probe.py
```

- **Headless sampling** produced 52 region predictions, 18 accepted IDs and 34 rejections across seven frames. Counts describe outputs on this clip. Identity and localization accuracy require frame-aligned ground truth.
- **Continuous playback** ran the actual app loop starting at decoded frame 300 for 13 wall-clock seconds with a 20 ms polling interval and mocked Tk widgets. Initial detection published eight Pending regions. The first completed scan published three names and four Unknowns across seven current regions after one detector box dropped. Subsequent changes included regions returning to Pending when appearance changed. By displayed frame 414 the name near (600, 600) had reverted to Pending while hands covered the card group. At frame 425 it was Unknown after the group was picked up. By frame 481 the region was gone. These are display-state observations aligned to visually inspected frames. The name's identity was not independently verified, and this segment had no verified two-card swap.
- **Paused playback** held frame 300 for five seconds. Eight Pending regions appeared at 0.47 s, then three names and five Unknowns at 2.06 s. Exactly one scan completed, with no scan errors. This run reused the loaded detector and matcher from continuous playback.
- **Worker timings** during playback were median 419.48 ms detection (295.52–1969.76 ms, 23 calls, initial warmup included) and 1400.88 ms recognition including crop warp (1223.36–1713.66 ms, six batches of 6–8 regions). On the fixed paused frame they were 430.01 ms detection and 1567.53 ms for the eight-region scan. The playback harness and sampled headless run briefly overlapped on the same CPU, so these timings describe this run under shared load. They exclude capture, queue wait and display, and do not represent a desktop frame-rate benchmark.

### Generated composite with production models

Ran `PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 rtk .venv-validation/bin/python -u .venv-validation/production_replay.py` with the same preset. The probe used the earlier stage layout with 24 frames per stage and a 1920×1080 output. It pasted catalog images for Dark Magical Circle (47222536) and Magician's Rod (7084129). The preset's standalone headless launcher sampled six stages and returned the expected seven named regions, with no regions on the empty or generated distractor frames. The launcher's report labels any input as `real`, including this generated composite.

During continuous playback, the prior overlay names lasted about 254 ms on the 30 px move, 269 ms after the displayed swap, and 460 ms / 269 ms after the two removal transitions. On the swap both old labels cleared to Pending with the next detected snapshot, and the correct new locations had names by frame 54 (swap at 48). Pausing on the initial frame resolved both Pending boxes; seeking to the distractor briefly showed the old field count and then cleared it. The production detector did not propose the distractor, and a separate direct matcher query on its crop returned no match. Continuous median worker times were 247.16 ms detection and 285.64 ms per scan batch of 1–2; the paused medians were 240.86 ms for two detector calls and 241.17 ms for the single two-card scan.

The generated swap shows the position and appearance gate clearing the names for this image pair. The earlier equal-grayscale failure remains a reproducible association limitation. Check a close look-alike swap in recorded gameplay and reproduce the historical labeled benchmark once the original clips are available. Webcam and physical cards remain deferred.
