# Two Players mode — validation log

**Worktree:** `/Users/kaiartty/.t3/worktrees/realtime-card-detection/comvision-two-players-de3c8e990a54d08d`  
**Branch:** `comvision/two-players`  
**Base (merge-base with main):** `ac0d3fb947ffb1947a8c7ef24bdeb3b30a91968c`  
**Head:** `204bf62fbd00ddcd7afcc2696c3f09b558449c41`

## Scope implemented

- Optional **Two Players** toggle (Yu-Gi-Oh! only). Default **Single Field** keeps FIELD CARDS sidebar, pending/unknown handling, and video click behavior.
- **Two Players:** horizontal trays **Player A** (above video) and **Player B** (below video) with clickable card tiles; right sidebar remains **Card Details** only (FIELD CARDS hidden).
- Player assignment uses **bbox centers** in **frame coordinates** vs a straight split line (top/left → A, bottom/right → B).
- **Top / Bottom** split (default) or **Left / Right**; trays stay above/below video for both axes. No tilted split.
- Cyan split line on the letterboxed video; drag along the perpendicular axis; **Reset split** → center (0.5). Trays refresh on every detection update and immediately while dragging.
- CLI: `--two-players` on startup (with existing Camera / stream, Open video, Auto-Scan).

## Files

| File | Role |
|------|------|
| `two_player.py` | Split geometry, partition, canvas/letterbox helpers |
| `app.py` | UI, trays, drag line, mode toggle |
| `test_two_players.py` | Unit tests |

## Commands and results

```bash
cd /Users/kaiartty/.t3/worktrees/realtime-card-detection/comvision-two-players-de3c8e990a54d08d
python3 -m venv .venv
.venv/bin/pip install numpy
.venv/bin/python -m unittest test_two_players -v
```

**Result:** 4 tests, OK (`test_top_bottom_assigns_by_vertical_center`, `test_left_right_assigns_by_horizontal_center`, `test_moving_split_reclassifies_immediately`, `test_letterboxed_canvas_mapping_and_hit_test`).

Full app stack (`opencv-python`, YGO index, `verify_app.py`, live webcam) was **not** run in this harness — no project venv with full `requirements-ygo.txt` preinstalled.

## Manual test plan (operator)

1. `python app.py --game ygo` — confirm Single Field unchanged (FIELD CARDS, list, video click).
2. Enable **Two Players** — trays appear; FIELD CARDS hidden; details sidebar still works.
3. Open prerecorded video or webcam (`Camera / stream` / `Open video`) — tiles populate per side.
4. Drag split line — cards move between trays without rescan delay.
5. **Reset split** — line at center; reassignment correct.
6. Switch **Left / Right** — vertical line; trays still above/below video.
7. Click one tray tile — correct card details (incl. Auto-Scan hit when enabled).
8. Click video border — same selection path as before (letterboxed coords).

## Limitations

- Split drag starts only when pointer is near the line (±10 px on canvas); otherwise click selects a card.
- Tray thumbnails rebuild each refresh (simple, may flicker on very fast motion).
- Two Players is Yu-Gi-Oh! only (MTG unchanged).

## GUI smoke (2026-12-09)

**Inputs**

| Item | Location |
|------|----------|
| Demo asset zip (verified) | `/Users/kaiartty/.t3/comvision-assets/tablelens-demo-data.zip` SHA256 `84decdadb8472963136700367fd4a61e0367f8d21cae2652b1309b563ee12128` |
| Extract target (gitignored) | `data/` under worktree (`data/ygo-demo`, `data/draw2`, …) |
| UI fixture (gitignored) | `.lane-local/two_player_smoke.avi` — synthetic MJPG, 2 contour-detectable cards (no broadcast clip) |
| Smoke driver | `validation/smoke_two_players_gui.py` |

**Commands**

```bash
cd /Users/kaiartty/.t3/worktrees/realtime-card-detection/comvision-two-players-de3c8e990a54d08d
unzip -qo /Users/kaiartty/.t3/comvision-assets/tablelens-demo-data.zip -d .
/usr/bin/python3 -m venv .venv-tk   # Tk-enabled CPython 3.9
.venv-tk/bin/pip install numpy opencv-python-headless pillow requests
.venv/bin/pip install numpy opencv-python-headless pillow requests   # headless path

.venv/bin/python validation/smoke_two_players_gui.py --headless-only
.venv-tk/bin/python validation/smoke_two_players_gui.py   # auto: GUI if desktop, else headless fallback
```

**Headless results (ran in T3 agent shell)**

```
fixture: .lane-local/two_player_smoke.avi (190670 bytes)
headless_detection: 2 regions on fixture
headless_top_bottom: split 0.5 -> A=1 B=1; 0.12 -> A=0 B=2
headless_left_right: split 0.5 -> A=1 B=1; 0.12 -> A=0 B=2
headless_recognizer: mock names resolved for two warped crops
```

Exit code `3` — script signals partial coverage (`LIMITATION` line present).

**Full Tk GUI checks — not completed in agent shell**

| Check | Status |
|-------|--------|
| Both split axes in live UI | Not run (no GUI) — partition logic covered headlessly for both axes |
| Drag split + Reset | Not run (no GUI) — tray reassignment via `split_ratio` headlessly |
| Tray tile → Card Details | Not run (no GUI) — mock recognizer + `select_card_by_index` path only in `--gui-only` |
| Two Players ↔ Single Field visibility | Not run (no GUI) |
| Prerecorded video in app | Not run — used local fixture only (per brief) |
| Webcam | Skipped (per brief) |

**Concrete environment limitations**

1. **Homebrew Python 3.15** (`.venv`): `_tkinter` missing — cannot import `app.py` / Tk at all.
2. **CPython 3.9 + Tk** (`.venv-tk`): `Tk()` blocks without an interactive macOS GUI session (8–25s probe timeouts in agent shell); full `run_smoke()` never completed here.
3. Operator should run on a logged-in desktop:  
   `.venv-tk/bin/python validation/smoke_two_players_gui.py --gui-only`

## Next step

- Run `--gui-only` smoke on a desktop session; then optional PR from `comvision/two-players`.
## macOS gameplay follow-up

- Starting HEAD `c3c6409`. The desktop uses lane-local Python 3.13 and Tk 9.0.
- Input `~/.t3/comvision-assets/paris-preview.mp4` is a real Paris duel excerpt supplied by the parent thread. OpenCV decoded the first frame at 1920 × 1080. Relaunched the app with this clip, Auto-Scan, and Two Players using the contour detector and gradient-art recognizer.
- Tray height now follows its contents so captions and status tags fit. Restoring Single Field puts Field Cards back above the details text.
- `PYTHONDONTWRITEBYTECODE=1 .lane-local/venv-modern-tk/bin/python validation/smoke_two_players_gui.py --gui-only` passed tray-caption bounds, both axes, drag/reset, matching tile details, and Single Field restore. This automated run uses synthetic detections for recognizer results. Real-footage recognition accuracy remains for visual inspection.

## Tray refresh and Paris playmat detections

- Starting HEAD `4aed938`. The user's screen recording showed empty playmat zones in both trays and frequent changes to captions.
- Removed the temporary `local.tablelens.paris-preview` launchd job. It could restart the process after the application window closed.
- Tray refresh keeps existing widgets and updates captions only when the displayed name or status changes. The Tk smoke verifies widget reuse, caption bounds, both axes, reassignment, reset, tile details, and Single Field restore.
- On six frames of `paris-preview.mp4` at 0–10 seconds, contour detection returned 15–16 regions, including empty playmat zones. The local DRAW2 YOLO weights returned 3–5 regions at confidence .25 and detector size 1920, with no observed empty playmat zones in that sample. Gameplay can still change detections when cards move or hands cover them.

- The tray canvas now uses the same themed background as its contents, so an empty tray does not reveal a contrasting background. The GUI smoke passed with the background change.
- A timed five-second GUI run of the Paris excerpt with DRAW2 completed the normal window close. At close, the app reported five detected regions and a ready recognizer. Visual confirmation of flicker on the user's display remains pending.

## Paris seek controls at minimum window size

- Starting HEAD `cd4807d`. Packed the status and seek controls at the bottom before the expanding body, so populated trays cannot consume their space.
- Tested `paris-preview.mp4` at 1024 × 720 on Tk 9.0. The slider mapped in both modes. Button press/release events sought forward to frame 539/540 and backward to frame 119. Each displayed frame matched an independently decoded frame at the resulting position.
- Switched the capture to non-file mode using the same file as input and confirmed the timeline hid. No physical camera was used. The Two Players GUI smoke also passed.

## On-demand Yu-Gi-Oh! reference images

- Starting HEAD `22f9d0e`. Card Details checks bundled paths and the separate `data/ygo-reference-images/<card-id>.jpg` disk cache before downloading the catalog image URL on the existing asset worker. The crop stays visible during download and on failure; validated image bytes are installed atomically. The worker does not write the catalog.
- Tk 9.0 verification with mocked HTTP and a temporary cache passed automatic crop replacement, cache reuse across modes, bundled-path precedence, invalid response handling, and completion after switching cards or starting the Paris source. The full GUI smoke command `PYTHONDONTWRITEBYTECODE=1 .lane-local/venv-modern-tk/bin/python validation/smoke_two_players_gui.py --gui-only` passed. Live CDN availability was not tested.
