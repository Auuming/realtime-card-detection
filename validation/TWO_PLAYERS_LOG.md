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

## Next step

- Run `verify_app.py` / labeled demo video with full deps; optional PR from `comvision/two-players`.