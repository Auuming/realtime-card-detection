"""Automated Tk smoke test for Yu-Gi-Oh Two Players UI (no webcam)."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LANE = ROOT / '.lane-local'
FIXTURE_AVI = LANE / 'two_player_smoke.avi'

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from two_player import AXIS_LEFT_RIGHT, AXIS_TOP_BOTTOM, partition_indices, split_line_canvas_segment  # noqa: E402
from ygo_catalog import parse_card  # noqa: E402
from ygo_recognition import YgoRecognitionResult  # noqa: E402


def _load_app_class():
    import app as app_module

    app_module._load_ygo_recognizer = lambda *args, **kwargs: None
    from app import App

    return App


class TkTimeout(Exception):
    pass


def build_fixture_video() -> Path:
    """Two high-contrast card-like rectangles: upper-left and lower-right."""
    LANE.mkdir(parents=True, exist_ok=True)
    height, width = 480, 640
    canvas = np.full((height, width, 3), (36, 48, 42), np.uint8)

    def draw_card(cx, cy, color):
        cw, ch = 84, 118
        x1, y1 = int(cx - cw / 2), int(cy - ch / 2)
        canvas[y1:y1 + ch, x1:x1 + cw] = color
        cv2.rectangle(canvas, (x1, y1), (x1 + cw, y1 + ch), (245, 245, 245), 2)

    draw_card(170, 105, (210, 70, 55))  # BGR blue — top / left
    draw_card(470, 385, (50, 60, 205))  # BGR red — bottom / right

    writer = cv2.VideoWriter(str(FIXTURE_AVI), cv2.VideoWriter_fourcc(*'MJPG'), 10, (width, height))
    if not writer.isOpened():
        raise RuntimeError('MJPG VideoWriter unavailable for fixture')
    for _ in range(40):
        writer.write(canvas)
    writer.release()
    return FIXTURE_AVI


def make_smoke_recognizer():
    cards = {
        9001: parse_card({'id': 9001, 'name': 'SMOKE_CARD_TOP', 'type': 'Monster'}),
        9002: parse_card({'id': 9002, 'name': 'SMOKE_CARD_BOTTOM', 'type': 'Monster'}),
    }

    def recognize(crop_bgr):
        b, g, r = crop_bgr.mean(axis=(0, 1))
        if r > b + 8:
            cid = 9002
        else:
            cid = 9001
        card = cards[cid]
        return YgoRecognitionResult(cid, card.name, 0.99, card, 'smoke')

    recognizer = Mock()
    recognizer.is_ready = lambda: True
    recognizer.banlist_format = 'tcg'
    recognizer.recognize = recognize
    recognizer.rank_candidates = lambda crop, _top_k: [recognize(crop)]
    recognizer.accept_candidates = lambda candidates: candidates[0]
    return recognizer


def pump(root, app, seconds=0.5):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        root.update()
        time.sleep(0.02)


def wait_boxes(root, app, minimum=2, timeout=25):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        root.update()
        if len(app.boxes) >= minimum and app.detection_frame is not None:
            return
        time.sleep(0.02)
    raise AssertionError(f'expected >={minimum} card regions, got {len(app.boxes)}')


def wait_scan(root, app, timeout=30):
    # App tick clears unstale scan results when last_scan_applied is still 0.
    app.last_scan_applied = time.perf_counter()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        root.update()
        app.last_scan_applied = time.perf_counter()
        if app.scan_pending is not None:
            time.sleep(0.02)
            continue
        if len(app.box_results) >= 2 and all(r is not None for r in app.box_results[:2]):
            return
        if len(app.boxes) >= 2 and app.scan_pending is None:
            app.submit_field_scan()
        time.sleep(0.02)
    raise AssertionError('field scan did not populate box_results')


def tray_counts(app):
    return len(app.tray_a_inner.winfo_children()), len(app.tray_b_inner.winfo_children())


def probe_tk(timeout_sec=8):
    import signal
    import tkinter as tk

    def on_alarm(_signum, _frame):
        raise TkTimeout(f'Tk() did not respond within {timeout_sec}s (no GUI session?)')

    signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(timeout_sec)
    try:
        root = tk.Tk()
        root.withdraw()
        root.update_idletasks()
        root.destroy()
    finally:
        signal.alarm(0)


def run_headless_smoke() -> list[str]:
    """Non-Tk checks when desktop is unavailable in CI/agent shells."""
    from vision import detect_cards

    lines = []
    video_path = build_fixture_video()
    lines.append(f'fixture: {video_path} ({video_path.stat().st_size} bytes)')
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    assert ok, 'fixture frame read failed'
    boxes = detect_cards(frame, None)
    assert len(boxes) >= 2, f'expected >=2 regions, got {len(boxes)}'
    lines.append(f'headless_detection: {len(boxes)} regions on fixture')

    height, width = frame.shape[:2]
    for axis_label, axis in (('top_bottom', AXIS_TOP_BOTTOM), ('left_right', AXIS_LEFT_RIGHT)):
        a, b = partition_indices(boxes, (height, width), axis, 0.5)
        assert a and b, f'{axis_label}: expected both sides populated'
        a2, b2 = partition_indices(boxes, (height, width), axis, 0.12)
        assert (len(a), len(b)) != (len(a2), len(b2)), f'{axis_label}: split shift should reassign'
        lines.append(f'headless_{axis_label}: split 0.5 -> A={len(a)} B={len(b)}; 0.12 -> A={len(a2)} B={len(b2)}')

    recognizer = make_smoke_recognizer()
    from vision import warp

    for idx, pts in enumerate(boxes[:2]):
        hit = recognizer.recognize(warp(frame, pts))
        assert hit and hit.name.startswith('SMOKE_CARD'), hit
    lines.append('headless_recognizer: mock names resolved for two warped crops')
    lines.append('LIMITATION: Tk/desktop not available — FIELD CARDS visibility, tray clicks, and on-canvas drag not exercised here')
    return lines


def run_smoke() -> list[str]:
    import tkinter as tk

    App = _load_app_class()
    lines = []
    FIXTURE_AVI.parent.mkdir(parents=True, exist_ok=True)
    video_path = build_fixture_video()
    lines.append(f'fixture: {video_path} ({video_path.stat().st_size} bytes)')

    root = tk.Tk()
    root.geometry('1280x850')
    root.update_idletasks()
    app = App(root, game='ygo', auto_scan=True)
    app.ygo_recognizer = make_smoke_recognizer()
    app.last_scan_applied = time.perf_counter()
    app.start(str(video_path), True)
    pump(root, app, 0.3)
    wait_boxes(root, app)
    wait_scan(root, app)
    lines.append(f'detection: {len(app.boxes)} regions')

    # Single Field baseline
    assert app.field_header.winfo_ismapped(), 'FIELD CARDS should be visible in single-field mode'
    lines.append('single_field: FIELD CARDS visible')

    app.two_player_var.set(True)
    app.on_two_player_toggle()
    pump(root, app, 0.2)
    assert not app.field_header.winfo_ismapped(), 'FIELD CARDS should hide in Two Players'
    assert app.tray_a_outer.winfo_ismapped() and app.tray_b_outer.winfo_ismapped()
    app.refresh_player_trays()
    pump(root, app, 0.1)
    a0, b0 = tray_counts(app)
    assert a0 >= 1 and b0 >= 1, f'expected cards in both trays, got A={a0} B={b0}'
    root.update_idletasks()
    for inner, canvas in (
        (app.tray_a_inner, app.tray_a_canvas),
        (app.tray_b_inner, app.tray_b_canvas),
    ):
        for tile in inner.winfo_children():
            caption = tile.winfo_children()[-1]
            caption_bottom = caption.winfo_rooty() + caption.winfo_height()
            canvas_bottom = canvas.winfo_rooty() + canvas.winfo_height()
            assert caption_bottom <= canvas_bottom, 'card caption is clipped'
    lines.append('tray_captions: both captions fit within their trays')
    trays = (app.tray_a_inner, app.tray_b_inner)
    tiles_before = [tray.winfo_children() for tray in trays]
    app.refresh_player_trays()
    assert [tray.winfo_children() for tray in trays] == tiles_before
    lines.append('tray_refresh: existing tile widgets reused')
    lines.append(f'top_bottom_default: tray A={a0} tray B={b0}')

    # Drag split — reassign without rescan
    fh, fw = app.detection_frame.shape[:2]
    app.split_ratio = 0.12
    app.refresh_player_trays()
    pump(root, app, 0.05)
    a1, b1 = tray_counts(app)
    assert (a1, b1) != (a0, b0), 'drag/reassign should move tiles between trays'
    lines.append(f'drag_split: trays changed ({a0},{b0}) -> ({a1},{b1})')

    app.reset_split()
    pump(root, app, 0.05)
    assert abs(app.split_ratio - 0.5) < 1e-6
    app.refresh_player_trays()
    a2, b2 = tray_counts(app)
    assert a2 >= 1 and b2 >= 1
    lines.append('reset_split: ratio=0.5 trays repopulated')

    # Left / Right axis
    app.split_axis_var.set('Left / Right')
    app.on_split_axis_change()
    pump(root, app, 0.1)
    player_a, player_b = partition_indices(app.boxes, app.detection_frame.shape[:2], app.split_axis(), app.split_ratio)
    assert player_a and player_b
    app.refresh_player_trays()
    assert tray_counts(app)[0] >= 1 and tray_counts(app)[1] >= 1
    cw, ch = max(1, app.canvas.winfo_width()), max(1, app.canvas.winfo_height())
    segment, _ = split_line_canvas_segment(fw, fh, cw, ch, app.split_axis(), app.split_ratio)
    assert abs(segment[0] - segment[2]) < 2 or abs(segment[1] - segment[3]) < 2
    lines.append('left_right_axis: vertical split + trays above/below video')

    # Tile opens matching details
    top_idx = player_a[0]
    app.select_card_by_index(top_idx)
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        root.update()
        if app.detail_pending is None and 'SMOKE_CARD' in app.text.get('1.0', 'end'):
            break
        time.sleep(0.02)
    details = app.text.get('1.0', 'end')
    assert 'SMOKE_CARD' in details, details[:240]
    lines.append(f'tile_details: selected index {top_idx} -> {details.splitlines()[0].strip()}')

    # Back to Single Field
    app.two_player_var.set(False)
    app.on_two_player_toggle()
    pump(root, app, 0.1)
    assert app.field_header.winfo_ismapped()
    assert not app.tray_a_outer.winfo_ismapped()
    lines.append('single_field_restore: FIELD CARDS visible, trays hidden')

    app.close()
    lines.append('PASS: automated Two Players GUI smoke')
    return lines


def main():
    mode = 'gui-only' if '--gui-only' in sys.argv else 'headless-only' if '--headless-only' in sys.argv else 'auto'
    try:
        if mode == 'headless-only':
            lines = run_headless_smoke()
        elif mode == 'gui-only':
            lines = run_smoke()
        else:
            try:
                probe_tk()
                lines = run_smoke()
            except (TkTimeout, OSError, ModuleNotFoundError) as exc:
                lines = run_headless_smoke()
                lines.append(f'tk_probe: skipped full GUI ({exc})')
        for line in lines:
            print(line, flush=True)
        if any('LIMITATION' in line or 'tk_probe' in line for line in lines):
            sys.exit(3)
    except AssertionError as exc:
        print(f'FAIL: {exc}')
        sys.exit(1)


if __name__ == '__main__':
    main()
