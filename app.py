"""TableLens desktop scanner. All camera/video processing stays local."""
import argparse
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
from catalog import ROOT
from camera_sources import is_still_image_path, parse_source_input, probe_opencv_camera_indices
from vision import detect_cards, signature, warp
from ygo_catalog import format_ban_status_label
from field_tracking import remap_results, validate_field_region
from recognition import create_recognizer
from two_player import (
    AXIS_LEFT_RIGHT,
    AXIS_TOP_BOTTOM,
    near_split_line,
    partition_indices,
    split_line_canvas_segment,
    split_ratio_from_canvas_drag,
)

YGO_SETUP_MSG = (
    'Run ygo_catalog.py & ygo_recognition.py --build-index first.\n\n'
    'Then open a webcam or video and use Auto-Scan to highlight banlist status on the field.'
)

UNKNOWN_CARD = object()

BAN_PRIORITY = {'Forbidden': 0, 'Limited': 1, 'Semi-Limited': 2, 'Unlimited': 3}


def _ban_border_bgr(status):
    if status == 'Forbidden':
        return (0, 0, 255)
    if status in ('Limited', 'Semi-Limited'):
        return (0, 165, 255)
    if status == 'Unlimited':
        return (0, 200, 0)
    return (210, 100, 240)


LOW_CONFIDENCE_TAG = 'LOW'

SELECTION_BORDER_BGR = (80, 255, 255)
SELECTION_FILL_BGR = (0, 215, 255)
SELECTION_FILL_ALPHA = 0.35
HIGHLIGHT_MATCH_THRESHOLD = 0.8


def _fill_selection_tint(frame, int_pts):
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [int_pts], 255)
    region = mask.astype(bool)
    if not region.any():
        return
    blended = frame.astype(np.float32)
    tint = np.array(SELECTION_FILL_BGR, dtype=np.float32)
    blended[region] = blended[region] * (1.0 - SELECTION_FILL_ALPHA) + tint * SELECTION_FILL_ALPHA
    frame[:] = blended.astype(np.uint8)


def clamp_video_frame(frame, video_frames):
    if video_frames <= 0:
        return 0
    return int(min(max(round(float(frame)), 0), video_frames - 1))


def seek_frame_by_seconds(current_frame, delta_seconds, fps, video_frames):
    if video_frames <= 0 or fps <= 0:
        return 0
    return clamp_video_frame(current_frame + round(delta_seconds * fps), video_frames)


def _result_low_confidence(result):
    return getattr(result, 'low_confidence', False)


def _result_accepted(result):
    return result is not None and result is not UNKNOWN_CARD and not _result_low_confidence(result)


def _ban_short_tag(status):
    if status == 'Forbidden':
        return 'FORBIDDEN'
    if status == 'Limited':
        return 'LIMITED'
    if status == 'Semi-Limited':
        return 'SEMI-LIMITED'
    if status == 'Unlimited':
        return 'OK'
    return 'UNKNOWN'


def _load_ygo_recognizer(backbone, banlist_format, data_dir='data/ygo', min_score=.55, min_margin=0,
                         draw2_dir='data/draw2', **draw2_options):
    try:
        from ygo_recognition import create_ygo_recognizer
    except ImportError:
        return None
    return create_ygo_recognizer(
        data_dir=data_dir,
        backbone=backbone,
        banlist_format=banlist_format,
        min_score=min_score,
        min_margin=min_margin,
        draw2_dir=draw2_dir,
        **draw2_options,
    )


class App:
    def __init__(
        self,
        root,
        model=None,
        backend='collectorvision',
        recognizer=None,
        game='mtg',
        banlist_format='tcg',
        backbone='dinov2',
        auto_scan=False,
        ygo_data_dir='data/ygo',
        ygo_min_score=.55,
        ygo_min_margin=0,
        max_frame_width=1100,
        draw2_dir='data/draw2',
        detector_confidence=.35,
        detector_size=640,
        max_card_area_fraction=1.0,
        field_region=None,
        draw2_crop_retry=False,
        draw2_retry_reference_dir=None,
        hide_weak_gradient=False,
    ):
        self.root = root
        self.game = game
        self.is_ygo = game == 'ygo'
        self.banlist_format = banlist_format
        self.backbone = backbone
        self.hide_weak_gradient = hide_weak_gradient
        if max_frame_width < 1:
            raise ValueError('max_frame_width must be positive')
        self.max_frame_width = max_frame_width
        self.detector_confidence = detector_confidence
        self.detector_size = detector_size
        self.max_card_area_fraction = max_card_area_fraction
        self.field_region = validate_field_region(field_region)
        self.last_scan_applied = 0
        self.last_scan_frame = None

        if self.is_ygo:
            self.ygo_data_dir = Path(ygo_data_dir)
            self.ygo_image_cache = ROOT / 'data' / 'ygo-reference-images'
            root.title('CardPomDonBan | Yu-Gi-Oh!')
            self.ygo_recognizer = _load_ygo_recognizer(backbone, banlist_format, ygo_data_dir,
                                                       ygo_min_score, ygo_min_margin, draw2_dir,
                                                       crop_retry=draw2_crop_retry,
                                                       retry_reference_dir=(draw2_retry_reference_dir
                                                                            or self.ygo_image_cache))
            self.recognizer = None
        else:
            root.title('CardPomDonBan | Magic: The Gathering')
            self.ygo_recognizer = None
            self.recognizer = recognizer or create_recognizer(backend, defer_details=True)

        root.geometry('1280x850')
        root.minsize(1024, 720)
        self.model = None
        if model:
            from ultralytics import YOLO
            self.model = YOLO(model)
        self.capture = None
        self.still_image = False
        self.is_file = False
        self.paused = False
        self.generation = 0
        self.pending = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.detail_pool = ThreadPoolExecutor(max_workers=1)
        self.scan_pool = ThreadPoolExecutor(max_workers=1) if self.is_ygo else None
        self.detail_pending = None
        self.scan_pending = None
        self.asset_pool = ThreadPoolExecutor(max_workers=1)
        self.asset_pending = None
        self.camera_pool = ThreadPoolExecutor(max_workers=1)
        self.camera_pending = None
        self.selected_key = None
        self.selected_score = 0
        self.displayed_card = None
        self.ygo_selected = None
        self.highlight_index = None
        self.highlight_anchor = None
        self.selection_token = 0
        self.preview_photo = None
        self.detail_photo = None
        self.detection_frame = None
        self.frame = None
        self.boxes = []
        self.box_results = []
        self.last_submit = 0
        self.last_read = 0
        self.last_auto_scan = 0
        self.auto_scan_interval = 1.0
        self.interval = 1 / 30
        self.video_fps = 0
        self.video_frames = 0
        self.video_frame = -1
        self.video_ended = False
        self.scrubbing = False
        self.split_ratio = 0.5
        self.split_dragging = False
        self.scale = 1.0
        self.offset = (0, 0)

        bar = ttk.Frame(root, padding=10)
        bar.pack(fill='x')
        ttk.Label(bar, text='CardPomDonBan', font=('Segoe UI', 18, 'bold')).pack(side='left', padx=10)
        ttk.Label(bar, text='Camera index / stream URL:').pack(side='left', padx=(4, 2))
        self.source = tk.StringVar(value='0')
        self.source_combo = ttk.Combobox(
            bar,
            textvariable=self.source,
            width=26,
            values=['(searching for cameras…)'],
            postcommand=self.schedule_camera_discovery,
        )
        self.source_combo.pack(side='left')
        ttk.Button(bar, text='Camera / stream', command=self.open_source).pack(side='left', padx=4)
        ttk.Button(bar, text='Open video / image', command=self.open_file).pack(side='left', padx=4)
        self.pause_button = ttk.Button(bar, text='Pause', command=self.toggle)
        self.pause_button.pack(side='left', padx=4)

        if self.is_ygo:
            self.auto_scan_var = tk.BooleanVar(value=auto_scan)
            ttk.Checkbutton(
                bar,
                text='Auto-Scan',
                variable=self.auto_scan_var,
            ).pack(side='left', padx=8)
            ttk.Label(bar, text='Format').pack(side='left')
            self.format_var = tk.StringVar(value=banlist_format.upper())
            fmt = ttk.Combobox(
                bar,
                textvariable=self.format_var,
                values=['TCG', 'OCG', 'GOAT'],
                state='readonly',
                width=6,
            )
            fmt.pack(side='left', padx=4)
            fmt.bind('<<ComboboxSelected>>', self.on_format_change)
            player_bar = ttk.Frame(root, padding=(10, 0, 10, 6))
            player_bar.pack(fill='x')
            self.two_player_var = tk.BooleanVar(value=False)
            ttk.Checkbutton(
                player_bar,
                text='Two Players',
                variable=self.two_player_var,
                command=self.on_two_player_toggle,
            ).pack(side='left', padx=(12, 4))
            self.split_axis_var = tk.StringVar(value='Top / Bottom')
            self.split_axis_combo = ttk.Combobox(
                player_bar,
                textvariable=self.split_axis_var,
                values=['Top / Bottom', 'Left / Right'],
                state='disabled',
                width=14,
            )
            self.split_axis_combo.pack(side='left', padx=4)
            self.split_axis_combo.bind('<<ComboboxSelected>>', self.on_split_axis_change)
            self.reset_split_button = ttk.Button(
                player_bar,
                text='Reset split',
                command=self.reset_split,
                state='disabled',
            )
            self.reset_split_button.pack(side='left', padx=4)

        body = ttk.Frame(root)
        self.main_column = ttk.Frame(body)
        self.main_column.pack(side='left', fill='both', expand=True)
        self.main_column.grid_columnconfigure(0, weight=1)
        if self.is_ygo:
            self.tray_a_outer, self.tray_a_inner, self.tray_a_canvas = self._build_horizontal_tray(
                self.main_column,
                'Player A — top / left',
            )
            self.tray_b_outer, self.tray_b_inner, self.tray_b_canvas = self._build_horizontal_tray(
                self.main_column,
                'Player B — bottom / right',
            )
            self.tray_a_outer.grid_remove()
            self.tray_b_outer.grid_remove()
            self.tray_a_label = self.tray_a_outer.winfo_children()[0]
            self.tray_b_label = self.tray_b_outer.winfo_children()[0]
        else:
            self.tray_a_outer = self.tray_a_inner = self.tray_a_canvas = None
            self.tray_b_outer = self.tray_b_inner = self.tray_b_canvas = None
            self.tray_a_label = self.tray_b_label = None
        self.canvas = tk.Canvas(self.main_column, bg='#101820', highlightthickness=0, height=420)
        self.canvas.grid(row=0, column=0, sticky='nsew')
        self.canvas.bind('<Button-1>', self.on_canvas_press)
        self.canvas.bind('<B1-Motion>', self.on_canvas_drag)
        self.canvas.bind('<ButtonRelease-1>', self.on_canvas_release)
        side = ttk.Frame(body, width=310, padding=15)
        side.pack(side='right', fill='y')
        side.pack_propagate(False)
        ttk.Label(side, text='CARD DETAILS', font=('Segoe UI', 16, 'bold')).pack(anchor='w')
        self.image_label = ttk.Label(side)
        self.image_label.pack(pady=10)
        self.image_status = tk.StringVar(value='')
        ttk.Label(side, textvariable=self.image_status, wraplength=275).pack()
        self.retry_button = ttk.Button(side, text='Retry image / details', command=lambda: self.load_assets(force=True))
        self.retry_button.pack(pady=4)
        self.retry_button.state(['disabled'])

        self.field_header = None
        self.field_count_label = None
        self.field_frame = None
        if self.is_ygo:
            self.field_header = ttk.Label(side, text='FIELD CARDS', font=('Segoe UI', 12, 'bold'))
            self.field_header.pack(anchor='w', pady=(8, 2))
            self.field_count = tk.StringVar(
                value='0 regions | 0 identified | 0 low confidence | 0 pending | 0 unknown',
            )
            self.field_count_label = ttk.Label(side, textvariable=self.field_count)
            self.field_count_label.pack(anchor='w')
            self.field_frame = ttk.Frame(side)
            self.field_frame.pack(fill='x', pady=(0, 8))
            self.field_list = tk.Listbox(self.field_frame, height=6, font=('Segoe UI', 9))
            field_scroll = ttk.Scrollbar(self.field_frame, orient='vertical', command=self.field_list.yview)
            self.field_list.configure(yscrollcommand=field_scroll.set)
            self.field_list.pack(side='left', fill='x', expand=True)
            field_scroll.pack(side='right', fill='y')
            self.field_list.bind('<<ListboxSelect>>', self.on_field_list_select)
            self.field_list_indices = []
        else:
            self.field_list = None
            self.field_count = None

        self.text = tk.Text(side, wrap='word', font=('Segoe UI', 11), height=20, relief='flat')
        self.text.pack(fill='both', expand=True)

        if self.is_ygo:
            self._set_ygo_startup_text()
        else:
            self.set_text(
                'Open a webcam, video file, or direct RTSP/HTTP video stream.\n\n'
                'Click a detected card to inspect its reference image and rules.\n\n'
                + self.recognizer.description
                + '\n\nFirst lookup of a card needs internet for its image and rules; later lookups use the local cache.'
            )

        det_label = 'YOLO detector' if model else 'Contour baseline'
        if self.is_ygo:
            ready = self.ygo_recognizer and self.ygo_recognizer.is_ready()
            ygo_status = 'YGO index ready' if ready else 'YGO index not built'
            self.status = tk.StringVar(value=f'Ready | {det_label} | {ygo_status}')
        else:
            self.status = tk.StringVar(value='Ready | ' + det_label)
        self.status_bar = ttk.Label(root, textvariable=self.status, padding=8)
        self.status_bar.pack(side='bottom', fill='x')
        body.pack(fill='both', expand=True)
        self.timeline = ttk.Frame(root, padding=(10, 0, 10, 8))
        self.playhead = tk.DoubleVar()
        self.time_text = tk.StringVar()
        self.seek_back_button = ttk.Button(self.timeline, text='−5s', width=5, command=lambda: self.seek_seconds(-5))
        self.seek_fwd_button = ttk.Button(self.timeline, text='+5s', width=5, command=lambda: self.seek_seconds(5))
        self.seek_back_button.pack(side='left', padx=(0, 6))
        self.seek_bar = ttk.Scale(self.timeline, variable=self.playhead, command=self.seek)
        self.seek_bar.pack(side='left', fill='x', expand=True, padx=(0, 6))
        self.seek_fwd_button.pack(side='left', padx=(0, 10))
        self.seek_bar.bind('<ButtonPress-1>', self.begin_scrub)
        self.seek_bar.bind('<B1-Motion>', self.preview_scrub)
        self.seek_bar.bind('<ButtonRelease-1>', self.end_scrub)
        ttk.Label(self.timeline, textvariable=self.time_text).pack(side='right')
        root.protocol('WM_DELETE_WINDOW', self.close)
        self._apply_main_column_layout()
        root.update_idletasks()
        root.after(20, self.tick)

    def _set_ygo_startup_text(self):
        if not self.ygo_recognizer:
            self.set_text(YGO_SETUP_MSG)
            return
        if not self.ygo_recognizer.is_ready():
            self.set_text(YGO_SETUP_MSG)
            return
        self.set_text(
            'Yu-Gi-Oh! field scanner (one camera per field).\n\n'
            'Enable Auto-Scan to recognize every detected card and color borders by banlist.\n'
            'Click a card border for full details.\n\n'
            f'Backbone: {self.backbone} | Format: {self.banlist_format.upper()}'
        )

    def set_text(self, text):
        self.text.configure(state='normal')
        self.text.delete('1.0', 'end')
        self.text.insert('1.0', text)
        self.text.configure(state='disabled')

    def _update_pause_ui(self):
        self.pause_button.configure(text='Resume' if self.paused else 'Pause')

    def _ygo_ban_display(self, status):
        return format_ban_status_label(status)

    def _set_highlight_index(self, idx):
        if self.detection_frame is None or idx is None or idx < 0 or idx >= len(self.boxes):
            self.highlight_index = None
            self.highlight_anchor = None
            return
        self.highlight_index = idx
        crop = warp(self.detection_frame, self.boxes[idx])
        self.highlight_anchor = signature(crop)
        self._sync_field_list_selection()

    def _sync_field_list_selection(self):
        if self.field_list is None or self.two_player_enabled():
            return
        if self.highlight_index is None:
            self.field_list.selection_clear(0, 'end')
            return
        try:
            row = self.field_list_indices.index(self.highlight_index)
        except ValueError:
            self.field_list.selection_clear(0, 'end')
            return
        self.field_list.selection_clear(0, 'end')
        self.field_list.selection_set(row)
        self.field_list.see(row)

    def _refresh_highlight_index(self):
        if self.highlight_anchor is None:
            return
        if self.detection_frame is None or not self.boxes:
            self.highlight_index = None
            self.highlight_anchor = None
            self._sync_field_list_selection()
            return
        best_index = None
        best_similarity = HIGHLIGHT_MATCH_THRESHOLD
        anchor = self.highlight_anchor
        for idx, pts in enumerate(self.boxes):
            crop = warp(self.detection_frame, pts)
            rotated = cv2.rotate(crop, cv2.ROTATE_180)
            similarity = max(
                float(anchor @ signature(crop)),
                float(anchor @ signature(rotated)),
            )
            if similarity >= best_similarity:
                best_similarity = similarity
                best_index = idx
        if best_index is None:
            self.highlight_index = None
            self.highlight_anchor = None
        else:
            self.highlight_index = best_index
        self._sync_field_list_selection()

    def seek_seconds(self, delta_seconds):
        if not self.capture or not self.video_frames or not self.video_fps:
            return False
        paused = self.paused
        current = self.video_frame if self.video_frame >= 0 else int(round(self.playhead.get()))
        target = seek_frame_by_seconds(current, delta_seconds, self.video_fps, self.video_frames)
        ok = self.seek(target)
        if ok:
            self.paused = paused
            self._update_pause_ui()
        return ok

    def on_format_change(self, _event=None):
        label = self.format_var.get().strip().upper()
        mapping = {'TCG': 'tcg', 'OCG': 'ocg', 'GOAT': 'goat'}
        self.banlist_format = mapping.get(label, 'tcg')
        if self.ygo_recognizer is not None:
            self.ygo_recognizer.banlist_format = self.banlist_format
        self.refresh_field_list()
        if self.ygo_selected is not None:
            self.show_ygo_detail(self.ygo_selected)

    @staticmethod
    def _build_horizontal_tray(parent, title):
        outer = ttk.Frame(parent)
        ttk.Label(outer, text=title, font=('Segoe UI', 10, 'bold')).pack(anchor='w', padx=4, pady=(4, 0))
        row = ttk.Frame(outer)
        row.pack(fill='x', padx=4, pady=(0, 4))
        tray_background = ttk.Style(row).lookup('TFrame', 'background')
        if not tray_background:
            tray_background = row.winfo_toplevel().cget('background')
        canvas = tk.Canvas(row, height=92, bg=tray_background, highlightthickness=0)
        scroll = ttk.Scrollbar(row, orient='horizontal', command=canvas.xview)
        canvas.configure(xscrollcommand=scroll.set)
        canvas.pack(side='top', fill='x', expand=True)
        scroll.pack(side='bottom', fill='x')
        inner = ttk.Frame(canvas)
        window_id = canvas.create_window((0, 0), window=inner, anchor='nw')

        def on_configure(event, c=canvas, wid=window_id):
            c.configure(
                height=max(92, inner.winfo_reqheight()),
                scrollregion=c.bbox('all'),
            )
            c.itemconfigure(wid, width=max(c.winfo_width(), inner.winfo_reqwidth()))

        inner.bind('<Configure>', on_configure)
        canvas.bind('<Configure>', on_configure)
        return outer, inner, canvas

    def two_player_enabled(self):
        return self.is_ygo and getattr(self, 'two_player_var', None) and self.two_player_var.get()

    def split_axis(self):
        if self.split_axis_var.get().startswith('Left'):
            return AXIS_LEFT_RIGHT
        return AXIS_TOP_BOTTOM

    def _apply_main_column_layout(self):
        if not self.is_ygo:
            self.main_column.grid_rowconfigure(0, weight=1, minsize=320)
            return
        enabled = self.two_player_enabled()
        if enabled:
            self.main_column.grid_rowconfigure(0, weight=0, minsize=0)
            self.main_column.grid_rowconfigure(1, weight=1, minsize=320)
            self.main_column.grid_rowconfigure(2, weight=0, minsize=0)
        else:
            self.main_column.grid_rowconfigure(0, weight=1, minsize=320)
            self.main_column.grid_rowconfigure(1, weight=0, minsize=0)
            self.main_column.grid_rowconfigure(2, weight=0, minsize=0)

    def on_two_player_toggle(self):
        enabled = self.two_player_enabled()
        state = 'readonly' if enabled else 'disabled'
        self.split_axis_combo.configure(state=state)
        self.reset_split_button.configure(state='normal' if enabled else 'disabled')
        if self.field_header is not None:
            if enabled:
                self.field_header.pack_forget()
                self.field_count_label.pack_forget()
                self.field_frame.pack_forget()
                self.canvas.grid(row=1, column=0, sticky='nsew')
                self.tray_a_outer.grid(row=0, column=0, sticky='ew')
                self.tray_b_outer.grid(row=2, column=0, sticky='ew')
            else:
                self.tray_a_outer.grid_remove()
                self.tray_b_outer.grid_remove()
                self.canvas.grid(row=0, column=0, sticky='nsew')
                self.field_header.pack(before=self.text, anchor='w', pady=(8, 2))
                self.field_count_label.pack(before=self.text, anchor='w')
                self.field_frame.pack(before=self.text, fill='x', pady=(0, 8))
        self._apply_main_column_layout()
        self.main_column.update_idletasks()
        self._update_tray_axis_labels()
        self.refresh_field_list()

    def on_split_axis_change(self, _event=None):
        self._update_tray_axis_labels()
        self.refresh_player_trays()

    def _update_tray_axis_labels(self):
        if not self.is_ygo or self.tray_a_label is None:
            return
        if self.split_axis() == AXIS_LEFT_RIGHT:
            self.tray_a_label.configure(text='Player A — top / left (field split: left ↔ right)')
            self.tray_b_label.configure(text='Player B — bottom / right (field split: left ↔ right)')
        else:
            self.tray_a_label.configure(text='Player A — top / left (field split: top ↔ bottom)')
            self.tray_b_label.configure(text='Player B — bottom / right (field split: top ↔ bottom)')

    def reset_split(self):
        self.split_ratio = 0.5
        self.refresh_player_trays()

    def on_field_list_select(self, _event=None):
        if self.two_player_enabled():
            return
        selection = self.field_list.curselection()
        if not selection:
            return
        row = selection[0]
        if row < len(getattr(self, 'field_list_indices', [])):
            self.select_card_by_index(self.field_list_indices[row])

    def _card_tile_label(self, idx):
        result = self.box_results[idx] if idx < len(self.box_results) else None
        if result is None:
            return f'Card {idx + 1}', 'Pending'
        if result is UNKNOWN_CARD:
            return f'Card {idx + 1}', 'Unknown'
        if _result_low_confidence(result):
            name = result.name or f'id {result.card_id}'
            return name, 'Low confidence'
        fmt = self.banlist_format
        status = self._ygo_ban_display(result.details.ban_status(fmt))
        name = result.name or f'id {result.card_id}'
        return name, status

    def refresh_player_trays(self):
        if not self.two_player_enabled() or self.tray_a_inner is None:
            return
        frame = self.detection_frame
        player_a, player_b = (), ()
        if frame is not None:
            player_a, player_b = partition_indices(
                self.boxes, frame.shape[:2], self.split_axis(), self.split_ratio,
            )
        for inner, indices in ((self.tray_a_inner, player_a), (self.tray_b_inner, player_b)):
            tiles = inner.winfo_children()
            for tile in tiles[len(indices):]:
                tile.destroy()
            for slot, idx in enumerate(indices):
                if slot < len(tiles):
                    tile = tiles[slot]
                    thumb_label, text_label = tile.winfo_children()
                else:
                    tile = ttk.Frame(inner, padding=2)
                    tile.pack(side='left', padx=2, pady=2)
                    thumb_label = ttk.Label(tile)
                    thumb_label.pack()
                    text_label = ttk.Label(tile, font=('Segoe UI', 8), justify='center')
                    text_label.pack()
                    for widget in (tile, thumb_label, text_label):
                        widget.bind(
                            '<Button-1>',
                            lambda _event, card_tile=tile: self.select_card_by_index(card_tile.card_index),
                        )
                if getattr(tile, 'snapshot', None) is not frame or tile.card_index != idx:
                    tile.snapshot = frame
                    tile.card_index = idx
                    try:
                        crop = warp(frame, self.boxes[idx])
                        preview = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                        preview.thumbnail((56, 78))
                        thumb_label.photo = ImageTk.PhotoImage(preview)
                    except (cv2.error, ValueError):
                        thumb_label.photo = None
                    thumb_label.configure(image=thumb_label.photo or '')
                name, status = self._card_tile_label(idx)
                short_status = status.split(' (', 1)[0] if ' (' in status else status
                tag = (
                    status.upper()
                    if status in ('Pending', 'Unknown', 'Low confidence')
                    else _ban_short_tag(short_status)
                )
                caption = f'{name[:22]}\n[{tag}]'
                if text_label.cget('text') != caption:
                    text_label.configure(text=caption)

    def on_canvas_press(self, event):
        if self.two_player_enabled() and self.detection_frame is not None:
            frame = self.detection_frame
            height, width = frame.shape[:2]
            cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
            if near_split_line(
                event.x,
                event.y,
                width,
                height,
                cw,
                ch,
                self.split_axis(),
                self.split_ratio,
            ):
                self.split_dragging = True
                return
        self.click(event)

    def on_canvas_drag(self, event):
        if not self.split_dragging or not self.two_player_enabled() or self.detection_frame is None:
            return
        frame = self.detection_frame
        height, width = frame.shape[:2]
        self.split_ratio = split_ratio_from_canvas_drag(
            event.x,
            event.y,
            width,
            height,
            self.scale,
            self.offset[0],
            self.offset[1],
            self.split_axis(),
        )
        self.refresh_player_trays()

    def on_canvas_release(self, _event):
        self.split_dragging = False

    def ygo_ready(self):
        return self.ygo_recognizer is not None and self.ygo_recognizer.is_ready()

    def open_file(self):
        path = filedialog.askopenfilename(
            filetypes=[
                ('Media', '*.mp4 *.avi *.mov *.mkv *.jpg *.jpeg *.png *.webp *.bmp'),
                ('Video', '*.mp4 *.avi *.mov *.mkv'),
                ('Images', '*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff'),
                ('All', '*.*'),
            ]
        )
        if not path:
            return
        if is_still_image_path(path):
            self.start_image(path)
        else:
            self.start(path, True)

    def _camera_probe_skipped(self):
        return self.capture is not None and not self.is_file

    def schedule_camera_discovery(self):
        if self._camera_probe_skipped():
            if self.source_combo['values'] == ('(searching for cameras…)',):
                self.source_combo.configure(values=['(stop live capture to scan for cameras)'])
        elif self.camera_pending is None:
            self.camera_pending = self.camera_pool.submit(probe_opencv_camera_indices)

    def _apply_camera_discovery(self):
        future = self.camera_pending
        if future is None or not future.done():
            return
        self.camera_pending = None
        if self._camera_probe_skipped():
            return
        try:
            indices = future.result()
        except (cv2.error, OSError):
            indices = []
        values = [f'{index} — Camera {index}' for index in indices]
        self.source_combo.configure(
            values=values or ['(no cameras detected — type an index or stream URL)'],
        )
        popdown = self.root.tk.call('ttk::combobox::PopdownWindow', self.source_combo)
        if self.root.tk.call('winfo', 'ismapped', popdown):
            self.root.tk.call('ttk::combobox::ConfigureListbox', self.source_combo)

    def open_source(self):
        label = self.source.get().strip()
        if label.startswith('('):
            messagebox.showinfo(
                'Choose a source',
                'Pick a listed camera, type a numeric index (default 0), or paste a stream URL.',
            )
            return
        self.start(parse_source_input(label), False)

    def _reset_source_state(self):
        if self.capture:
            self.capture.release()
        self.capture = None
        self.still_image = False
        self.timeline.pack_forget()
        self.video_frames = 0
        self.video_frame = -1
        self.video_ended = False
        self.scrubbing = False
        self.last_read = 0
        self.last_auto_scan = 0
        self.generation += 1
        self.boxes = []
        self.box_results = []
        self.frame = None
        self.detection_frame = None
        self.clear_selection()
        hint = 'Enable Auto-Scan or click a card border for details.' if self.is_ygo else (
            'Click a card border to identify it and load its details.'
        )
        self.set_text(hint)

    def start_image(self, path):
        image = cv2.imread(str(path))
        if image is None or image.size == 0:
            messagebox.showerror('Source unavailable', 'Could not open that image file.')
            return
        self._reset_source_state()
        self.still_image = True
        self.is_file = True
        self.paused = True
        self.interval = 1 / 30
        self._update_pause_ui()
        now = time.perf_counter()
        self.last_read = now
        self.set_frame(image)
        self.submit_detection(now)
        self.status.set('Still image | Auto-Scan recognizes detected cards')

    def start(self, source, is_file):
        self._reset_source_state()
        self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            self.capture.release()
            self.capture = None
            messagebox.showerror(
                'Source unavailable',
                'Could not open source. Check path, camera permissions, or direct stream URL.',
            )
            return
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.interval = 1 / fps if is_file and 1 < fps < 240 else 1 / 30
        self.is_file, self.paused = is_file, False
        self._update_pause_ui()
        if is_file:
            frames = self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if np.isfinite(frames) and frames >= 1 and np.isfinite(fps) and fps > 0:
                self.video_frames = int(frames)
                self.video_fps = fps
                self.seek_bar.configure(to=max(1, self.video_frames - 1))
                self.update_timeline(0)
                self.timeline.pack(before=self.status_bar, side='bottom', fill='x')
        self.status.set('Running | click a card for details')

    def toggle(self):
        if self.video_ended:
            if self.seek(0):
                self.paused = False
                self._update_pause_ui()
            return
        self.paused = not self.paused
        self._update_pause_ui()

    @staticmethod
    def format_time(seconds):
        minutes, seconds = divmod(int(seconds), 60)
        if minutes >= 60:
            hours, minutes = divmod(minutes, 60)
            return f'{hours}:{minutes:02d}:{seconds:02d}'
        return f'{minutes:02d}:{seconds:02d}'

    def update_timeline(self, frame):
        self.playhead.set(min(frame, max(1, self.video_frames - 1)))
        elapsed = self.format_time(frame / self.video_fps)
        duration = self.format_time(self.video_frames / self.video_fps)
        self.time_text.set(f'{elapsed} / {duration}')

    def begin_scrub(self, event):
        self.scrubbing = True
        self.seek_bar.focus_set()
        return self.preview_scrub(event)

    def preview_scrub(self, event):
        if self.scrubbing:
            self.update_timeline(self.seek_bar.get(event.x, event.y))
        return 'break'

    def end_scrub(self, event):
        if self.scrubbing:
            self.scrubbing = False
            self.seek(self.seek_bar.get(event.x, event.y))
        return 'break'

    def seek(self, frame):
        if not self.capture or not self.video_frames:
            return False
        target = clamp_video_frame(frame, self.video_frames)
        if self.capture.set(cv2.CAP_PROP_POS_FRAMES, target):
            ok, image = self.capture.read()
            if not ok:
                # Some decoders report a frame count longer than the readable clip.
                position = self.capture.get(cv2.CAP_PROP_POS_FRAMES)
                if np.isfinite(position) and 0 < position < target:
                    last_frame = int(position) - 1
                    if self.capture.set(cv2.CAP_PROP_POS_FRAMES, last_frame):
                        ok, image = self.capture.read()
                        if ok:
                            target = last_frame
                            self.video_frames = last_frame + 1
                            self.seek_bar.configure(to=max(1, last_frame))
            if ok:
                self.generation += 1
                self.clear_selection()
                hint = 'Enable Auto-Scan or click a card border for details.' if self.is_ygo else (
                    'Click a card border to identify it and load its details.'
                )
                self.set_text(hint)
                self.boxes = []
                self.box_results = []
                self.detection_frame = None
                if self.pending:
                    self.pending.cancel()
                if self.scan_pending:
                    self.scan_pending.cancel()
                    self.scan_pending = None
                self.video_frame = target
                self.video_ended = False
                self.update_timeline(target)
                self.last_read = time.perf_counter()
                self.set_frame(image)
                self.submit_detection(self.last_read)
                return True
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, self.video_frame + 1)
        self.update_timeline(self.video_frames if self.video_ended else max(self.video_frame, 0))
        self.status.set('Could not seek to that point in the video')
        return False

    def set_frame(self, frame):
        scale = min(1.0, self.max_frame_width / frame.shape[1])
        self.frame = cv2.resize(frame, None, fx=scale, fy=scale)

    def submit_detection(self, now):
        self.pending = self.pool.submit(self.analyze, self.frame.copy(), self.generation)
        self.last_submit = now

    def analyze(self, frame, generation):
        started = time.perf_counter()
        points = detect_cards(frame, self.model, confidence=self.detector_confidence,
                              image_size=self.detector_size, max_area_fraction=self.max_card_area_fraction)
        if self.field_region is not None:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = self.field_region
            points = [p for p in points if x1*w <= p.mean(axis=0)[0] <= x2*w and y1*h <= p.mean(axis=0)[1] <= y2*h]
        return generation, points, frame, (time.perf_counter() - started) * 1000

    def recognize_field_crop(self, crop_bgr):
        """GUI path: rank top-2, apply accept_candidates, else tentative or Unknown."""
        candidates = self.ygo_recognizer.rank_candidates(crop_bgr, 2)
        if not candidates:
            return UNKNOWN_CARD
        accepted = self.ygo_recognizer.accept_candidates(candidates)
        if accepted is not None:
            return accepted
        if (getattr(self, 'hide_weak_gradient', False)
                and candidates[0].source == 'gradient_art'
                and not candidates[0].neural_corroborated
                and len(candidates) >= 2
                and candidates[0].score < self.ygo_recognizer.min_score
                and candidates[0].score - candidates[1].score <= .02):
            return UNKNOWN_CARD
        return replace(candidates[0], low_confidence=True)

    def submit_field_scan(self):
        if not self.is_ygo or not self.ygo_ready() or self.scan_pending is not None:
            return
        if self.detection_frame is None or not self.boxes:
            return
        snapshot = self.detection_frame.copy()
        boxes = [pts.copy() for pts in self.boxes]
        generation = self.generation
        self.last_scan_frame = self.detection_frame
        self.scan_pending = self.scan_pool.submit(self.run_field_scan, snapshot, boxes, generation)

    def run_field_scan(self, frame, boxes, generation):
        results = []
        errors = []
        for pts in boxes:
            try:
                crop = warp(frame, pts)
                hit = self.recognize_field_crop(crop)
            except Exception as exc:
                errors.append(str(exc))
                results.append(None)
            else:
                results.append(hit)
        return generation, frame, boxes, results, errors

    def refresh_field_list(self):
        if not self.is_ygo:
            return
        unknown = sum(result is UNKNOWN_CARD for result in self.box_results)
        low_confidence = sum(_result_low_confidence(result) for result in self.box_results)
        identified = sum(_result_accepted(result) for result in self.box_results)
        pending = len(self.boxes) - identified - low_confidence - unknown
        self.field_count.set(
            f'{len(self.boxes)} regions | {identified} identified | {low_confidence} low confidence | '
            f'{pending} pending | {unknown} unknown'
        )
        entries = []
        for idx, pts in enumerate(self.boxes):
            result = self.box_results[idx] if idx < len(self.box_results) else None
            if result is None or result is UNKNOWN_CARD:
                status = 'Unknown' if result is UNKNOWN_CARD else 'Pending'
                entries.append((4, f'Card {idx + 1}', status, idx, status))
                continue
            if _result_low_confidence(result):
                name = result.name or f'id {result.card_id}'
                entries.append((5, name, 'Low confidence', idx, 'Low confidence'))
                continue
            fmt = self.banlist_format
            raw_status = result.details.ban_status(fmt)
            display_status = self._ygo_ban_display(raw_status)
            pri = BAN_PRIORITY.get(raw_status, 9)
            name = result.name or f'id {result.card_id}'
            entries.append((pri, name, display_status, idx, raw_status))
        entries.sort(key=lambda row: (row[0], row[1].lower()))
        self.field_list.delete(0, 'end')
        self.field_list_indices = []
        for _pri, name, status, idx, raw_status in entries:
            tag = (
                status.upper()
                if status in ('Pending', 'Unknown', 'Low confidence')
                else _ban_short_tag(raw_status)
            )
            self.field_list.insert('end', f'{name} [{tag}]')
            self.field_list_indices.append(idx)
        self._sync_field_list_selection()
        if self.two_player_enabled():
            self.refresh_player_trays()

    def show_ygo_detail(self, result):
        if result is None:
            self.ygo_selected = None
            self.image_label.configure(image='')
            self.image_status.set('No match')
            self.set_text('Unknown card — no verified reference match.')
            return
        self.ygo_selected = result
        d = result.details
        score_line = f'Match score: {result.score:.3f} (not accuracy)'
        type_line = d.card_type or '—'
        atk = d.atk if d.atk is not None else '—'
        defense = d.defense if d.defense is not None else '—'
        level = d.level if d.level is not None else '—'
        desc = d.desc or '(no effect text)'
        if _result_low_confidence(result):
            badge = 'Low confidence — below acceptance threshold (tentative name only)'
        else:
            fmt = self.banlist_format
            status = self._ygo_ban_display(result.details.ban_status(fmt))
            badge = f'Banlist ({fmt.upper()}): {status}'
        self.set_text(
            f'{result.name}\n\n{badge}\n{score_line}\n\n'
            f'Type: {type_line}\nATK: {atk}  DEF: {defense}  Level: {level}\n\n{desc}'
        )
        image_path = getattr(d, 'image_path', None)
        if image_path:
            path = Path(image_path)
            bundled_paths = (path,) if path.is_absolute() else (self.ygo_data_dir / path, ROOT / path)
            if any(self.show_ygo_image(candidate) for candidate in bundled_paths):
                return
        if self.show_ygo_image(self.ygo_cache_path(d.card_id)):
            return
        self.image_label.configure(image=self.preview_photo or '')
        self.image_status.set('Video crop • reference image unavailable')
        self.load_assets()

    def ygo_cache_path(self, card_id):
        return self.ygo_image_cache / f'{int(card_id)}.jpg'

    def show_ygo_image(self, path):
        try:
            with Image.open(path) as source:
                image = source.copy()
            image.thumbnail((260, 305))
        except (OSError, ValueError, Image.DecompressionBombError):
            return False
        self.detail_photo = ImageTk.PhotoImage(image)
        self.image_label.configure(image=self.detail_photo)
        self.image_status.set('Card image')
        return True

    def tick(self):
        self._apply_camera_discovery()
        if self.pending and self.pending.done():
            try:
                generation, boxes, snapshot, ms = self.pending.result()
                if generation == self.generation:
                    self.box_results = remap_results(self.detection_frame, self.boxes, self.box_results, snapshot, boxes)
                    if time.perf_counter() - self.last_scan_applied > 2.5:
                        self.box_results = [None] * len(boxes)
                    self.boxes = boxes
                    self.detection_frame = snapshot
                    self._refresh_highlight_index()
                    if self.is_ygo:
                        self.refresh_field_list()
                    if not self.video_ended:
                        extra = ''
                        if self.is_ygo and self.auto_scan_var.get():
                            extra = ' | Auto-Scan on'
                        self.status.set(
                            f'{len(boxes)} card regions | detection {ms:.0f} ms | click a border for details{extra}'
                        )
            except Exception as e:
                self.status.set('Analysis error: ' + str(e))
            self.pending = None

        if self.is_ygo and self.scan_pending and self.scan_pending.done():
            try:
                generation, snapshot, boxes, results, errors = self.scan_pending.result()
                if generation == self.generation:
                    self.box_results = remap_results(snapshot, boxes, results, self.detection_frame, self.boxes)
                    self.last_scan_applied = time.perf_counter()
                    self.refresh_field_list()
                    self._refresh_highlight_index()
                    if errors:
                        self.status.set("Recognition error: " + errors[0])
            except Exception:
                pass
            self.scan_pending = None

        if self.detail_pending and self.detail_pending.done():
            try:
                if self.is_ygo:
                    result, error = self.detail_pending.result()
                    if error:
                        self.set_text(str(error))
                    else:
                        self.show_ygo_detail(result)
                else:
                    key, count, _, *reason = self.detail_pending.result()
                    self.show_detail(key, count, *reason)
                    if key:
                        self.load_assets()
            except Exception as e:
                msg = 'Could not identify the selected card: ' + str(e)
                self.set_text(msg)
            self.detail_pending = None

        if self.asset_pending and self.asset_pending[1].done():
            token, future = self.asset_pending
            self.asset_pending = None
            if token == self.selection_token:
                try:
                    path = future.result()
                    if self.is_ygo and not self.show_ygo_image(path):
                        raise OSError('Downloaded image could not be opened')
                except Exception as e:
                    self.image_status.set('Video crop • reference download failed: ' + str(e))
                    if self.is_ygo:
                        self.retry_button.state(['!disabled'])
                if self.selected_key:
                    self.retry_button.state(['!disabled'])

        if not self.is_ygo and self.selected_key:
            card = self.recognizer.cards[self.selected_key]
            if card is not self.displayed_card:
                self.show_detail(self.selected_key, self.selected_score)

        now = time.perf_counter()
        if (
            self.is_ygo
            and self.auto_scan_var.get()
            and self.ygo_ready()
            and (self.capture is not None or self.still_image)
            and (not self.paused or self.last_scan_frame is not self.detection_frame)
            and not self.scrubbing
            and now - self.last_auto_scan >= self.auto_scan_interval
        ):
            self.last_auto_scan = now
            self.submit_field_scan()

        if self.capture and not self.paused and not self.scrubbing and now - self.last_read >= self.interval:
            ok, frame = self.capture.read()
            self.last_read = now
            if ok:
                self.set_frame(frame)
                if self.video_frames:
                    self.video_frame = min(self.video_frame + 1, self.video_frames - 1)
                    self.update_timeline(self.video_frame)
                if self.pending is None and now - self.last_submit >= 0.05:
                    self.submit_detection(now)
            elif self.video_frames:
                self.paused = True
                self.video_ended = True
                self._update_pause_ui()
                self.update_timeline(self.video_frames)
                self.status.set('Video ended | drag the timeline or resume to replay')
            else:
                self.capture.release()
                self.capture = None
                self.status.set('Video ended' if self.is_file else 'Source disconnected')

        if self.frame is not None:
            frame = self.frame.copy()
            fmt = self.banlist_format
            for idx, pts in enumerate(self.boxes):
                if self.is_ygo:
                    result = self.box_results[idx] if idx < len(self.box_results) else None
                    if result is not None and result is not UNKNOWN_CARD:
                        if _result_low_confidence(result):
                            color = (255, 197, 112)  # #70C5FF in OpenCV BGR order
                            label = f'[{LOW_CONFIDENCE_TAG}] {result.name}'
                        else:
                            raw_status = result.details.ban_status(fmt)
                            color = _ban_border_bgr(raw_status)
                            label = f'{result.name} [{_ban_short_tag(raw_status)}]'
                    elif result is UNKNOWN_CARD:
                        color = (170, 170, 170)
                        label = 'Unknown'
                    else:
                        color = (210, 100, 240)
                        label = 'Pending'
                    int_pts = pts.astype(int)
                    if idx == self.highlight_index:
                        _fill_selection_tint(frame, int_pts)
                        cv2.polylines(frame, [int_pts], True, SELECTION_BORDER_BGR, 6)
                    cv2.polylines(frame, [int_pts], True, color, 2)
                    anchor = int_pts.min(axis=0)
                    cv2.putText(
                        frame,
                        label[:48],
                        (int(anchor[0]), max(14, int(anchor[1]) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1,
                        cv2.LINE_AA,
                    )
                else:
                    int_pts = pts.astype(int)
                    if idx == self.highlight_index:
                        _fill_selection_tint(frame, int_pts)
                        cv2.polylines(frame, [int_pts], True, SELECTION_BORDER_BGR, 6)
                    cv2.polylines(frame, [int_pts], True, (210, 100, 240), 2)
            w, h = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
            self.scale = min(w / frame.shape[1], h / frame.shape[0])
            im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            im = im.resize((max(1, int(frame.shape[1] * self.scale)), max(1, int(frame.shape[0] * self.scale))))
            self.offset = ((w - im.width) // 2, (h - im.height) // 2)
            self.photo = ImageTk.PhotoImage(im)
            self.canvas.delete('all')
            self.canvas.create_image(*self.offset, image=self.photo, anchor='nw')
            if self.two_player_enabled() and self.detection_frame is not None:
                fh, fw = self.detection_frame.shape[:2]
                segment, _ = split_line_canvas_segment(
                    fw,
                    fh,
                    w,
                    h,
                    self.split_axis(),
                    self.split_ratio,
                )
                self.canvas.create_line(*segment, fill='#53d6ff', width=2, tags='split_line')
            if self.paused and self.capture:
                x0, y0 = self.offset
                label = self.canvas.create_text(
                    x0 + 16,
                    y0 + 12,
                    anchor='nw',
                    text='Paused',
                    fill='#ffffff',
                    font=('Segoe UI', 16, 'bold'),
                    tags='paused_overlay',
                )
                left, top, right, bottom = self.canvas.bbox(label)
                background = self.canvas.create_rectangle(
                    left - 7, top - 3, right + 7, bottom + 3,
                    fill='#121a24', outline='', tags='paused_overlay',
                )
                self.canvas.tag_lower(background, label)
        self.root.after(20, self.tick)

    def click(self, event):
        if self.detection_frame is None:
            return
        point = ((event.x - self.offset[0]) / self.scale, (event.y - self.offset[1]) / self.scale)
        for idx, pts in enumerate(self.boxes):
            if cv2.pointPolygonTest(pts.astype(np.float32), point, False) < 0:
                continue
            self.select_card_by_index(idx)
            break

    def select_card_by_index(self, idx):
        if self.detection_frame is None or idx < 0 or idx >= len(self.boxes):
            return
        pts = self.boxes[idx]
        self.clear_selection()
        self._set_highlight_index(idx)
        preview = Image.fromarray(cv2.cvtColor(warp(self.detection_frame, pts), cv2.COLOR_BGR2RGB))
        preview.thumbnail((260, 350))
        self.preview_photo = ImageTk.PhotoImage(preview)
        self.image_label.configure(image=self.preview_photo)
        self.image_status.set('Selected video crop • identifying…')
        self.set_text('Identifying selected card…\n\nVideo and card borders continue updating.')
        if self.is_ygo:
            if not self.ygo_ready():
                self.set_text(YGO_SETUP_MSG)
                return
            crop = warp(self.detection_frame, pts)
            hit = self.box_results[idx] if idx < len(self.box_results) else None
            if hit is not None and self.auto_scan_var.get():
                self.show_ygo_detail(None if hit is UNKNOWN_CARD else hit)
                return
            self.detail_pending = self.detail_pool.submit(self._ygo_recognize_crop, crop)
        elif hasattr(self.recognizer, 'identify_selection'):
            self.detail_pending = self.detail_pool.submit(
                self.recognizer.identify_selection,
                self.detection_frame.copy(),
                pts.copy(),
            )
        else:
            self.detail_pending = self.detail_pool.submit(self.recognizer.identify, warp(self.detection_frame, pts))

    def _ygo_recognize_crop(self, crop_bgr):
        if not self.ygo_ready():
            return None, YGO_SETUP_MSG
        try:
            hit = self.recognize_field_crop(crop_bgr)
        except Exception as exc:
            return None, str(exc)
        if hit is UNKNOWN_CARD:
            return None, None
        return hit, None

    def clear_selection(self):
        self.selection_token += 1
        for future in [self.detail_pending, self.asset_pending[1] if self.asset_pending else None]:
            if future:
                future.cancel()
        self.detail_pending = None
        self.asset_pending = None
        self.selected_key = None
        self.displayed_card = None
        self.ygo_selected = None
        self.highlight_index = None
        self.highlight_anchor = None
        self.preview_photo = None
        self.image_label.configure(image='')
        self.image_status.set('')
        self.retry_button.state(['disabled'])
        self._sync_field_list_selection()

    def load_assets(self, force=False):
        if self.is_ygo:
            if self.asset_pending or self.ygo_selected is None:
                return
            details = self.ygo_selected.details
            if not getattr(details, 'image_url', None):
                return
            from ygo_catalog import download_reference_image

            self.retry_button.state(['disabled'])
            self.image_status.set('Video crop • loading reference image…')
            self.asset_pending = (
                self.selection_token,
                self.asset_pool.submit(
                    download_reference_image, details.image_url, self.ygo_cache_path(details.card_id),
                ),
            )
            return
        store = getattr(self.recognizer, 'store', None)
        if not self.selected_key or not store or not hasattr(store, 'refresh'):
            return
        if self.asset_pending:
            return
        self.retry_button.state(['disabled'])
        self.asset_pending = (
            self.selection_token,
            self.asset_pool.submit(store.refresh, self.selected_key, force=force),
        )

    def show_detail(self, key, count, reason=None):
        score = f'{count:.1%} ({count:.3f})' if isinstance(count, float) else str(count)
        score_line = f'{self.recognizer.score_label}: {score}'
        if not key:
            self.selected_key = None
            self.image_label.configure(image='')
            self.image_status.set('No verified reference match')
            message = 'Unknown card'
            if count:
                message += f'\n{score_line}'
            reason = reason or 'The recognizer could not verify a unique reference match.'
            self.set_text(f'{message}\n\nReason for rejection\n{reason}')
            return
        card = self.recognizer.cards[key]
        self.selected_key, self.selected_score = key, count
        self.displayed_card = card
        if card.get('image'):
            try:
                with Image.open(ROOT / card['image']) as source:
                    im = source.copy()
                im.thumbnail((260, 350))
                self.detail_photo = ImageTk.PhotoImage(im)
                self.image_label.configure(image=self.detail_photo)
                self.image_status.set('Reference image • cached locally')
            except (OSError, ValueError):
                self.image_label.configure(image=self.preview_photo or '')
                self.image_status.set('Video crop • cached reference image could not be opened')
        else:
            self.image_label.configure(image=self.preview_photo or '')
            state = card.get('image_state', 'absent')
            self.image_status.set(
                'Video crop • ' + ('loading reference image…' if state == 'pending' else 'reference image unavailable')
            )
        warning = card.get('warning', '')
        details_note = (
            'Loading card details…'
            if card.get('details_state') == 'pending'
            else (
                'Rules text cached from Scryfall.'
                if card.get('details_state', 'ready') == 'ready'
                else 'Full card details unavailable.'
            )
        )
        self.set_text(
            f"{card['name']}\n{card['mana_cost']}\n{card['type_line']}\n{score_line}\n\n"
            f"{card['oracle_text']}\n\nSet: {card['set']} #{card['collector_number']}\n\n{details_note}\n{warning}"
        )

    def close(self):
        self.camera_pool.shutdown(wait=False, cancel_futures=True)
        if self.capture:
            self.capture.release()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.detail_pool.shutdown(wait=True, cancel_futures=True)
        if self.scan_pool:
            self.scan_pool.shutdown(wait=True, cancel_futures=True)
        self.asset_pool.shutdown(wait=True, cancel_futures=True)
        self.pending = None
        self.detail_pending = None
        self.scan_pending = None
        self.root.destroy()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', help='Optional trained YOLO detection weights')
    p.add_argument('--game', choices=['ygo', 'mtg'], default='ygo')
    p.add_argument('--banlist-format', choices=['tcg', 'ocg', 'goat'], default='tcg')
    p.add_argument('--backbone', choices=['dinov2', 'clip', 'color_hist', 'gradient_art', 'draw2_hybrid'], default='dinov2')
    p.add_argument('--draw2-dir', default='data/draw2')
    p.add_argument('--draw2-crop-retry', action='store_true',
                   help='Try two inner ViT views on unresolved DRAW2 crops')
    p.add_argument('--draw2-retry-reference-dir',
                   help='Optional local directory of card-ID JPEGs for DRAW2 retry geometry')
    p.add_argument('--hide-weak-gradient', action='store_true',
                   help='Show Unknown for uncorroborated weak gradient results with a near tie')
    p.add_argument('--video', help='Open a recorded video on startup')
    p.add_argument('--detector-size', type=int, default=640)
    p.add_argument('--max-card-area-fraction', type=float, default=1.0)
    p.add_argument('--field-region', type=float, nargs=4)
    p.add_argument('--detector-confidence', type=float, default=.35)
    p.add_argument('--ygo-data-dir', default='data/ygo')
    p.add_argument('--ygo-min-score', type=float, default=.55)
    p.add_argument('--ygo-min-margin', type=float, default=0)
    p.add_argument('--max-frame-width', type=int, default=1100)
    p.add_argument('--auto-scan', action='store_true', help='Enable Auto-Scan on startup (Yu-Gi-Oh! mode)')
    p.add_argument('--two-players', action='store_true', help='Enable Two Players layout on startup (Yu-Gi-Oh! mode)')
    p.add_argument('--recognizer', choices=['collectorvision', 'orb'], default='collectorvision')
    args = p.parse_args()
    root = tk.Tk()
    try:
        if args.game == 'mtg':
            scanner = App(
                root,
                args.model,
                backend=args.recognizer,
                game='mtg',
            )
        else:
            scanner = App(
                root,
                args.model,
                game='ygo',
                banlist_format=args.banlist_format,
                backbone=args.backbone,
                auto_scan=args.auto_scan,
                ygo_data_dir=args.ygo_data_dir,
                ygo_min_score=args.ygo_min_score,
                ygo_min_margin=args.ygo_min_margin,
                max_frame_width=args.max_frame_width,
                draw2_dir=args.draw2_dir,
                draw2_crop_retry=args.draw2_crop_retry,
                draw2_retry_reference_dir=args.draw2_retry_reference_dir,
                hide_weak_gradient=args.hide_weak_gradient,
                detector_confidence=args.detector_confidence,
                detector_size=args.detector_size,
                max_card_area_fraction=args.max_card_area_fraction,
                field_region=args.field_region,
            )
    except Exception as exc:
        hint = (
            'Run ygo_catalog.py & ygo_recognition.py --build-index first.'
            if args.game == 'ygo'
            else 'Run .venv\\Scripts\\python.exe recognition.py --prepare first. Use --recognizer orb for the starter baseline.'
        )
        messagebox.showerror('Scanner setup', str(exc) + '\n\n' + hint)
        root.destroy()
        raise
    if args.game == 'ygo' and args.two_players:
        scanner.two_player_var.set(True)
        scanner.on_two_player_toggle()
        root.update_idletasks()
    if args.video:
        scanner.start(args.video, True)
    root.mainloop()
