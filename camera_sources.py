"""Discover local video capture devices for the TableLens source combobox."""

from __future__ import annotations

from pathlib import Path

import cv2

# A bounded scan keeps refresh responsive on backends without enumeration.
OPENCV_CAMERA_PROBE_MAX = 10

STILL_IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}


def is_still_image_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in STILL_IMAGE_SUFFIXES


def parse_source_input(text: str) -> int | str:
    """Resolve combobox text to an OpenCV index or stream URL / file path."""
    raw = (text or "").strip()
    if not raw:
        return 0
    for sep in (" — ", " - ", ": "):
        if sep in raw:
            prefix = raw.split(sep, 1)[0].strip()
            if prefix.isdigit():
                return int(prefix)
    if raw.isdigit():
        return int(raw)
    return raw


def probe_opencv_camera_indices(
    max_index: int = OPENCV_CAMERA_PROBE_MAX,
) -> list[int]:
    found: list[int] = []
    for index in range(max_index):
        cap = cv2.VideoCapture(index)
        try:
            if cap.isOpened():
                found.append(index)
        finally:
            cap.release()
    return found
