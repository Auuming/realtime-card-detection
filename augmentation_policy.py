"""Labeling policies for synthetic occlusion experiments (V2+)."""
from __future__ import annotations

import numpy as np

VISIBLE_AREA_TRAIN = 0.70
VISIBLE_CORNERS_TRAIN = 3
CORNER_VISIBLE_RADIUS = 6.0


def _corner_visible(corner: np.ndarray, occlusion_mask: np.ndarray) -> bool:
    x, y = int(round(corner[0])), int(round(corner[1]))
    h, w = occlusion_mask.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return False
    r = int(CORNER_VISIBLE_RADIUS)
    patch = occlusion_mask[max(0, y - r):min(h, y + r + 1), max(0, x - r):min(w, x + r + 1)]
    if patch.size == 0:
        return False
    return float((patch == 0).mean()) >= 0.85


def visible_fraction(quad: np.ndarray, occlusion_mask: np.ndarray) -> float:
    """Fraction of card quad area not covered by occlusion_mask (255 = occluded)."""
    mask = np.zeros(occlusion_mask.shape[:2], np.uint8)
    cv2 = __import__("cv2")
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    card_pixels = int((mask > 0).sum())
    if card_pixels == 0:
        return 0.0
    occluded = int(((mask > 0) & (occlusion_mask > 0)).sum())
    return max(0.0, 1.0 - occluded / card_pixels)


def label_bucket(quad: np.ndarray, occlusion_mask: np.ndarray) -> str:
    """Return train | fp_eval | skip for a face-up card quad under V2 policy."""
    frac = visible_fraction(quad, occlusion_mask)
    corners = sum(_corner_visible(c, occlusion_mask) for c in quad)
    if frac >= VISIBLE_AREA_TRAIN and corners >= VISIBLE_CORNERS_TRAIN:
        return "train"
    if corners <= 1:
        return "fp_eval"
    return "skip"


def yolo_line_from_quad(quad: np.ndarray, width: int, height: int) -> str:
    lo, hi = quad.min(axis=0), quad.max(axis=0)
    cx, cy = (lo + hi) / 2.0 / [width, height]
    bw, bh = (hi - lo) / [width, height]
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"