"""Observe Yu-Gi-Oh! print-frame color in a rectified BGR crop."""

from dataclasses import dataclass

import cv2
import numpy as np


RECTIFIED_SIZE = (252, 352)
# Use mirrored side strips. Their positions avoid central artwork and card text
# and are invariant to the 180-degree orientation of a detector crop.
SIDE_INSET = (12, 19)
STRIP_ROWS = ((65, 100), (119, 154), (198, 233), (252, 287))

# OpenCV HSV. Chromatic centers come from the median of cached print-frame
# strips in data/ygo-demo/images, with achromatic families handled separately.
_CHROMATIC_CENTERS = {
    "normal": (19, 156, 194),
    "effect": (10, 188, 182),
    "spell": (86, 230, 148),
    "trap": (162, 200, 170),
    "fusion": (145, 138, 154),
    "link": (104, 206, 152),
    "ritual": (109, 143, 186),
}
_EXPECTED_FAMILIES = {
    "normal monster": "normal",
    "normal tuner monster": "normal",
    "effect monster": "effect",
    "flip effect monster": "effect",
    "flip tuner effect monster": "effect",
    "tuner monster": "effect",
    "union effect monster": "effect",
    "gemini monster": "effect",
    "spirit monster": "effect",
    "toon monster": "effect",
    "spell card": "spell",
    "trap card": "trap",
    "fusion monster": "fusion",
    "synchro monster": "synchro",
    "synchro tuner monster": "synchro",
    "xyz monster": "xyz",
    "link monster": "link",
    "ritual monster": "ritual",
    "ritual effect monster": "ritual",
}


@dataclass(frozen=True)
class FrameColorObservation:
    family: str | None
    confidence: float
    reason: str


def expected_frame_family(card_type: str | None) -> str | None:
    """Return a family for supported catalog types with a single frame color."""
    return _EXPECTED_FAMILIES.get(card_type.strip().casefold()) if card_type else None


def _strip_hsv(strip):
    hue, saturation, value = cv2.split(strip)
    glare = (saturation <= 48) & (value >= 248)
    valid = (value > 13) & ~glare
    if valid.mean() < .60:
        return None
    h, s, v = (float(np.median(channel[valid])) for channel in (hue, saturation, value))
    # A median hue from two materially different colors is unreliable.
    if s >= 55:
        chromatic = valid & (saturation >= 55)
        distance = np.abs(hue[chromatic].astype(np.float32) - h)
        if (np.minimum(distance, 180 - distance) <= 12).mean() < .70:
            return None
    return h, s, v


def _classify_strip(hsv):
    h, s, v = hsv
    if s <= 36 and v >= 188:
        return "synchro"
    if s <= 85 and v <= 65:
        return "xyz"
    if s < 55 or v < 65:
        return None
    distances = []
    for family, (center_h, center_s, center_v) in _CHROMATIC_CENTERS.items():
        hue_distance = abs(h - center_h)
        hue_distance = min(hue_distance, 180 - hue_distance)
        distance = (hue_distance / 10) ** 2 + ((s - center_s) / 65) ** 2 + ((v - center_v) / 65) ** 2
        distances.append((distance, family))
    (best_distance, family), (next_distance, _) = sorted(distances)[:2]
    if best_distance > 2.25 or next_distance - best_distance < .30:
        return None
    return family


def observe_frame_color(bgr: np.ndarray) -> FrameColorObservation:
    """Summarize frame evidence without using card identity or catalog metadata."""
    if bgr is None or not bgr.size:
        return FrameColorObservation(None, 0.0, "empty_image")
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        return FrameColorObservation(None, 0.0, "invalid_image")
    if min(bgr.shape[:2]) < 40:
        return FrameColorObservation(None, 0.0, "small_crop")

    image = cv2.resize(bgr, RECTIFIED_SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    start, end = SIDE_INSET
    bands = []
    for y0, y1 in STRIP_ROWS:
        votes = []
        for strip in (hsv[y0:y1, start:end], hsv[y0:y1, -end:-start]):
            sample = _strip_hsv(strip)
            votes.append(_classify_strip(sample) if sample is not None else None)
        bands.append(votes)

    votes = [family for band in bands for family in band if family is not None]
    families = set(votes)
    if len(families) >= 2:
        return FrameColorObservation(None, 0.0, "mixed_or_ambiguous")
    left, right = zip(*bands)
    top = left[:2] + right[:2]
    bottom = left[2:] + right[2:]
    if len(votes) < 4 or not all(any(samples) for samples in (left, right, top, bottom)):
        return FrameColorObservation(None, 0.0, "insufficient_consistent_strips")
    return FrameColorObservation(votes[0], len(votes) / (2 * len(STRIP_ROWS)), "consistent_strips")
