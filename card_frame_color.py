"""Observe Yu-Gi-Oh! print-frame color on rectified card crops (252×352 BGR)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

RECTIFIED_SIZE = (252, 352)  # width, height (matches vision.warp)
FRAME_FAMILIES = (
    "normal",
    "effect",
    "spell",
    "trap",
    "fusion",
    "synchro",
    "xyz",
    "link",
    "ritual",
)

MIN_VALID_STRIPS = 3
MIN_VOTE_SHARE = 0.55
MIN_WIN_MARGIN = 0.18
MIN_VALID_PIXEL_FRACTION = 0.45

GLARE_SAT_MAX = 42
GLARE_VAL_MIN = 215
CLIP_VAL_MAX = 28
CLIP_FRACTION_MAX = 0.55

# Normalized inner print-frame strips: away from sleeve edges and central artwork.
STRIP_ROIS: tuple[tuple[str, float, float, float, float], ...] = (
    ("left_mid", 0.07, 0.36, 0.13, 0.64),
    ("right_mid", 0.87, 0.36, 0.93, 0.64),
    ("left_upper", 0.08, 0.24, 0.14, 0.36),
    ("right_upper", 0.86, 0.24, 0.92, 0.36),
    ("top_mid", 0.28, 0.12, 0.72, 0.19),
    ("bottom_mid", 0.28, 0.83, 0.72, 0.90),
)


@dataclass(frozen=True)
class FrameColorObservation:
    family: str | None
    confidence: float
    reason: str


@dataclass(frozen=True)
class _HsvPrototype:
    h: float
    s: float
    v: float
    h_tol: float = 14.0
    s_tol: float = 85.0
    v_tol: float = 85.0
    low_sat: bool = False
    low_val: bool = False


def _default_prototypes() -> dict[str, _HsvPrototype]:
    return {
        "normal": _HsvPrototype(18.0, 150.0, 175.0, h_tol=16.0),
        "effect": _HsvPrototype(12.0, 170.0, 190.0, h_tol=14.0),
        "spell": _HsvPrototype(52.0, 155.0, 165.0, h_tol=18.0),
        "trap": _HsvPrototype(158.0, 120.0, 175.0, h_tol=16.0),
        "fusion": _HsvPrototype(136.0, 115.0, 160.0, h_tol=18.0),
        "synchro": _HsvPrototype(0.0, 25.0, 220.0, s_tol=45.0, low_sat=True),
        "xyz": _HsvPrototype(0.0, 40.0, 45.0, v_tol=40.0, low_val=True),
        "link": _HsvPrototype(108.0, 150.0, 95.0, h_tol=18.0, v_tol=55.0),
        "ritual": _HsvPrototype(92.0, 130.0, 185.0, h_tol=18.0),
    }


_active_prototypes: dict[str, _HsvPrototype] = _default_prototypes()
_calibration_report: dict | None = None


def expected_frame_family(card_type: str | None) -> str | None:
    """Map catalog card_type to a frame family; abstain on Pendulum and unknown types."""
    if not card_type:
        return None
    text = card_type.casefold()
    if "pendulum" in text:
        return None
    if "spell" in text:
        return "spell"
    if "trap" in text:
        return "trap"
    if "link" in text:
        return "link"
    if "xyz" in text or "xzy" in text:
        return "xyz"
    if "synchro" in text:
        return "synchro"
    if "fusion" in text:
        return "fusion"
    if "ritual" in text:
        return "ritual"
    if "effect" in text and "monster" in text:
        return "effect"
    if "normal" in text and "monster" in text:
        return "normal"
    return None


def get_calibration_report() -> dict | None:
    """Latest empirical calibration summary for coordinator / holdout evaluation."""
    if _calibration_report is None:
        return None
    return dict(_calibration_report)


def calibrate_from_catalog(data_dir: str | Path) -> dict:
    """Fit HSV prototypes from local reference crops grouped by expected_frame_family."""
    global _active_prototypes, _calibration_report
    root = Path(data_dir)
    catalog_path = root / "catalog.json"
    report: dict = {
        "data_dir": str(root),
        "calibrated": False,
        "samples_per_family": {family: 0 for family in FRAME_FAMILIES},
        "skipped": 0,
        "prototypes": {},
    }
    if not catalog_path.is_file():
        _calibration_report = report
        return report

    try:
        rows = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        _calibration_report = report
        return report

    buckets: dict[str, list[tuple[float, float, float]]] = {family: [] for family in FRAME_FAMILIES}
    for row in rows:
        family = expected_frame_family(row.get("type") or row.get("card_type"))
        if family is None:
            report["skipped"] += 1
            continue
        image_rel = row.get("image_path")
        if not image_rel:
            report["skipped"] += 1
            continue
        image_path = root / image_rel
        if not image_path.is_file():
            report["skipped"] += 1
            continue
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            report["skipped"] += 1
            continue
        bgr = _normalize_rectified(bgr)
        for hsv in _strip_median_hsvs(bgr):
            buckets[family].append(hsv)

    prototypes = _default_prototypes()
    for family in FRAME_FAMILIES:
        samples = buckets[family]
        report["samples_per_family"][family] = len(samples)
        if len(samples) < 8:
            continue
        arr = np.asarray(samples, dtype=np.float32)
        med = np.median(arr, axis=0)
        base = prototypes[family]
        prototypes[family] = _HsvPrototype(
            float(med[0]),
            float(med[1]),
            float(med[2]),
            h_tol=base.h_tol,
            s_tol=base.s_tol,
            v_tol=base.v_tol,
            low_sat=base.low_sat,
            low_val=base.low_val,
        )

    total = sum(report["samples_per_family"].values())
    if total >= 40:
        _active_prototypes = prototypes
        report["calibrated"] = True
    report["prototypes"] = {
        family: {"h": p.h, "s": p.s, "v": p.v} for family, p in _active_prototypes.items()
    }
    _calibration_report = report
    return report


def reset_calibration() -> None:
    """Restore built-in prototypes (tests)."""
    global _active_prototypes, _calibration_report
    _active_prototypes = _default_prototypes()
    _calibration_report = None


def observe_frame_color(bgr: np.ndarray) -> FrameColorObservation:
    """Classify frame color from multiple inner print-frame strips on a rectified crop."""
    if bgr is None or bgr.size == 0:
        return FrameColorObservation(None, 0.0, "empty_image")
    normalized = _normalize_rectified(bgr)
    if normalized is None:
        return FrameColorObservation(None, 0.0, "invalid_shape")

    strip_votes: list[str] = []
    skipped = 0
    for name, x0, y0, x1, y1 in STRIP_ROIS:
        hsv = _strip_median_hsv(normalized, x0, y0, x1, y1)
        if hsv is None:
            skipped += 1
            continue
        family, _score = _classify_hsv(hsv)
        if family is None:
            skipped += 1
            continue
        strip_votes.append(family)

    if len(strip_votes) < MIN_VALID_STRIPS:
        return FrameColorObservation(
            None,
            0.0,
            f"insufficient_strips:{len(strip_votes)}<{MIN_VALID_STRIPS}",
        )

    counts = {family: 0 for family in FRAME_FAMILIES}
    for vote in strip_votes:
        counts[vote] += 1
    ranked = sorted(counts.items(), key=lambda row: -row[1])
    best_family, best_count = ranked[0]
    second_count = ranked[1][1] if len(ranked) > 1 else 0
    total = len(strip_votes)
    share = best_count / total
    margin = (best_count - second_count) / total

    if best_count == 0:
        return FrameColorObservation(None, 0.0, "no_votes")
    if share < MIN_VOTE_SHARE:
        return FrameColorObservation(None, share, "mixed_frames")
    if margin < MIN_WIN_MARGIN:
        return FrameColorObservation(None, share, "near_tie")
    confidence = min(1.0, share * (0.65 + 0.35 * margin))
    return FrameColorObservation(best_family, round(confidence, 4), f"agreed:{best_count}/{total}")


def _normalize_rectified(bgr: np.ndarray) -> np.ndarray | None:
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        return None
    height, width = bgr.shape[:2]
    target_w, target_h = RECTIFIED_SIZE
    if (width, height) != (target_w, target_h):
        bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return bgr


def _strip_median_hsvs(bgr: np.ndarray) -> list[tuple[float, float, float]]:
    values = []
    for _name, x0, y0, x1, y1 in STRIP_ROIS:
        hsv = _strip_median_hsv(bgr, x0, y0, x1, y1)
        if hsv is not None:
            values.append(hsv)
    return values


def _strip_median_hsv(
    bgr: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> tuple[float, float, float] | None:
    height, width = bgr.shape[:2]
    xs, xe = int(width * x0), max(int(width * x1), int(width * x0) + 1)
    ys, ye = int(height * y0), max(int(height * y1), int(height * y0) + 1)
    patch = bgr[ys:ye, xs:xe]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    glare = (hsv[:, :, 1] <= GLARE_SAT_MAX) & (hsv[:, :, 2] >= GLARE_VAL_MIN)
    clip = hsv[:, :, 2] <= CLIP_VAL_MAX
    valid = ~(glare | clip)
    if valid.mean() < MIN_VALID_PIXEL_FRACTION:
        return None
    if clip.mean() > CLIP_FRACTION_MAX:
        return None
    pixels = hsv[valid]
    return float(np.median(pixels[:, 0])), float(np.median(pixels[:, 1])), float(np.median(pixels[:, 2]))


def _classify_hsv(hsv: tuple[float, float, float]) -> tuple[str | None, float]:
    h, s, v = hsv
    best_family = None
    best_score = -1.0
    for family, proto in _active_prototypes.items():
        score = _proto_score(h, s, v, proto)
        if score > best_score:
            best_score = score
            best_family = family
    if best_score < 0.35:
        return None, best_score
    return best_family, best_score


def _proto_score(h: float, s: float, v: float, proto: _HsvPrototype) -> float:
    if proto.low_sat:
        sat_match = 1.0 - min(1.0, max(0.0, (s - proto.s) / max(proto.s_tol, 1.0)))
        val_match = 1.0 - min(1.0, abs(v - proto.v) / max(proto.v_tol, 1.0))
        return 0.55 * sat_match + 0.45 * val_match
    if proto.low_val:
        val_match = 1.0 - min(1.0, max(0.0, (v - proto.v) / max(proto.v_tol, 1.0)))
        sat_match = 1.0 - min(1.0, abs(s - proto.s) / max(proto.s_tol, 1.0))
        return 0.7 * val_match + 0.3 * sat_match
    dh = abs(h - proto.h)
    dh = min(dh, 180.0 - dh)
    ds = abs(s - proto.s) / max(proto.s_tol, 1.0)
    dv = abs(v - proto.v) / max(proto.v_tol, 1.0)
    return max(0.0, 1.0 - (dh / max(proto.h_tol, 1.0) + ds + dv) / 3.0)


def _maybe_calibrate_from_env() -> None:
    env_dir = os.environ.get("CARD_FRAME_DATA_DIR")
    candidates = [Path(env_dir)] if env_dir else []
    candidates.append(Path("data/ygo"))
    for path in candidates:
        if (path / "catalog.json").is_file():
            calibrate_from_catalog(path)
            break


_maybe_calibrate_from_env()