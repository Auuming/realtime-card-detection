"""Versioned synthetic detector datasets (V1–V3). Artifacts stay under data/ (gitignored)."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

from augmentation_policy import label_bucket, yolo_line_from_quad
from catalog import DATA
from train import _load_card_groups


CANVAS_W, CANVAS_H = 960, 720
TRAIN_SEED = 42


def _base_canvas(rng: np.random.Generator, background_paths: list[Path]) -> np.ndarray:
    if background_paths:
        bg = cv2.imread(str(random.choice(background_paths)))
        if bg is not None:
            return cv2.resize(bg, (CANVAS_W, CANVAS_H))
    return np.full((CANVAS_H, CANVAS_W, 3), rng.integers(35, 180, size=3), np.uint8)


def _warp_card(image: np.ndarray, quad: np.ndarray, canvas: np.ndarray) -> None:
    source = np.float32([[0, 0], [image.shape[1] - 1, 0], [image.shape[1] - 1, image.shape[0] - 1], [0, image.shape[0] - 1]])
    matrix = cv2.getPerspectiveTransform(source, quad.astype(np.float32))
    warped = cv2.warpPerspective(image, matrix, (CANVAS_W, CANVAS_H))
    mask = cv2.warpPerspective(np.full(image.shape[:2], 255, np.uint8), matrix, (CANVAS_W, CANVAS_H))
    canvas[mask > 0] = warped[mask > 0]


def _localized_glare(canvas: np.ndarray, quad: np.ndarray, rng: np.random.Generator) -> None:
    lo, hi = quad.min(axis=0), quad.max(axis=0)
    cx, cy = (lo + hi) / 2
    radius = int(max(20, min(hi - lo) * 0.35))
    overlay = canvas.copy()
    cv2.ellipse(
        overlay,
        (int(cx + rng.uniform(-8, 8)), int(cy + rng.uniform(-8, 8))),
        (radius, int(radius * 0.55)),
        angle=float(rng.uniform(0, 180)),
        startAngle=0,
        endAngle=360,
        color=(245, 250, 255),
        thickness=-1,
    )
    alpha = float(rng.uniform(0.25, 0.55))
    mask = np.zeros(canvas.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    blended = cv2.addWeighted(canvas, 1 - alpha, overlay, alpha, 0)
    canvas[mask > 0] = blended[mask > 0]


def _hand_patch(rng: np.random.Generator, size: tuple[int, int]) -> np.ndarray:
    h, w = size
    patch = np.zeros((h, w, 3), np.uint8)
    tone = rng.integers(95, 175, size=3)
    cv2.ellipse(patch, (w // 2, h // 2), (w // 2, h // 2), 0, 0, 360, tone.tolist(), -1)
    patch = cv2.GaussianBlur(patch, (9, 9), 0)
    return patch


def _apply_hand_occlusion(canvas: np.ndarray, quad: np.ndarray, rng: np.random.Generator, occlusion_mask: np.ndarray) -> None:
    lo, hi = quad.min(axis=0), quad.max(axis=0)
    w, h = int((hi[0] - lo[0]) * rng.uniform(0.45, 0.85)), int((hi[1] - lo[1]) * rng.uniform(0.35, 0.7))
    w, h = max(w, 40), max(h, 40)
    patch = _hand_patch(rng, (h, w))
    x = int(rng.uniform(lo[0], max(lo[0], hi[0] - w)))
    y = int(rng.uniform(lo[1], max(lo[1], hi[1] - h)))
    roi = canvas[y:y + h, x:x + w]
    if roi.shape[0] == h and roi.shape[1] == w:
        alpha = float(rng.uniform(0.65, 0.92))
        roi[:] = cv2.addWeighted(roi, 1 - alpha, patch, alpha, 0)
        occ = occlusion_mask[y:y + h, x:x + w]
        occ[:] = np.maximum(occ, (patch.mean(axis=2) > 10).astype(np.uint8) * 255)


def _hard_negative(canvas: np.ndarray, rng: np.random.Generator) -> None:
    """Card-like rectangle without a card identity (tokens, playmat art)."""
    w = int(rng.integers(70, 140))
    h = int(w * rng.uniform(1.25, 1.45))
    x, y = int(rng.integers(20, CANVAS_W - w - 20)), int(rng.integers(20, CANVAS_H - h - 20))
    color = rng.integers(40, 220, size=3).tolist()
    cv2.rectangle(canvas, (x, y), (x + w, y + h), color, -1)
    inner = rng.integers(0, 255, size=3).tolist()
    cv2.rectangle(canvas, (x + 6, y + 6), (x + w - 6, y + int(h * 0.38)), inner, -1)


def _motion_blur(canvas: np.ndarray, rng: np.random.Generator) -> None:
    k = int(rng.choice([9, 11, 15]))
    angle = float(rng.uniform(0, 180))
    kernel = np.zeros((k, k))
    kernel[k // 2, :] = 1
    m = cv2.getRotationMatrix2D((k / 2, k / 2), angle, 1)
    kernel = cv2.warpAffine(kernel, m, (k, k))
    kernel /= max(kernel.sum(), 1e-6)
    canvas[:] = cv2.filter2D(canvas, -1, kernel)


def _place_cards(pool: list, rng: np.random.Generator, allow_overlap: bool) -> list[np.ndarray]:
    quads = []
    cells = [(x, y) for x in [0, 320, 640] for y in [0, 360]]
    random.shuffle(cells)
    count = rng.integers(0, 7 if allow_overlap else 6)
    for x, y in cells[:count]:
        image = random.choice(pool)
        w = int(rng.integers(80, 160))
        h = int(w * 1.4)
        theta = float(rng.uniform(-np.pi, np.pi))
        base = np.float32([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
        rotation = np.float32([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        quad = base @ rotation.T + [x + 160, y + 180]
        quad += rng.uniform(-10 if allow_overlap else -8, 10 if allow_overlap else 8, (4, 2))
        quads.append((image, quad))
    return quads


def generate_version(
    version: str,
    output: Path,
    count: int,
    backgrounds: Path | None,
    source: str = "ygo",
    ygo_dir: Path | None = None,
    seed: int = TRAIN_SEED,
) -> dict:
    rng = np.random.default_rng(seed)
    random.seed(seed)
    ygo_dir = ygo_dir or (DATA / "ygo")
    groups = _load_card_groups(source, ygo_dir)
    identities = list(groups)
    random.shuffle(identities)
    split = max(1, int(len(identities) * 0.8))
    train_images = [im for key in identities[:split] for im in groups[key]]
    val_images = [im for key in identities[split:] for im in groups[key]]
    background_paths = list(backgrounds.glob("*")) if backgrounds else []
    meta = {"version": version, "seed": seed, "count": count, "backgrounds": str(backgrounds) if backgrounds else None}

    for subset, pool, amount in [("train", train_images, count), ("val", val_images, max(10, count // 5))]:
        for kind in ["images", "labels", "labels_fp_eval"]:
            (output / kind / subset).mkdir(parents=True, exist_ok=True)
        stats = {"train_labels": 0, "fp_eval_labels": 0, "negatives": 0}
        for index in range(amount):
            canvas = _base_canvas(rng, background_paths)
            occlusion_mask = np.zeros((CANVAS_H, CANVAS_W), np.uint8)
            allow_overlap = version in {"v2", "v3"}
            placements = _place_cards(pool, rng, allow_overlap=allow_overlap)
            train_lines, fp_lines = [], []
            for image, quad in placements:
                _warp_card(image, quad, canvas)
                if version in {"v1", "v2", "v3"} and rng.random() < 0.55:
                    _localized_glare(canvas, quad, rng)
                if version in {"v2", "v3"} and rng.random() < 0.5:
                    _apply_hand_occlusion(canvas, quad, rng, occlusion_mask)
            if version in {"v1", "v2", "v3"}:
                if rng.random() < 0.18:
                    _hard_negative(canvas, rng)
                if rng.random() < 0.12:
                    stats["negatives"] += 1
            if version in {"v2", "v3"}:
                for _image, quad in placements:
                    bucket = label_bucket(quad.astype(np.float32), occlusion_mask)
                    line = yolo_line_from_quad(quad.astype(np.float32), CANVAS_W, CANVAS_H)
                    if bucket == "train":
                        train_lines.append(line)
                        stats["train_labels"] += 1
                    elif bucket == "fp_eval":
                        fp_lines.append(line)
                        stats["fp_eval_labels"] += 1
            else:
                for _image, quad in placements:
                    train_lines.append(yolo_line_from_quad(quad.astype(np.float32), CANVAS_W, CANVAS_H))
                    stats["train_labels"] += 1
            canvas = np.clip(canvas.astype(np.float32) * rng.uniform(0.65, 1.25) + rng.normal(0, 2, canvas.shape), 0, 255).astype(np.uint8)
            if version == "v3" and rng.random() < 0.35:
                _motion_blur(canvas, rng)
            elif rng.random() < 0.3:
                canvas = cv2.GaussianBlur(canvas, (5, 5), 0)
            cv2.imwrite(str(output / "images" / subset / f"{index:06d}.jpg"), canvas)
            (output / "labels" / subset / f"{index:06d}.txt").write_text("\n".join(train_lines), "utf-8")
            if fp_lines:
                (output / "labels_fp_eval" / subset / f"{index:06d}.txt").write_text("\n".join(fp_lines), "utf-8")
        meta[f"{subset}_stats"] = stats

    yaml = (
        f"path: {output.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n  0: card\n"
    )
    (output / "dataset.yaml").write_text(yaml, "utf-8")
    (output / "augmentation_meta.json").write_text(json.dumps(meta, indent=2), "utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=["v1", "v2", "v3"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--backgrounds", type=Path)
    parser.add_argument("--source", choices=["ygo", "mtg"], default="ygo")
    parser.add_argument("--ygo-dir", type=Path, default=DATA / "ygo")
    parser.add_argument("--seed", type=int, default=TRAIN_SEED)
    args = parser.parse_args()
    meta = generate_version(
        args.version, args.output, args.count, args.backgrounds, args.source, args.ygo_dir, args.seed
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()