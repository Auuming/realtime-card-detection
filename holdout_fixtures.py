"""Pinned evaluation fixtures shared across V0 pilot and V1–V3 runs."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from augmentation_policy import yolo_line_from_quad
from augmentation_generate import (
    CANVAS_H,
    CANVAS_W,
    _base_canvas,
    _localized_glare,
    _place_cards,
    _warp_card,
)
from train import _load_card_groups


def identity_val_pool(ygo_dir: Path, seed: int = 42):
    random.seed(seed)
    groups = _load_card_groups("ygo", ygo_dir)
    identities = list(groups)
    random.shuffle(identities)
    split = max(1, int(len(identities) * 0.8))
    return [im for key in identities[split:] for im in groups[key]]


def pin_identity_holdout(source_val_images: Path, source_val_labels: Path, output: Path) -> dict:
    """Copy the V0 baseline generator val split (fixed bytes for cross-version compare)."""
    out_img = output / "images"
    out_lab = output / "labels"
    for sub in (out_img, out_lab):
        if sub.exists():
            shutil.rmtree(sub)
        sub.mkdir(parents=True)
    for path in sorted(source_val_images.glob("*.jpg")):
        shutil.copy2(path, out_img / path.name)
        lab = source_val_labels / f"{path.stem}.txt"
        if lab.is_file():
            shutil.copy2(lab, out_lab / f"{path.stem}.txt")
        else:
            (out_lab / f"{path.stem}.txt").write_text("", encoding="utf-8")
    return {"kind": "identity_val", "images": len(list(out_img.glob("*.jpg"))), "source": str(source_val_images.resolve())}


def generate_glare_challenge(output: Path, count: int, ygo_dir: Path, split_seed: int = 42, scene_seed: int = 4242) -> dict:
    """Held-out identities (split_seed) with localized glare on every card (scene_seed)."""
    rng = np.random.default_rng(scene_seed)
    random.seed(scene_seed)
    pool = identity_val_pool(ygo_dir, split_seed)
    out_img = output / "images"
    out_lab = output / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lab.mkdir(parents=True, exist_ok=True)
    labels_total = 0
    for index in range(count):
        canvas = _base_canvas(rng, [])
        placements = _place_cards(pool, rng, allow_overlap=False)
        lines = []
        for image, quad in placements:
            _warp_card(image, quad, canvas)
            _localized_glare(canvas, quad, rng)
            lines.append(yolo_line_from_quad(quad.astype(np.float32), CANVAS_W, CANVAS_H))
        canvas = np.clip(canvas.astype(np.float32) * rng.uniform(0.65, 1.25) + rng.normal(0, 2, canvas.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(out_img / f"{index:06d}.jpg"), canvas)
        (out_lab / f"{index:06d}.txt").write_text("\n".join(lines), encoding="utf-8")
        labels_total += len(lines)
    return {
        "kind": "glare_challenge",
        "count": count,
        "split_seed": split_seed,
        "scene_seed": scene_seed,
        "labels_total": labels_total,
        "backgrounds": None,
        "note": "Synthetic glare on held-out identities; not real tabletop footage.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pin = sub.add_parser("pin-identity")
    pin.add_argument("--val-images", type=Path, required=True)
    pin.add_argument("--val-labels", type=Path, required=True)
    pin.add_argument("--output", type=Path, required=True)
    glare = sub.add_parser("glare-challenge")
    glare.add_argument("--output", type=Path, required=True)
    glare.add_argument("--count", type=int, default=80)
    glare.add_argument("--ygo-dir", type=Path, default=Path("data/ygo-demo"))
    glare.add_argument("--split-seed", type=int, default=42)
    glare.add_argument("--scene-seed", type=int, default=4242)
    args = parser.parse_args()
    if args.command == "pin-identity":
        meta = pin_identity_holdout(args.val_images, args.val_labels, args.output)
    else:
        meta = generate_glare_challenge(args.output, args.count, args.ygo_dir, args.split_seed, args.scene_seed)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()