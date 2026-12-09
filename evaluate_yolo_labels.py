"""Box recall/precision on YOLO-format label folders (synthetic val fixture)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def yolo_to_xyxy(line: str, w: int, h: int):
    _, cx, cy, bw, bh = map(float, line.split())
    x1 = (cx - bw / 2) * w
    y1 = (cy - bh / 2) * h
    x2 = (cx + bw / 2) * w
    y2 = (cy + bh / 2) * h
    return [x1, y1, x2, y2]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)
    return inter / union


def load_labels(path: Path, w: int, h: int):
    if not path.is_file():
        return []
    lines = [ln.strip() for ln in path.read_text("utf-8").splitlines() if ln.strip()]
    return [yolo_to_xyxy(ln, w, h) for ln in lines]


def score_image(targets, preds, threshold=0.5):
    used = set()
    tp = 0
    for pred in preds:
        best = 0.0
        best_i = -1
        for i, target in enumerate(targets):
            if i in used:
                continue
            overlap = iou(pred, target)
            if overlap > best:
                best = overlap
                best_i = i
        if best >= threshold and best_i >= 0:
            used.add(best_i)
            tp += 1
    fp = len(preds) - tp
    fn = len(targets) - tp
    return tp, fp, fn


def evaluate(model_path: Path, dataset_dir: Path, split: str = "val", conf: float = 0.25, iou_threshold: float = 0.5):
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    images_dir = dataset_dir / "images" / split
    labels_dir = dataset_dir / "labels" / split
    totals = {"tp": 0, "fp": 0, "fn": 0, "images": 0, "empty_gt": 0}
    for image_path in sorted(images_dir.glob("*.jpg")):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        targets = load_labels(labels_dir / f"{image_path.stem}.txt", w, h)
        result = model.predict(image, verbose=False, conf=conf)[0]
        preds = [box.xyxy[0].tolist() for box in result.boxes] if result.boxes is not None else []
        tp, fp, fn = score_image(targets, preds, iou_threshold)
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn
        totals["images"] += 1
        if not targets:
            totals["empty_gt"] += 1
    p_den = totals["tp"] + totals["fp"]
    r_den = totals["tp"] + totals["fn"]
    return {
        "model": str(model_path.resolve()),
        "dataset": str(dataset_dir.resolve()),
        "split": split,
        "conf": conf,
        "box_iou_threshold": iou_threshold,
        **totals,
        "precision": totals["tp"] / p_den if p_den else None,
        "recall": totals["tp"] / r_den if r_den else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.model, args.dataset, args.split, args.conf, args.iou)
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()