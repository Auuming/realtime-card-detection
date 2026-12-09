"""Evaluate one or more checkpoints on pinned holdout folders (flat images/ + labels/)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate_yolo_labels import load_labels, score_image


def eval_flat(model_path: Path, root: Path, conf: float, iou: float = 0.5) -> dict:
    from ultralytics import YOLO
    import cv2

    model = YOLO(str(model_path))
    images_dir = root / "images"
    labels_dir = root / "labels"
    totals = {"tp": 0, "fp": 0, "fn": 0, "images": 0}
    for image_path in sorted(images_dir.glob("*.jpg")):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        targets = load_labels(labels_dir / f"{image_path.stem}.txt", w, h)
        result = model.predict(image, verbose=False, conf=conf)[0]
        preds = [box.xyxy[0].tolist() for box in result.boxes] if result.boxes is not None else []
        tp, fp, fn = score_image(targets, preds, iou)
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn
        totals["images"] += 1
    p_den = totals["tp"] + totals["fp"]
    r_den = totals["tp"] + totals["fn"]
    return {
        **totals,
        "precision": totals["tp"] / p_den if p_den else None,
        "recall": totals["tp"] / r_den if r_den else None,
        "model": str(model_path.resolve()),
        "holdout": str(root.resolve()),
        "conf": conf,
        "box_iou_threshold": iou,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True, help="label=path.pt")
    parser.add_argument("--holdouts", nargs="+", required=True, help="label=dir")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def parse_kv(items):
        out = {}
        for item in items:
            name, path = item.split("=", 1)
            out[name] = Path(path)
        return out

    models = parse_kv(args.models)
    holdouts = parse_kv(args.holdouts)
    report = {"results": {}}
    for hname, hdir in holdouts.items():
        report["results"][hname] = {
            mname: eval_flat(mpath, hdir, args.conf, args.iou) for mname, mpath in models.items()
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()