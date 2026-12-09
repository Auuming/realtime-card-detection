"""Evaluate detector checkpoints on hand-labeled freeze-frame JSON (xyxy boxes)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from evaluate_yolo_labels import score_image


def eval_manifest(manifest: dict, models: dict[str, Path], conf: float, imgsz: int, iou: float) -> dict:
    from ultralytics import YOLO

    loaded = {name: YOLO(str(path)) for name, path in models.items()}
    region = manifest.get("region")
    rows = []
    totals = {name: {"tp": 0, "fp": 0, "fn": 0} for name in models}

    for frame in manifest["frames"]:
        image_path = Path(manifest["frames_root"]) / frame["file"]
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Missing image {image_path}")
        targets = [c["bbox_xyxy"] for c in frame["cards"] if c.get("visibility", "train_full") == "train_full"]
        ignored = frame.get("ignore", [])
        preds_by_model = {}
        for name, model in loaded.items():
            result = model.predict(image, verbose=False, conf=conf, imgsz=imgsz)[0]
            preds = []
            if result.boxes is not None:
                for box in result.boxes.xyxy.cpu().numpy():
                    x1, y1, x2, y2 = box.tolist()
                    if region:
                        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                        if not (region[0] <= cx <= region[2] and region[1] <= cy <= region[3]):
                            continue
                    preds.append([x1, y1, x2, y2])
            # drop predictions mostly in ignore regions
            filtered = []
            for pred in preds:
                px1, py1, px2, py2 = pred
                pcx, pcy = (px1 + px2) / 2, (py1 + py2) / 2
                skip = False
                for ig in ignored:
                    if ig[0] <= pcx <= ig[2] and ig[1] <= pcy <= ig[3]:
                        skip = True
                        break
                if not skip:
                    filtered.append(pred)
            tp, fp, fn = score_image(targets, filtered, iou)
            totals[name]["tp"] += tp
            totals[name]["fp"] += fp
            totals[name]["fn"] += fn
            preds_by_model[name] = filtered
        rows.append(
            {
                "frame": frame["frame"],
                "source_time_sec": frame.get("source_time_sec"),
                "targets": len(targets),
                "preds": {k: len(v) for k, v in preds_by_model.items()},
            }
        )

    summary = {}
    for name, t in totals.items():
        p_den = t["tp"] + t["fp"]
        r_den = t["tp"] + t["fn"]
        summary[name] = {
            **t,
            "precision": t["tp"] / p_den if p_den else None,
            "recall": t["tp"] / r_den if r_den else None,
        }
    return {
        "manifest": manifest["source"]["video_id"],
        "conf": conf,
        "imgsz": imgsz,
        "box_iou_threshold": iou,
        "frames_evaluated": len(rows),
        "summary": summary,
        "per_frame": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True, help="name=path.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.labels.read_text(encoding="utf-8"))
    models = {}
    for item in args.models:
        name, path = item.split("=", 1)
        models[name] = Path(path)
    report = eval_manifest(manifest, models, args.conf, args.imgsz, args.iou)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()