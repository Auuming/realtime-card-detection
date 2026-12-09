"""Detector-only evaluation on labeled real-video holdout (no recognition)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from vision import detect_cards


def bounds(points):
    points = np.asarray(points)
    return [*points.min(axis=0).tolist(), *points.max(axis=0).tolist()]


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def iou(a, b):
    overlap = intersection(a, b)
    return overlap / max(area(a) + area(b) - overlap, 1e-9)


def score_boxes(predictions, targets, ignored, threshold=.5):
    candidates = sorted([(iou(p, t), pi, ti) for pi, p in enumerate(predictions) for ti, t in enumerate(targets)], reverse=True)
    used_p, used_t, matches = set(), set(), []
    for overlap, pi, ti in candidates:
        if overlap < threshold:
            break
        if pi not in used_p and ti not in used_t:
            used_p.add(pi)
            used_t.add(ti)
            matches.append([pi, ti])
    skipped = {
        pi
        for pi, box in enumerate(predictions)
        if pi not in used_p and any(intersection(box, ignore) / max(area(box), 1e-9) > 0.5 for ignore in ignored)
    }
    return {
        "tp": len(matches),
        "fp": len(predictions) - len(matches) - len(skipped),
        "fn": len(targets) - len(matches),
        "ignored_predictions": len(skipped),
        "matches": matches,
    }


def summarize(rows):
    totals = {key: sum(row["localization"][key] for row in rows) for key in ["tp", "fp", "fn"]}
    totals["precision"] = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else None
    totals["recall"] = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else None
    return {"frames": len(rows), "localization": totals}


def evaluate_holdout(manifest, videos_dir, model=None, split="cross-recording", confidence=.35, image_size=640):
    rows = []
    captures = {}
    try:
        for label in manifest["frames"]:
            if label.get("split") != split:
                continue
            source = label["source"]
            if source not in captures:
                path = videos_dir / manifest["sources"][source]["file"]
                captures[source] = cv2.VideoCapture(str(path))
            capture = captures[source]
            if not capture.isOpened():
                raise ValueError(f"Cannot open {path}")
            capture.set(cv2.CAP_PROP_POS_FRAMES, label["frame"])
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode {source} frame {label['frame']}")
            region = label["region"]
            polygons = detect_cards(frame, model, confidence=confidence, image_size=image_size)
            offset = np.float32([0, 0])
            polygons = [
                p
                for p in polygons
                if region[0] <= np.asarray(p).mean(axis=0)[0] <= region[2]
                and region[1] <= np.asarray(p).mean(axis=0)[1] <= region[3]
            ]
            predictions = [bounds(p) for p in polygons]
            targets = [bounds(card["polygon"]) for card in label["cards"]]
            local = score_boxes(predictions, targets, label.get("ignore", []))
            rows.append({"source": source, "frame": label["frame"], "split": label["split"], "localization": local})
    finally:
        for capture in captures.values():
            capture.release()
    return {"split": split, "detector": "yolo" if model else "contour", "results": rows, "summary": summarize(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("validation/real_video_labels.json"))
    parser.add_argument("--videos-dir", type=Path, required=True)
    parser.add_argument("--split", default="cross-recording")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--detector-confidence", type=float, default=0.35)
    parser.add_argument("--detector-size", type=int, default=640)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.videos_dir.is_dir():
        parser.exit(2, f"Missing videos dir: {args.videos_dir}\n")
    manifest = json.loads(args.labels.read_text("utf-8"))
    model = None
    if args.model:
        if not args.model.is_file():
            parser.exit(2, f"Checkpoint not found: {args.model}\n")
        from ultralytics import YOLO

        model = YOLO(str(args.model))
    report = evaluate_holdout(
        manifest,
        args.videos_dir,
        model,
        split=args.split,
        confidence=args.detector_confidence,
        image_size=args.detector_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()