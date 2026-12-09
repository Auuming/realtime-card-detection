"""Exploratory detection counts on a public clip (not frame-aligned labeled holdout)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from vision import detect_cards


def sample_clip(video: Path, model_path: Path | None, every_n_frames: int, max_samples: int, conf: float):
    from ultralytics import YOLO

    model = YOLO(str(model_path)) if model_path else None
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {video}")
    rows = []
    index = 0
    samples = 0
    while samples < max_samples:
        ok, frame = cap.read()
        if not ok:
            break
        if index % every_n_frames == 0:
            polygons = detect_cards(frame, model, confidence=conf) if model else detect_cards(frame)
            rows.append({"frame_index": index, "detections": len(polygons)})
            samples += 1
        index += 1
    cap.release()
    return {
        "video": str(video.resolve()),
        "note": "Exploratory only; not the original frame-aligned real_video holdout.",
        "every_n_frames": every_n_frames,
        "samples": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--every-n-frames", type=int, default=90)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = sample_clip(args.video, args.model, args.every_n_frames, args.max_samples, args.conf)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()