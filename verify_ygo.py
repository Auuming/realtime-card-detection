"""Headless Yu-Gi-Oh catalog smoke checks or sampled video inspection.

Catalog checks reuse reference images: they are not independent accuracy results.
Unlabeled video reports predictions and timings, never accuracy or mAP.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from vision import detect_cards, warp
from ygo_recognition import BACKBONES, YgoRecognizer


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def variants(image):
    yield "reference", image
    yield "upside_down", cv2.rotate(image, cv2.ROTATE_180)
    yield "mild_blur", cv2.GaussianBlur(image, (5, 5), 1.2)
    small = cv2.resize(image, (126, 176), interpolation=cv2.INTER_AREA)
    yield "small_126x176", cv2.resize(small, (252, 352))


def predict(recognizer, image):
    started = time.perf_counter()
    result = recognizer.recognize(image)
    return {
        "card_id": result.card_id if result else None,
        "name": result.name if result else None,
        "score": float(result.score) if result else None,
        "ban_status": result.details.ban_status(recognizer.banlist_format) if result else None,
        "recognition_ms": round((time.perf_counter() - started) * 1000, 2),
    }


def catalog_smoke(recognizer, samples):
    if samples < 1:
        raise ValueError("samples must be positive")
    # Sample across catalog IDs instead of taking only the first cards.
    ids = sorted(recognizer.cards)
    if not ids:
        raise ValueError("Catalog is empty")
    selected = [ids[i] for i in np.linspace(0, len(ids) - 1, min(samples, len(ids)), dtype=int)]
    rows = []
    for card_id in selected:
        card = recognizer.cards[card_id]
        path = Path(card.image_path) if card.image_path else recognizer.data_dir / "images" / f"{card_id}.jpg"
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Missing/unreadable catalog image: {path}")
        for variant, query in variants(image):
            prediction = predict(recognizer, query)
            rows.append({"expected_card_id": card_id, "variant": variant,
                         "matched": prediction["card_id"] == card_id, **prediction})
    negatives = []
    for name, image in [("black", np.zeros((352, 252, 3), np.uint8)),
                        ("white", np.full((352, 252, 3), 255, np.uint8)),
                        ("noise", np.random.default_rng(0).integers(0, 256, (352, 252, 3), dtype=np.uint8))]:
        negatives.append({"input": name, **predict(recognizer, image)})
    return {"kind": "catalog_smoke", "independent_accuracy": False,
            "note": "Reference images and synthetic variants; not gameplay accuracy. First query includes model initialization.",
            "catalog_cards": len(ids), "sampled_cards": len(selected),
            "cases": len(rows), "matched": sum(row["matched"] for row in rows),
            "negative_false_accepts": sum(row["card_id"] is not None for row in negatives),
            "negative_cases": negatives, "results": rows}


def inspect_video(recognizer, video, output, every_seconds=2.0, max_frames=30, model=None,
                  max_width=1100):
    if every_seconds <= 0 or max_frames < 1 or max_width < 1:
        raise ValueError("every-seconds, max-frames, and max-width must be positive")
    output.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Video has no usable FPS metadata")
        stride = max(1, round(fps * every_seconds))
        rows = []
        frame_number = 0
        # Decode sequentially so sample indices do not depend on inaccurate seeks.
        while len(rows) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_number % stride == 0:
                scale = min(1.0, max_width / frame.shape[1])
                frame = cv2.resize(frame, None, fx=scale, fy=scale)
                annotated = frame.copy()
                started = time.perf_counter()
                polygons = detect_cards(frame, model)
                detector_ms = round((time.perf_counter() - started) * 1000, 2)
                predictions = []
                for i, polygon in enumerate(polygons):
                    crop = warp(frame, polygon)
                    result = predict(recognizer, crop)
                    predictions.append({"polygon": polygon.tolist(), **result})
                    cv2.imwrite(str(output / f"frame_{frame_number:06d}_card_{i}.jpg"), crop)
                    color = (0, 180, 0) if result["card_id"] is not None else (0, 120, 255)
                    cv2.polylines(annotated, [polygon.astype(np.int32)], True, color, 2)
                    x, y = polygon.min(axis=0).astype(int)
                    cv2.putText(annotated, f"{i}: {result['card_id'] or 'unknown'}", (int(x), max(18, int(y))),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
                cv2.imwrite(str(output / f"frame_{frame_number:06d}.jpg"), annotated)
                rows.append({"frame": frame_number, "time_seconds": round(frame_number / fps, 3),
                             "frame_size": [frame.shape[1], frame.shape[0]],
                             "detection_ms": detector_ms, "cards": predictions})
            frame_number += 1
        if not rows:
            raise ValueError("Video contains no decodable frames")
        total = sum(len(row["cards"]) for row in rows)
        accepted = sum(card["card_id"] is not None for row in rows for card in row["cards"])
        return {"kind": "unlabeled_video", "independent_accuracy": False,
                "note": "Predictions require manual review; timings exclude GUI and video decoding. First inference includes warmup.",
                "video": str(video), "detector": "yolo" if model is not None else "contour",
                "max_width": max_width, "sampled_frames": len(rows),
                "card_regions": total, "accepted_predictions": accepted,
                "rejected_predictions": total - accepted, "results": rows}
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--catalog-smoke", action="store_true")
    source.add_argument("--video", type=Path)
    parser.add_argument("--data-dir", default="data/ygo")
    parser.add_argument("--backbone", choices=BACKBONES, default="dinov2")
    parser.add_argument("--banlist-format", choices=["tcg", "ocg", "goat"], default="tcg")
    parser.add_argument("--min-score", type=float, default=.55)
    parser.add_argument("--min-margin", type=float, default=0)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--every-seconds", type=float, default=2)
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--max-width", type=int, default=1100,
                        help="Processing width cap; use the source width to preserve native resolution")
    parser.add_argument("--source-kind", choices=["real", "synthetic", "unknown"], default="unknown")
    parser.add_argument("--source-url", help="Optional provenance URL, recorded without fetching")
    parser.add_argument("--output-dir", type=Path, default=Path("data/ygo-check"))
    args = parser.parse_args()
    try:
        if not -1 <= args.min_score <= 1:
            raise ValueError("min-score must be between -1 and 1")
        recognizer = YgoRecognizer(args.data_dir, args.backbone, args.banlist_format, args.min_score, args.min_margin)
        if not recognizer.is_ready():
            raise ValueError(f"No usable {args.backbone} index in {args.data_dir}")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if args.catalog_smoke:
            if args.model:
                raise ValueError("--model is for --video; catalog smoke checks recognition only")
            report = catalog_smoke(recognizer, args.samples)
        else:
            model = None
            if args.model:
                if not args.model.is_file():
                    raise ValueError(f"Checkpoint not found: {args.model}")
                from ultralytics import YOLO
                model = YOLO(str(args.model))
            report = inspect_video(recognizer, args.video, args.output_dir,
                                   args.every_seconds, args.max_frames, model, args.max_width)
            report.update(source_kind=args.source_kind, source_url=args.source_url,
                          video_sha256=file_sha256(args.video))
        report.update(backbone=args.backbone, banlist_format=args.banlist_format,
                      min_score=args.min_score, min_margin=args.min_margin)
        root = Path(args.data_dir)
        report["assets"] = {
            "data_dir": str(root.resolve()),
            "catalog_sha256": file_sha256(root / "catalog.json"),
            "index_sha256": file_sha256(root / f"index_{args.backbone}.npy"),
            "index_ids_sha256": file_sha256(root / f"index_{args.backbone}_ids.json"),
            "model_path": str(args.model.resolve()) if args.model else None,
            "model_sha256": file_sha256(args.model) if args.model else None,
        }
        path = args.output_dir / "report.json"
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {report['kind']} report to {path}")
        if args.catalog_smoke:
            print(f"Matched {report['matched']}/{report['cases']} synthetic cases; "
                  f"negative false accepts: {report['negative_false_accepts']}/3")
            if report["matched"] != report["cases"] or report["negative_false_accepts"]:
                raise SystemExit(1)
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        parser.exit(2, f"Check failed: {exc}\n")


if __name__ == "__main__":
    main()
