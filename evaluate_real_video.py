"""Evaluate manually labeled real-video frames; separate localization from recognition.

No model is trained by this command. Null card identities are excluded from ID
accuracy, not assumed to be unknown references. See the manifest's scope/splits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from vision import detect_cards, propose_cards, warp
from verify_ygo import file_sha256
from ygo_recognition import RECOGNIZERS, create_ygo_recognizer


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
    """One-to-one box matching, then ignore unmatched predictions in ignored areas."""
    candidates = sorted([(iou(p, t), pi, ti) for pi, p in enumerate(predictions)
                         for ti, t in enumerate(targets)], reverse=True)
    used_p, used_t, matches = set(), set(), []
    for overlap, pi, ti in candidates:
        if overlap < threshold:
            break
        if pi not in used_p and ti not in used_t:
            used_p.add(pi)
            used_t.add(ti)
            matches.append([pi, ti])
    skipped = {pi for pi, box in enumerate(predictions) if pi not in used_p
               and any(intersection(box, ignore) / max(area(box), 1e-9) > .5 for ignore in ignored)}
    return {"tp": len(matches), "fp": len(predictions) - len(matches) - len(skipped),
            "fn": len(targets) - len(matches), "ignored_predictions": len(skipped), "matches": matches}


def describe(recognizer, crop, frame_color=False):
    candidates = recognizer.rank_candidates(crop, 3)
    accepted = recognizer.accept_candidates(candidates)
    report = {"card_id": accepted.card_id if accepted else None,
              "candidates": [{"card_id": c.card_id, "name": c.name, "score": c.score} for c in candidates],
              "margin": candidates[0].score - candidates[1].score if len(candidates) > 1 else None,
              "method": accepted.source if accepted else None}
    if frame_color:
        started = time.perf_counter()
        report["frame_color"] = recognizer.diagnose_frame_color(crop, candidates)
        report["frame_color"]["elapsed_ms"] = (time.perf_counter() - started) * 1000
    return report


def accepted_nms(rows):
    accepted = sorted([row for row in rows if row["card_id"] is not None],
                      key=lambda row: row["candidates"][0]["score"], reverse=True)
    kept = []
    for row in accepted:
        if not any(iou(row["box"], other["box"]) > .5 for other in kept):
            kept.append(row)
    return kept


def summarize(rows):
    totals = {key: sum(row["localization"][key] for row in rows) for key in ["tp", "fp", "fn"]}
    accepted = {key: sum(row["accepted_localization"][key] for row in rows) for key in ["tp", "fp", "fn"]}
    for metrics in (totals, accepted):
        metrics["precision"] = metrics["tp"] / (metrics["tp"] + metrics["fp"]) if metrics["tp"] + metrics["fp"] else None
        metrics["recall"] = metrics["tp"] / (metrics["tp"] + metrics["fn"]) if metrics["tp"] + metrics["fn"] else None
    wrong = sum(row.get("wrong_accepted_id", 0) for row in rows)
    oracle = [card for row in rows for card in row["oracle"]]
    negatives = [card for row in rows for card in row["negatives"]]
    known = sum(row["known_targets"] for row in rows)
    correct = sum(row["correct_accepted_id"] for row in rows)
    return {"frames": len(rows), "localization": totals, "accepted_localization": accepted,
            "known_targets": known, "end_to_end_correct_id": correct,
            "end_to_end_id_rate": correct / known if known else None,
            "end_to_end_wrong_accepted_id": wrong,
            "known_identity_precision": correct / (correct + wrong) if correct + wrong else None,
            "oracle_crops": len(oracle),
            "oracle_correct_id": sum(card["card_id"] == card["expected_card_id"] for card in oracle),
            "oracle_wrong_accepts": sum(card["card_id"] is not None and card["card_id"] != card["expected_card_id"] for card in oracle),
            "negative_crops": len(negatives),
            "negative_false_accepts": sum(card["card_id"] is not None for card in negatives)}


def evaluate(manifest, videos_dir, recognizer, detector="yolo", model=None, output=None, crop_region=False, detector_confidence=.35, max_card_area_fraction=1.0, detector_size=None, frame_color=False):
    rows = []
    captures = {}
    try:
        for label in manifest["frames"]:
            source = label["source"]
            if source not in captures:
                captures[source] = cv2.VideoCapture(str(videos_dir / manifest["sources"][source]["file"]))
            capture = captures[source]
            if not capture.isOpened():
                raise ValueError(f"Cannot open source {source}")
            capture.set(cv2.CAP_PROP_POS_FRAMES, label["frame"])
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode {source} frame {label['frame']}")
            started = time.perf_counter()
            region = label["region"]
            if crop_region:
                x1, y1, x2, y2 = region
                image = frame[y1:y2, x1:x2]
                offset = np.float32([x1, y1])
            else:
                image = frame
                offset = np.float32([0, 0])
            polygons = propose_cards(image) if detector == "proposals" else detect_cards(image, model, confidence=detector_confidence, max_area_fraction=max_card_area_fraction, image_size=detector_size)
            polygons = [p + offset for p in polygons]
            polygons = [p for p in polygons if region[0] <= np.asarray(p).mean(axis=0)[0] <= region[2]
                        and region[1] <= np.asarray(p).mean(axis=0)[1] <= region[3]]
            predictions = [{"box": bounds(p), "polygon": np.asarray(p).tolist(),
                            **describe(recognizer, warp(frame, p), frame_color)} for p in polygons]
            accepted = accepted_nms(predictions)
            targets = [bounds(card["polygon"]) for card in label["cards"]]
            local = score_boxes([row["box"] for row in predictions], targets, label["ignore"])
            accepted_local = score_boxes([row["box"] for row in accepted], targets, label["ignore"])
            correct = sum(accepted[pi]["card_id"] == label["cards"][ti]["card_id"]
                          for pi, ti in accepted_local["matches"] if label["cards"][ti]["card_id"] is not None)
            wrong = sum(accepted[pi]["card_id"] != label["cards"][ti]["card_id"]
                        for pi, ti in accepted_local["matches"] if label["cards"][ti]["card_id"] is not None)
            oracle = [{"expected_card_id": card["card_id"], **describe(recognizer, warp(frame, card["polygon"]), frame_color)}
                      for card in label["cards"] if card["card_id"] is not None]
            negatives = [{"box": box, **describe(recognizer, frame[box[1]:box[3], box[0]:box[2]])}
                         for box in label.get("negative_regions", [])]
            row = {"source": source, "frame": label["frame"], "split": label["split"],
                   "known_targets": sum(card["card_id"] is not None for card in label["cards"]),
                   "localization": local, "accepted_localization": accepted_local,
                   "correct_accepted_id": correct, "wrong_accepted_id": wrong, "oracle": oracle, "negatives": negatives,
                   "predictions": predictions, "accepted": accepted,
                   "elapsed_ms": round((time.perf_counter() - started) * 1000, 2)}
            rows.append(row)
            if output:
                preview = frame.copy()
                for card in label["cards"]:
                    cv2.polylines(preview, [np.array(card["polygon"], np.int32)], True, (0, 220, 0), 2)
                for pred in accepted:
                    cv2.polylines(preview, [np.array(pred["polygon"], np.int32)], True, (255, 100, 0), 2)
                    x, y = map(int, pred["box"][:2])
                    cv2.putText(preview, str(pred["card_id"]), (x, max(20, y)), 0, .6, (255, 100, 0), 2)
                cv2.imwrite(str(output / f"{source}_{label['frame']:06d}.jpg"), preview)
    finally:
        for capture in captures.values():
            capture.release()
    return {"scope": manifest["scope"], "labeler": manifest["labeler"], "split_policy": manifest["split_policy"],
            "max_card_area_fraction": max_card_area_fraction, "detector_confidence": detector_confidence, "detector_size": detector_size, "detector": detector, "crop_region_before_detection": crop_region, "backbone": recognizer.backbone,
            "min_score": recognizer.min_score, "min_margin": recognizer.min_margin,
            "box_iou_threshold": .5, "not_a_blind_final_test": True,
            "splits": {split: summarize([r for r in rows if r["split"] == split])
                       for split in dict.fromkeys(r["split"] for r in rows)}, "results": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("validation/real_video_labels.json"))
    parser.add_argument("--videos-dir", type=Path, required=True)
    parser.add_argument("--data-dir", default="data/ygo")
    parser.add_argument("--backbone", choices=RECOGNIZERS, default="dinov2")
    parser.add_argument("--min-score", type=float, default=.55)
    parser.add_argument("--min-margin", type=float, default=0)
    parser.add_argument("--detector", choices=["yolo", "contour", "proposals"], default="yolo")
    parser.add_argument("--draw2-dir", default="data/draw2")
    parser.add_argument("--max-card-area-fraction", type=float, default=1.0)
    parser.add_argument("--detector-size", type=int, default=640)
    parser.add_argument("--detector-confidence", type=float, default=.35)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--crop-region", action="store_true", help="Crop the annotated player field before detection")
    parser.add_argument("--frame-color", action="store_true", help="Include DRAW2 frame color diagnostics in report.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.detector == "yolo" and (not args.model or not args.model.is_file()):
            raise ValueError("yolo requires an existing --model checkpoint")
        if args.detector != "yolo" and args.model:
            raise ValueError("--model is only used with --detector yolo")
        if args.frame_color and args.backbone != "draw2_hybrid":
            raise ValueError("--frame-color requires --backbone draw2_hybrid")
        recognizer = create_ygo_recognizer(args.data_dir, args.backbone, min_score=args.min_score,
                                           min_margin=args.min_margin, draw2_dir=args.draw2_dir)
        if not recognizer.is_ready():
            raise ValueError("Recognition index is not ready")
        model = None
        if args.model:
            from ultralytics import YOLO
            model = YOLO(str(args.model))
        manifest = json.loads(args.labels.read_text("utf-8"))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        report = evaluate(manifest, args.videos_dir, recognizer, args.detector, model, args.output_dir, args.crop_region, args.detector_confidence, args.max_card_area_fraction, args.detector_size, frame_color=args.frame_color)
        root = Path(args.data_dir)
        report["hashes"] = {"labels": file_sha256(args.labels), "catalog": file_sha256(root / "catalog.json"),
                            "index": file_sha256(root / f"index_{'gradient_art' if args.backbone == 'draw2_hybrid' else args.backbone}.npy"),
                            "index_ids": file_sha256(root / f"index_{'gradient_art' if args.backbone == 'draw2_hybrid' else args.backbone}_ids.json"),
                            "checkpoint": file_sha256(args.model) if args.model else None,
                            "videos": {key: file_sha256(args.videos_dir / source["file"])
                                       for key, source in manifest["sources"].items()}}
        if args.backbone == "draw2_hybrid":
            report["classifier"] = {"model_sha256": file_sha256(recognizer.model_path),
                                    "labels_sha256": file_sha256(recognizer.labels_path),
                                    "min_score": recognizer.classifier_min_score,
                                    "min_margin": recognizer.classifier_min_margin}
        (args.output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report["splits"], indent=2))
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
