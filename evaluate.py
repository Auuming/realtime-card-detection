"""Evaluate Yu-Gi-Oh! card recognition and banlist accuracy on a labeled folder or CSV."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import cv2

from ygo_recognition import YgoRecognizer


def evaluate_csv(
    csv_path: Path,
    data_dir: str = "data/ygo",
    backbone: str = "dinov2",
    banlist_format: str = "tcg",
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Evaluate recognition on a CSV with columns: image_path,expected_card_id[,expected_ban_status]."""
    recognizer = YgoRecognizer(data_dir=data_dir, backbone=backbone, banlist_format=banlist_format)
    if not recognizer.is_ready():
        raise RuntimeError(
            f"YGO index not ready in {data_dir} for backbone={backbone}. "
            "Run ygo_catalog.py --download and ygo_recognition.py --build-index first."
        )

    rows = list(csv.DictReader(csv_path.read_text("utf-8").splitlines()))
    if not rows:
        raise ValueError(f"No evaluation rows found in {csv_path}")

    total = 0
    id_correct = 0
    ban_checked = 0
    ban_correct = 0
    latencies_ms: list[float] = []
    failures: list[dict[str, Any]] = []

    for row in rows:
        img_path = Path(row["image_path"])
        if not img_path.is_absolute():
            img_path = csv_path.parent / img_path
        image = cv2.imread(str(img_path))
        if image is None:
            failures.append({"image_path": str(img_path), "error": "unreadable image"})
            continue

        expected_id = int(row["expected_card_id"])
        expected_ban = (row.get("expected_ban_status") or "").strip()

        t0 = time.perf_counter()
        result = recognizer.recognize(image)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        total += 1

        pred_id = result.card_id if result else None
        pred_ban = result.details.ban_status(banlist_format) if result else None
        pred_name = result.name if result else None
        score = round(result.score, 4) if result else 0.0

        is_id_ok = pred_id == expected_id
        if is_id_ok:
            id_correct += 1
        else:
            failures.append(
                {
                    "image_path": str(img_path),
                    "expected_card_id": expected_id,
                    "predicted_card_id": pred_id,
                    "predicted_name": pred_name,
                    "score": score,
                }
            )

        if expected_ban:
            ban_checked += 1
            if pred_ban and pred_ban.lower() == expected_ban.lower():
                ban_correct += 1

    report: dict[str, Any] = {
        "backbone": backbone,
        "banlist_format": banlist_format,
        "total_evaluated": total,
        "id_top1_accuracy": round(id_correct / total, 4) if total else 0.0,
        "banlist_accuracy": round(ban_correct / ban_checked, 4) if ban_checked else None,
        "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0,
        "failures": failures,
    }

    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="CSV with image_path,expected_card_id[,expected_ban_status]")
    parser.add_argument("--data-dir", default="data/ygo")
    parser.add_argument("--backbone", default="dinov2", choices=["dinov2", "clip", "color_hist"])
    parser.add_argument("--banlist-format", default="tcg", choices=["tcg", "ocg", "goat"])
    parser.add_argument("--output", type=Path, default=Path("data/ygo/eval_report.json"))
    args = parser.parse_args()

    report = evaluate_csv(
        csv_path=args.csv,
        data_dir=args.data_dir,
        backbone=args.backbone,
        banlist_format=args.banlist_format,
        output_json=args.output,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
