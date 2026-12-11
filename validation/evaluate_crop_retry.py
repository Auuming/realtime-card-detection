"""Paired DRAW2 crop experiment on labeled photo crops and reference-image controls."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import App, UNKNOWN_CARD
from draw2_recognition import Draw2HybridRecognizer


def load_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not decode {path}")
    return image


def padded(image, fraction):
    height, width = image.shape[:2]
    y, x = round(height * fraction), round(width * fraction)
    return cv2.copyMakeBorder(image, y, y, x, x, cv2.BORDER_CONSTANT, value=(55, 55, 100))


def fixtures(photo_manifest, reference_dir, recognizer, sample_size):
    photo = json.loads(photo_manifest.read_text())
    for card in photo["cards"]:
        yield "photo", card["card_id"], card["file"], load_image(photo_manifest.parent / card["file"])

    # This authentic card image is an indexed reference, so keep it separate
    # from physical footage and from the off-index stress controls.
    allure = load_image(reference_dir / "1475311.jpg")
    yield "allure_reference", 1475311, "clean", allure
    for fraction in (.06, .12, .18):
        yield "allure_reference", 1475311, f"padding_{fraction}", padded(allure, fraction)

    excluded = set(recognizer.gradient._card_ids) | {card["card_id"] for card in photo["cards"]}
    available = sorted(int(path.stem) for path in reference_dir.glob("*.jpg")
                       if path.stem.isdecimal() and int(path.stem) in recognizer.cards
                       and int(path.stem) not in excluded)
    for card_id in random.Random(7155677).sample(available, min(sample_size, len(available))):
        image = load_image(reference_dir / f"{card_id}.jpg")
        yield "off_index_reference", card_id, "padding_0.12", padded(image, .12)


def classify_outcome(hit, truth):
    if hit is UNKNOWN_CARD:
        return {"outcome": "unknown", "card_id": None}
    correct = hit.card_id == truth
    if hit.low_confidence:
        outcome = "correct_tentative" if correct else "wrong_tentative"
    else:
        outcome = "correct_accepted" if correct else "wrong_accepted"
    return {"outcome": outcome, "card_id": hit.card_id, "source": hit.source, "score": hit.score}


def summarise(rows, mode):
    results = [row["results"][mode] for row in rows]
    elapsed = sorted(result["ms"] for result in results)
    return {
        "counts": dict(Counter(result["outcome"] for result in results)),
        "recovered": sum(row["results"]["baseline"]["outcome"] != "correct_accepted"
                         and row["results"][mode]["outcome"] == "correct_accepted" for row in rows),
        "false_allure_tentative": sum(row["truth"] != 1475311
                                      and row["results"][mode]["card_id"] == 1475311
                                      and row["results"][mode]["outcome"] == "wrong_tentative"
                                      for row in rows),
        "median_ms": round(median(elapsed), 2),
        "p95_ms": round(elapsed[(95 * len(elapsed) - 1) // 100], 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo-manifest", type=Path, required=True)
    parser.add_argument("--footage-manifest", type=Path, help="Optional labeled crop manifest")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--reference-sample", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    recognizer = Draw2HybridRecognizer(args.data_dir, args.model_dir,
                                       retry_reference_dir=args.reference_dir)
    if not recognizer.is_ready():
        parser.error("DRAW2 model or gradient index unavailable")
    cv2.setNumThreads(1)
    images = list(fixtures(args.photo_manifest, args.reference_dir, recognizer, args.reference_sample))
    if args.footage_manifest:
        manifest = args.footage_manifest
        for card in json.loads(manifest.read_text())["cards"]:
            images.append(("footage", card["card_id"], card["file"],
                           load_image(manifest.parent / card["file"])))
    for enabled in (False, True):
        recognizer.crop_retry = enabled
        recognizer.rank_candidates(images[0][3], 2)

    rows = []
    for index, (cohort, truth, condition, crop) in enumerate(images):
        results = {}
        ranked = {}
        for enabled in (False, True) if index % 2 == 0 else (True, False):
            recognizer.crop_retry = enabled
            start = perf_counter()
            candidates = recognizer.rank_candidates(crop, 2)
            rank_ms = (perf_counter() - start) * 1000
            ranked["retry" if enabled else "baseline"] = [
                {"card_id": item.card_id, "score": item.score, "source": item.source,
                 "neural_corroborated": item.neural_corroborated}
                for item in candidates
            ]
            replay = SimpleNamespace(rank_candidates=lambda *_: candidates,
                                     accept_candidates=recognizer.accept_candidates,
                                     min_score=recognizer.min_score)
            for hide in (False, True):
                mode = ("retry" if enabled else "baseline") + ("_unknown" if hide else "")
                app = SimpleNamespace(ygo_recognizer=replay, hide_weak_gradient=hide)
                start = perf_counter()
                hit = App.recognize_field_crop(app, crop)
                elapsed = rank_ms + (perf_counter() - start) * 1000
                results[mode] = {**classify_outcome(hit, truth), "ms": round(elapsed, 3)}
        rows.append({"cohort": cohort, "truth": truth, "condition": condition,
                     "results": results, "ranked": ranked})

    summary = {}
    for cohort in sorted({row["cohort"] for row in rows} | {"all"}):
        group = [row for row in rows if cohort == "all" or row["cohort"] == cohort]
        summary[cohort] = {mode: summarise(group, mode) for mode in sorted(group[0]["results"])}
    args.output.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
