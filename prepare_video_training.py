"""Prepare a small detector pilot from development labels only.

The last development frame per source is validation; adjacent frames are not an
independent test. Cross-recording labels are never exported to training/validation.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from verify_ygo import file_sha256


def prepare(manifest, videos_dir, output):
    frames = [f for f in manifest["frames"] if f["split"] == "development"]
    if len(frames) < 2:
        raise ValueError("Need at least two development frames")
    last = {source: max(f["frame"] for f in frames if f["source"] == source)
            for source in {f["source"] for f in frames}}
    if not any(f["frame"] != last[f["source"]] for f in frames):
        raise ValueError("Need at least one training frame before the per-source validation frame")
    output.mkdir(parents=True, exist_ok=False)
    for split in ["train", "val"]:
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)
    sources = []
    for label in frames:
        source = label["source"]
        split = "val" if label["frame"] == last[source] else "train"
        capture = cv2.VideoCapture(str(videos_dir / manifest["sources"][source]["file"]))
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, label["frame"])
            ok, image = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode {source}:{label['frame']}")
        finally:
            capture.release()
        x1, y1, x2, y2 = label["region"]
        crop = image[y1:y2, x1:x2]
        height, width = crop.shape[:2]
        if width == 0 or height == 0:
            raise ValueError("Empty field region")
        lines = []
        for card in label["cards"]:
            points = np.asarray(card["polygon"])
            a, b = points.min(axis=0)
            c, d = points.max(axis=0)
            if not x1 <= a < c <= x2 or not y1 <= b < d <= y2:
                raise ValueError("A training card extends outside the field region")
            lines.append(f"0 {((a+c)/2-x1)/width} {((b+d)/2-y1)/height} {(c-a)/width} {(d-b)/height}")
        stem = f"{source}_{label['frame']:06d}"
        if not cv2.imwrite(str(output / "images" / split / f"{stem}.jpg"), crop):
            raise OSError("Cannot write training image")
        (output / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        for index, (a, b, c, d) in enumerate(label.get("negative_regions", [])):
            stem = f"negative_{source}_{label['frame']:06d}_{index}"
            if not cv2.imwrite(str(output / "images" / split / f"{stem}.jpg"), image[b:d, a:c]):
                raise OSError("Cannot write negative training image")
            (output / "labels" / split / f"{stem}.txt").write_text("")
        sources.append({"source": source, "frame": label["frame"], "split": split})
    (output / "dataset.yaml").write_text(f"path: {output.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: card\n")
    (output / "provenance.json").write_text(json.dumps({
        "sources": sources, "independent_test": False,
        "scope": "Tiny fully-visible face-up card pilot; partial cards are unlabeled negatives; not a production training set",
        "warning": "Validation frames share a recording with training; use cross-recording evaluation separately"
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("validation/real_video_labels.json"))
    parser.add_argument("--videos-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="A new, empty destination")
    args = parser.parse_args()
    prepare(json.loads(args.labels.read_text("utf-8")), args.videos_dir, args.output_dir)
    provenance = args.output_dir / "provenance.json"
    data = json.loads(provenance.read_text())
    data["labels_sha256"] = file_sha256(args.labels)
    provenance.write_text(json.dumps(data, indent=2))
