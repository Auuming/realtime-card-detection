"""Build and query a local Yu-Gi-Oh! image embedding index."""

import argparse
import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ygo_catalog import YgoCardDetails, atomic_write, load_catalog

BACKBONES = ("dinov2", "clip", "color_hist", "gradient_art")
RECOGNIZERS = BACKBONES + ("draw2_hybrid",)


@dataclass
class YgoRecognitionResult:
    card_id: int
    name: str
    score: float
    details: YgoCardDetails
    source: str = "embedding"
    low_confidence: bool = False
    neural_corroborated: bool = False


def color_histogram(image: np.ndarray) -> np.ndarray:
    image = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    # Preserve rough spatial layout so inversions can be scored separately.
    regions = [region for half in np.vsplit(image, 2) for region in np.hsplit(half, 2)]
    histograms = [
        cv2.calcHist([region], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).ravel()
        for region in regions
    ]
    return np.concatenate(histograms)


def artwork_gradients(image: np.ndarray, region=(.16, .73, .09, .91)) -> np.ndarray:
    """Experimental, illumination-tolerant artwork descriptor for standard YGO layouts.

    Separate index name prevents mixing these features with neural embeddings.
    Gradients preserve artwork structure while reducing text/background influence.
    """
    height, width = image.shape[:2]
    top, bottom, left, right = region
    art = image[max(0, int(top * height)):max(1, int(bottom * height)),
                max(0, int(left * width)):max(1, int(right * width))]
    gray = cv2.cvtColor(art, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    vector = np.concatenate([
        cv2.Sobel(gray, cv2.CV_32F, 1, 0).ravel(),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1).ravel(),
    ])
    return vector - vector.mean()


def make_embedder(backbone: str):
    if backbone == "color_hist":
        return color_histogram
    if backbone == "gradient_art":
        return artwork_gradients

    import torch
    from PIL import Image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if backbone == "dinov2":
        from torchvision import transforms

        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True)
        preprocess = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        encode = model
    else:
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", image_resize_mode="squash"
        )
        encode = model.encode_image
    model.to(device).eval()

    def embed(image: np.ndarray) -> np.ndarray:
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        batch = preprocess(rgb).unsqueeze(0).to(device)
        with torch.inference_mode():
            return encode(batch).float().cpu().numpy().ravel()

    return embed


def normalized(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


class YgoRecognizer:
    def __init__(
        self,
        data_dir: str = "data/ygo",
        backbone: str = "dinov2",
        banlist_format: str = "tcg",
        min_score: float = 0.55,
        min_margin: float = 0.0,
    ):
        if backbone not in BACKBONES:
            raise ValueError(f"Unknown backbone: {backbone!r}")
        self.data_dir = Path(data_dir)
        self.backbone = backbone
        self.banlist_format = banlist_format
        self.min_score = min_score
        self.min_margin = min_margin
        if not np.isfinite(min_score) or not -1 <= min_score <= 1:
            raise ValueError("min_score must be finite and between -1 and 1")
        if not np.isfinite(min_margin) or not 0 <= min_margin <= 2:
            raise ValueError("min_margin must be finite and between 0 and 2")
        self.cards = load_catalog(data_dir)
        for card in self.cards.values():
            if card.image_path:
                card.image_path = str((self.data_dir / card.image_path).resolve())
        self._embedder = None
        self._embeddings = None
        self._card_ids = []
        self._index_path = self.data_dir / f"index_{backbone}.npy"
        self._ids_path = self.data_dir / f"index_{backbone}_ids.json"
        try:
            ids = json.loads(self._ids_path.read_text(encoding="utf-8"))
            embeddings = np.load(self._index_path, allow_pickle=False)
        except (EOFError, OSError, ValueError):
            return
        if (
            isinstance(ids, list)
            and ids
            and all(isinstance(card_id, int) for card_id in ids)
            and all(card_id in self.cards for card_id in ids)
            and embeddings.ndim == 2
            and embeddings.shape[0] == len(ids)
            and embeddings.shape[1] > 0
            and embeddings.dtype == np.float32
            and np.isfinite(embeddings).all()
        ):
            self._embeddings = embeddings
            self._card_ids = ids

    def is_ready(self) -> bool:
        return self._embeddings is not None

    def get_details(self, card_id: int) -> Optional[YgoCardDetails]:
        return self.cards.get(card_id)

    def _embed(self, image: np.ndarray) -> np.ndarray:
        if self._embedder is None:
            self._embedder = make_embedder(self.backbone)
        return normalized(self._embedder(image))

    def build_index(self) -> int:
        ids = []
        vectors = []
        for card_id, card in self.cards.items():
            path = self.data_dir / (card.image_path or f"images/{card_id}.jpg")
            if not path.is_file():
                continue
            image = cv2.imread(str(path))
            if image is not None:
                vectors.append(self._embed(image))
                ids.append(card_id)
        if not ids:
            raise ValueError(f"No usable catalog images in {self.data_dir}")
        embeddings = np.stack(vectors)
        buffer = BytesIO()
        np.save(buffer, embeddings, allow_pickle=False)
        atomic_write(self._index_path, buffer.getvalue())
        atomic_write(self._ids_path, json.dumps(ids).encode("utf-8"))
        self._embeddings = embeddings
        self._card_ids = ids
        return len(ids)

    def rank_candidates(self, crop_bgr: np.ndarray, top_k: int = 3) -> list[YgoRecognitionResult]:
        """Return unthresholded candidates for reproducible calibration and diagnostics."""
        if not self.is_ready() or crop_bgr.size == 0 or top_k < 1:
            return []
        upright = self._embed(crop_bgr)
        inverted = self._embed(cv2.rotate(crop_bgr, cv2.ROTATE_180))
        return self.rank_vectors(np.stack([upright, inverted]), top_k)

    def rank_vectors(self, vectors, top_k=3):
        if not self.is_ready() or top_k < 1:
            return []
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self._embeddings.shape[1] or not np.isfinite(vectors).all():
            raise ValueError("Invalid query feature vectors")
        scores = (self._embeddings @ vectors.T).max(axis=1)
        results = []
        seen = set()
        for index in np.argsort(-scores, kind="stable"):
            score = float(np.clip(scores[index], -1, 1))
            card_id = self._card_ids[index]
            details = self.get_details(card_id)
            if details is not None and card_id not in seen:
                results.append(YgoRecognitionResult(details.card_id, details.name, score, details, self.backbone))
                seen.add(card_id)
                if len(results) == top_k:
                    break
        return results

    def accept_candidates(self, candidates: list[YgoRecognitionResult]) -> Optional[YgoRecognitionResult]:
        if not candidates or candidates[0].score < self.min_score:
            return None
        if len(candidates) > 1 and candidates[0].score - candidates[1].score < self.min_margin:
            return None
        return candidates[0]

    def recognize(self, crop_bgr: np.ndarray, top_k: int = 1) -> Optional[YgoRecognitionResult]:
        if top_k < 1:
            return None
        return self.accept_candidates(self.rank_candidates(crop_bgr, max(2, top_k)))


def create_ygo_recognizer(data_dir="data/ygo", backbone="dinov2", banlist_format="tcg",
                          min_score=.55, min_margin=0, draw2_dir="data/draw2",
                          *, crop_retry=False, retry_reference_dir=None):
    if backbone == "draw2_hybrid":
        from draw2_recognition import Draw2HybridRecognizer
        return Draw2HybridRecognizer(data_dir, draw2_dir, banlist_format, min_score, min_margin,
                                     crop_retry=crop_retry, retry_reference_dir=retry_reference_dir)
    return YgoRecognizer(data_dir, backbone, banlist_format, min_score, min_margin)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-index", action="store_true", required=True)
    parser.add_argument("--data-dir", default="data/ygo")
    parser.add_argument("--backbone", choices=BACKBONES, default="dinov2")
    args = parser.parse_args()
    try:
        count = YgoRecognizer(args.data_dir, args.backbone).build_index()
    except (ImportError, OSError, ValueError) as exc:
        parser.exit(1, f"Index build failed: {exc}\n")
    print(f"Indexed {count} cards with {args.backbone}")


if __name__ == "__main__":
    main()
