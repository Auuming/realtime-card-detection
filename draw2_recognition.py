"""Guarded DRAW2 classifier with a separately indexed artwork-gradient fallback.

Published models: https://huggingface.co/HichTala/draw2 (AGPL-3.0).
Classifier scores are raw model scores, not calibrated correctness probabilities.
No network access is performed during recognition.
"""
from dataclasses import replace
from pathlib import Path
import json
import threading

import cv2
import numpy as np

from ygo_recognition import YgoRecognizer, YgoRecognitionResult, artwork_gradients, normalized


class Draw2HybridRecognizer:
    backbone = "draw2_hybrid"

    def __init__(self, data_dir="data/ygo", model_dir="data/draw2", banlist_format="tcg",
                 min_score=.35, min_margin=.08, classifier_min_score=.5, classifier_min_margin=.2,
                 crop_retry=False, retry_reference_dir=None):
        self.gradient = YgoRecognizer(data_dir, "gradient_art", banlist_format, min_score, min_margin)
        self.data_dir = self.gradient.data_dir
        self.cards = self.gradient.cards
        self.banlist_format = banlist_format
        self.min_score, self.min_margin = min_score, min_margin
        if not np.isfinite(classifier_min_score) or not 0 <= classifier_min_score <= 1:
            raise ValueError("classifier_min_score must be within 0..1")
        if not np.isfinite(classifier_min_margin) or not 0 <= classifier_min_margin <= 1:
            raise ValueError("classifier_min_margin must be within 0..1")
        self.classifier_min_score = classifier_min_score
        self.classifier_min_margin = classifier_min_margin
        self.crop_retry = bool(crop_retry)
        self.retry_reference_dir = Path(retry_reference_dir) if retry_reference_dir else None
        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / "onnx/vit_yugiscan_int8.onnx"
        self.labels_path = self.model_dir / "onnx/card_labels_yugiscan.json"
        self._session = None
        self._load_lock = threading.Lock()
        self._labels = None

    def is_ready(self):
        return self.gradient.is_ready() and self.model_path.is_file() and self.labels_path.is_file()

    def get_details(self, card_id):
        return self.cards.get(card_id)

    def _classify(self, crop, top_k):
        with self._load_lock:
            self._ensure_session()
        return self._infer(crop, top_k)

    def _inner_classify(self, crop_bgr, fraction, top_k=2):
        h, w = crop_bgr.shape[:2]
        y, x = max(1, round(h * fraction)), max(1, round(w * fraction))
        if h <= 2 * y or w <= 2 * x:
            return []
        return self._classify(crop_bgr[y:h - y, x:w - x], top_k)

    def _neural_strong(self, ranked):
        if not ranked:
            return False
        if ranked[0][1] < self.classifier_min_score:
            return False
        return len(ranked) < 2 or ranked[0][1] - ranked[1][1] >= self.classifier_min_margin

    def _metadata_reference(self, card_id, cache):
        key = ("metadata", card_id)
        if key in cache:
            return cache[key]
        image = None
        details = self.cards.get(card_id)
        if details is not None and details.image_path:
            image = cv2.imread(str(details.image_path))
        cache[key] = image
        return image

    def _retry_reference(self, card_id, cache):
        key = ("retry", card_id)
        if key in cache:
            return cache[key]
        image = None
        if self.retry_reference_dir is not None:
            path = self.retry_reference_dir / f"{card_id}.jpg"
            if path.is_file():
                image = cv2.imread(str(path))
        if image is None:
            image = self._metadata_reference(card_id, cache)
        cache[key] = image
        return image

    def _strong_inner_pair(self, inner_view):
        outer = inner_view(.12)
        if not self._neural_strong(outer) or outer[0][0] not in self.cards:
            return None
        inner = inner_view(.05)
        if not self._neural_strong(inner):
            return None
        if outer[0][0] != inner[0][0]:
            return None
        card_id = outer[0][0]
        score = min(outer[0][1], inner[0][1])
        return card_id, score

    def _evaluate_crop_retry(self, neural, inner_view, ref_cache, geometry):
        if not self.crop_retry:
            return None, None
        pair = self._strong_inner_pair(inner_view)
        if pair is None:
            return None, None
        card_id, score = pair
        reference = self._retry_reference(card_id, ref_cache)
        if reference is not None:
            if geometry(reference) is None:
                return None, card_id
        elif not neural or neural[0][0] != card_id:
            return None, card_id
        details = self.cards[card_id]
        return (YgoRecognitionResult(card_id, details.name, score, details, "draw2_crop_retry"),
                card_id)

    def _annotate_gradient_fallback(self, candidates, neural, inner_agreed_card_id):
        if not candidates:
            return candidates
        head = candidates[0]
        corroborated = (bool(neural) and neural[0][0] == head.card_id)
        if not corroborated and inner_agreed_card_id is not None:
            corroborated = inner_agreed_card_id == head.card_id
        if corroborated:
            return [replace(head, neural_corroborated=True), *candidates[1:]]
        return candidates

    def _ensure_session(self):
        if self._session is None:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(self.model_path), sess_options=options,
                                                providers=["CPUExecutionProvider"])
            labels = json.loads(self.labels_path.read_text("utf-8"))
            shape = session.get_outputs()[0].shape
            if shape[-1] != len(labels):
                raise ValueError("DRAW2 classifier/label vocabulary mismatch")
            self._labels = labels
            self._session = session

    def _infer(self, crop, top_k):
        images = [crop, cv2.rotate(crop, cv2.ROTATE_180)]
        batch = np.stack([cv2.cvtColor(cv2.resize(image, (224, 224)), cv2.COLOR_BGR2RGB)
                          .transpose(2, 0, 1).astype(np.float32) / 127.5 - 1 for image in images])
        name = self._session.get_inputs()[0].name
        logits = self._session.run(None, {name: np.ascontiguousarray(batch)})[0]
        if not np.isfinite(logits).all():
            raise ValueError("Non-finite classifier output")
        probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        scores = probabilities.max(axis=0)
        indices = np.argsort(-scores, kind="stable")[:max(2, top_k)]
        return [(int(self._labels[str(index)].rsplit("-", 1)[1]), float(scores[index])) for index in indices]

    def rank_candidates(self, crop_bgr, top_k=3):
        if not self.is_ready() or crop_bgr.size == 0 or top_k < 1:
            return []
        ref_cache = {}
        neural = self._classify(crop_bgr, max(2, top_k))
        # A small fixed crop-layout search tolerates different print layouts and
        # tight oriented boxes. Matrix lookup is batched; no reference rebuilding.
        vectors = [normalized(artwork_gradients(image, (top, bottom, side, 1-side)))
                   for image in [crop_bgr, cv2.rotate(crop_bgr, cv2.ROTATE_180)]
                   for top in [.12, .16, .20] for bottom in [.69, .73, .77]
                   for side in [.06, .09, .12]]
        gradient = self.gradient.rank_vectors(vectors, max(2, top_k))
        if self._neural_strong(neural):
            # Never silently substitute the nearest supported card for a strong
            # prediction outside this metadata catalog.
            if neural[0][0] not in self.cards:
                return []
            edge_hit = self.gradient.accept_candidates(gradient)
            if edge_hit is not None and edge_hit.score >= .60 and edge_hit.card_id != neural[0][0]:
                return []
            return [YgoRecognitionResult(card_id, self.cards[card_id].name, score,
                                         self.cards[card_id], "draw2_classifier")
                    for card_id, score in neural if card_id in self.cards][:top_k]
        views = {}
        geometry_scores = {}

        def inner_view(fraction):
            if fraction not in views:
                views[fraction] = self._inner_classify(crop_bgr, fraction)
            return views[fraction]

        def geometry(reference):
            if reference is None:
                return None
            key = id(reference)
            if key not in geometry_scores:
                geometry_scores[key] = verify_artwork_geometry(crop_bgr, reference)
            return geometry_scores[key]

        # Sleeve/padding can obscure the classifier even when artwork search
        # has the right hypothesis. Require agreement in two bounded inner views
        # plus the separately indexed artwork descriptor; keep strong neural
        # acceptance thresholds unchanged.
        if gradient and gradient[0].score >= .35:
            tight = inner_view(.12)
            if (len(tight) >= 2 and tight[0][0] == gradient[0].card_id
                    and tight[0][1] >= .15 and tight[0][1] - tight[1][1] >= .10):
                inner = inner_view(.08)
                if (len(inner) >= 2 and inner[0][0] == tight[0][0]
                        and inner[0][1] >= .03 and inner[0][1] - inner[1][1] >= .02):
                    hit = gradient[0]
                    return [YgoRecognitionResult(hit.card_id, hit.name, hit.score, hit.details,
                                                 "draw2_consensus")]
        # A low-score neural candidate may still have convincing local feature
        # geometry against a cached reference. No image is fetched at runtime.
        if len(neural) >= 2 and neural[0][1] >= .01 and neural[0][1] - neural[1][1] >= .005:
            details = self.cards.get(neural[0][0])
            if details is not None:
                reference = self._metadata_reference(neural[0][0], ref_cache)
                evidence = geometry(reference)
                if evidence is not None:
                    return [YgoRecognitionResult(details.card_id, details.name, evidence,
                                                 details, "draw2_geometry")]
        if gradient and self.gradient.accept_candidates(gradient) is not None:
            return gradient[:top_k]
        retry, inner_agreed = self._evaluate_crop_retry(neural, inner_view, ref_cache, geometry)
        if retry is not None:
            return [retry]
        return self._annotate_gradient_fallback(gradient[:top_k], neural, inner_agreed)

    def accept_candidates(self, candidates):
        if not candidates:
            return None
        if candidates[0].source == "draw2_classifier":
            if candidates[0].score < self.classifier_min_score:
                return None
            if len(candidates) > 1 and candidates[0].score - candidates[1].score < self.classifier_min_margin:
                return None
            return candidates[0]
        if candidates[0].source == "draw2_consensus":
            return candidates[0] if candidates[0].score >= .35 else None
        if candidates[0].source == "draw2_geometry":
            return candidates[0] if candidates[0].score >= .65 else None
        if candidates[0].source == "draw2_crop_retry":
            if candidates[0].score < self.classifier_min_score:
                return None
            return candidates[0]
        return self.gradient.accept_candidates(candidates)

    def recognize(self, crop_bgr, top_k=1):
        if top_k < 1:
            return None
        return self.accept_candidates(self.rank_candidates(crop_bgr, max(2, top_k)))

    def diagnose_frame_color(self, crop_bgr, candidates):
        """Compare frame color with ranked candidates for offline inspection."""
        from card_frame_color import expected_frame_family, observe_frame_color

        observed = observe_frame_color(crop_bgr)
        comparisons = []
        for candidate in candidates:
            card_type = candidate.details.card_type
            expected = expected_frame_family(card_type)
            comparison = "abstain"
            if observed.family is not None and expected is not None:
                comparison = "match" if observed.family == expected else "conflict"
            comparisons.append({"card_id": candidate.card_id, "expected_type": card_type,
                                "expected_family": expected, "comparison": comparison})
        return {"observed_family": observed.family, "confidence": observed.confidence,
                "reason": observed.reason, "candidates": comparisons}


def verify_artwork_geometry(crop, reference):
    """Verify a neural hypothesis with distributed, projectively consistent ORB matches.

    Restrict reference features to artwork so shared card text/borders cannot
    establish an identity. Return inlier fraction, not a correctness probability.
    """
    reference = cv2.resize(reference, (252, 352))
    orb = cv2.ORB_create(nfeatures=1800)
    mask = np.zeros((352, 252), np.uint8)
    mask[42:273, 15:237] = 255
    rk, rd = orb.detectAndCompute(reference, mask)
    if rd is None:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    for image in [crop, cv2.rotate(crop, cv2.ROTATE_180)]:
        image = cv2.resize(image, (252, 352))
        qk, qd = orb.detectAndCompute(image, None)
        if qd is None or len(qd) < 2:
            continue
        pairs = matcher.knnMatch(rd, qd, k=2)
        good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .75 * pair[1].distance]
        if len(good) < 12:
            continue
        source = np.float32([rk[m.queryIdx].pt for m in good])
        target = np.float32([qk[m.trainIdx].pt for m in good])
        transform, inliers = cv2.findHomography(source, target, cv2.RANSAC, 4)
        if transform is None or inliers is None or not np.isfinite(transform).all():
            continue
        keep = inliers.ravel().astype(bool)
        count, fraction = int(keep.sum()), float(keep.mean())
        if count < 12 or fraction < .65:
            continue
        # Avoid accepting a small repeated motif or the common frame alone.
        if cv2.contourArea(cv2.convexHull(source[keep])) < 7000:
            continue
        if cv2.contourArea(cv2.convexHull(target[keep])) < 4500:
            continue
        corners = cv2.perspectiveTransform(np.float32([[[0,0],[251,0],[251,351],[0,351]]]), transform)[0]
        if not np.isfinite(corners).all() or not cv2.isContourConvex(corners):
            continue
        if not 25000 <= cv2.contourArea(corners) <= 110000:
            continue
        if np.any(corners < -70) or np.any(corners > np.float32([321, 422])):
            continue
        return fraction
    return None
