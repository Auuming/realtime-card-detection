"""CPU baseline: quadrilaterals -> perspective warp -> visual shortlist -> ORB geometry."""
import json
from pathlib import Path
import cv2
import numpy as np
from catalog import ROOT, DATA

# Avoid oversubscribing a desktop CPU for many small matching operations.
cv2.setNumThreads(2)

SIZE = (252, 352)


def propose_cards(frame, min_area=2200, max_area_fraction=.15, limit=128):
    """High-recall geometric proposals; these are NOT verified card detections.

    Keep nested shapes until recognition, since a playmat rectangle must not
    suppress a smaller physical card. Separate from the default YOLO path.
    """
    if not 0 < max_area_fraction <= 1 or limit < 1:
        raise ValueError("Invalid proposal area fraction or limit")
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    candidates = []
    total = frame.shape[0] * frame.shape[1]
    for low, high in [(20, 60), (50, 150)]:
        edges = cv2.Canny(gray, low, high)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            rectangle = cv2.minAreaRect(contour)
            short, long = sorted(rectangle[1])
            box_area = short * long
            if not min_area <= box_area <= total * max_area_fraction:
                continue
            if long < 60 or not .4 <= short / max(long, 1) <= .95:
                continue
            if area / box_area < .7:
                continue
            poly = cv2.approxPolyDP(contour, .025 * cv2.arcLength(contour, True), True)
            points = order(poly) if len(poly) == 4 and cv2.isContourConvex(poly) else order(cv2.boxPoints(rectangle))
            candidates.append((box_area, points))
    kept = []
    for _, points in sorted(candidates, key=lambda row: -row[0]):
        duplicate = False
        for other in kept:
            intersection, _ = cv2.intersectConvexConvex(points.astype(np.float32), other.astype(np.float32))
            union = cv2.contourArea(points) + cv2.contourArea(other) - intersection
            if intersection / max(union, 1) > .9:
                duplicate = True
                break
        if not duplicate:
            kept.append(points)
            if len(kept) == limit:
                break
    return kept

def detect_cards(frame, model=None, confidence=.35, max_area_fraction=None, image_size=None):
    """Shared GUI/headless detector, including YOLO corner refinement."""
    if max_area_fraction is not None and not 0 < max_area_fraction <= 1:
        raise ValueError("max_area_fraction must be between 0 and 1")
    def bounded(regions):
        if max_area_fraction is None:
            return regions
        maximum = frame.shape[0] * frame.shape[1] * max_area_fraction
        return [p for p in regions if cv2.contourArea(p.astype(np.float32)) <= maximum]
    if model is None:
        return bounded(detect(frame))
    options = {"imgsz": image_size} if image_size is not None else {}
    prediction = model.predict(frame, verbose=False, conf=confidence, **options)[0]
    if prediction.obb is not None:
        # Oriented models already supply a rotated card quadrilateral. Preserve
        # it instead of converting to an axis-aligned box and guessing corners.
        return bounded([order(points) for points in prediction.obb.xyxyxyxy.cpu().numpy()
                        if np.isfinite(points).all() and cv2.contourArea(points) > 1])
    points = []
    for x1, y1, x2, y2 in prediction.boxes.xyxy.cpu().numpy():
        pts = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        left, top = np.maximum(pts[0].astype(int) - 8, 0)
        right, bottom = np.minimum(pts[2].astype(int) + 8, [frame.shape[1], frame.shape[0]])
        if right <= left or bottom <= top:
            continue
        local = detect(frame[top:bottom, left:right], min_area=600)
        points.append(local[0] + [left, top] if local else pts)
    return bounded(points)

def order(points):
    pts = np.asarray(points, np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1]-center[1], pts[:, 0]-center[0]))]
    pts = np.roll(pts, -np.argmin(pts.sum(axis=1)), axis=0)
    # Canonical portrait even for tapped/landscape cards.
    if np.linalg.norm(pts[1]-pts[0]) > np.linalg.norm(pts[2]-pts[1]):
        pts = np.roll(pts, -1, axis=0)
    return pts

def warp(frame, points):
    dest = np.float32([[0, 0], [251, 0], [251, 351], [0, 351]])
    return cv2.warpPerspective(frame, cv2.getPerspectiveTransform(order(points), dest), SIZE)

def detect(frame, min_area=2200):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    total = frame.shape[0]*frame.shape[1]
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > total * .85:
            continue
        poly = cv2.approxPolyDP(c, .025*cv2.arcLength(c, True), True)
        if len(poly) != 4 or not cv2.isContourConvex(poly):
            continue
        pts = order(poly)
        width = (np.linalg.norm(pts[1]-pts[0])+np.linalg.norm(pts[2]-pts[3]))/2
        height = (np.linalg.norm(pts[2]-pts[1])+np.linalg.norm(pts[3]-pts[0]))/2
        if not .48 < width/max(height, 1) < .9:
            continue
        candidates.append((area, pts))
    result = []
    for _, pts in sorted(candidates, key=lambda v: -v[0]):
        if any(cv2.pointPolygonTest(q, tuple(map(float, pts.mean(axis=0))), False) >= 0 for q in result):
            continue
        result.append(pts)
    return result[:16]

def signature(image):
    small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32)
    vec = cv2.dct(small)[:12, :12].flatten()[1:]
    vec -= vec.mean()
    return vec / (np.linalg.norm(vec)+1e-8)

class Recognizer:
    def __init__(self):
        path = DATA / 'cards.json'
        self.cards = json.loads(path.read_text('utf-8')) if path.exists() else {}
        self.orb = cv2.ORB_create(nfeatures=1000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.refs = {}
        self.keys, vectors = [], []
        for key, card in self.cards.items():
            image = cv2.imread(str(ROOT / card['image']))
            if image is None:
                continue
            image = cv2.resize(image, SIZE)
            self.keys.append(key)
            vectors.append(signature(image))
        self.vectors = np.array(vectors, np.float32)
        # Small galleries can be warmed once rather than pausing the first frame.
        if len(self.keys) <= 200:
            for key in self.keys:
                self.reference(key)

    def reference(self, key):
        if key not in self.refs:
            image = cv2.resize(cv2.imread(str(ROOT / self.cards[key]['image'])), SIZE)
            self.refs[key] = self.orb.detectAndCompute(image, None)
        return self.refs[key]

    def identify(self, crop):
        if not self.keys:
            return None, 0, 0
        scores = {}
        for rotated in [crop, cv2.rotate(crop, cv2.ROTATE_180)]:
            kp, desc = self.orb.detectAndCompute(rotated, None)
            if desc is None or len(desc) < 8:
                continue
            similarity = self.vectors @ signature(rotated)
            shortlist = np.argsort(similarity)[-min(12, len(self.keys)):]
            for idx in shortlist:
                key = self.keys[idx]
                rk, rd = self.reference(key)
                if rd is None or len(rd) < 2:
                    continue
                pairs = self.matcher.knnMatch(desc, rd, k=2)
                good = [m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance < .72*n.distance]
                if len(good) < 8:
                    continue
                src = np.float32([kp[m.queryIdx].pt for m in good])
                dst = np.float32([rk[m.trainIdx].pt for m in good])
                _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4)
                inliers = int(mask.sum()) if mask is not None else 0
                scores[key] = max(scores.get(key, 0), inliers)
        ranked = sorted(scores.items(), key=lambda v: -v[1])
        if not ranked:
            return None, 0, 0
        key, best = ranked[0]
        second = ranked[1][1] if len(ranked)>1 else 0
        accepted = best >= 14 and best-second >= 4
        return key if accepted else None, best, best-second
