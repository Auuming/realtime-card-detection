"""Conservative association of asynchronous IDs with current card regions."""
import cv2
import numpy as np
from vision import warp, signature


def validate_field_region(region):
    if region is None:
        return None
    x1, y1, x2, y2 = region
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError('field-region must be normalized X1 Y1 X2 Y2 within 0..1')
    return tuple(region)


def remap_results(old_frame, old_boxes, results, new_frame, new_boxes):
    """Require spatial overlap AND matching appearance; never associate by index."""
    mapped = [None] * len(new_boxes)
    if old_frame is None or new_frame is None or old_frame.shape != new_frame.shape:
        return mapped
    candidates = []
    for i, (old, result) in enumerate(zip(old_boxes, results)):
        if result is None:
            continue
        old = np.asarray(old, np.float32)
        for j, new in enumerate(new_boxes):
            new = np.asarray(new, np.float32)
            intersection, _ = cv2.intersectConvexConvex(old, new)
            overlap = intersection / max(cv2.contourArea(old) + cv2.contourArea(new) - intersection, 1)
            if overlap >= .45:
                before, after = warp(old_frame, old), warp(new_frame, new)
                feature = signature(before)
                similarity = max(float(feature @ signature(after)),
                                 float(feature @ signature(cv2.rotate(after, cv2.ROTATE_180))))
                if similarity >= .8:
                    candidates.append((overlap, similarity, i, j, result))
    used = set()
    for _, _, i, j, result in sorted(candidates, key=lambda x: x[:2], reverse=True):
        if i not in used and mapped[j] is None:
            mapped[j] = result
            used.add(i)
    return mapped
