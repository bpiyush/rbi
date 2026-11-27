"""Fixed, detector-guided spacetime crops. Adapted from JohanssonBench (MIT)."""

import math


def points_to_bbox(points, padding_ratio=0.08):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    pad_x = (x2 - x1) * padding_ratio
    pad_y = (y2 - y1) * padding_ratio
    return [x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y]


def clamp_bbox(bbox, width, height):
    x1, y1, x2, y2 = bbox
    x1 = max(0.0, min(x1, width - 1))
    y1 = max(0.0, min(y1, height - 1))
    x2 = max(x1 + 1.0, min(x2, width))
    y2 = max(y1 + 1.0, min(y2, height))
    return [x1, y1, x2, y2]


def bbox_area(bbox):
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def expand_bbox_for_occupancy(bbox, target_occupancy=0.65):
    """Expand a bbox around its center so its area equals bbox_area / occupancy."""
    x1, y1, x2, y2 = bbox
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    scale = math.sqrt(1.0 / target_occupancy)
    half_w = 0.5 * (x2 - x1) * scale
    half_h = 0.5 * (y2 - y1) * scale
    return [cx - half_w, cy - half_h, cx + half_w, cy + half_h]


def union_bbox(bboxes):
    return [
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    ]


def compute_global_spacetime_crop(frame_bboxes, width, height, target_occupancy=0.65):
    """
    Maximal fixed spacetime crop:
    1. Take the union of all per-frame person boxes (person always visible).
    2. Expand minimally so the union occupies ~target_occupancy of the crop.
    3. Clamp to the frame; same crop for every frame.
    """
    tight_union = union_bbox(frame_bboxes)
    crop = expand_bbox_for_occupancy(tight_union, target_occupancy)
    crop = clamp_bbox(crop, width, height)
    return tight_union, crop


def crop_frame(frame, bbox):
    x1, y1, x2, y2 = [round(v) for v in bbox]
    return frame[y1:y2, x1:x2]
