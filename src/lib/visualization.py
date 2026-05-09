from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from lib.schemas import FaceDetection

_KP_EDGES_5 = ((0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4))
_KP_COLORS_BGR = (
    (40, 40, 220),
    (220, 40, 40),
    (60, 220, 60),
    (220, 220, 60),
    (220, 60, 220),
)


def draw_detections_on_image(
    image_bgr: np.ndarray,
    detections: list[FaceDetection],
    *,
    draw_unknown: bool = True,
) -> np.ndarray:
    vis = image_bgr.copy()
    height, width = vis.shape[:2]
    min_side = max(1, min(width, height))
    stroke_width = max(2, int(round(min_side * 0.004)))
    font_scale = max(0.45, min_side / 1200.0)

    for detection in detections:
        if detection.label == "unknown" and not draw_unknown:
            continue

        x1, y1, x2, y2 = [int(v) for v in detection.bbox]
        known = detection.label != "unknown"
        box_color = (80, 220, 80) if known else (110, 110, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, stroke_width)

        text = f"{detection.label} ({detection.score:.2f})"
        (text_width, text_height), baseline = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            stroke_width,
        )
        tag_y1 = max(0, y1 - text_height - baseline - 12)
        tag_y2 = tag_y1 + text_height + baseline + 10
        tag_x2 = min(width, x1 + text_width + 16)
        cv2.rectangle(vis, (x1, tag_y1), (tag_x2, tag_y2), box_color, -1)
        cv2.putText(
            vis,
            text,
            (x1 + 8, tag_y2 - baseline - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (7, 17, 30),
            stroke_width,
            cv2.LINE_AA,
        )

        points_by_index: dict[int, tuple[int, int]] = {}
        for key, value in detection.keypoints.items():
            if not key.startswith("k") or len(value) < 2:
                continue
            try:
                index = int(key[1:])
            except ValueError:
                continue
            px = max(0, min(int(value[0]), width - 1))
            py = max(0, min(int(value[1]), height - 1))
            points_by_index[index] = (px, py)

        for left, right in _KP_EDGES_5:
            pa = points_by_index.get(left)
            pb = points_by_index.get(right)
            if pa is None or pb is None:
                continue
            cv2.line(vis, pa, pb, (200, 230, 255), 1, cv2.LINE_AA)

        for index, (px, py) in sorted(points_by_index.items()):
            color = _KP_COLORS_BGR[index % len(_KP_COLORS_BGR)]
            cv2.circle(vis, (px, py), max(3, stroke_width + 1), color, -1, cv2.LINE_AA)
            cv2.circle(vis, (px, py), max(4, stroke_width + 2), (255, 255, 255), 1, cv2.LINE_AA)

    return vis


def write_image(path: str | Path, image_bgr: np.ndarray) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), image_bgr)
    return str(target)
