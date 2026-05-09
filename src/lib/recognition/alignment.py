from __future__ import annotations

import cv2
import numpy as np

from lib.schemas import AlignedFace

from .types import DetectedFace


def _expand_bbox(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    width: int,
    height: int,
    padding_ratio: float = 0.1,
) -> tuple[int, int, int, int]:
    box_width = max(1, x2 - x1)
    box_height = max(1, y2 - y1)
    pad_x = int(box_width * padding_ratio)
    pad_y = int(box_height * padding_ratio)

    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


class FaceAligner:
    def __init__(self, output_size: int = 224) -> None:
        self.output_size = output_size

    def align(self, image_bgr: np.ndarray, detection: DetectedFace) -> AlignedFace:
        x1, y1, x2, y2 = detection.bbox.as_int_tuple()
        image_height, image_width = image_bgr.shape[:2]

        if detection.landmarks:
            try:
                from insightface.utils import face_align

                landmarks = np.asarray(detection.landmarks, dtype=np.float32)
                aligned = face_align.norm_crop(
                    image_bgr,
                    landmark=landmarks,
                    image_size=self.output_size,
                )
                return AlignedFace(
                    bbox=[x1, y1, x2, y2],
                    keypoints={},
                    image=aligned,
                )
            except Exception:
                pass

        crop_x1, crop_y1, crop_x2, crop_y2 = _expand_bbox(
            x1,
            y1,
            x2,
            y2,
            image_width,
            image_height,
        )
        crop = image_bgr[crop_y1:crop_y2, crop_x1:crop_x2]
        if crop.size == 0:
            crop = image_bgr[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]

        aligned = cv2.resize(crop, (self.output_size, self.output_size))
        keypoints = {}
        if detection.landmarks:
            keypoints = {
                f"k{index}": [
                    int(round(point[0] - crop_x1)),
                    int(round(point[1] - crop_y1)),
                ]
                for index, point in enumerate(detection.landmarks)
            }

        return AlignedFace(
            bbox=[crop_x1, crop_y1, crop_x2, crop_y2],
            keypoints=keypoints,
            image=aligned,
        )
