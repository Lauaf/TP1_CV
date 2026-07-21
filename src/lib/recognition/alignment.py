from __future__ import annotations

import cv2
import numpy as np

from lib.schemas import AlignedFace

from .types import DetectedFace

# Landmarks de referencia tipo ArcFace para una salida de 112x112 (insightface/face_align.py).
_REFERENCE_LANDMARKS_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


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

    def _reference_landmarks(self) -> np.ndarray:
        scale = self.output_size / 112.0
        return _REFERENCE_LANDMARKS_112 * scale

    def _align_by_landmarks(self, image_bgr: np.ndarray, detection: DetectedFace) -> AlignedFace | None:
        # Transformacion de similitud (rotacion + escala + traslacion) a los landmarks de referencia.
        if len(detection.landmarks) != 5:
            return None

        source_points = np.asarray(detection.landmarks, dtype=np.float32)
        reference_points = self._reference_landmarks()

        transform, _ = cv2.estimateAffinePartial2D(source_points, reference_points)
        if transform is None:
            return None

        aligned_image = cv2.warpAffine(
            image_bgr,
            transform,
            (self.output_size, self.output_size),
            borderValue=(0, 0, 0),
        )

        keypoints: dict[str, list[int]] = {}
        for index, (x, y) in enumerate(source_points):
            warped = transform @ np.array([x, y, 1.0], dtype=np.float32)
            keypoints[f"k{index}"] = [int(round(float(warped[0]))), int(round(float(warped[1])))]

        x1, y1, x2, y2 = detection.bbox.as_int_tuple()
        return AlignedFace(bbox=[x1, y1, x2, y2], keypoints=keypoints, image=aligned_image)

    def align(self, image_bgr: np.ndarray, detection: DetectedFace) -> AlignedFace:
        aligned = self._align_by_landmarks(image_bgr, detection)
        if aligned is not None:
            return aligned

        # Sin landmarks confiables (ej. deteccion via Haar): recorte expandido + resize.
        x1, y1, x2, y2 = detection.bbox.as_int_tuple()
        image_height, image_width = image_bgr.shape[:2]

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

        aligned_image = cv2.resize(crop, (self.output_size, self.output_size))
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
            image=aligned_image,
        )
