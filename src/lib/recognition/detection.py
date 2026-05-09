from __future__ import annotations

from pathlib import Path

import numpy as np

from .types import BoundingBox, DetectedFace


class OpenCVHaarDetector:
    def __init__(self, scale_factor: float = 1.1, min_neighbors: int = 5) -> None:
        import cv2

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cv2 = cv2
        self.classifier = cv2.CascadeClassifier(cascade_path)
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        gray = self.cv2.cvtColor(image_bgr, self.cv2.COLOR_BGR2GRAY)
        faces = self.classifier.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
        )

        return [
            DetectedFace(
                bbox=BoundingBox(float(x), float(y), float(x + w), float(y + h)),
                confidence=1.0,
                landmarks=[],
            )
            for x, y, w, h in faces
        ]


class OpenCVYuNetDetector:
    def __init__(
        self,
        model_path: str | Path,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        top_k: int = 20,
    ) -> None:
        import cv2

        resolved_model = Path(model_path)
        if not resolved_model.exists():
            raise FileNotFoundError(f"No se encontro el modelo YuNet: {resolved_model}")

        self.detector = cv2.FaceDetectorYN_create(
            str(resolved_model),
            "",
            (320, 320),
            score_threshold,
            nms_threshold,
            top_k,
        )

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        height, width = image_bgr.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(image_bgr)
        if faces is None:
            return []

        detections: list[DetectedFace] = []
        for face in faces:
            x, y, w, h = [float(value) for value in face[:4]]
            raw_landmarks = face[4:14]
            landmarks = [
                (float(raw_landmarks[index]), float(raw_landmarks[index + 1]))
                for index in range(0, len(raw_landmarks), 2)
            ]
            detections.append(
                DetectedFace(
                    bbox=BoundingBox(x, y, x + w, y + h),
                    confidence=float(face[-1]),
                    landmarks=landmarks,
                )
            )
        return detections


class FallbackDetector:
    def __init__(self, primary, fallback) -> None:
        self.primary = primary
        self.fallback = fallback

    @staticmethod
    def _iou(left: DetectedFace, right: DetectedFace) -> float:
        x1 = max(left.bbox.x1, right.bbox.x1)
        y1 = max(left.bbox.y1, right.bbox.y1)
        x2 = min(left.bbox.x2, right.bbox.x2)
        y2 = min(left.bbox.y2, right.bbox.y2)
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if intersection <= 0:
            return 0.0

        left_area = left.bbox.width * left.bbox.height
        right_area = right.bbox.width * right.bbox.height
        union = left_area + right_area - intersection
        return intersection / union if union > 0 else 0.0

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        primary_detections = self.primary.detect(image_bgr)
        fallback_detections = self.fallback.detect(image_bgr)

        if not primary_detections:
            return fallback_detections
        if not fallback_detections:
            return primary_detections

        merged = list(primary_detections)
        for candidate in fallback_detections:
            if any(self._iou(candidate, detected) >= 0.35 for detected in merged):
                continue
            merged.append(candidate)
        return merged
