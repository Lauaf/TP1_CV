from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageOps

from lib.recognition import (
    FaceAligner,
    FallbackDetector,
    OpenCVHaarDetector,
    OpenCVYuNetDetector,
    blur_score,
    build_embedder,
)
from lib.recognition.types import DetectedFace
from lib.schemas import AlignedFace, EmbeddingRecord, FaceDetection, PredictResult
from lib.services.task_manager import TaskResult
from lib.storage.base import EmbeddingStoreProtocol
from lib.visualization import draw_detections_on_image, write_image

logger = logging.getLogger(__name__)


class FaceService:
    def __init__(
        self,
        store: EmbeddingStoreProtocol,
        similarity_metric: str,
        similarity_threshold: float,
        face_size: int,
        model_path: Path | None,
        output_path: Path = Path("output"),
        detector_backend: str = "opencv_yunet",
        embedding_backend: str = "facenet_pytorch",
        embedding_model_name: str = "vit_base_patch16_224",
        embedding_pretrained: bool = False,
        yunet_model_path: Path | None = None,
        yunet_score_threshold: float = 0.6,
        yunet_nms_threshold: float = 0.3,
        yunet_top_k: int = 20,
        min_face_area_ratio: float = 0.01,
        identity_match_top_n: int = 2,
        identity_min_margin: float = 0.08,
        identity_candidate_pool_size: int = 24,
        blur_threshold: float = 60.0,
    ) -> None:
        self.store = store
        self.similarity_metric = similarity_metric
        self.similarity_threshold = similarity_threshold
        self.face_size = face_size
        self.output_path = output_path
        self.min_face_area_ratio = min_face_area_ratio
        self.blur_threshold = blur_threshold
        self.identity_match_top_n = max(1, identity_match_top_n)
        self.identity_min_margin = identity_min_margin
        self.identity_candidate_pool_size = max(1, identity_candidate_pool_size)

        self.detector = self._build_detector(
            detector_backend=detector_backend,
            yunet_model_path=yunet_model_path,
            yunet_score_threshold=yunet_score_threshold,
            yunet_nms_threshold=yunet_nms_threshold,
            yunet_top_k=yunet_top_k,
        )
        self.aligner = FaceAligner(output_size=face_size)
        self.embedder = build_embedder(
            backend=embedding_backend,
            model_name=embedding_model_name,
            checkpoint_path=model_path,
            image_size=face_size,
            pretrained=embedding_pretrained,
        )

        self.output_path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _build_detector(
        detector_backend: str,
        yunet_model_path: Path | None,
        yunet_score_threshold: float,
        yunet_nms_threshold: float,
        yunet_top_k: int,
    ):
        if detector_backend == "opencv_haar":
            return OpenCVHaarDetector()

        if detector_backend == "opencv_yunet":
            try:
                return FallbackDetector(
                    OpenCVYuNetDetector(
                        model_path=yunet_model_path or Path("models/face_detection_yunet_2023mar.onnx"),
                        score_threshold=yunet_score_threshold,
                        nms_threshold=yunet_nms_threshold,
                        top_k=yunet_top_k,
                    ),
                    OpenCVHaarDetector(),
                )
            except Exception as exc:
                logger.warning("YuNet no disponible, uso Haar fallback: %s", exc)
                return OpenCVHaarDetector()

        return OpenCVHaarDetector()

    @staticmethod
    def _load_image(source_path: str) -> np.ndarray:
        try:
            image = ImageOps.exif_transpose(Image.open(source_path)).convert("RGB")
        except Exception as exc:
            raise ValueError(f"Could not read image: {source_path}") from exc
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

    @staticmethod
    def _kps_to_keypoints_dict(keypoints: dict | None) -> dict[str, list[int]]:
        if not keypoints:
            return {}
        normalized: dict[str, list[int]] = {}
        for key, value in keypoints.items():
            if not isinstance(value, (list, tuple)) or len(value) < 2:
                continue
            normalized[str(key)] = [int(round(float(value[0]))), int(round(float(value[1])))]
        return normalized

    @staticmethod
    def _landmarks_to_keypoints_dict(landmarks: list[tuple[float, float]] | None) -> dict[str, list[int]]:
        if not landmarks:
            return {}
        return {
            f"k{index}": [int(round(float(point[0]))), int(round(float(point[1])))]
            for index, point in enumerate(landmarks)
        }

    @classmethod
    def _export_keypoints(cls, detection: DetectedFace, aligned: AlignedFace) -> dict[str, list[int]]:
        keypoints = cls._landmarks_to_keypoints_dict(detection.landmarks)
        if keypoints:
            return keypoints

        aligned_keypoints = cls._kps_to_keypoints_dict(aligned.keypoints)
        if not aligned_keypoints:
            return {}

        if not isinstance(aligned.bbox, (list, tuple)) or len(aligned.bbox) < 2:
            return aligned_keypoints

        offset_x = int(aligned.bbox[0])
        offset_y = int(aligned.bbox[1])
        return {
            key: [value[0] + offset_x, value[1] + offset_y]
            for key, value in aligned_keypoints.items()
        }

    @staticmethod
    def _intersection_area(left: DetectedFace, right: DetectedFace) -> float:
        x1 = max(left.bbox.x1, right.bbox.x1)
        y1 = max(left.bbox.y1, right.bbox.y1)
        x2 = min(left.bbox.x2, right.bbox.x2)
        y2 = min(left.bbox.y2, right.bbox.y2)
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @classmethod
    def _intersection_over_union(cls, left: DetectedFace, right: DetectedFace) -> float:
        intersection = cls._intersection_area(left, right)
        if intersection <= 0:
            return 0.0
        left_area = left.bbox.width * left.bbox.height
        right_area = right.bbox.width * right.bbox.height
        union = left_area + right_area - intersection
        return intersection / union if union > 0 else 0.0

    @classmethod
    def _overlap_ratio(cls, left: DetectedFace, right: DetectedFace) -> float:
        intersection = cls._intersection_area(left, right)
        if intersection <= 0:
            return 0.0
        smaller_area = min(
            left.bbox.width * left.bbox.height,
            right.bbox.width * right.bbox.height,
        )
        return intersection / smaller_area if smaller_area > 0 else 0.0

    def _rank_and_filter_detections(
        self,
        detections: list[DetectedFace],
        image_bgr: np.ndarray,
        *,
        min_face_area_ratio: float | None = None,
        max_faces: int | None = None,
        primary_face_only: bool = False,
        prefer_landmarked_faces: bool = True,
    ) -> list[DetectedFace]:
        image_height, image_width = image_bgr.shape[:2]
        image_area = max(1.0, float(image_width * image_height))
        min_area = image_area * (
            self.min_face_area_ratio if min_face_area_ratio is None else min_face_area_ratio
        )

        filtered = [
            detection
            for detection in detections
            if (detection.bbox.width * detection.bbox.height) >= min_area
        ]
        ranked = filtered if filtered else detections
        if prefer_landmarked_faces:
            landmarked = [detection for detection in ranked if detection.landmarks]
            if landmarked:
                ranked = landmarked
        ranked.sort(
            key=lambda detection: (
                1 if detection.landmarks else 0,
                detection.confidence,
                detection.bbox.width * detection.bbox.height,
            ),
            reverse=True,
        )

        selected: list[DetectedFace] = []
        for candidate in ranked:
            if any(
                self._intersection_over_union(candidate, existing) >= 0.3
                or self._overlap_ratio(candidate, existing) >= 0.65
                for existing in selected
            ):
                continue
            selected.append(candidate)

        if primary_face_only:
            return selected[:1]
        if max_faces is not None:
            return selected[: max(1, max_faces)]
        return selected

    def detect_faces(
        self,
        image_bgr: np.ndarray,
        *,
        min_face_area_ratio: float | None = None,
        max_faces: int | None = None,
        primary_face_only: bool = False,
        prefer_landmarked_faces: bool = True,
    ) -> list[DetectedFace]:
        return self._rank_and_filter_detections(
            self.detector.detect(image_bgr),
            image_bgr,
            min_face_area_ratio=min_face_area_ratio,
            max_faces=max_faces,
            primary_face_only=primary_face_only,
            prefer_landmarked_faces=prefer_landmarked_faces,
        )

    def align_face(self, image_bgr: np.ndarray, detection: DetectedFace) -> AlignedFace:
        return self.aligner.align(image_bgr, detection)

    def extract_embedding_from_face(self, face: AlignedFace) -> list[float]:
        return self.embedder.extract(face.image)

    def _cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)

    def _l2_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        dist = float(np.linalg.norm(a - b))
        return 1.0 / (1.0 + dist)

    def similarity(self, query: list[float], ref: list[float]) -> float:
        a = np.asarray(query, dtype=np.float32)
        b = np.asarray(ref, dtype=np.float32)
        if self.similarity_metric.lower() == "l2":
            return self._l2_similarity(a, b)
        return self._cosine(a, b)

    def identify(
        self,
        query_embedding: list[float],
        *,
        similarity_threshold: float | None = None,
    ) -> tuple[str, float]:
        records = self.store.all()
        if not records:
            return "unknown", 0.0

        grouped_scores: dict[str, list[float]] = defaultdict(list)
        for record in records:
            grouped_scores[record.etiqueta].append(self.similarity(query_embedding, record.embedding))

        ranked_labels: list[tuple[float, float, str]] = []
        for label, scores in grouped_scores.items():
            top_scores = sorted(scores, reverse=True)[: self.identity_match_top_n]
            average_score = sum(top_scores) / len(top_scores)
            best_score = max(top_scores)
            ranked_labels.append((average_score, best_score, label))

        ranked_labels.sort(reverse=True)
        if not ranked_labels:
            return "unknown", 0.0

        best_average, _, best_label = ranked_labels[0]
        second_average = ranked_labels[1][0] if len(ranked_labels) > 1 else 0.0
        threshold = self.similarity_threshold if similarity_threshold is None else similarity_threshold

        if best_average < threshold:
            return "unknown", max(best_average, 0.0)
        if (best_average - second_average) < self.identity_min_margin:
            return "unknown", max(best_average, 0.0)
        return best_label, best_average

    def register_identity(
        self,
        identity: str,
        image_path: str,
        metadata: dict[str, object],
    ) -> EmbeddingRecord:
        image = self._load_image(image_path)
        faces = self.detect_faces(image)
        if not faces:
            raise ValueError("No face detected for identity registration.")

        face = faces[0]
        aligned = self.align_face(image, face)

        quality = blur_score(aligned.image)
        if quality < self.blur_threshold:
            raise ValueError(
                f"Imagen demasiado borrosa para registrar (blur_score={quality:.1f}, "
                f"minimo={self.blur_threshold})."
            )

        embedding = self.extract_embedding_from_face(aligned)

        img_id = str(uuid4())
        img_output_path = self.output_path / f"img_{img_id}.jpg"
        cv2.imwrite(str(img_output_path), aligned.image)

        record = EmbeddingRecord(
            id_imagen=str(uuid4()),
            embedding=embedding,
            path=str(img_output_path),
            etiqueta=identity,
            metadata={
                **metadata,
                "bbox": face.bbox.as_int_tuple(),
                "confidence": round(float(face.confidence), 4),
                "keypoints": self._export_keypoints(face, aligned),
            },
        )
        self.store.append(record)
        logger.info("Identity registered: %s with image: %s", identity, image_path)
        return record

    def register_identity_batch(
        self,
        identity: str,
        image_paths: list[str],
        metadata: dict[str, object],
        output_path: Path,
    ) -> str:
        registered: list[EmbeddingRecord] = []
        failed: list[dict[str, str]] = []

        for image_path in image_paths:
            try:
                registered.append(self.register_identity(identity, image_path, metadata))
            except Exception as exc:
                failed.append({"image_path": image_path, "error": str(exc)})

        if not registered:
            summary = "; ".join(
                f"{Path(item['image_path']).name}: {item['error']}" for item in failed[:3]
            )
            raise ValueError(summary or "No se pudo registrar ninguna imagen.")

        output_path.mkdir(parents=True, exist_ok=True)
        result_file = output_path / f"insert-batch-{uuid4()}.json"
        payload = {
            "identity": identity,
            "registered_count": len(registered),
            "failed_count": len(failed),
            "registered_faces": [
                {
                    "id_imagen": record.id_imagen,
                    "path": record.path,
                    "etiqueta": record.etiqueta,
                    "metadata": record.metadata,
                }
                for record in registered
            ],
            "failed_images": failed,
        }
        result_file.write_text(
            json.dumps(payload, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
        return str(result_file)

    @staticmethod
    def _suppress_duplicate_labels(detections: list[FaceDetection]) -> list[FaceDetection]:
        best_index_by_label: dict[str, int] = {}
        for index, detection in enumerate(detections):
            label = detection.label
            if label == "unknown":
                continue
            previous_index = best_index_by_label.get(label)
            if previous_index is None or detections[previous_index].score < detection.score:
                best_index_by_label[label] = index

        normalized: list[FaceDetection] = []
        for index, detection in enumerate(detections):
            label = detection.label
            if label != "unknown" and best_index_by_label.get(label) != index:
                normalized.append(
                    FaceDetection(
                        bbox=detection.bbox,
                        keypoints=detection.keypoints,
                        label="unknown",
                        score=detection.score,
                    )
                )
            else:
                normalized.append(detection)
        return normalized

    def _predict_detections(
        self,
        image_bgr: np.ndarray,
        *,
        similarity_threshold: float | None = None,
        min_face_area_ratio: float | None = None,
        max_faces: int | None = None,
        primary_face_only: bool = False,
        prefer_landmarked_faces: bool = True,
    ) -> list[FaceDetection]:
        faces = self.detect_faces(
            image_bgr,
            min_face_area_ratio=min_face_area_ratio,
            max_faces=max_faces,
            primary_face_only=primary_face_only,
            prefer_landmarked_faces=prefer_landmarked_faces,
        )
        detections: list[FaceDetection] = []

        for face in faces:
            aligned = self.align_face(image_bgr, face)
            embedding = self.extract_embedding_from_face(aligned)
            label, score = self.identify(
                embedding,
                similarity_threshold=similarity_threshold,
            )
            detections.append(
                FaceDetection(
                    bbox=list(face.bbox.as_int_tuple()),
                    keypoints=self._export_keypoints(face, aligned),
                    label=label,
                    score=round(float(score), 4),
                )
            )

        return self._suppress_duplicate_labels(detections)

    def _write_predict_json(
        self,
        *,
        source_path: str,
        detections: list[FaceDetection],
        output_path: Path,
        source_type: str,
        extra: dict[str, object] | None = None,
    ) -> str:
        detected_people = sorted({item.label for item in detections if item.label != "unknown"})
        payload = PredictResult(
            source_path=source_path,
            detections=detections,
            detected_people=detected_people,
        ).model_dump()
        payload["source_type"] = source_type
        if extra:
            payload.update(extra)

        output_path.mkdir(parents=True, exist_ok=True)
        result_file = output_path / f"result-{uuid4()}.json"
        result_file.write_text(
            json.dumps(payload, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
        return str(result_file)

    def _process_video(
        self,
        source_path: str,
        output_path: Path,
        *,
        similarity_threshold: float | None = None,
        min_face_area_ratio: float | None = None,
        max_faces: int | None = None,
        primary_face_only: bool = False,
        prefer_landmarked_faces: bool = True,
    ) -> TaskResult:
        capture = cv2.VideoCapture(source_path)
        if not capture.isOpened():
            raise ValueError(f"Could not read video: {source_path}")

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if width <= 0 or height <= 0:
            capture.release()
            raise ValueError("Video without valid dimensions.")

        fps = fps if fps > 0 else 24.0
        output_path.mkdir(parents=True, exist_ok=True)
        video_path = output_path / f"result-{uuid4()}.mp4"
        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError("Could not create processed video.")

        frame_index = 0
        frames_with_faces = 0
        detected_people: set[str] = set()
        frame_summaries: list[dict[str, object]] = []

        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                detections = self._predict_detections(
                    frame,
                    similarity_threshold=similarity_threshold,
                    min_face_area_ratio=min_face_area_ratio,
                    max_faces=max_faces,
                    primary_face_only=primary_face_only,
                    prefer_landmarked_faces=prefer_landmarked_faces,
                )
                if detections:
                    frames_with_faces += 1
                    detected_people.update(
                        detection.label for detection in detections if detection.label != "unknown"
                    )
                    frame_summaries.append(
                        {
                            "frame_index": frame_index,
                            "detections": [item.model_dump() for item in detections],
                        }
                    )

                writer.write(draw_detections_on_image(frame, detections, draw_unknown=True))
                frame_index += 1
        finally:
            writer.release()
            capture.release()

        json_path = self._write_predict_json(
            source_path=source_path,
            detections=[],
            output_path=output_path,
            source_type="video",
            extra={
                "detected_people": sorted(detected_people),
                "frames_processed": frame_index,
                "frames_with_faces": frames_with_faces,
                "frame_summaries": frame_summaries,
                "processed_media_path": str(video_path),
            },
        )
        return TaskResult(
            link=str(video_path),
            artifact_path=json_path,
            source_path=source_path,
        )

    def predict(
        self,
        source_path: str,
        output_path: Path,
        *,
        source_type: str = "image",
        similarity_threshold: float | None = None,
        min_face_area_ratio: float | None = None,
        max_faces: int | None = None,
        primary_face_only: bool = False,
        prefer_landmarked_faces: bool = True,
    ) -> TaskResult:
        if source_type == "video":
            return self._process_video(
                source_path,
                output_path,
                similarity_threshold=similarity_threshold,
                min_face_area_ratio=min_face_area_ratio,
                max_faces=max_faces,
                primary_face_only=primary_face_only,
                prefer_landmarked_faces=prefer_landmarked_faces,
            )

        image = self._load_image(source_path)
        detections = self._predict_detections(
            image,
            similarity_threshold=similarity_threshold,
            min_face_area_ratio=min_face_area_ratio,
            max_faces=max_faces,
            primary_face_only=primary_face_only,
            prefer_landmarked_faces=prefer_landmarked_faces,
        )
        json_path = self._write_predict_json(
            source_path=source_path,
            detections=detections,
            output_path=output_path,
            source_type="image",
        )
        annotated_path = output_path / f"result-{uuid4()}.jpg"
        write_image(annotated_path, draw_detections_on_image(image, detections, draw_unknown=True))
        return TaskResult(
            link=str(annotated_path),
            artifact_path=json_path,
            source_path=source_path,
        )
