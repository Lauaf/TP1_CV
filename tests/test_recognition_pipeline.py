from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np
from PIL import Image, ImageOps

import cv2

from lib.recognition import (
    BoundingBox,
    DetectedFace,
    FaceAligner,
    FallbackDetector,
    OpenCVHaarDetector,
    OpenCVYuNetDetector,
    build_embedder,
)

YUNET_MODEL_PATH = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
SAMPLE_IMAGE = PROJECT_ROOT / "data" / "demo" / "register" / "lau" / "lau_register_01.jpg"


def _load_bgr(path: Path) -> np.ndarray:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


@unittest.skipUnless(SAMPLE_IMAGE.exists(), "sample image not available")
class DetectFacesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = _load_bgr(SAMPLE_IMAGE)

    def test_haar_detects_at_least_one_face(self) -> None:
        detector = OpenCVHaarDetector()
        faces = detector.detect(self.image)
        self.assertGreaterEqual(len(faces), 1)
        face = faces[0]
        self.assertGreater(face.bbox.width, 0)
        self.assertGreater(face.bbox.height, 0)

    @unittest.skipUnless(YUNET_MODEL_PATH.exists(), "YuNet model not available")
    def test_yunet_with_haar_fallback_detects_face_with_landmarks(self) -> None:
        detector = FallbackDetector(
            OpenCVYuNetDetector(model_path=YUNET_MODEL_PATH),
            OpenCVHaarDetector(),
        )
        faces = detector.detect(self.image)
        self.assertGreaterEqual(len(faces), 1)
        landmarked = [face for face in faces if face.landmarks]
        self.assertTrue(landmarked, "expected at least one detection with landmarks from YuNet")
        self.assertEqual(len(landmarked[0].landmarks), 5)

    def test_bbox_stays_within_image_bounds(self) -> None:
        detector = OpenCVHaarDetector()
        height, width = self.image.shape[:2]
        for face in detector.detect(self.image):
            x1, y1, x2, y2 = face.bbox.as_int_tuple()
            self.assertGreaterEqual(x1, 0)
            self.assertGreaterEqual(y1, 0)
            self.assertLessEqual(x2, width)
            self.assertLessEqual(y2, height)


@unittest.skipUnless(SAMPLE_IMAGE.exists(), "sample image not available")
class AlignFaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = _load_bgr(SAMPLE_IMAGE)
        self.detector = OpenCVHaarDetector()
        self.aligner = FaceAligner(output_size=160)

    def test_align_returns_square_output_of_requested_size(self) -> None:
        faces = self.detector.detect(self.image)
        self.assertTrue(faces)
        aligned = self.aligner.align(self.image, faces[0])
        self.assertEqual(aligned.image.shape[:2], (160, 160))

    def test_align_handles_bbox_touching_image_edge(self) -> None:
        height, width = self.image.shape[:2]
        edge_face = DetectedFace(bbox=BoundingBox(0, 0, min(50, width), min(50, height)), confidence=1.0)
        aligned = self.aligner.align(self.image, edge_face)
        self.assertEqual(aligned.image.shape[:2], (160, 160))


@unittest.skipUnless(SAMPLE_IMAGE.exists(), "sample image not available")
class ExtractEmbeddingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = _load_bgr(SAMPLE_IMAGE)
        detector = OpenCVHaarDetector()
        aligner = FaceAligner(output_size=160)
        faces = detector.detect(self.image)
        self.aligned = aligner.align(self.image, faces[0])

    def test_facenet_embedding_has_expected_dimension_and_is_normalized(self) -> None:
        embedder = build_embedder(backend="facenet_pytorch")
        embedding = embedder.extract(self.aligned.image)
        self.assertEqual(len(embedding), 512)
        norm = float(np.linalg.norm(np.asarray(embedding, dtype=np.float32)))
        self.assertAlmostEqual(norm, 1.0, places=3)

    def test_same_face_yields_more_similar_embedding_than_different_crop(self) -> None:
        embedder = build_embedder(backend="facenet_pytorch")
        embedding_a = np.asarray(embedder.extract(self.aligned.image), dtype=np.float32)
        embedding_b = np.asarray(embedder.extract(self.aligned.image), dtype=np.float32)
        noise_image = np.random.randint(0, 255, self.aligned.image.shape, dtype=np.uint8)
        embedding_noise = np.asarray(embedder.extract(noise_image), dtype=np.float32)

        same_similarity = float(np.dot(embedding_a, embedding_b))
        noise_similarity = float(np.dot(embedding_a, embedding_noise))
        self.assertGreater(same_similarity, noise_similarity)


if __name__ == "__main__":
    unittest.main()
