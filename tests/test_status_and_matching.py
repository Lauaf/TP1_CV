from __future__ import annotations

import unittest
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fastapi.testclient import TestClient

from app.main import app
from lib.api import settings, task_manager
from lib.schemas import FaceDetection
from lib.services.face_service import FaceService
from lib.services.task_manager import TaskState


class StatusResponseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self.job_id = "job-test-status"

        settings.output_path.mkdir(parents=True, exist_ok=True)
        settings.data_path.mkdir(parents=True, exist_ok=True)

        self.processed = settings.output_path / "unit_result.jpg"
        self.artifact = settings.output_path / "unit_result.json"
        self.source = settings.data_path / "unit_source.jpg"
        self.processed.write_bytes(b"jpg")
        self.artifact.write_text("{}", encoding="utf-8")
        self.source.write_bytes(b"jpg")

        task_manager.jobs[self.job_id] = TaskState(
            status="done",
            link=str(self.processed),
            artifact_path=str(self.artifact),
            source_path=str(self.source),
        )

    def tearDown(self) -> None:
        task_manager.jobs.pop(self.job_id, None)
        for path in (self.processed, self.artifact, self.source):
            if path.exists():
                path.unlink()

    def test_status_returns_public_urls(self) -> None:
        response = self.client.get(f"/status/{self.job_id}")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "done")
        self.assertTrue(payload["link"].startswith("/files/output/"))
        self.assertTrue(payload["artifact_url"].startswith("/files/output/"))
        self.assertTrue(payload["source_image_url"].startswith("/files/data/"))


class DuplicateSuppressionTests(unittest.TestCase):
    def test_duplicate_labels_are_reduced_to_single_known_match(self) -> None:
        detections = [
            FaceDetection(
                bbox=[0, 0, 10, 10],
                keypoints={},
                label="lau",
                score=0.91,
            ),
            FaceDetection(
                bbox=[20, 20, 30, 30],
                keypoints={},
                label="lau",
                score=0.66,
            ),
            FaceDetection(
                bbox=[40, 40, 50, 50],
                keypoints={},
                label="valu",
                score=0.88,
            ),
        ]

        normalized = FaceService._suppress_duplicate_labels(detections)
        labels = [item.label for item in normalized]
        self.assertEqual(labels.count("lau"), 1)
        self.assertEqual(labels.count("valu"), 1)
        self.assertEqual(labels.count("unknown"), 1)


if __name__ == "__main__":
    unittest.main()
