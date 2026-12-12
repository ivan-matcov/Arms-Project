import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app


class AppRecognitionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = app.app.test_client()

    def test_index_is_served_without_legacy_mediapipe_solutions_api(self) -> None:
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)

    def test_model_status_explains_when_training_has_not_been_done(self) -> None:
        with patch.object(app, "RECOGNITION_MODEL_PATH", Path("missing-sign-model.json")):
            response = self.client.get("/recognition_model")

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json["ready"])
        self.assertIn("обучен модел", response.json["message"])

    def test_trained_model_is_served_as_json(self) -> None:
        model = {"schema_version": 1, "samples": []}
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "sign_model.json"
            model_path.write_text(json.dumps(model), encoding="utf-8")
            with patch.object(app, "RECOGNITION_MODEL_PATH", model_path):
                response = self.client.get("/recognition_model")

        self.assertTrue(response.json["ready"])
        self.assertEqual(response.json["model"], model)

    def test_hand_landmarker_asset_is_served_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "hand_landmarker.task"
            model_path.write_bytes(b"model")
            with patch.object(app, "HAND_LANDMARKER_MODEL_PATH", model_path):
                response = self.client.get("/hand_landmarker.task")

            try:
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.mimetype, "application/octet-stream")
                self.assertEqual(response.data, b"model")
            finally:
                response.close()

    def test_missing_hand_landmarker_asset_returns_setup_instructions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing_path = Path(directory) / "hand_landmarker.task"
            with patch.object(app, "HAND_LANDMARKER_MODEL_PATH", missing_path):
                response = self.client.get("/hand_landmarker.task")

        self.assertEqual(response.status_code, 404)
        self.assertIn("download_hand_model.py", response.json["error"])


if __name__ == "__main__":
    unittest.main()
