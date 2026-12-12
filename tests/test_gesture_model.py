import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gesture_model import FEATURE_COUNT, normalize_landmarks, predict, save_model, train_model


def make_features(center: float, offset: float) -> list[float]:
    features = np.full(FEATURE_COUNT, center, dtype=np.float64)
    features[0] += offset
    return features.tolist()


class GestureModelTests(unittest.TestCase):
    def test_normalize_landmarks_is_translation_and_scale_invariant(self) -> None:
        points = np.arange(63, dtype=np.float64).reshape(21, 3) / 100
        points[9] = (0, 1, 0)
        translated_and_scaled = points * 4 + np.array((3, -2, 1))

        np.testing.assert_allclose(
            normalize_landmarks(points.tolist()),
            normalize_landmarks(translated_and_scaled.tolist()),
        )

    def test_normalize_landmarks_rejects_missing_or_degenerate_points(self) -> None:
        with self.assertRaises(ValueError):
            normalize_landmarks([(0, 0, 0)] * 20)

        points = np.zeros((21, 3))
        with self.assertRaises(ValueError):
            normalize_landmarks(points.tolist())

    def test_classifier_predicts_known_pose_and_rejects_far_pose(self) -> None:
        samples = []
        for label, center in (("А", 0.0), ("Б", 1.0)):
            for offset in (-0.02, -0.01, 0, 0.01, 0.02):
                samples.append({"label": label, "features": make_features(center, offset)})

        model, accuracy = train_model(samples)

        self.assertEqual(predict(make_features(0.0, 0.005), model)[0], "А")
        self.assertEqual(predict(make_features(1.0, -0.005), model)[0], "Б")
        self.assertIsNone(predict(make_features(10.0, 0), model)[0])
        self.assertEqual(accuracy, 1.0)

    def test_training_requires_multiple_samples_per_class(self) -> None:
        samples = [
            {"label": "А", "features": make_features(0.0, 0.0)},
            {"label": "Б", "features": make_features(1.0, 0.0)},
        ]

        with self.assertRaisesRegex(ValueError, "at least 5"):
            train_model(samples)

    def test_saved_model_can_be_loaded_by_browser_endpoint_format(self) -> None:
        samples = []
        for label, center in (("А", 0.0), ("Б", 1.0)):
            for offset in (-0.02, -0.01, 0, 0.01, 0.02):
                samples.append({"label": label, "features": make_features(center, offset)})
        model, _ = train_model(samples)

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "sign_model.json"
            save_model(model, model_path)
            loaded_model = json.loads(model_path.read_text(encoding="utf-8"))

        self.assertEqual(predict(make_features(0.0, 0), loaded_model)[0], "А")


if __name__ == "__main__":
    unittest.main()
