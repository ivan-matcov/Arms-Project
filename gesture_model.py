from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "data" / "sign_samples.jsonl"
DEFAULT_MODEL_PATH = ROOT / "models" / "sign_model.json"
ALPHABET = tuple("АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЬЮЯ")
FEATURE_COUNT = 21 * 3
MODEL_SCHEMA_VERSION = 1
MIN_SAMPLES_PER_CLASS = 5
NEIGHBOR_COUNT = 3


def normalize_landmarks(landmarks: Sequence[Sequence[float]]) -> list[float]:
    points = np.asarray(landmarks, dtype=np.float64)
    if points.shape != (21, 3):
        raise ValueError("Expected 21 hand landmarks with x, y, and z coordinates.")
    if not np.isfinite(points).all():
        raise ValueError("Landmarks must contain only finite coordinates.")

    palm_scale = float(np.linalg.norm(points[9, :2] - points[0, :2]))
    if palm_scale < 1e-6:
        raise ValueError("Could not normalize landmarks because palm size is zero.")

    normalized = (points - points[0]) / palm_scale
    return normalized.flatten().tolist()


def load_samples(path: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as sample_file:
        for line_number, line in enumerate(sample_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                label = record["label"]
                features = record["features"]
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise ValueError(f"Invalid sample on line {line_number}.") from error
            if label not in ALPHABET:
                raise ValueError(
                    f"Unknown alphabet label on line {line_number}: {_format_label(label)}."
                )
            _validate_features(features, line_number)
            samples.append({"label": label, "features": features})
    return samples


def train_model(samples: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], float]:
    if not samples:
        raise ValueError("No training samples were provided.")

    grouped: dict[str, list[list[float]]] = defaultdict(list)
    validated: list[dict[str, Any]] = []
    for index, sample in enumerate(samples, start=1):
        if not isinstance(sample, dict):
            raise ValueError(f"Sample {index} must be a JSON object.")
        label = sample.get("label")
        features = sample.get("features")
        if label not in ALPHABET:
            raise ValueError(f"Invalid alphabet label in sample {index}: {_format_label(label)}.")
        _validate_features(features, index)
        grouped[label].append([float(value) for value in features])
        validated.append({"label": label, "features": [float(value) for value in features]})

    if len(grouped) < 2:
        raise ValueError("At least two different letters are needed to train the classifier.")
    for label, class_samples in grouped.items():
        if len(class_samples) < MIN_SAMPLES_PER_CLASS:
            raise ValueError(
                f"Letter U+{ord(label):04X} has {len(class_samples)} samples; "
                f"collect at least {MIN_SAMPLES_PER_CLASS}."
            )

    thresholds: dict[str, float] = {}
    for label, class_samples in grouped.items():
        points = np.asarray(class_samples, dtype=np.float64)
        distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        np.fill_diagonal(distances, np.inf)
        nearest_same_class = np.min(distances, axis=1)
        thresholds[label] = max(float(np.quantile(nearest_same_class, 0.95)) * 1.5, 0.15)

    model = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "feature_count": FEATURE_COUNT,
        "neighbor_count": NEIGHBOR_COUNT,
        "samples": validated,
        "distance_thresholds": thresholds,
    }

    correct = 0
    for held_out_index, held_out in enumerate(validated):
        training_samples = validated[:held_out_index] + validated[held_out_index + 1 :]
        training_features = np.asarray([sample["features"] for sample in training_samples], dtype=np.float64)
        distances = np.linalg.norm(training_features - held_out["features"], axis=1)
        nearest_index = int(np.argmin(distances))
        correct += training_samples[nearest_index]["label"] == held_out["label"]
    return model, correct / len(validated)


def predict(
    features: Sequence[float],
    model: dict[str, Any],
    *,
    training_samples: Sequence[dict[str, Any]] | None = None,
) -> tuple[str | None, float]:
    _validate_features(features)
    if model.get("schema_version") != MODEL_SCHEMA_VERSION:
        raise ValueError("Unsupported classifier model version.")
    if model.get("feature_count") != FEATURE_COUNT:
        raise ValueError("Classifier model has an incompatible feature count.")

    samples = training_samples if training_samples is not None else model.get("samples")
    if not samples:
        raise ValueError("Classifier model has no training samples.")

    feature_array = np.asarray(features, dtype=np.float64)
    training_features = np.asarray([sample["features"] for sample in samples], dtype=np.float64)
    if training_features.ndim != 2 or training_features.shape[1] != FEATURE_COUNT:
        raise ValueError("Classifier model contains invalid training samples.")

    distances = np.linalg.norm(training_features - feature_array, axis=1)
    neighbor_count = min(int(model["neighbor_count"]), len(samples))
    nearest_indices = np.argsort(distances)[:neighbor_count]
    votes = Counter(samples[int(index)]["label"] for index in nearest_indices)
    nearest_distance: dict[str, float] = {}
    for index in nearest_indices:
        label = samples[int(index)]["label"]
        nearest_distance[label] = min(nearest_distance.get(label, float("inf")), float(distances[index]))
    winning_label = min(votes, key=lambda label: (-votes[label], nearest_distance[label]))
    confidence = votes[winning_label] / neighbor_count
    winning_distances = [
        float(distances[index])
        for index in nearest_indices
        if samples[int(index)]["label"] == winning_label
    ]
    mean_distance = sum(winning_distances) / len(winning_distances)
    max_distance = model.get("distance_thresholds", {}).get(winning_label)

    if confidence < 2 / 3 or max_distance is None or mean_distance > max_distance:
        return None, confidence
    return winning_label, confidence


def save_model(model: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _validate_features(features: Any, sample_number: int | None = None) -> None:
    prefix = f"Sample {sample_number}: " if sample_number is not None else ""
    try:
        array = np.asarray(features, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{prefix}features must be numeric.") from error
    if array.shape != (FEATURE_COUNT,):
        raise ValueError(f"{prefix}expected {FEATURE_COUNT} features.")
    if not np.isfinite(array).all():
        raise ValueError(f"{prefix}features must contain only finite values.")


def _format_label(label: Any) -> str:
    if isinstance(label, str) and len(label) == 1:
        return f"U+{ord(label):04X}"
    return repr(label)
