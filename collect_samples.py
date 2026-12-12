from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from gesture_model import ALPHABET, normalize_landmarks

ROOT = Path(__file__).resolve().parent
DEFAULT_TASK_MODEL = ROOT / "models" / "hand_landmarker.task"
DEFAULT_DATASET = ROOT / "data" / "sign_samples.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture labeled webcam examples for one static Bulgarian dactyl letter."
    )
    parser.add_argument("--label", required=True, metavar="LETTER", help="The Bulgarian dactyl letter shown.")
    parser.add_argument("--count", type=int, default=30, help="Number of examples to capture.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument("--task-model", type=Path, default=DEFAULT_TASK_MODEL)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.label not in ALPHABET:
        raise SystemExit("--label must be one Bulgarian alphabet letter.")
    if args.count < 1:
        raise SystemExit("--count must be at least 1.")
    if not args.task_model.is_file():
        raise SystemExit(
            f"Hand landmark model not found: {args.task_model}\n"
            "Run `python download_hand_model.py` first."
        )

    args.dataset.parent.mkdir(parents=True, exist_ok=True)
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(args.task_model)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        raise SystemExit(f"Could not open camera index {args.camera}.")

    collected = 0
    label_code = f"U+{ord(args.label):04X}"
    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while collected < args.count:
                success, frame = camera.read()
                if not success or frame is None:
                    raise RuntimeError("The camera stopped returning frames.")

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                result = landmarker.detect_for_video(image, time.monotonic_ns() // 1_000_000)

                hand_detected = bool(result.hand_landmarks)
                if hand_detected:
                    for landmark in result.hand_landmarks[0]:
                        point = (int(landmark.x * frame.shape[1]), int(landmark.y * frame.shape[0]))
                        cv2.circle(frame, point, 4, (74, 222, 128), -1)

                status = "Hand detected" if hand_detected else "Show one hand"
                cv2.putText(frame, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(
                    frame,
                    f"Label {label_code} | Added: {collected}/{args.count} | SPACE capture / Q quit",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (74, 222, 128),
                    2,
                )
                cv2.imshow("Collect dactyl samples", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break
                if key == ord(" ") and hand_detected:
                    landmarks = [(point.x, point.y, point.z) for point in result.hand_landmarks[0]]
                    sample = {"label": args.label, "features": normalize_landmarks(landmarks)}
                    with args.dataset.open("a", encoding="utf-8") as dataset_file:
                        dataset_file.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    collected += 1
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"Saved {collected} samples for label {label_code} to {args.dataset}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
