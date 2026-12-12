from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"


def main() -> int:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = MODEL_PATH.with_suffix(".task.download")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
            with temporary_path.open("wb") as output_file:
                shutil.copyfileobj(response, output_file)
        if temporary_path.stat().st_size < 1_000_000:
            raise RuntimeError("Downloaded hand model is unexpectedly small.")
        temporary_path.replace(MODEL_PATH)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    print(f"Downloaded MediaPipe hand landmark model to {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
