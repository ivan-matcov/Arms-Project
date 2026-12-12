from __future__ import annotations

import argparse
from pathlib import Path

from gesture_model import DEFAULT_DATASET, DEFAULT_MODEL_PATH, load_samples, save_model, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the static dactyl-letter classifier.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.dataset.is_file():
        raise SystemExit(f"Training dataset not found: {args.dataset}")

    samples = load_samples(args.dataset)
    model, accuracy = train_model(samples)
    save_model(model, args.output)

    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample["label"]] = counts.get(sample["label"], 0) + 1
    print(f"Saved model to {args.output}")
    print(f"Samples: {len(samples)} across {len(counts)} letters")
    print(
        "Samples per letter: "
        + ", ".join(f"U+{ord(letter):04X}={count}" for letter, count in sorted(counts.items()))
    )
    print(f"1-NN leave-one-out accuracy: {accuracy:.1%}")
    print("This score is an initial check, not a measure of accuracy on new signers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
