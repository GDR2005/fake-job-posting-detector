#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CLI entry point: python __main__.py train|predict ...
Also supports: python -m fake_job_posting_detector train|predict ... (when installed as package)
"""
import sys
from pathlib import Path

# Allow running as a script from inside the project directory
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m fake_job_posting_detector <command> [args...]")
        print("Commands:")
        print("  train    - Train a new model")
        print("  predict  - Predict on new data")
        sys.exit(1)

    command = sys.argv[1]
    args = sys.argv[2:]

    if command == "train":
        try:
            from .train import main as train_main
        except ImportError:
            from train import main as train_main
        sys.argv = ["train.py"] + args
        train_main()
    elif command == "predict":
        try:
            from .predict import main as predict_main
        except ImportError:
            from predict import main as predict_main
        sys.argv = ["predict.py"] + args
        predict_main()
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
