#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CLI entry point: python -m fake_job_detector train|predict ...
"""
import sys
import subprocess


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m fake_job_detector <command> [args...]")
        print("Commands:")
        print("  train    - Train a new model")
        print("  predict  - Predict on new data")
        sys.exit(1)

    command = sys.argv[1]
    args = sys.argv[2:]

    if command == "train":
        from train import main as train_main
        # Replace sys.argv for train.py's argparse
        sys.argv = ["train.py"] + args
        train_main()
    elif command == "predict":
        from predict import main as predict_main
        sys.argv = ["predict.py"] + args
        predict_main()
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    main()