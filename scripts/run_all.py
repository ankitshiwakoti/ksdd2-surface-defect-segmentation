#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys


CONFIGS = [
    "configs/exp1_baseline.yaml",
    "configs/exp2_imbalance.yaml",
    "configs/exp3_clahe.yaml",
    "configs/exp4_standard_augmentation.yaml",
    "configs/exp5_copy_paste.yaml",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    for config in CONFIGS:
        train_command = [sys.executable, "scripts/train.py", "--config", config]
        if args.smoke_test:
            train_command.append("--smoke-test")
        subprocess.run(train_command, check=True)
        if not args.smoke_test:
            subprocess.run([sys.executable, "scripts/evaluate.py", "--config", config], check=True)
    if not args.smoke_test:
        subprocess.run([sys.executable, "scripts/compare_results.py"], check=True)


if __name__ == "__main__":
    main()

