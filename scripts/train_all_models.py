from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Decision Tree, Random Forest and XGBoost baselines.")
    parser.add_argument("--max-rows-per-class", type=int, default=50000)
    parser.add_argument("--run", action="store_true", help="Actually start training. Without this flag the script only prints the planned command.")
    args = parser.parse_args()

    commands = [
        [
            sys.executable,
            str(ROOT / "scripts" / "compare_baselines.py"),
            "--max-rows-per-class",
            str(args.max_rows_per_class),
        ],
        [
            sys.executable,
            str(ROOT / "src" / "security_xgboost" / "train_xgboost.py"),
            "--max-rows-per-class",
            str(args.max_rows_per_class),
        ],
    ]
    for command in commands:
        print(" ".join(command))
        if args.run:
            subprocess.run(command, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
