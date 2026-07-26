from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(script: str) -> None:
    subprocess.run([sys.executable, str(ROOT / "scripts" / script)], check=True, cwd=ROOT)


def main() -> None:
    # This command regenerates report metrics and figures from the latest available
    # experiment artifacts. It intentionally does not retrain models automatically.
    run("evaluate_models.py")
    run("update_report_assets.py")


if __name__ == "__main__":
    main()
