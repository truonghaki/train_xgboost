from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
LATEX = ROOT / "docs" / "latex_report"


def copy_tree(source: Path, target: Path, pattern: str) -> None:
    target.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        return
    for path in source.glob(pattern):
        shutil.copy2(path, target / path.name)


def main() -> None:
    copy_tree(ARTIFACTS / "figures", LATEX / "figures", "*.png")
    copy_tree(ARTIFACTS / "metrics", LATEX / "tables", "*.csv")
    print(f"Updated LaTeX assets under {LATEX}")


if __name__ == "__main__":
    main()
