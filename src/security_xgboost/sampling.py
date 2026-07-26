from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import PROCESSED_DATA_DIR
from .preprocessing import find_label_column, normalize_attack_label


def _read_header(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, nrows=0, low_memory=False)


def _count_labels(path: Path, label_column: str, chunksize: int) -> dict[str, int]:
    counts: dict[str, int] = {}
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        labels = chunk[label_column].map(normalize_attack_label)
        for label, count in labels.value_counts().items():
            counts[str(label)] = counts.get(str(label), 0) + int(count)
    return counts


def sample_csv_by_label(
    input_path: Path,
    output_path: Path,
    max_rows_per_class: int,
    random_state: int,
    chunksize: int = 250_000,
    force: bool = False,
    min_rows_per_class: int | None = None,
) -> dict:
    if output_path.exists() and not force:
        existing = pd.read_csv(output_path, usecols=None, low_memory=False)
        label_column = find_label_column(existing)
        counts = existing[label_column].map(normalize_attack_label).value_counts().to_dict()
        return {
            "input_path": str(input_path),
            "output_path": str(output_path),
            "reused_existing": True,
            "sampled_counts": {str(k): int(v) for k, v in counts.items()},
            "sampled_rows": int(len(existing)),
        }

    header_df = _read_header(input_path)
    label_column = find_label_column(header_df)
    source_counts = _count_labels(input_path, label_column, chunksize)
    target_counts = {label: min(count, max_rows_per_class) for label, count in source_counts.items()}
    written_counts = {label: 0 for label in source_counts}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    wrote_header = False
    chunk_index = 0
    for chunk in pd.read_csv(input_path, chunksize=chunksize, low_memory=False):
        labels = chunk[label_column].map(normalize_attack_label)
        sampled_parts = []
        for label, group in chunk.groupby(labels, sort=False):
            label = str(label)
            remaining = target_counts[label] - written_counts[label]
            if remaining <= 0:
                continue
            take = min(len(group), remaining)
            if take < len(group):
                group = group.sample(n=take, random_state=random_state + chunk_index)
            sampled_parts.append(group)
            written_counts[label] += take
        if sampled_parts:
            sampled = pd.concat(sampled_parts).sample(frac=1.0, random_state=random_state + chunk_index)
            sampled.to_csv(output_path, mode="a", header=not wrote_header, index=False)
            wrote_header = True
        chunk_index += 1
        if all(written_counts[label] >= target_counts[label] for label in target_counts):
            break

    oversampled_counts: dict[str, int] = {}
    if min_rows_per_class:
        sampled_df = pd.read_csv(output_path, low_memory=False)
        sampled_labels = sampled_df[label_column].map(normalize_attack_label)
        current_counts = sampled_labels.value_counts().to_dict()
        extra_parts = []
        for label, current_count in current_counts.items():
            current_count = int(current_count)
            if current_count >= min_rows_per_class:
                continue
            label_mask = sampled_labels == label
            label_df = sampled_df.loc[label_mask]
            if label_df.empty:
                continue
            needed = min_rows_per_class - current_count
            extra = label_df.sample(n=needed, replace=True, random_state=random_state + needed)
            extra_parts.append(extra)
            oversampled_counts[str(label)] = int(min_rows_per_class)
        if extra_parts:
            sampled_df = pd.concat([sampled_df, *extra_parts], ignore_index=True)
            sampled_df = sampled_df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
            sampled_df.to_csv(output_path, index=False)
            final_labels = sampled_df[label_column].map(normalize_attack_label)
            written_counts = {str(k): int(v) for k, v in final_labels.value_counts().to_dict().items()}

    report = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "reused_existing": False,
        "label_column": label_column,
        "source_counts": {str(k): int(v) for k, v in source_counts.items()},
        "target_max_rows_per_class": int(max_rows_per_class),
        "target_min_rows_per_class": int(min_rows_per_class) if min_rows_per_class else None,
        "oversampled_counts": oversampled_counts,
        "sampled_counts": {str(k): int(v) for k, v in written_counts.items() if v > 0},
        "sampled_rows": int(sum(written_counts.values())),
    }
    output_path.with_suffix(".metadata.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def sample_all_splits(
    train_path: Path,
    validation_path: Path,
    test_path: Path,
    max_rows_per_class: int,
    random_state: int,
    chunksize: int,
    force: bool = False,
    min_train_rows_per_class: int | None = None,
) -> tuple[Path, Path, Path, dict]:
    sample_dir_name = f"max_{max_rows_per_class}_per_class"
    if min_train_rows_per_class:
        sample_dir_name += f"_train_min_{min_train_rows_per_class}"
    sample_dir = PROCESSED_DATA_DIR / "CICIoT23_sampled" / sample_dir_name
    paths = {
        "train": sample_dir / "train.csv",
        "validation": sample_dir / "validation.csv",
        "test": sample_dir / "test.csv",
    }
    reports = {
        "train": sample_csv_by_label(
            train_path,
            paths["train"],
            max_rows_per_class,
            random_state,
            chunksize,
            force,
            min_rows_per_class=min_train_rows_per_class,
        ),
        "validation": sample_csv_by_label(
            validation_path,
            paths["validation"],
            max_rows_per_class,
            random_state + 1,
            chunksize,
            force,
        ),
        "test": sample_csv_by_label(test_path, paths["test"], max_rows_per_class, random_state + 2, chunksize, force),
    }
    (sample_dir / "sampling_report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return paths["train"], paths["validation"], paths["test"], reports
