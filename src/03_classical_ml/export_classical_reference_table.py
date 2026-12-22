#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export the classical subject-level accuracy table for EEGNet comparison.

Example:
    python src/03_classical_ml/export_classical_reference_table.py \
        --summary results/milestone3_1/subject_summary.csv \
        --output results/milestone3_1/classical_within_subject_accuracy_m3.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("results/milestone3_1/subject_summary.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/milestone3_1/classical_within_subject_accuracy_m3.csv"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.summary.is_file():
        raise FileNotFoundError(
            f"Could not find {args.summary}. Run the nine-subject classical benchmark first."
        )
    summary = pd.read_csv(args.summary)
    required_columns = {"subject", "model", "pooled_accuracy"}
    missing_columns = required_columns.difference(summary.columns)
    if missing_columns:
        raise ValueError(
            f"The subject summary is missing columns: {sorted(missing_columns)}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary[["subject", "model", "pooled_accuracy"]].rename(
        columns={"pooled_accuracy": "accuracy"}
    ).to_csv(args.output, index=False)
    print(f"Saved classical reference table: {args.output}")


if __name__ == "__main__":
    main()
