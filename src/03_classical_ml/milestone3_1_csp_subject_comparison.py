#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Milestone 3.1: CSP interpretability and 9-subject comparison.

This script reuses the exact feature/model/evaluation functions from
milestone3_classical_baselines.py to keep the benchmark definition consistent.

MNE 1.11 stores ``patterns_`` component-first (components × channels). The
export and plotting helpers explicitly select component rows and transpose
them to channel × component layout.

Modes (run in the intended order):
  1) csp-patterns: fit CSP on all subject-1 0train epochs for visualization only.
  2) subject-benchmark: run the four classical models with within-session LOGO
     separately for each requested subject (default: subjects 1..9).

The full-data CSP fit in csp-patterns is NOT used to calculate CV performance.
For subject-benchmark, CSP and StandardScaler are fitted inside each LOGO fold
through the original sklearn Pipelines, as in Milestone 3.

Expected inputs:
  data/processed/sub-01_ses-0train_epo.fif
  ...
  data/processed/sub-09_ses-0train_epo.fif

Examples in Colab:
  !python milestone3_1_csp_subject_comparison.py \\
      --mode csp-patterns \\
      --epochs-dir data/processed \\
      --output-dir results/milestone3_1

  !python milestone3_1_csp_subject_comparison.py \\
      --mode subject-benchmark \\
      --epochs-dir data/processed \\
      --output-dir results/milestone3_1

Notebook alternative:
  main(["--mode", "csp-patterns", "--epochs-dir", "data/processed",
        "--output-dir", "results/milestone3_1"])
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from mne.decoding import CSP

from milestone3_classical_baselines import (
    CLASS_ORDER,
    EXPECTED_N_CHANNELS,
    EXPECTED_N_RUNS,
    build_models,
    evaluate_model_logo,
    load_and_validate_epochs,
    save_confusion_matrices,
    summarize_results,
)

MODEL_ORDER = ["bandpower_lda", "bandpower_svm", "csp_lda", "csp_svm"]


def _save_patterns_csv(
    csp: CSP, ch_names: list[str], output_file: Path, n_components: int
) -> None:
    """Save selected MNE CSP patterns as channel x component.

    In MNE 1.11, ``patterns_`` is stored component-first (components x
    channels). The array is square for full-rank CSP, so checking only its
    shape cannot distinguish the axes; use the component-first convention
    and transpose the selected rows.
    """
    patterns = np.asarray(csp.patterns_)
    n_channels = len(ch_names)
    if patterns.ndim != 2 or patterns.shape[1] != n_channels:
        raise ValueError(
            "Expected MNE CSP patterns_ with shape (n_components_total, "
            f"{n_channels} channels), received {patterns.shape}."
        )
    if n_components > patterns.shape[0]:
        raise ValueError(
            f"Requested {n_components} components, but patterns_ contains "
            f"only {patterns.shape[0]} rows."
        )
    channel_component = patterns[:n_components, :].T
    columns = [f"CSP_component_{i + 1}" for i in range(channel_component.shape[1])]
    pd.DataFrame(channel_component, index=ch_names, columns=columns).to_csv(
        output_file, index_label="channel"
    )


def run_csp_patterns(
    epochs_dir: Path,
    output_dir: Path,
    subject: int,
    n_csp_components: int,
) -> None:
    """Fit CSP on all 0train epochs of one subject for interpretation only."""
    epochs_file = epochs_dir / f"sub-{subject:02d}_ses-0train_epo.fif"
    epochs, y, _groups, metadata = load_and_validate_epochs(epochs_file)
    X = epochs.get_data(copy=True)

    if n_csp_components < 2 or n_csp_components > min(EXPECTED_N_CHANNELS, X.shape[1]):
        raise ValueError(
            f"n_csp_components must be between 2 and {min(EXPECTED_N_CHANNELS, X.shape[1])}."
        )

    # This fit uses all available 0train labels and is strictly for descriptive
    # visualization. The CV results are calculated separately, fold by fold.
    csp = CSP(
        n_components=n_csp_components,
        reg=None,
        log=True,
        norm_trace=False,
        info=epochs.info,
        component_order="mutual_info",
    )
    csp.fit(X, y)

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"csp_patterns_sub-{subject:02d}_ses-0train"

    # For MNE 1.11, patterns_ is component-first (components x channels).
    # With full-rank CSP this matrix is square, so both dimensions equal
    # n_channels; selecting columns here would silently plot the wrong maps.
    # For multi-class AJD, evals_ can be None and the legacy plot wrapper may
    # fail, so plot the first component rows directly.
    fitted_patterns = np.asarray(csp.patterns_)
    if fitted_patterns.ndim != 2 or fitted_patterns.shape[1] != len(epochs.ch_names):
        raise ValueError(
            "Unexpected CSP pattern matrix shape "
            f"{fitted_patterns.shape}; expected (n_components_total, n_channels)."
        )
    if n_csp_components > fitted_patterns.shape[0]:
        raise ValueError(
            f"Requested {n_csp_components} components, but patterns_ contains "
            f"only {fitted_patterns.shape[0]} rows."
        )
    patterns_for_plot = fitted_patterns[:n_csp_components, :]
    shared_limit = float(np.max(np.abs(patterns_for_plot)))
    if not np.isfinite(shared_limit) or shared_limit <= 0:
        raise ValueError("CSP patterns contain no finite non-zero values to plot.")

    fig, axes = plt.subplots(
        1, n_csp_components, figsize=(4.0 * n_csp_components, 4.2), squeeze=False
    )
    for component_index, ax in enumerate(axes[0]):
        mne.viz.plot_topomap(
            patterns_for_plot[component_index],
            epochs.info,
            ch_type="eeg",
            axes=ax,
            show=False,
            contours=6,
            cmap="RdBu_r",
            vlim=(-shared_limit, shared_limit),
        )
        ax.set_title(f"CSP component {component_index + 1}")
    fig.suptitle(
        f"CSP spatial patterns – Subject {subject:02d}, session 0train\n"
        "Descriptive fit on all 0train epochs; not a CV performance estimate",
        y=1.04,
    )
    fig.tight_layout()
    fig.savefig(output_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    _save_patterns_csv(
        csp, epochs.ch_names, output_dir / f"{stem}.csv", n_csp_components
    )

    # Class-conditional transformed component power helps inspect which
    # components separate the four labels. This is descriptive, not a test set.
    component_features = csp.transform(X)
    feature_names = [f"CSP_component_{i + 1}" for i in range(component_features.shape[1])]
    feature_df = pd.DataFrame(component_features, columns=feature_names)
    feature_df["label"] = y
    feature_df["run"] = metadata["run"].astype(str).to_numpy()
    feature_df.groupby("label", observed=False)[feature_names].agg(["mean", "std"]).to_csv(
        output_dir / f"{stem}_component_power_by_class.csv"
    )

    # Boxplots: component power distributions grouped by class.
    fig, axes = plt.subplots(1, n_csp_components, figsize=(4 * n_csp_components, 4), squeeze=False)
    for component_index, ax in enumerate(axes[0]):
        column = feature_names[component_index]
        box_data = [
            feature_df.loc[feature_df["label"] == label, column].to_numpy()
            for label in CLASS_ORDER
        ]
        ax.boxplot(box_data, showfliers=False)
        ax.set_xticks(range(1, len(CLASS_ORDER) + 1))
        ax.set_xticklabels(CLASS_ORDER, rotation=35, ha="right")
        ax.set_title(f"CSP component {component_index + 1}")
        ax.set_ylabel("Log average power" if component_index == 0 else "")
    fig.suptitle(
        f"CSP component power by class – Subject {subject:02d}, 0train\n"
        "Descriptive full-session fit; not an independent evaluation",
        y=1.05,
    )
    fig.tight_layout()
    fig.savefig(output_dir / f"{stem}_power_by_class.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    details: dict[str, Any] = {
        "subject": subject,
        "session": "0train",
        "n_epochs": int(len(epochs)),
        "n_channels": int(len(epochs.ch_names)),
        "channel_names": list(epochs.ch_names),
        "sampling_rate_hz": float(epochs.info["sfreq"]),
        "n_csp_components": int(n_csp_components),
        "csp": {
            "reg": None,
            "log": True,
            "norm_trace": False,
            "component_order": "mutual_info",
            "multiclass": True,
        },
        "fit_scope": "all 0train epochs; visualization/interpretation only",
        "not_for_cv_scoring": True,
    }
    (output_dir / f"{stem}_config.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\nCSP interpretation artifacts saved to: {output_dir.resolve()}")
    print(f"  - {stem}.png")
    print(f"  - {stem}.csv")
    print(f"  - {stem}_power_by_class.png")
    print(f"  - {stem}_component_power_by_class.csv")


def _save_subject_accuracy_plot(subject_summary: pd.DataFrame, output_dir: Path) -> None:
    """Save per-subject scores and across-subject mean +/- SD."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pivot = subject_summary.pivot(index="subject", columns="model", values="pooled_accuracy")
    pivot = pivot.reindex(columns=MODEL_ORDER)

    fig, ax = plt.subplots(figsize=(11, 6))
    for model in MODEL_ORDER:
        if model in pivot:
            ax.plot(
                pivot.index,
                100.0 * pivot[model],
                marker="o",
                linewidth=1.7,
                label=model.replace("_", " "),
            )
    ax.set_xticks(range(1, 10))
    ax.set_xlabel("Subject")
    ax.set_ylabel("Pooled out-of-fold accuracy (%)")
    ax.set_title("Within-subject LOGO accuracy by subject (0train)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Model")
    fig.tight_layout()
    fig.savefig(output_dir / "subject_accuracy_by_model.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    group = (
        subject_summary.groupby("model", sort=False)["pooled_accuracy"]
        .agg(mean_subject_accuracy="mean", std_across_subjects="std", n_subjects="count")
        .reindex(MODEL_ORDER)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(group))
    means = group["mean_subject_accuracy"].to_numpy() * 100.0
    stds = group["std_across_subjects"].to_numpy() * 100.0
    ax.bar(x, means, yerr=stds, capsize=5)
    ax.set_xticks(x, [name.replace("_", " ") for name in group["model"]], rotation=18, ha="right")
    ax.set_ylabel("Mean subject accuracy (%)")
    ax.set_title("Classical benchmark across subjects (mean ± SD)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "group_accuracy_mean_sd.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    group.to_csv(output_dir / "group_summary.csv", index=False)


def run_subject_benchmark(
    epochs_dir: Path,
    output_dir: Path,
    subjects: list[int],
    n_csp_components: int,
) -> None:
    """Run the original four-model LOGO benchmark separately per subject."""
    expected_files = [
        epochs_dir / f"sub-{subject:02d}_ses-0train_epo.fif" for subject in subjects
    ]
    missing = [path for path in expected_files if not path.exists()]
    if missing:
        missing_text = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "Missing preprocessed epoch files. Run Milestone-2 preprocessing for "
            "these subjects first:\n" + missing_text
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    all_fold_results: list[pd.DataFrame] = []
    all_prediction_results: list[pd.DataFrame] = []
    subject_summaries: list[pd.DataFrame] = []

    for subject, epochs_file in zip(subjects, expected_files):
        print("\n" + "=" * 72)
        print(f"SUBJECT {subject:02d} — WITHIN-SESSION LEAVE-ONE-RUN-OUT")
        print("=" * 72)
        epochs, y, groups, metadata = load_and_validate_epochs(epochs_file)
        X = epochs.get_data(copy=True)
        models = build_models(epochs, n_csp_components)

        subject_folds: list[pd.DataFrame] = []
        subject_predictions: list[pd.DataFrame] = []
        confusion_matrices: dict[str, np.ndarray] = {}

        for model_name in MODEL_ORDER:
            fold_df, prediction_df, cm = evaluate_model_logo(
                model_name, models[model_name], X, y, groups, metadata
            )
            fold_df.insert(0, "subject", subject)
            prediction_df.insert(0, "subject_id", subject)
            subject_folds.append(fold_df)
            subject_predictions.append(prediction_df)
            confusion_matrices[model_name] = cm

        folds_df = pd.concat(subject_folds, ignore_index=True)
        predictions_df = pd.concat(subject_predictions, ignore_index=True)
        summary_df = summarize_results(folds_df.drop(columns=["subject"]), predictions_df)
        summary_df.insert(0, "subject", subject)

        all_fold_results.append(folds_df)
        all_prediction_results.append(predictions_df)
        subject_summaries.append(summary_df)

        subject_dir = output_dir / f"sub-{subject:02d}"
        save_confusion_matrices(confusion_matrices, subject_dir)

    all_folds = pd.concat(all_fold_results, ignore_index=True)
    all_predictions = pd.concat(all_prediction_results, ignore_index=True)
    subject_summary = pd.concat(subject_summaries, ignore_index=True)

    all_folds.to_csv(output_dir / "all_subject_fold_metrics.csv", index=False)
    all_predictions.to_csv(output_dir / "all_subject_out_of_fold_predictions.csv", index=False)
    subject_summary.to_csv(output_dir / "subject_summary.csv", index=False)
    _save_subject_accuracy_plot(subject_summary, output_dir)

    config = {
        "dataset": "BNCI2014_001 / BCI Competition IV Dataset 2a",
        "subjects": subjects,
        "session": "0train",
        "evaluation": "within-subject Leave-One-Run-Out; six held-out run folds per subject",
        "models": MODEL_ORDER,
        "n_csp_components": n_csp_components,
        "class_order": CLASS_ORDER,
        "preprocessing": "same preprocessed M2 epochs as Milestone 3",
        "pipeline_note": "CSP and StandardScaler are fit inside each training fold",
        "subject_aggregation": "mean and standard deviation across subject-level pooled OOF accuracies",
        "not_cross_subject": True,
    }
    (output_dir / "subject_benchmark_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== SUBJECT-LEVEL SUMMARY ===")
    print(
        subject_summary[
            ["subject", "model", "pooled_accuracy", "pooled_balanced_accuracy", "pooled_macro_f1"]
        ].round(4).to_string(index=False)
    )
    print(f"\nSaved all-subject benchmark to: {output_dir.resolve()}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Milestone 3.1: CSP interpretability and subject comparison."
    )
    parser.add_argument(
        "--mode",
        choices=["csp-patterns", "subject-benchmark"],
        default="csp-patterns",
        help="Run the CSP interpretation first, then the 9-subject benchmark.",
    )
    parser.add_argument("--epochs-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/milestone3_1"))
    parser.add_argument("--pattern-subject", type=int, default=1)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    parser.add_argument("--n-csp-components", type=int, default=4)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.n_csp_components < 2 or args.n_csp_components > EXPECTED_N_CHANNELS:
        raise ValueError(f"n-csp-components must be between 2 and {EXPECTED_N_CHANNELS}.")

    if args.mode == "csp-patterns":
        run_csp_patterns(
            epochs_dir=args.epochs_dir,
            output_dir=args.output_dir,
            subject=args.pattern_subject,
            n_csp_components=args.n_csp_components,
        )
    else:
        if len(set(args.subjects)) != len(args.subjects):
            raise ValueError("--subjects contains duplicate subject IDs.")
        if any(subject < 1 or subject > 9 for subject in args.subjects):
            raise ValueError("Subject IDs must be between 1 and 9 for BNCI2014_001.")
        run_subject_benchmark(
            epochs_dir=args.epochs_dir,
            output_dir=args.output_dir,
            subjects=args.subjects,
            n_csp_components=args.n_csp_components,
        )


if __name__ == "__main__":
    main()
