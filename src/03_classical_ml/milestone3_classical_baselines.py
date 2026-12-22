#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Milestone 3: classical ML baselines for BCI Competition IV 2a.

Loads preprocessed MNE Epochs (one subject/session), then compares:
    1. Bandpower + LDA
    2. Bandpower + RBF-SVM
    3. CSP + LDA
    4. CSP + RBF-SVM

Evaluation: Leave-One-Run-Out (LOGO) within one subject/session.
Every fitted transformation (CSP, StandardScaler) lives inside a sklearn
Pipeline and is therefore fitted using training folds only.

Expected input file from the reviewed Milestone 2 preprocessing script:
    data/processed/sub-01_ses-0train_epo.fif

Example (Colab shell):
    !python milestone3_classical_baselines.py \
        --epochs-file data/processed/sub-01_ses-0train_epo.fif \
        --output-dir results/classical/sub-01_ses-0train

Example (inside a notebook cell):
    main([
        "--epochs-file", "data/processed/sub-01_ses-0train_epo.fif",
        "--output-dir", "results/classical/sub-01_ses-0train",
    ])
"""
from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import scipy
from scipy.integrate import trapezoid
from scipy.signal import welch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneGroupOut
from mne.decoding import CSP
import sklearn


CLASS_ORDER = ["left_hand", "right_hand", "feet", "tongue"]
EXPECTED_N_CHANNELS = 22
EXPECTED_SFREQ_HZ = 250.0
EXPECTED_N_RUNS = 6


class BandpowerFeatures(BaseEstimator, TransformerMixin):
    """Extract log bandpower per EEG channel using Welch's PSD estimate.

    Input shape:  (n_epochs, n_channels, n_times)
    Output shape: (n_epochs, n_channels * n_bands)

    Defaults are Mu (8-13 Hz) and Beta (13-30 Hz). The features are
    deterministic per epoch; no population statistics are learned here.
    StandardScaler is applied afterwards inside the CV Pipeline.
    """

    def __init__(
        self,
        sfreq: float = EXPECTED_SFREQ_HZ,
        bands: tuple[tuple[float, float], ...] = ((8.0, 13.0), (13.0, 30.0)),
        nperseg: int = 250,
        noverlap: int = 125,
        epsilon: float = 1e-30,
    ) -> None:
        self.sfreq = sfreq
        self.bands = bands
        self.nperseg = nperseg
        self.noverlap = noverlap
        self.epsilon = epsilon

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "BandpowerFeatures":
        X = self._validate_X(X)
        self.n_channels_in_ = X.shape[1]
        self.n_times_in_ = X.shape[2]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = self._validate_X(X)
        if hasattr(self, "n_channels_in_") and X.shape[1] != self.n_channels_in_:
            raise ValueError(
                f"Expected {self.n_channels_in_} channels, received {X.shape[1]}."
            )

        n_times = X.shape[-1]
        segment_length = min(int(self.nperseg), n_times)
        if segment_length < 8:
            raise ValueError(
                "Epoch is too short for Welch bandpower estimation."
            )
        overlap = min(int(self.noverlap), segment_length - 1)

        freqs, psd = welch(
            X,
            fs=float(self.sfreq),
            window="hann",
            nperseg=segment_length,
            noverlap=overlap,
            detrend="constant",
            scaling="density",
            axis=-1,
        )
        # psd shape: (n_epochs, n_channels, n_frequencies), in V^2/Hz.

        band_features: list[np.ndarray] = []
        nyquist = float(self.sfreq) / 2.0
        for low_hz, high_hz in self.bands:
            if not (0 <= low_hz < high_hz <= nyquist):
                raise ValueError(
                    f"Invalid frequency band ({low_hz}, {high_hz}) for "
                    f"sampling rate {self.sfreq} Hz."
                )
            mask = (freqs >= low_hz) & (freqs <= high_hz)
            if int(mask.sum()) < 2:
                raise ValueError(
                    f"Not enough Welch frequency bins in {low_hz}-{high_hz} Hz. "
                    "Increase nperseg or check the epoch duration."
                )
            power = trapezoid(psd[..., mask], x=freqs[mask], axis=-1)
            # Convert integrated band power to a log/dB-like feature.
            band_features.append(
                10.0 * np.log10(np.maximum(power, self.epsilon))
            )

        # Each block has shape (epochs, channels); concatenate per band.
        return np.concatenate(band_features, axis=1)

    @staticmethod
    def _validate_X(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 3:
            raise ValueError(
                "Expected X with shape (n_epochs, n_channels, n_times); "
                f"received shape {X.shape}."
            )
        if X.shape[0] == 0 or X.shape[1] == 0 or X.shape[2] == 0:
            raise ValueError("X must not contain an empty dimension.")
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinite values.")
        return X


def get_package_version(package_name: str) -> str | None:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def load_and_validate_epochs(
    epochs_file: Path,
    *,
    expected_runs: int = EXPECTED_N_RUNS,
) -> tuple[mne.Epochs, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load Milestone-2 epochs and validate their structure/metadata."""
    if not epochs_file.exists():
        raise FileNotFoundError(
            f"Epochs file not found: {epochs_file}\n"
            "Run the reviewed Milestone-2 preprocessing script first."
        )

    epochs = mne.read_epochs(epochs_file, preload=True, verbose="ERROR")
    if epochs.metadata is None:
        raise ValueError(
            "Epochs contain no metadata. Required columns: subject, session, run, label."
        )

    required_columns = {"subject", "session", "run", "label"}
    missing_columns = required_columns - set(epochs.metadata.columns)
    if missing_columns:
        raise ValueError(
            f"Missing metadata columns: {sorted(missing_columns)}"
        )

    if len(epochs.ch_names) != EXPECTED_N_CHANNELS:
        raise ValueError(
            f"Expected {EXPECTED_N_CHANNELS} EEG channels, got {len(epochs.ch_names)}."
        )
    if not np.isclose(float(epochs.info["sfreq"]), EXPECTED_SFREQ_HZ):
        raise ValueError(
            f"Expected sampling rate {EXPECTED_SFREQ_HZ} Hz, "
            f"got {epochs.info['sfreq']} Hz."
        )

    metadata = epochs.metadata.reset_index(drop=True).copy()
    y = metadata["label"].astype(str).to_numpy()
    groups = metadata["run"].astype(str).to_numpy()

    observed_classes = set(np.unique(y))
    expected_classes = set(CLASS_ORDER)
    if observed_classes != expected_classes:
        raise ValueError(
            f"Expected classes {sorted(expected_classes)}, "
            f"found {sorted(observed_classes)}."
        )

    observed_runs = sorted(
        np.unique(groups), key=lambda value: (not value.isdigit(), value)
    )
    expected_run_names = {str(index) for index in range(expected_runs)}
    if set(observed_runs) != expected_run_names:
        raise ValueError(
            f"Expected run names {sorted(expected_run_names)}, found {observed_runs}."
        )

    # Every held-out run must contain all four classes; otherwise LOGO metrics
    # and their comparison could be misleading/incomplete.
    run_class_counts = pd.crosstab(
        metadata["run"].astype(str), metadata["label"].astype(str)
    )
    run_class_counts = run_class_counts.reindex(columns=CLASS_ORDER, fill_value=0)
    missing_per_run = run_class_counts.columns[
        (run_class_counts == 0).any(axis=0)
    ].tolist()
    if missing_per_run:
        raise ValueError(f"At least one run is missing classes: {missing_per_run}")

    print("=== INPUT VALIDATION ===")
    print(f"File: {epochs_file}")
    print(f"Epochs: {len(epochs)}")
    print(f"Data shape: {epochs.get_data().shape}")
    print(
        f"Channels: {len(epochs.ch_names)} | Sampling rate: {epochs.info['sfreq']} Hz"
    )
    print(f"Runs ({len(observed_runs)}): {observed_runs}")
    print("Class counts:")
    print(metadata["label"].value_counts().reindex(CLASS_ORDER).to_string())
    print("Run x class counts:")
    print(run_class_counts.to_string())

    return epochs, y, groups, metadata


def build_models(epochs: mne.Epochs, n_csp_components: int) -> dict[str, Pipeline]:
    """Create independent, fixed pipelines for the first baseline."""

    def make_lda() -> LinearDiscriminantAnalysis:
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")

    def make_svm() -> SVC:
        return SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
        )

    def make_csp() -> CSP:
        return CSP(
            n_components=n_csp_components,
            reg=None,
            log=True,
            norm_trace=False,
            info=epochs.info,
            component_order="mutual_info",
        )

    return {
        "bandpower_lda": Pipeline(
            [
                ("features", BandpowerFeatures()),
                ("scaler", StandardScaler()),
                ("classifier", make_lda()),
            ]
        ),
        "bandpower_svm": Pipeline(
            [
                ("features", BandpowerFeatures()),
                ("scaler", StandardScaler()),
                ("classifier", make_svm()),
            ]
        ),
        "csp_lda": Pipeline(
            [
                ("csp", make_csp()),
                ("scaler", StandardScaler()),
                ("classifier", make_lda()),
            ]
        ),
        "csp_svm": Pipeline(
            [
                ("csp", make_csp()),
                ("scaler", StandardScaler()),
                ("classifier", make_svm()),
            ]
        ),
    }


def evaluate_model_logo(
    model_name: str,
    estimator: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Evaluate a pipeline using one complete run as the test fold each time."""
    splitter = LeaveOneGroupOut()
    fold_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    all_true: list[str] = []
    all_pred: list[str] = []

    for fold_number, (train_idx, test_idx) in enumerate(
        splitter.split(X, y, groups=groups), start=1
    ):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        if train_groups.intersection(test_groups):
            raise RuntimeError(
                "Run leakage detected: train and test groups overlap."
            )
        if len(test_groups) != 1:
            raise RuntimeError(f"Expected one held-out run, found {test_groups}.")

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        missing_train_classes = set(CLASS_ORDER) - set(np.unique(y_train))
        missing_test_classes = set(CLASS_ORDER) - set(np.unique(y_test))
        if missing_train_classes or missing_test_classes:
            raise ValueError(
                f"Fold {fold_number} missing classes. "
                f"Train: {sorted(missing_train_classes)}, "
                f"test: {sorted(missing_test_classes)}"
            )

        # All learned preprocessing (CSP and scaling) is fitted only here.
        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)

        test_run = next(iter(test_groups))
        fold_rows.append(
            {
                "model": model_name,
                "fold": fold_number,
                "held_out_run": test_run,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "balanced_accuracy": float(
                    balanced_accuracy_score(y_test, y_pred)
                ),
                "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
            }
        )

        fold_metadata = metadata.iloc[test_idx].reset_index(drop=True)
        prediction_frames.append(
            pd.DataFrame(
                {
                    "model": model_name,
                    "epoch_index": test_idx,
                    "subject": fold_metadata["subject"].astype(str),
                    "session": fold_metadata["session"].astype(str),
                    "run": fold_metadata["run"].astype(str),
                    "trial_in_run": (
                        fold_metadata["trial_in_run"]
                        if "trial_in_run" in fold_metadata
                        else np.arange(len(test_idx))
                    ),
                    "true_label": y_test,
                    "predicted_label": y_pred,
                }
            )
        )
        all_true.extend(y_test.tolist())
        all_pred.extend(np.asarray(y_pred).tolist())

        print(
            f"  {model_name:16s} | fold {fold_number}/"
            f"{splitter.get_n_splits(groups=groups)} | held-out run {test_run} | "
            f"BA={balanced_accuracy_score(y_test, y_pred):.3f} | "
            f"Macro-F1={f1_score(y_test, y_pred, average='macro'):.3f}"
        )

    fold_df = pd.DataFrame(fold_rows)
    prediction_df = pd.concat(prediction_frames, ignore_index=True)
    cm = confusion_matrix(all_true, all_pred, labels=CLASS_ORDER)
    return fold_df, prediction_df, cm


def summarize_results(
    fold_df: pd.DataFrame, prediction_df: pd.DataFrame
) -> pd.DataFrame:
    """Produce fold mean/std and pooled out-of-fold metrics."""
    rows: list[dict[str, Any]] = []
    for model_name, model_folds in fold_df.groupby("model", sort=False):
        model_predictions = prediction_df[prediction_df["model"] == model_name]
        y_true = model_predictions["true_label"].to_numpy()
        y_pred = model_predictions["predicted_label"].to_numpy()
        rows.append(
            {
                "model": model_name,
                "mean_fold_accuracy": model_folds["accuracy"].mean(),
                "std_fold_accuracy": model_folds["accuracy"].std(ddof=1),
                "mean_fold_balanced_accuracy": model_folds[
                    "balanced_accuracy"
                ].mean(),
                "std_fold_balanced_accuracy": model_folds[
                    "balanced_accuracy"
                ].std(ddof=1),
                "mean_fold_macro_f1": model_folds["macro_f1"].mean(),
                "std_fold_macro_f1": model_folds["macro_f1"].std(ddof=1),
                "pooled_accuracy": accuracy_score(y_true, y_pred),
                "pooled_balanced_accuracy": balanced_accuracy_score(
                    y_true, y_pred
                ),
                "pooled_macro_f1": f1_score(y_true, y_pred, average="macro"),
            }
        )
    return pd.DataFrame(rows)


def save_confusion_matrices(
    confusion_matrices: dict[str, np.ndarray],
    output_dir: Path,
) -> None:
    """Save raw-count confusion matrices in one 2x2 figure and individual CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, (model_name, cm) in zip(axes.flat, confusion_matrices.items()):
        image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(model_name.replace("_", " ").title())
        ax.set_xticks(range(len(CLASS_ORDER)), CLASS_ORDER, rotation=35, ha="right")
        ax.set_yticks(range(len(CLASS_ORDER)), CLASS_ORDER)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        threshold = cm.max() / 2.0 if cm.size else 0.0
        for row in range(cm.shape[0]):
            for col in range(cm.shape[1]):
                ax.text(
                    col,
                    row,
                    str(cm[row, col]),
                    ha="center",
                    va="center",
                    color="white" if cm[row, col] > threshold else "black",
                )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        pd.DataFrame(cm, index=CLASS_ORDER, columns=CLASS_ORDER).to_csv(
            output_dir / f"confusion_matrix_{model_name}.csv",
            index_label="true_label",
        )
    fig.suptitle(
        "Leave-One-Run-Out confusion matrices (pooled out-of-fold predictions)"
    )
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_environment(
    output_dir: Path, epochs_file: Path, args: argparse.Namespace
) -> None:
    provenance = {
        "input_epochs_file": str(epochs_file),
        "evaluation": "Leave-One-Run-Out within one subject/session",
        "expected_classes": CLASS_ORDER,
        "n_csp_components": args.n_csp_components,
        "models": ["bandpower_lda", "bandpower_svm", "csp_lda", "csp_svm"],
        "bandpower": {
            "method": "Welch PSD followed by integration within frequency bands",
            "bands_hz": [[8.0, 13.0], [13.0, 30.0]],
            "nperseg_samples": 250,
            "noverlap_samples": 125,
            "feature_transform": "10 * log10(integrated_power)",
            "input_units": "Volt",
        },
        "csp": {
            "n_components": args.n_csp_components,
            "regularization": None,
            "transform_into": "average_power",
            "log": True,
            "multiclass": True,
        },
        "classifiers": {
            "lda": {"solver": "lsqr", "shrinkage": "auto"},
            "svm": {
                "kernel": "rbf",
                "C": 1.0,
                "gamma": "scale",
                "class_weight": "balanced",
            },
        },
        "scaling": "StandardScaler fitted within each training fold via Pipeline",
        "environment": {
            "python": platform.python_version(),
            "mne": mne.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": get_package_version("matplotlib"),
        },
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classical ML baselines for preprocessed BCI IV 2a EEG epochs."
    )
    parser.add_argument(
        "--epochs-file",
        type=Path,
        default=Path("data/processed/sub-01_ses-0train_epo.fif"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/classical/sub-01_ses-0train"),
    )
    parser.add_argument("--expected-runs", type=int, default=EXPECTED_N_RUNS)
    parser.add_argument("--n-csp-components", type=int, default=4)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.n_csp_components < 2 or args.n_csp_components > EXPECTED_N_CHANNELS:
        raise ValueError(
            f"n-csp-components must be between 2 and {EXPECTED_N_CHANNELS}."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    epochs, y, groups, metadata = load_and_validate_epochs(
        args.epochs_file, expected_runs=args.expected_runs
    )
    X = epochs.get_data(copy=True)

    models = build_models(epochs, args.n_csp_components)
    fold_results: list[pd.DataFrame] = []
    prediction_results: list[pd.DataFrame] = []
    confusion_matrices: dict[str, np.ndarray] = {}

    print("\n=== LEAVE-ONE-RUN-OUT EVALUATION ===")
    print(
        f"{len(np.unique(groups))} folds: each fold holds out one complete run. "
        "With 48 retained trials per run, that is 240 train / 48 test epochs per fold."
    )
    for model_name, estimator in models.items():
        fold_df, prediction_df, cm = evaluate_model_logo(
            model_name, estimator, X, y, groups, metadata
        )
        fold_results.append(fold_df)
        prediction_results.append(prediction_df)
        confusion_matrices[model_name] = cm

    all_folds = pd.concat(fold_results, ignore_index=True)
    all_predictions = pd.concat(prediction_results, ignore_index=True)
    summary = summarize_results(all_folds, all_predictions)

    all_folds.to_csv(args.output_dir / "fold_metrics.csv", index=False)
    all_predictions.to_csv(
        args.output_dir / "out_of_fold_predictions.csv", index=False
    )
    summary.to_csv(args.output_dir / "summary_metrics.csv", index=False)
    save_confusion_matrices(confusion_matrices, args.output_dir)
    save_environment(args.output_dir, args.epochs_file, args)

    print("\n=== SUMMARY (fold mean/std and pooled out-of-fold metrics) ===")
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved results to: {args.output_dir.resolve()}")
    print("Interpretation note: these are within-subject, held-out-run results;")
    print("they are not subject-independent / LOSO-subject results.")


if __name__ == "__main__":
    main()
