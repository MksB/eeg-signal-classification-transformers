#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Milestone 3.1.2: cross-subject descriptive CSP-pattern comparison.

Fits the same full-session descriptive CSP model separately for each subject
on 0train, aligns the four selected spatial patterns across subjects while
accounting for permutation and sign ambiguity, and exports group-level
visualizations and auditable CSV/JSON tables.

IMPORTANT
---------
* These full-session CSP fits are for interpretation only. They do NOT
  replace or contribute to the Leave-One-Run-Out (LOGO) performance estimates.
* In MNE 1.11, each CSP component pattern is stored as a row (component x
  channel). This script selects patterns_[:n_components, :].T to obtain the
  channel x component representation used by the alignment functions.
* Cross-subject component matching is based on absolute Pearson correlation
  between mean-centred, unit-L2-normalized sensor topographies, with a
  one-to-one Hungarian assignment. Signs are aligned to a data-driven medoid
  subject. The resulting group component labels are matching labels, not
  physiological class labels.
* Low matching correlations indicate weak correspondence. Because the
  Hungarian algorithm always returns a complete assignment, matched labels
  must never be interpreted as proof that the components are equivalent.

Expected files:
    data/processed/sub-01_ses-0train_epo.fif
    ...
    data/processed/sub-09_ses-0train_epo.fif

Example (Colab shell):
    !python milestone3_1_2_csp_group_interpretability.py \\
      --epochs-dir data/processed \\
      --output-dir results/milestone3_1_2

Notebook alternative:
    main(["--epochs-dir", "data/processed",
          "--output-dir", "results/milestone3_1_2"])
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
from scipy.optimize import linear_sum_assignment
from mne.decoding import CSP

CLASS_ORDER = ["left_hand", "right_hand", "feet", "tongue"]
EXPECTED_N_CHANNELS = 22
EXPECTED_SFREQ_HZ = 250.0
EXPECTED_N_RUNS = 6
EXPECTED_TRIALS_PER_CLASS_PER_RUN = 12
EXPECTED_EPOCHS = EXPECTED_N_RUNS * EXPECTED_TRIALS_PER_CLASS_PER_RUN * len(CLASS_ORDER)
N_CSP_COMPONENTS_DEFAULT = 4


def _package_version(package_name: str) -> str | None:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def _validate_positions(info: mne.Info, subject: int) -> None:
    """Require finite, non-zero EEG sensor locations for topographic plots."""
    locs = np.asarray([ch["loc"][:3] for ch in info["chs"]], dtype=float)
    if locs.shape != (len(info["ch_names"]), 3):
        raise ValueError(f"Subject {subject:02d}: unexpected sensor-location shape {locs.shape}.")
    if not np.isfinite(locs).all() or np.any(np.linalg.norm(locs, axis=1) <= 0):
        raise ValueError(
            f"Subject {subject:02d}: one or more EEG channels have missing/invalid 3-D "
            "sensor positions. Ensure the Milestone-2 Epochs include the correct montage."
        )


def load_subject_epochs(
    epochs_file: Path,
    subject: int,
    reference_channel_names: list[str] | None = None,
) -> tuple[mne.Epochs, np.ndarray, pd.DataFrame]:
    """Load and strictly validate one subject's 0train Epochs."""
    if not epochs_file.exists():
        raise FileNotFoundError(f"Missing Epochs file: {epochs_file}")

    epochs = mne.read_epochs(epochs_file, preload=True, verbose="ERROR")
    if epochs.metadata is None:
        raise ValueError(f"Subject {subject:02d}: Epochs have no metadata.")

    required = {"subject", "session", "run", "label"}
    missing = required - set(epochs.metadata.columns)
    if missing:
        raise ValueError(f"Subject {subject:02d}: missing metadata columns {sorted(missing)}.")

    if len(epochs.ch_names) != EXPECTED_N_CHANNELS:
        raise ValueError(
            f"Subject {subject:02d}: expected {EXPECTED_N_CHANNELS} channels, got {len(epochs.ch_names)}."
        )
    channel_types = [mne.channel_type(epochs.info, i) for i in range(len(epochs.ch_names))]
    if any(ch_type != "eeg" for ch_type in channel_types):
        raise ValueError(f"Subject {subject:02d}: all selected channels must be EEG; got {channel_types}.")
    if not np.isclose(float(epochs.info["sfreq"]), EXPECTED_SFREQ_HZ):
        raise ValueError(
            f"Subject {subject:02d}: expected {EXPECTED_SFREQ_HZ} Hz, got {epochs.info['sfreq']} Hz."
        )

    metadata = epochs.metadata.reset_index(drop=True).copy()
    subject_values = pd.to_numeric(metadata["subject"], errors="coerce").dropna().unique()
    if len(subject_values) != 1 or int(subject_values[0]) != subject:
        raise ValueError(
            f"Subject {subject:02d}: metadata subject values do not match the file name: {subject_values}."
        )
    session_values = metadata["session"].astype(str).unique().tolist()
    if session_values != ["0train"]:
        raise ValueError(f"Subject {subject:02d}: expected only session '0train', found {session_values}.")

    labels = metadata["label"].astype(str).to_numpy()
    if set(np.unique(labels)) != set(CLASS_ORDER):
        raise ValueError(
            f"Subject {subject:02d}: expected labels {CLASS_ORDER}, found {sorted(np.unique(labels))}."
        )

    runs = metadata["run"].astype(str)
    expected_runs = {str(i) for i in range(EXPECTED_N_RUNS)}
    if set(runs.unique()) != expected_runs:
        raise ValueError(
            f"Subject {subject:02d}: expected runs {sorted(expected_runs)}, found {sorted(runs.unique())}."
        )

    # The reviewed Milestone-2 pipeline retained all 48 trials per run.
    # A mismatch is stopped explicitly rather than silently changing the data design.
    if len(epochs) != EXPECTED_EPOCHS:
        raise ValueError(
            f"Subject {subject:02d}: expected {EXPECTED_EPOCHS} epochs, got {len(epochs)}. "
            "Check the Milestone-2 rejection log and do not silently proceed with a different trial set."
        )
    class_counts = metadata["label"].value_counts().reindex(CLASS_ORDER, fill_value=0)
    if not (class_counts == EXPECTED_N_RUNS * EXPECTED_TRIALS_PER_CLASS_PER_RUN).all():
        raise ValueError(
            f"Subject {subject:02d}: unexpected total class counts:\n{class_counts.to_string()}"
        )
    run_class_counts = pd.crosstab(runs, metadata["label"].astype(str)).reindex(
        index=sorted(expected_runs, key=int), columns=CLASS_ORDER, fill_value=0
    )
    if not (run_class_counts == EXPECTED_TRIALS_PER_CLASS_PER_RUN).all().all():
        raise ValueError(
            f"Subject {subject:02d}: expected {EXPECTED_TRIALS_PER_CLASS_PER_RUN} trials per class/run; "
            f"found:\n{run_class_counts.to_string()}"
        )

    if reference_channel_names is not None:
        if set(epochs.ch_names) != set(reference_channel_names):
            missing_channels = sorted(set(reference_channel_names) - set(epochs.ch_names))
            extra_channels = sorted(set(epochs.ch_names) - set(reference_channel_names))
            raise ValueError(
                f"Subject {subject:02d}: channel set differs from Subject 1. "
                f"Missing={missing_channels}; extra={extra_channels}."
            )
        epochs.reorder_channels(reference_channel_names)

    _validate_positions(epochs.info, subject)
    X = epochs.get_data(copy=True)
    if not np.isfinite(X).all():
        raise ValueError(f"Subject {subject:02d}: Epoch data contains NaN or infinite values.")

    print(
        f"Validated Subject {subject:02d}: {len(epochs)} epochs, "
        f"{len(epochs.ch_names)} EEG channels, {epochs.info['sfreq']} Hz, "
        f"runs={sorted(runs.unique(), key=int)}"
    )
    return epochs, labels, metadata


def fit_subject_csp(
    epochs: mne.Epochs,
    labels: np.ndarray,
    subject: int,
    n_components: int,
) -> tuple[CSP, np.ndarray, np.ndarray]:
    """Fit descriptive full-0train CSP; return model, channel x component maps and log-power."""
    csp = CSP(
        n_components=n_components,
        reg=None,
        log=True,
        norm_trace=False,
        info=epochs.info,
        component_order="mutual_info",
    )
    X = epochs.get_data(copy=True)
    csp.fit(X, labels)

    patterns = np.asarray(csp.patterns_)
    filters = np.asarray(csp.filters_)
    # MNE 1.11 CSP stores each component pattern as a row (components x channels).
    # The selected rows are transposed below into a channel x component matrix
    # for cross-subject handling. This explicit convention is important because
    # the full-rank 22x22 matrix is square and shape alone cannot reveal axes.
    expected_shape = (len(epochs.ch_names), len(epochs.ch_names))
    if patterns.ndim != 2 or patterns.shape != expected_shape:
        raise ValueError(
            f"Subject {subject:02d}: expected MNE patterns_ shape {expected_shape} "
            f"(components x channels), received {patterns.shape}."
        )
    if filters.ndim != 2 or filters.shape != expected_shape:
        raise ValueError(
            f"Subject {subject:02d}: expected filters_ shape {expected_shape}, received {filters.shape}."
        )
    # In the MNE CSP implementation used here, patterns_ is the pseudoinverse
    # of filters_.T and is stored component-first. This identity is an explicit
    # orientation/version guard for the square full-rank matrix.
    patterns_from_filters = np.linalg.pinv(filters.T)
    if not np.allclose(patterns, patterns_from_filters, rtol=1e-7, atol=1e-12):
        raise RuntimeError(
            f"Subject {subject:02d}: CSP pattern orientation/definition differs from the "
            "expected MNE implementation identity patterns_ == pinv(filters_.T). "
            "Check the installed MNE version before interpreting topographies."
        )
    if n_components > patterns.shape[0]:
        raise ValueError(
            f"Subject {subject:02d}: requested {n_components} components but patterns_ has "
            f"only {patterns.shape[0]} rows."
        )

    # MNE CSP pattern rows are components; transpose to channels x components.
    selected_patterns = patterns[:n_components, :].T.copy()
    if not np.isfinite(selected_patterns).all():
        raise ValueError(f"Subject {subject:02d}: CSP patterns contain non-finite values.")

    component_log_power = csp.transform(X)
    if component_log_power.shape != (len(epochs), n_components):
        raise ValueError(
            f"Subject {subject:02d}: unexpected CSP transform shape {component_log_power.shape}."
        )
    return csp, selected_patterns, component_log_power


def normalize_topographies(patterns: np.ndarray, subject: int) -> np.ndarray:
    """Mean-centre and unit-L2-normalize each sensor topography column."""
    normalized = np.empty_like(patterns, dtype=float)
    for comp in range(patterns.shape[1]):
        values = np.asarray(patterns[:, comp], dtype=float)
        centered = values - values.mean()
        norm = float(np.linalg.norm(centered))
        if not np.isfinite(norm) or norm <= np.finfo(float).eps:
            raise ValueError(
                f"Subject {subject:02d}, component {comp + 1}: constant/zero pattern; "
                "topographic correlation is undefined."
            )
        normalized[:, comp] = centered / norm
    return normalized


def _optimal_match_similarity(patterns_a: np.ndarray, patterns_b: np.ndarray) -> float:
    """Mean absolute Pearson correlation after optimal one-to-one component matching."""
    corr = patterns_a.T @ patterns_b
    rows, cols = linear_sum_assignment(-np.abs(corr))
    return float(np.mean(np.abs(corr[rows, cols])))


def choose_medoid_subject(
    subject_ids: list[int], normalized_patterns: dict[int, np.ndarray]
) -> tuple[int, pd.DataFrame, pd.DataFrame]:
    """Choose the subject with highest mean pairwise optimal pattern similarity."""
    n_subjects = len(subject_ids)
    matrix = np.eye(n_subjects, dtype=float)
    for i in range(n_subjects):
        for j in range(i + 1, n_subjects):
            similarity = _optimal_match_similarity(
                normalized_patterns[subject_ids[i]], normalized_patterns[subject_ids[j]]
            )
            matrix[i, j] = similarity
            matrix[j, i] = similarity
    off_diagonal_means = (matrix.sum(axis=1) - 1.0) / max(n_subjects - 1, 1)
    medoid_idx = int(np.argmax(off_diagonal_means))  # deterministic first maximum
    medoid_subject = subject_ids[medoid_idx]

    similarity_df = pd.DataFrame(matrix, index=subject_ids, columns=subject_ids)
    similarity_df.index.name = "subject"
    summary_df = pd.DataFrame(
        {
            "subject": subject_ids,
            "mean_pairwise_matched_abs_correlation": off_diagonal_means,
            "selected_as_medoid": [sid == medoid_subject for sid in subject_ids],
        }
    )
    return medoid_subject, similarity_df, summary_df


def align_to_medoid(
    subject_ids: list[int],
    normalized_patterns: dict[int, np.ndarray],
    medoid_subject: int,
) -> tuple[dict[int, np.ndarray], pd.DataFrame]:
    """Align component order and sign to the selected medoid subject."""
    reference = normalized_patterns[medoid_subject]
    n_components = reference.shape[1]
    aligned: dict[int, np.ndarray] = {}
    assignment_rows: list[dict[str, Any]] = []

    for subject in subject_ids:
        subject_patterns = normalized_patterns[subject]
        if subject == medoid_subject:
            mapping = np.arange(n_components)
            signed_correlations = np.ones(n_components, dtype=float)
        else:
            corr = reference.T @ subject_patterns
            ref_indices, subject_indices = linear_sum_assignment(-np.abs(corr))
            mapping = np.full(n_components, -1, dtype=int)
            signed_correlations = np.full(n_components, np.nan, dtype=float)
            for ref_idx, subject_idx in zip(ref_indices, subject_indices):
                mapping[ref_idx] = subject_idx
                signed_correlations[ref_idx] = corr[ref_idx, subject_idx]
            if (mapping < 0).any() or not np.isfinite(signed_correlations).all():
                raise RuntimeError(f"Subject {subject:02d}: incomplete component alignment.")

        aligned_patterns = np.empty_like(reference)
        for group_component in range(n_components):
            raw_component = int(mapping[group_component])
            signed_corr = float(signed_correlations[group_component])
            sign = 1.0 if signed_corr >= 0 else -1.0
            aligned_patterns[:, group_component] = subject_patterns[:, raw_component] * sign
            assignment_rows.append(
                {
                    "subject": subject,
                    "group_component": group_component + 1,
                    "subject_component_original_order": raw_component + 1,
                    "signed_pearson_correlation_to_medoid": signed_corr,
                    "absolute_pearson_correlation_to_medoid": abs(signed_corr),
                    "sign_multiplier_applied": int(sign),
                    "medoid_subject": medoid_subject,
                }
            )
        aligned[subject] = aligned_patterns

    return aligned, pd.DataFrame(assignment_rows)


def _plot_subject_raw_patterns(
    patterns_channel_by_component: np.ndarray,
    info: mne.Info,
    subject: int,
    output_dir: Path,
) -> None:
    """Plot the four raw pattern vectors using the verified component-row mapping."""
    n_components = patterns_channel_by_component.shape[1]
    shared_limit = float(np.max(np.abs(patterns_channel_by_component)))
    if not np.isfinite(shared_limit) or shared_limit <= 0:
        raise ValueError(f"Subject {subject:02d}: raw patterns have no finite non-zero values.")

    fig, axes = plt.subplots(1, n_components, figsize=(4.0 * n_components, 4.2), squeeze=False)
    last_image = None
    for comp in range(n_components):
        last_image, _ = mne.viz.plot_topomap(
            patterns_channel_by_component[:, comp],
            info,
            axes=axes[0, comp],
            show=False,
            contours=5,
            cmap="RdBu_r",
            vlim=(-shared_limit, shared_limit),
        )
        axes[0, comp].set_title(f"CSP component {comp + 1}")
    fig.suptitle(
        f"Subject {subject:02d}: CSP spatial patterns (original component order)\n"
        "MNE patterns_ rows selected and transposed; shared scale within subject",
        y=1.04,
    )
    if last_image is not None:
        fig.colorbar(
            last_image,
            ax=axes.ravel().tolist(),
            shrink=0.75,
            label="Pattern coefficient (arbitrary scale)",
        )
    fig.savefig(
        output_dir / f"sub-{subject:02d}_csp_patterns_raw.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


def _plot_subject_aligned_grid(
    subject_ids: list[int],
    aligned_patterns: dict[int, np.ndarray],
    infos: dict[int, mne.Info],
    output_dir: Path,
) -> float:
    """Plot all subjects x medoid-aligned components on one shared colour scale."""
    n_subjects = len(subject_ids)
    n_components = next(iter(aligned_patterns.values())).shape[1]
    all_values = np.concatenate([aligned_patterns[s].ravel() for s in subject_ids])
    shared_limit = float(np.max(np.abs(all_values)))
    if not np.isfinite(shared_limit) or shared_limit <= 0:
        raise ValueError("Aligned normalized patterns have no finite non-zero values.")

    fig, axes = plt.subplots(
        n_subjects,
        n_components,
        figsize=(3.15 * n_components, 2.55 * n_subjects),
        squeeze=False,
    )
    last_image = None
    for row, subject in enumerate(subject_ids):
        for col in range(n_components):
            last_image, _ = mne.viz.plot_topomap(
                aligned_patterns[subject][:, col],
                infos[subject],
                axes=axes[row, col],
                show=False,
                contours=4,
                cmap="RdBu_r",
                vlim=(-shared_limit, shared_limit),
                sensors=True,
            )
            if row == 0:
                axes[row, col].set_title(f"Group-matched component {col + 1}")
            if col == 0:
                axes[row, col].set_ylabel(f"Subject {subject:02d}", rotation=90, labelpad=14)

    fig.suptitle(
        "CSP topographies across nine subjects\n"
        "Components matched to medoid; each map mean-centred and unit-L2-normalized",
        y=1.002,
    )
    if last_image is not None:
        fig.colorbar(
            last_image,
            ax=axes.ravel().tolist(),
            shrink=0.72,
            label="Normalized pattern value",
            pad=0.02,
        )
    fig.savefig(output_dir / "all_subjects_aligned_csp_topomaps.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return shared_limit


def _plot_group_mean_and_sd(
    group_mean: np.ndarray,
    group_sd: np.ndarray,
    info: mne.Info,
    output_dir: Path,
    shared_limit: float,
) -> None:
    n_components = group_mean.shape[1]
    fig, axes = plt.subplots(1, n_components, figsize=(4.0 * n_components, 4.2), squeeze=False)
    last_image = None
    for comp in range(n_components):
        last_image, _ = mne.viz.plot_topomap(
            group_mean[:, comp],
            info,
            axes=axes[0, comp],
            show=False,
            contours=5,
            cmap="RdBu_r",
            vlim=(-shared_limit, shared_limit),
        )
        axes[0, comp].set_title(f"Group mean – component {comp + 1}")
    fig.suptitle(
        "Mean aligned CSP topographies across subjects\n"
        "Descriptive mean of subject-normalized patterns (n=9)",
        y=1.04,
    )
    if last_image is not None:
        fig.colorbar(last_image, ax=axes.ravel().tolist(), shrink=0.75, label="Mean normalized pattern")
    fig.savefig(output_dir / "group_mean_csp_topomaps.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    sd_limit = float(np.max(group_sd))
    if not np.isfinite(sd_limit) or sd_limit <= 0:
        sd_limit = 1.0
    fig, axes = plt.subplots(1, n_components, figsize=(4.0 * n_components, 4.2), squeeze=False)
    last_image = None
    for comp in range(n_components):
        last_image, _ = mne.viz.plot_topomap(
            group_sd[:, comp],
            info,
            axes=axes[0, comp],
            show=False,
            contours=5,
            cmap="viridis",
            vlim=(0.0, sd_limit),
        )
        axes[0, comp].set_title(f"Between-subject SD – component {comp + 1}")
    fig.suptitle(
        "Between-subject dispersion of aligned CSP topographies\n"
        "SD across nine normalized subject maps; descriptive, not a confidence interval",
        y=1.04,
    )
    if last_image is not None:
        fig.colorbar(last_image, ax=axes.ravel().tolist(), shrink=0.75, label="Between-subject SD")
    fig.savefig(output_dir / "group_sd_csp_topomaps.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_pairwise_similarity(similarity: pd.DataFrame, output_dir: Path) -> None:
    values = similarity.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    image = ax.imshow(values, vmin=0.0, vmax=1.0, cmap="viridis")
    ax.set_xticks(np.arange(len(similarity.columns)), [f"S{x:02d}" for x in similarity.columns])
    ax.set_yticks(np.arange(len(similarity.index)), [f"S{x:02d}" for x in similarity.index])
    ax.set_xlabel("Subject")
    ax.set_ylabel("Subject")
    ax.set_title("Pairwise CSP-topography similarity\nMean absolute correlation after optimal 4-component matching")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", color="white" if values[i, j] < 0.55 else "black", fontsize=8)
    fig.colorbar(image, ax=ax, label="Mean matched |Pearson r|")
    fig.tight_layout()
    fig.savefig(output_dir / "pairwise_csp_topography_similarity.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_group_interpretability(
    epochs_dir: Path,
    output_dir: Path,
    subject_ids: list[int],
    n_components: int,
) -> None:
    if len(subject_ids) < 3:
        raise ValueError("At least three subjects are required for a meaningful medoid-based group comparison.")
    if len(set(subject_ids)) != len(subject_ids):
        raise ValueError("Subject list contains duplicates.")
    if any(s < 1 or s > 9 for s in subject_ids):
        raise ValueError("Subject IDs must be integers from 1 to 9.")

    output_dir.mkdir(parents=True, exist_ok=True)
    individual_dir = output_dir / "individual_raw_patterns"
    individual_dir.mkdir(parents=True, exist_ok=True)

    infos: dict[int, mne.Info] = {}
    labels_by_subject: dict[int, np.ndarray] = {}
    metadata_by_subject: dict[int, pd.DataFrame] = {}
    raw_patterns: dict[int, np.ndarray] = {}
    raw_component_power: dict[int, np.ndarray] = {}

    reference_channels: list[str] | None = None
    for subject in subject_ids:
        epochs_file = epochs_dir / f"sub-{subject:02d}_ses-0train_epo.fif"
        epochs, labels, metadata = load_subject_epochs(
            epochs_file, subject, reference_channel_names=reference_channels
        )
        if reference_channels is None:
            reference_channels = list(epochs.ch_names)
        csp, patterns, component_power = fit_subject_csp(
            epochs, labels, subject, n_components
        )

        infos[subject] = epochs.info.copy()
        labels_by_subject[subject] = labels
        metadata_by_subject[subject] = metadata
        raw_patterns[subject] = patterns
        raw_component_power[subject] = component_power

        _plot_subject_raw_patterns(patterns, epochs.info, subject, individual_dir)
        raw_rows = []
        for channel_idx, channel_name in enumerate(epochs.ch_names):
            for component_idx in range(n_components):
                raw_rows.append(
                    {
                        "subject": subject,
                        "channel": channel_name,
                        "subject_component_original_order": component_idx + 1,
                        "pattern_value": float(patterns[channel_idx, component_idx]),
                    }
                )
        pd.DataFrame(raw_rows).to_csv(
            output_dir / f"sub-{subject:02d}_csp_patterns_channels_by_components.csv", index=False
        )

    normalized_patterns = {
        subject: normalize_topographies(raw_patterns[subject], subject)
        for subject in subject_ids
    }

    medoid_subject, similarity_df, medoid_summary = choose_medoid_subject(
        subject_ids, normalized_patterns
    )
    aligned_patterns, assignment_df = align_to_medoid(
        subject_ids, normalized_patterns, medoid_subject
    )

    # Group summaries are computed on normalized, sign-aligned maps so subjects
    # with larger numerical pattern scales do not dominate the average.
    stack = np.stack([aligned_patterns[s] for s in subject_ids], axis=0)
    group_mean = stack.mean(axis=0)
    group_sd = stack.std(axis=0, ddof=1)
    medoid_info = infos[medoid_subject]

    shared_limit = _plot_subject_aligned_grid(subject_ids, aligned_patterns, infos, output_dir)
    _plot_group_mean_and_sd(group_mean, group_sd, medoid_info, output_dir, shared_limit)
    _plot_pairwise_similarity(similarity_df, output_dir)

    similarity_df.to_csv(output_dir / "pairwise_csp_topography_similarity.csv")
    medoid_summary.to_csv(output_dir / "subject_medoid_similarity_summary.csv", index=False)
    assignment_df.to_csv(output_dir / "subject_component_alignment.csv", index=False)

    # Store normalized maps after matching for a transparent audit trail.
    aligned_rows: list[dict[str, Any]] = []
    for subject in subject_ids:
        subject_assignment = assignment_df[assignment_df["subject"] == subject].set_index("group_component")
        for channel_idx, channel_name in enumerate(reference_channels or []):
            for group_component in range(n_components):
                aligned_rows.append(
                    {
                        "subject": subject,
                        "channel": channel_name,
                        "group_component": group_component + 1,
                        "subject_component_original_order": int(
                            subject_assignment.loc[group_component + 1, "subject_component_original_order"]
                        ),
                        "aligned_normalized_pattern": float(
                            aligned_patterns[subject][channel_idx, group_component]
                        ),
                    }
                )
    pd.DataFrame(aligned_rows).to_csv(
        output_dir / "all_subjects_aligned_normalized_patterns.csv", index=False
    )

    mean_df = pd.DataFrame(
        group_mean,
        index=reference_channels,
        columns=[f"group_component_{i + 1}" for i in range(n_components)],
    )
    mean_df.to_csv(output_dir / "group_mean_normalized_patterns.csv", index_label="channel")
    sd_df = pd.DataFrame(
        group_sd,
        index=reference_channels,
        columns=[f"group_component_{i + 1}" for i in range(n_components)],
    )
    sd_df.to_csv(output_dir / "group_sd_normalized_patterns.csv", index_label="channel")

    # Class-conditional average log power, re-ordered by the cross-subject match.
    class_power_rows: list[dict[str, Any]] = []
    per_run_power_rows: list[dict[str, Any]] = []
    for subject in subject_ids:
        subject_assignment = assignment_df[assignment_df["subject"] == subject].set_index("group_component")
        labels = labels_by_subject[subject]
        metadata = metadata_by_subject[subject]
        power = raw_component_power[subject]
        for group_component in range(n_components):
            raw_component = int(
                subject_assignment.loc[group_component + 1, "subject_component_original_order"]
            ) - 1
            values = power[:, raw_component]
            for label in CLASS_ORDER:
                selected = values[labels == label]
                class_power_rows.append(
                    {
                        "subject": subject,
                        "group_component": group_component + 1,
                        "subject_component_original_order": raw_component + 1,
                        "class": label,
                        "n_epochs": int(len(selected)),
                        "mean_log_power": float(np.mean(selected)),
                        "sd_log_power": float(np.std(selected, ddof=1)),
                        "median_log_power": float(np.median(selected)),
                    }
                )
            for run in sorted(metadata["run"].astype(str).unique(), key=int):
                for label in CLASS_ORDER:
                    selection = (metadata["run"].astype(str).to_numpy() == run) & (labels == label)
                    selected = values[selection]
                    per_run_power_rows.append(
                        {
                            "subject": subject,
                            "group_component": group_component + 1,
                            "subject_component_original_order": raw_component + 1,
                            "run": run,
                            "class": label,
                            "n_epochs": int(len(selected)),
                            "mean_log_power": float(np.mean(selected)),
                            "sd_log_power": float(np.std(selected, ddof=1)),
                        }
                    )
    pd.DataFrame(class_power_rows).to_csv(output_dir / "component_power_by_class.csv", index=False)
    pd.DataFrame(per_run_power_rows).to_csv(output_dir / "component_power_by_run_and_class.csv", index=False)

    config: dict[str, Any] = {
        "milestone": "3.1.2",
        "dataset": "BNCI2014_001 / BCI Competition IV Dataset 2a",
        "subjects": subject_ids,
        "session": "0train",
        "n_epochs_per_subject": EXPECTED_EPOCHS,
        "n_channels": EXPECTED_N_CHANNELS,
        "sampling_rate_hz": EXPECTED_SFREQ_HZ,
        "class_order": CLASS_ORDER,
        "runs": list(range(EXPECTED_N_RUNS)),
        "csp": {
            "n_components": n_components,
            "reg": None,
            "log": True,
            "norm_trace": False,
            "component_order": "mutual_info",
            "fit_scope": "all 0train epochs separately within each subject",
            "patterns_attribute_orientation": "components x channels; one component per row",
            "orientation_identity_checked": "patterns_ == np.linalg.pinv(filters_.T)",
            "selected_pattern_slice": f"patterns_[:{n_components}, :].T (channels x components for this analysis)",
        },
        "cross_subject_alignment": {
            "normalization": "per map: subtract channel mean, then unit L2 norm",
            "similarity": "Pearson correlation across the 22 EEG channels",
            "matching": "Hungarian one-to-one assignment maximizing absolute correlation",
            "sign_handling": "flip sign to match the medoid component orientation",
            "reference": "medoid subject maximizing mean pairwise matched absolute correlation",
            "selected_medoid_subject": medoid_subject,
            "interpretation": "matched labels are descriptive correspondence labels, not class labels",
        },
        "fit_scope_note": "full-session descriptive fits; not used for CV scoring",
        "statistical_scope": "descriptive only; no inferential p-values or confidence intervals",
        "performance_evaluation": "not performed here; see Milestone 3 LOGO benchmark outputs",
        "versions": {
            "python": platform.python_version(),
            "mne": mne.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": _package_version("scikit-learn"),
            "matplotlib": _package_version("matplotlib"),
        },
    }
    (output_dir / "milestone3_1_2_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== MILESTONE 3.1.2 COMPLETE ===")
    print(f"Subjects: {subject_ids}")
    print(f"Medoid subject for component alignment: {medoid_subject:02d}")
    print("Mean pairwise matched topographic similarity:")
    print(medoid_summary.round(3).to_string(index=False))
    print("\nComponent matches to medoid (absolute correlation):")
    print(
        assignment_df[["subject", "group_component", "subject_component_original_order", "absolute_pearson_correlation_to_medoid"]]
        .round(3)
        .to_string(index=False)
    )
    print(f"\nResults saved to: {output_dir.resolve()}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Milestone 3.1.2: group-level CSP pattern interpretability across subjects."
    )
    parser.add_argument("--epochs-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/milestone3_1_2"))
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    parser.add_argument("--n-csp-components", type=int, default=N_CSP_COMPONENTS_DEFAULT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not 2 <= args.n_csp_components <= EXPECTED_N_CHANNELS:
        raise ValueError(f"--n-csp-components must be between 2 and {EXPECTED_N_CHANNELS}.")
    run_group_interpretability(
        epochs_dir=args.epochs_dir,
        output_dir=args.output_dir,
        subject_ids=args.subjects,
        n_components=args.n_csp_components,
    )


if __name__ == "__main__":
    main()
