#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reproducible preprocessing for BCI Competition IV Dataset 2a.

Example (terminal / a separate Colab cell):
    python preprocessing.py --subject 1 --session 0train

Example (call from a notebook cell):
    main(["--subject", "1", "--session", "0train"])

The script filters each run independently, extracts the four motor-imagery
classes, and stores original run/trial metadata before epoch rejection.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Sequence

import mne
import numpy as np
import pandas as pd
from moabb.datasets import BNCI2014_001

CLASS_EVENT_ID: dict[str, int] = {
    "left_hand": 1,
    "right_hand": 2,
    "feet": 3,
    "tongue": 4,
}

EXPECTED_SFREQ_HZ = 250.0
EXPECTED_N_EEG_CHANNELS = 22
EXPECTED_RUN_NAMES = {str(i) for i in range(6)}
EXPECTED_TRIALS_PER_RUN = 48
EXPECTED_TRIALS_PER_CLASS_PER_RUN = 12


def package_version(distribution_name: str) -> str | None:
    """Return an installed distribution version, or None if unavailable."""
    try:
        return version(distribution_name)
    except PackageNotFoundError:
        return None


def load_session_runs(subject: int, session: str) -> dict[str, mne.io.BaseRaw]:
    """Load and validate all six raw runs for one subject/session."""
    if not 1 <= subject <= 9:
        raise ValueError("subject must be between 1 and 9 for BNCI2014_001")

    dataset = BNCI2014_001()
    all_data = dataset.get_data(subjects=[subject])
    if subject not in all_data:
        raise KeyError(f"Subject {subject} was not returned by MOABB")

    sessions = all_data[subject]
    if session not in sessions:
        raise KeyError(
            f"Session '{session}' not found. Available sessions: {list(sessions.keys())}"
        )

    source_runs = sessions[session]
    if not source_runs:
        raise RuntimeError(f"No runs found for subject {subject}, session {session}")

    runs = {str(name): raw.copy() for name, raw in source_runs.items()}
    actual_names = set(runs)
    if actual_names != EXPECTED_RUN_NAMES:
        missing = sorted(EXPECTED_RUN_NAMES - actual_names)
        unexpected = sorted(actual_names - EXPECTED_RUN_NAMES)
        raise RuntimeError(
            "Unexpected run set for BNCI2014_001. "
            f"Expected six runs {sorted(EXPECTED_RUN_NAMES)}, got {sorted(actual_names)}. "
            f"Missing: {missing}; unexpected: {unexpected}"
        )

    # Stable numeric ordering: 0, 1, ..., 5.
    runs = {name: runs[name] for name in sorted(runs, key=int)}
    print(
        f"Subject {subject} | session {session} | "
        f"validated {len(runs)} runs: {list(runs.keys())}"
    )
    return runs


def _validate_preprocessing_parameters(
    sfreq: float, l_freq: float, h_freq: float, tmin: float, tmax: float
) -> None:
    if not (0 < l_freq < h_freq < sfreq / 2):
        raise ValueError(
            f"Require 0 < l_freq < h_freq < Nyquist ({sfreq / 2:g} Hz); "
            f"got {l_freq:g}-{h_freq:g} Hz."
        )
    if not (tmin < tmax):
        raise ValueError(f"Require tmin < tmax; got {tmin} and {tmax}.")


def preprocess_run(
    raw_in: mne.io.BaseRaw,
    *,
    subject: int,
    session: str,
    run_name: str,
    l_freq: float,
    h_freq: float,
    tmin: float,
    tmax: float,
) -> mne.Epochs:
    """Filter one run and create labelled epochs with pre-rejection metadata."""
    raw = raw_in.copy()
    raw.pick(picks="eeg")

    sfreq = float(raw.info["sfreq"])
    if not np.isclose(sfreq, EXPECTED_SFREQ_HZ):
        raise ValueError(
            f"Expected sampling rate {EXPECTED_SFREQ_HZ:g} Hz, got {sfreq:g} Hz."
        )
    if len(raw.ch_names) != EXPECTED_N_EEG_CHANNELS:
        raise ValueError(
            f"Expected {EXPECTED_N_EEG_CHANNELS} EEG channels, got {len(raw.ch_names)}: "
            f"{raw.ch_names}"
        )
    _validate_preprocessing_parameters(sfreq, l_freq, h_freq, tmin, tmax)

    raw.filter(
        l_freq=l_freq,
        h_freq=h_freq,
        method="fir",
        phase="zero",
        fir_design="firwin",
        skip_by_annotation=("edge", "bad_acq_skip"),
        verbose="ERROR",
    )

    events, found_event_id = mne.events_from_annotations(
        raw, event_id=CLASS_EVENT_ID, verbose="ERROR"
    )
    missing_classes = set(CLASS_EVENT_ID) - set(found_event_id)
    if missing_classes:
        raise ValueError(
            f"Run {run_name} is missing class annotations: {sorted(missing_classes)}. "
            f"Found mapping: {found_event_id}"
        )

    code_counts = pd.Series(events[:, 2]).value_counts().to_dict()
    expected_code_counts = {
        code: EXPECTED_TRIALS_PER_CLASS_PER_RUN
        for code in CLASS_EVENT_ID.values()
    }
    if len(events) != EXPECTED_TRIALS_PER_RUN or code_counts != expected_code_counts:
        label_counts = {
            name: int(code_counts.get(code, 0))
            for name, code in CLASS_EVENT_ID.items()
        }
        raise ValueError(
            f"Unexpected event distribution in run {run_name}: "
            f"{len(events)} events, class counts={label_counts}; expected "
            f"{EXPECTED_TRIALS_PER_RUN} events and "
            f"{EXPECTED_TRIALS_PER_CLASS_PER_RUN} per class."
        )

    code_to_label = {code: label for label, code in CLASS_EVENT_ID.items()}
    metadata = pd.DataFrame(
        {
            "subject": np.full(len(events), subject, dtype=int),
            "session": [session] * len(events),
            "run": [run_name] * len(events),
            "trial_in_run": np.arange(len(events), dtype=int),
            "event_sample_in_run": events[:, 0].astype(int),
            "label": [code_to_label[int(code)] for code in events[:, 2]],
        }
    )

    epochs = mne.Epochs(
        raw,
        events,
        event_id=CLASS_EVENT_ID,
        tmin=tmin,
        tmax=tmax,
        baseline=None,
        preload=True,
        reject_by_annotation=True,
        on_missing="raise",
        metadata=metadata,
        verbose="ERROR",
    )

    kept_counts = (
        epochs.metadata["label"].value_counts().reindex(list(CLASS_EVENT_ID), fill_value=0)
        if epochs.metadata is not None
        else pd.Series(dtype=int)
    )
    dropped = len(events) - len(epochs)
    kept_display = {name: int(kept_counts[name]) for name in CLASS_EVENT_ID}
    print(
        f"  run {run_name}: {len(epochs)}/{len(events)} epochs kept "
        f"(dropped={dropped}) | class counts={kept_display} | "
        f"shape={epochs.get_data().shape}"
    )
    return epochs


def build_session_epochs(
    subject: int,
    session: str,
    *,
    l_freq: float = 8.0,
    h_freq: float = 30.0,
    tmin: float = 0.5,
    tmax: float = 3.5,
) -> tuple[mne.Epochs, list[str]]:
    """Process all runs independently, then concatenate their epochs."""
    raw_runs = load_session_runs(subject, session)
    epochs_per_run: list[mne.Epochs] = []
    run_names = list(raw_runs.keys())

    for run_name, raw in raw_runs.items():
        epochs_per_run.append(
            preprocess_run(
                raw,
                subject=subject,
                session=session,
                run_name=run_name,
                l_freq=l_freq,
                h_freq=h_freq,
                tmin=tmin,
                tmax=tmax,
            )
        )

    combined = mne.concatenate_epochs(epochs_per_run, add_offset=True, verbose="ERROR")
    if combined.metadata is None:
        raise RuntimeError("Combined epochs unexpectedly have no metadata")

    class_counts = combined.metadata["label"].value_counts().to_dict()
    run_counts = combined.metadata["run"].value_counts().to_dict()
    print(f"Combined shape: {combined.get_data().shape}")
    print(f"Kept class counts: {class_counts}")
    print(f"Kept run counts: {run_counts}")
    return combined, run_names


def save_reports(
    epochs: mne.Epochs,
    *,
    subject: int,
    session: str,
    run_names: list[str],
    output_dir: Path,
    l_freq: float,
    h_freq: float,
    tmin: float,
    tmax: float,
) -> None:
    """Save epochs, trial metadata, and a machine-readable provenance JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"sub-{subject:02d}_ses-{session}"

    epochs_path = output_dir / f"{stem}_epo.fif"
    metadata_path = output_dir / f"{stem}_epoch_metadata.csv"
    config_path = output_dir / f"{stem}_preprocessing.json"

    epochs.save(epochs_path, overwrite=True, verbose="ERROR")
    if epochs.metadata is None:
        raise RuntimeError("Cannot save trial metadata: epochs.metadata is None")
    epochs.metadata.to_csv(metadata_path, index=False)

    class_counts = {
        str(k): int(v)
        for k, v in epochs.metadata["label"].value_counts().to_dict().items()
    }
    run_class_counts_df = pd.crosstab(epochs.metadata["run"], epochs.metadata["label"])
    run_class_counts = {
        str(run): {str(label): int(count) for label, count in row.items()}
        for run, row in run_class_counts_df.to_dict(orient="index").items()
    }

    config: dict[str, object] = {
        "dataset": "BNCI2014_001 / BCI Competition IV Dataset 2a",
        "subject": subject,
        "session": session,
        "runs": run_names,
        "run_count": len(run_names),
        "expected_run_names": sorted(EXPECTED_RUN_NAMES, key=int),
        "sampling_rate_hz": float(epochs.info["sfreq"]),
        "n_eeg_channels": len(epochs.ch_names),
        "channel_names": list(epochs.ch_names),
        "preprocessing": {
            "filter_type": "FIR",
            "filter_design": "firwin",
            "phase": "zero (non-causal; offline analysis)",
            "l_freq_hz": l_freq,
            "h_freq_hz": h_freq,
            "filter_each_run_independently": True,
            "epoch_tmin_seconds": tmin,
            "epoch_tmax_seconds": tmax,
            "baseline": None,
            "reject_by_annotation": True,
            "normalization": None,
            "class_event_id": CLASS_EVENT_ID,
        },
        "results": {
            "n_epochs_kept": len(epochs),
            "epoch_shape": list(epochs.get_data().shape),
            "class_counts": class_counts,
            "run_class_counts": run_class_counts,
        },
        "environment": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "mne_version": mne.__version__,
            "moabb_version": package_version("moabb"),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
    }
    config_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Saved epochs:   {epochs_path}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Saved config:   {config_path}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI args; pass an explicit list when calling from a notebook."""
    parser = argparse.ArgumentParser(
        description="Preprocessing for BCI Competition IV Dataset 2a",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--session", type=str, default="0train")
    parser.add_argument("--l-freq", type=float, default=8.0)
    parser.add_argument("--h-freq", type=float, default=30.0)
    parser.add_argument("--tmin", type=float, default=0.5)
    parser.add_argument("--tmax", type=float, default=3.5)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))

    if argv is None and ('ipykernel' in sys.modules or 'IPython' in sys.modules):
        return parser.parse_args([])
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    epochs, run_names = build_session_epochs(
        subject=args.subject,
        session=args.session,
        l_freq=args.l_freq,
        h_freq=args.h_freq,
        tmin=args.tmin,
        tmax=args.tmax,
    )
    save_reports(
        epochs,
        subject=args.subject,
        session=args.session,
        run_names=run_names,
        output_dir=args.output_dir,
        l_freq=args.l_freq,
        h_freq=args.h_freq,
        tmin=args.tmin,
        tmax=args.tmax,
    )
    print("Preprocessing successfully completed!")


if __name__ == "__main__":
    main()
