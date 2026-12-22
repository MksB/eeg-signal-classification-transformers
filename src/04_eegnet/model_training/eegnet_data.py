#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Conversion and validation helpers for preprocessed MNE Epochs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

DEFAULT_CLASS_ORDER = ("left_hand", "right_hand", "feet", "tongue")


@dataclass
class EEGTensorData:
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray | None
    channel_names: list[str]


def epochs_to_eegnet_arrays(
    epochs,
    *,
    class_order: Sequence[str] = DEFAULT_CLASS_ORDER,
    expected_n_channels: int = 22,
    expected_n_samples: int = 751,
    expected_sfreq: float = 250.0,
    scale_to_microvolts: bool = True,
    run_column: str = "run",
) -> EEGTensorData:
    """Convert MNE Epochs to X=(N,1,C,T), y=(N,), and optional run groups.

    MNE EEG data are represented in Volts. By default, values are converted to
    microvolts with a fixed unit conversion (multiply by 1e6); this is not a
    data-fitted normalization and therefore does not leak information.
    Labels are mapped explicitly to the requested class_order, not inferred
    from the numeric event codes' incidental ordering.
    """
    channel_names = list(epochs.ch_names)
    if len(channel_names) != expected_n_channels:
        raise ValueError(f"Expected {expected_n_channels} EEG channels; got {len(channel_names)}")
    if not np.isclose(float(epochs.info["sfreq"]), expected_sfreq):
        raise ValueError(f"Expected sfreq={expected_sfreq}; got {epochs.info['sfreq']}")
    if len(epochs.times) != expected_n_samples:
        raise ValueError(f"Expected {expected_n_samples} time samples; got {len(epochs.times)}")
    if not np.isclose(float(epochs.tmin), 0.5) or not np.isclose(float(epochs.tmax), 3.5):
        raise ValueError(f"Expected epoch interval 0.5–3.5 s; got {epochs.tmin}–{epochs.tmax}")

    event_id = dict(epochs.event_id)
    missing = [label for label in class_order if label not in event_id]
    if missing:
        raise ValueError(f"Epochs event_id is missing required classes: {missing}")
    code_to_index = {int(event_id[label]): index for index, label in enumerate(class_order)}
    event_codes = np.asarray(epochs.events[:, 2], dtype=np.int64)
    unknown = sorted(set(event_codes.tolist()) - set(code_to_index))
    if unknown:
        raise ValueError(f"Found event codes with no class mapping: {unknown}")
    y = np.asarray([code_to_index[int(code)] for code in event_codes], dtype=np.int64)

    # MNE returns EEG in volts. Scale to microvolts to use numerically
    # convenient magnitudes; no statistics are estimated from the data.
    data = epochs.get_data().astype(np.float32, copy=False)
    if not np.isfinite(data).all():
        raise ValueError("Epoch data contain NaN or infinite values")
    if scale_to_microvolts:
        data = data * np.float32(1e6)
    X = data[:, np.newaxis, :, :].astype(np.float32, copy=False)
    if X.shape != (len(epochs), 1, expected_n_channels, expected_n_samples):
        raise RuntimeError(f"Unexpected EEGNet input tensor shape: {X.shape}")

    groups = None
    metadata = getattr(epochs, "metadata", None)
    if metadata is not None:
        if run_column not in metadata.columns:
            raise ValueError(
                f"Epoch metadata are present but do not contain run column '{run_column}'"
            )
        groups = metadata[run_column].astype(str).to_numpy()
        if len(groups) != len(y):
            raise RuntimeError("Run metadata length does not match epoch count")

    return EEGTensorData(X=X, y=y, groups=groups, channel_names=channel_names)
