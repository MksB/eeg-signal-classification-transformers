#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Explore one BNCI2014_001 recording and visualize its EEG characteristics.

This standalone script follows the dataset-exploration notebook. By default,
it loads Subject 1, session ``0train``, run ``0`` and displays class-wise
evoked responses plus the mean EEG power spectral density.

Example:
    python src/01_exploration/dataset_exploration.py
    python src/01_exploration/dataset_exploration.py --subject 2 --session 0train --run 1
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import mne
import numpy as np
from moabb.datasets import BNCI2014_001

CLASS_NAMES = ("left_hand", "right_hand", "feet", "tongue")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", type=int, default=1, help="MOABB subject ID (default: 1).")
    parser.add_argument("--session", default="0train", help="Session name (default: 0train).")
    parser.add_argument("--run", default="0", help="Run name (default: 0).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = BNCI2014_001()
    subject_data = dataset.get_data(subjects=[args.subject])

    if args.subject not in subject_data:
        raise KeyError(f"Subject {args.subject} was not returned by MOABB.")
    if args.session not in subject_data[args.subject]:
        raise KeyError(f"Session {args.session!r} is not available for Subject {args.subject}.")
    if args.run not in subject_data[args.subject][args.session]:
        raise KeyError(
            f"Run {args.run!r} is not available in session {args.session!r}."
        )

    raw = subject_data[args.subject][args.session][args.run].copy()
    print(f"Loaded Subject {args.subject}, session {args.session}, run {args.run}.")

    eeg_picks = mne.pick_types(raw.info, eeg=True)
    eog_picks = mne.pick_types(raw.info, eog=True)
    stim_picks = mne.pick_types(raw.info, stim=True)
    print(f"Total channels: {len(raw.ch_names)}")
    print(f"EEG channels: {len(eeg_picks)}")
    print(f"EOG channels: {len(eog_picks)}")
    print(f"Stimulus channels: {len(stim_picks)}")
    print(f"Sampling rate: {raw.info['sfreq']:.1f} Hz")
    print(f"Recording duration: {raw.times[-1]:.2f} seconds")
    print(f"Channel names: {raw.ch_names}")

    # Keep only EEG channels for event extraction and signal analysis.
    raw_eeg = raw.copy().pick(picks="eeg")
    events, all_event_ids = mne.events_from_annotations(raw_eeg, verbose=False)
    print("Event mapping:", all_event_ids)

    missing_classes = set(CLASS_NAMES).difference(all_event_ids)
    if missing_classes:
        raise ValueError(
            "The following expected motor-imagery classes are missing from the "
            f"recording annotations: {sorted(missing_classes)}"
        )
    selected_event_ids = {name: all_event_ids[name] for name in CLASS_NAMES}

    epochs = mne.Epochs(
        raw_eeg,
        events,
        event_id=selected_event_ids,
        tmin=0.0,
        tmax=3.0,
        baseline=None,
        preload=True,
        reject_by_annotation=True,
        verbose=False,
    )
    print(epochs)
    print("\nNumber of epochs per class:")
    for class_name in CLASS_NAMES:
        print(f"{class_name}: {len(epochs[class_name])}")
    print("\nEpoch data shape (trials, EEG channels, time points):", epochs.get_data().shape)

    evoked_by_class = {
        class_name: epochs[class_name].average() for class_name in CLASS_NAMES
    }
    for class_name, evoked in evoked_by_class.items():
        class_label = class_name.replace("_", " ").title()
        evoked.plot(
            picks="eeg",
            spatial_colors=True,
            gfp=True,
            titles={"eeg": f"Subject {args.subject} — {class_label}"},
        )
    plt.show()

    psds, frequencies = raw_eeg.compute_psd(
        method="welch",
        fmin=0.5,
        fmax=40.0,
        n_fft=2048,
        picks="eeg",
        verbose=False,
    ).get_data(return_freqs=True)
    mean_psd_uv2 = psds.mean(axis=0) * 1e12
    mean_psd_db = 10 * np.log10(np.maximum(mean_psd_uv2, np.finfo(float).tiny))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(frequencies, mean_psd_db, label="Mean across EEG channels")
    ax.axvspan(8, 12, alpha=0.2, label="Mu band (8–12 Hz)")
    ax.axvspan(13, 30, alpha=0.2, label="Beta band (13–30 Hz)")
    ax.set_title(
        f"Mean EEG Power Spectral Density — Subject {args.subject}, "
        f"{args.session}, Run {args.run}"
    )
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (dB re 1 µV²/Hz)")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
