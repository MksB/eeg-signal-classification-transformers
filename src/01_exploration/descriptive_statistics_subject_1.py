#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Calculate channel-wise descriptive statistics and EEG spectral summaries.

The defaults reproduce the notebook's selected recording: Subject 1,
session ``0train``, run ``0``.

Example:
    python src/01_exploration/descriptive_statistics_subject_1.py
    python src/01_exploration/descriptive_statistics_subject_1.py --subject 3 --run 2
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from moabb.datasets import BNCI2014_001


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--session", default="0train")
    parser.add_argument("--run", default="0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("Loading the selected recording...")
    dataset = BNCI2014_001()
    subject_data = dataset.get_data(subjects=[args.subject])

    if args.subject not in subject_data:
        raise KeyError(f"Subject {args.subject} was not returned by MOABB.")
    if args.session not in subject_data[args.subject]:
        raise KeyError(f"Session {args.session!r} is not available for Subject {args.subject}.")
    if args.run not in subject_data[args.subject][args.session]:
        raise KeyError(f"Run {args.run!r} is not available in session {args.session!r}.")

    raw = subject_data[args.subject][args.session][args.run].copy()
    raw_eeg = raw.copy().pick(picks="eeg")
    sampling_rate = float(raw_eeg.info["sfreq"])
    n_channels = len(raw_eeg.ch_names)
    duration_seconds = float(raw_eeg.times[-1])

    print("\nRecording overview")
    print(f"Subject: {args.subject}")
    print(f"Session: {args.session}")
    print(f"Run: {args.run}")
    print(f"Sampling rate: {sampling_rate:.1f} Hz")
    print(f"EEG channels: {n_channels}")
    print(
        f"Recording duration: {duration_seconds:.2f} seconds "
        f"({duration_seconds / 60:.2f} minutes)"
    )

    eeg_data = raw_eeg.get_data()
    channel_statistics = []
    for channel_index, channel_name in enumerate(raw_eeg.ch_names):
        channel_data = eeg_data[channel_index]
        channel_statistics.append(
            {
                "channel": channel_name,
                "mean_amplitude_uv": float(np.mean(channel_data) * 1e6),
                "standard_deviation_uv": float(np.std(channel_data) * 1e6),
                "peak_to_peak_uv": float((np.max(channel_data) - np.min(channel_data)) * 1e6),
            }
        )

    statistics_df = pd.DataFrame(channel_statistics)
    print("\nPer-channel descriptive statistics (first 10 channels)")
    print(statistics_df.head(10).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    events, event_id = mne.events_from_annotations(raw_eeg, verbose="ERROR")
    event_codes, event_counts = np.unique(events[:, 2], return_counts=True)
    code_to_name = {code: name for name, code in event_id.items()}
    print("\nEvent and class counts")
    for event_code, count in zip(event_codes, event_counts):
        event_name = code_to_name.get(int(event_code), f"unknown_{event_code}")
        print(f"{event_name} (code {event_code}): {count} markers")

    psds, frequencies = raw_eeg.compute_psd(
        method="welch",
        fmin=0.5,
        fmax=40.0,
        n_fft=2048,
        picks="eeg",
        verbose="ERROR",
    ).get_data(return_freqs=True)
    mean_psd_uv2 = psds.mean(axis=0) * 1e12
    mean_psd_db = 10 * np.log10(np.maximum(mean_psd_uv2, np.finfo(float).tiny))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].plot(frequencies, mean_psd_db, linewidth=2, label="Mean across EEG channels")
    axes[0].axvspan(8, 12, alpha=0.2, label="Mu band (8–12 Hz)")
    axes[0].axvspan(13, 30, alpha=0.2, label="Beta band (13–30 Hz)")
    axes[0].set_title("Mean Power Spectral Density")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("PSD (dB re 1 µV²/Hz)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].bar(statistics_df["channel"], statistics_df["peak_to_peak_uv"])
    axes[1].set_title("Peak-to-Peak Amplitude by EEG Channel")
    axes[1].set_xlabel("EEG channel")
    axes[1].set_ylabel("Peak-to-peak amplitude (µV)")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle(
        f"Subject {args.subject} · Session {args.session} · Run {args.run}",
        y=1.02,
    )
    fig.tight_layout()
    plt.show()
    print("\nDescriptive and spectral analysis completed.")


if __name__ == "__main__":
    main()
