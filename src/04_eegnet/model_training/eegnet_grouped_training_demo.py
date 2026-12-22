#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the notebook's exploratory run-grouped EEGNet training demonstration.

This is a three-fold GroupKFold demonstration on one preprocessed subject.
It is not the final nine-subject LOGO benchmark.

Example:
    python src/04_eegnet/model_training/eegnet_grouped_training_demo.py \
        --epochs-file data/processed/sub-01_ses-0train_epo.fif
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, TensorDataset

from eegnet import EEGNet, EEGNetConfig
from eegnet_data import epochs_to_eegnet_arrays
from eegnet_training import TrainConfig, fit_with_early_stopping, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--epochs-file",
        type=Path,
        default=Path("data/processed/sub-01_ses-0train_epo.fif"),
    )
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--max-epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.epochs_file.is_file():
        raise FileNotFoundError(f"Preprocessed epochs were not found: {args.epochs_file}")
    if args.n_splits < 2:
        raise ValueError("--n-splits must be at least 2")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this environment.")
    print(f"Training device: {device}")

    epochs = mne.read_epochs(args.epochs_file, preload=True, verbose="ERROR")
    tensor_data = epochs_to_eegnet_arrays(epochs, scale_to_microvolts=True)
    X_real = torch.from_numpy(tensor_data.X)
    y_real = torch.from_numpy(tensor_data.y)
    groups_real = tensor_data.groups
    if groups_real is None:
        raise ValueError("Run metadata is required for group-based validation.")

    unique_groups = np.unique(groups_real)
    if args.n_splits > len(unique_groups):
        raise ValueError(
            f"Requested {args.n_splits} folds, but only {len(unique_groups)} run groups exist."
        )
    print(f"Input tensor: {tuple(X_real.shape)}")
    print(f"Label tensor: {tuple(y_real.shape)}")
    print(f"Run groups: {unique_groups.tolist()}")

    training_config = TrainConfig(
        max_epochs=args.max_epochs,
        patience=args.patience,
        min_delta=1e-4,
        learning_rate=1e-3,
        gradient_clip_norm=1.0,
    )
    group_kfold = GroupKFold(n_splits=args.n_splits)
    fold_results = []

    for fold_number, (train_indices, validation_indices) in enumerate(
        group_kfold.split(X_real, y_real, groups=groups_real), start=1
    ):
        print(f"\n=== Training fold {fold_number}/{args.n_splits} ===")
        set_global_seed(args.seed + fold_number, deterministic=True)
        train_dataset = TensorDataset(X_real[train_indices], y_real[train_indices])
        validation_dataset = TensorDataset(
            X_real[validation_indices], y_real[validation_indices]
        )
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True
        )
        validation_loader = DataLoader(
            validation_dataset, batch_size=args.batch_size, shuffle=False
        )

        model_config = EEGNetConfig(
            n_channels=tensor_data.X.shape[2],
            n_samples=tensor_data.X.shape[3],
            n_classes=4,
        )
        model = EEGNet(model_config).to(device)
        fit_result = fit_with_early_stopping(
            model,
            train_loader,
            validation_loader,
            config=training_config,
            device=device,
        )
        fold_results.append(
            {
                "fold": fold_number,
                "epochs_run": fit_result["epochs_run"],
                "best_epoch": fit_result["best_epoch"],
                "best_validation_loss": fit_result["best_validation_loss"],
                "stopped_early": fit_result["stopped_early"],
            }
        )

    fold_summary = pd.DataFrame(fold_results)
    print("\nExploratory fold summary")
    print(fold_summary.to_string(index=False))


if __name__ == "__main__":
    main()
