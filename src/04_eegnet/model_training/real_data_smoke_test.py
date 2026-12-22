#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real-data EEGNet smoke test on Subject 1, session 0train.

This is a technical training integration test, NOT an unbiased performance
estimate. Four complete runs are used for training, one complete run for
validation-based early stopping, and the sixth run is kept unused. The unused
run is neither used for model fitting, early stopping, metrics nor checkpoint
selection. The later scientific evaluation belongs to M4.2 (outer LOGO CV with
inner run-based validation).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import mne
from torch.utils.data import DataLoader, TensorDataset

from eegnet_data import DEFAULT_CLASS_ORDER, epochs_to_eegnet_arrays
from eegnet_training import TrainConfig, fit_with_early_stopping, set_global_seed
from eegnet import EEGNet, EEGNetConfig


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def parse_run_list(value: str) -> list[str]:
    runs = [item.strip() for item in value.split(",") if item.strip()]
    if not runs or len(runs) != len(set(runs)):
        raise argparse.ArgumentTypeError("Run list must be non-empty and contain no duplicates")
    return runs


def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    loss_sum = 0.0
    count = 0
    ys: list[np.ndarray] = []
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device=device, dtype=torch.float32)
            yb = yb.to(device=device, dtype=torch.long)
            logits = model(xb)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite logits in smoke-test evaluation")
            loss_sum += float(criterion(logits, yb).item())
            count += int(yb.numel())
            ys.append(yb.cpu().numpy())
            preds.append(logits.argmax(dim=1).cpu().numpy())

    if count == 0:
        raise ValueError("Cannot evaluate an empty DataLoader")
    y_true = np.concatenate(ys).astype(np.int64)
    y_pred = np.concatenate(preds).astype(np.int64)
    cm = np.bincount(y_true * 4 + y_pred, minlength=16).reshape(4, 4)
    recalls = np.divide(
        np.diag(cm), cm.sum(axis=1),
        out=np.zeros(4, dtype=float), where=cm.sum(axis=1) > 0,
    )
    precisions = np.divide(
        np.diag(cm), cm.sum(axis=0),
        out=np.zeros(4, dtype=float), where=cm.sum(axis=0) > 0,
    )
    f1 = np.divide(
        2 * precisions * recalls,
        precisions + recalls,
        out=np.zeros(4, dtype=float),
        where=(precisions + recalls) > 0,
    )
    return {
        "n_trials": int(count),
        "cross_entropy": float(loss_sum / count),
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1)),
        "class_recall": {name: float(recalls[i]) for i, name in enumerate(DEFAULT_CLASS_ORDER)},
        "confusion_matrix": cm.astype(int).tolist(),
    }


def assert_finite_history(history: list[dict[str, float]]) -> None:
    required = (
        "train_loss", "validation_loss", "train_accuracy", "validation_accuracy"
    )
    if not history:
        raise AssertionError("Training returned an empty history")
    for epoch_row in history:
        for key in required:
            if not np.isfinite(float(epoch_row[key])):
                raise FloatingPointError(
                    f"Non-finite {key} at epoch {epoch_row.get('epoch')}"
                )


def state_dicts_equal(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    if a.keys() != b.keys():
        return False
    return all(torch.equal(a[key].cpu(), b[key].cpu()) for key in a)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--epochs-file", type=Path,
        default=Path("data/processed/sub-01_ses-0train_epo.fif"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("results/milestone4_1_real_smoke_test"),
    )
    parser.add_argument("--train-runs", type=parse_run_list, default=parse_run_list("0,1,2,3"))
    parser.add_argument("--validation-run", default="4")
    parser.add_argument("--unused-run", default="5")
    parser.add_argument("--seeds", type=parse_run_list, default=parse_run_list("2026,2027,2028"))
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")

    if "ipykernel" in sys.modules:
        args = parser.parse_args([])
    else:
        args = parser.parse_args()

    if not args.epochs_file.is_file():
        raise FileNotFoundError(
            f"Epochs file not found: {args.epochs_file.resolve()}"
        )

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    if device.type == "cpu":
        torch.set_num_threads(1)

    train_runs = list(args.train_runs)
    split_runs = train_runs + [str(args.validation_run), str(args.unused_run)]
    seeds = [int(value) for value in args.seeds]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading MNE epochs: {args.epochs_file.resolve()}")
    epochs = mne.read_epochs(args.epochs_file, preload=True, verbose="ERROR")
    converted = epochs_to_eegnet_arrays(epochs)
    X, y, groups = converted.X, converted.y, converted.groups

    train_mask = np.isin(groups, train_runs)
    val_mask = groups == str(args.validation_run)
    train_indices = np.flatnonzero(train_mask)
    val_indices = np.flatnonzero(val_mask)

    cfg = EEGNetConfig()
    train_cfg = TrainConfig(
        max_epochs=args.max_epochs,
        patience=args.patience,
        min_delta=args.min_delta,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gradient_clip_norm=args.gradient_clip_norm,
    )

    X_tensor = torch.from_numpy(X.astype(np.float32, copy=False))
    y_tensor = torch.from_numpy(y.astype(np.int64, copy=False))
    results = []
    all_history = []

    for seed in seeds:
        print(f"\n=== Seed {seed} | device={device} ===")
        set_global_seed(seed, deterministic=True)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)

        train_ds = TensorDataset(X_tensor[train_indices], y_tensor[train_indices])
        val_ds = TensorDataset(X_tensor[val_indices], y_tensor[val_indices])
        train_loader = DataLoader(
            train_ds,
            batch_size=min(args.batch_size, len(train_ds)),
            shuffle=True,
            generator=generator,
        )
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

        model = EEGNet(cfg).to(device)
        fit = fit_with_early_stopping(
            model, train_loader, val_loader, config=train_cfg, device=device
        )

        # Save the best checkpoint.
        checkpoint_path = checkpoint_dir / f"eegnet_sub-01_seed-{seed}_best.pt"
        checkpoint_payload = {
            "state_dict": {k: v.cpu().clone() for k, v in model.state_dict().items()},
            "model_config": asdict(cfg),
            "train_config": asdict(train_cfg),
        }
        torch.save(checkpoint_payload, checkpoint_path)

        print(f"seed={seed}: epochs={fit['epochs_run']}, best_epoch={fit['best_epoch']}, best_val_loss={fit['best_validation_loss']:.4f}")
        results.append({"seed": seed, "best_validation_loss": fit["best_validation_loss"]})

    # Write the run summary.
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2))
    print(f"\nSmoke test completed. Results saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    main()
