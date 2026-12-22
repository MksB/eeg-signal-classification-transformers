#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Technical validation suite for the project's PyTorch EEGNet implementation.

By default, tests are run on deterministic synthetic EEG-like signals. This
validates tensor handling, forward/backward passes, optimizer updates, finite
training dynamics, and EarlyStopping state restoration. It does NOT measure
motor-imagery decoding performance on BNCI2014_001.

Optional real-data check:
    python validate_eegnet.py --epochs-file data/processed/sub-01_ses-0train_epo.fif
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from eegnet_training import EarlyStopping, TrainConfig, fit_with_early_stopping, set_global_seed
from eegnet import EEGNet, EEGNetConfig
from eegnet_data import epochs_to_eegnet_arrays

CLASS_ORDER = ["left_hand", "right_hand", "feet", "tongue"]


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def make_synthetic_eeg(
    n_per_class: int,
    *,
    seed: int,
    n_channels: int = 22,
    n_samples: int = 751,
    sfreq: float = 250.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Create controlled four-class EEG-like signals for software tests only."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float32) / np.float32(sfreq)
    frequencies = (10.0, 14.0, 18.0, 22.0)
    X = np.empty((4 * n_per_class, 1, n_channels, n_samples), dtype=np.float32)
    y = np.repeat(np.arange(4, dtype=np.int64), n_per_class)

    channel_axis = np.arange(n_channels, dtype=np.float32)
    for cls in range(4):
        spatial = np.exp(-0.5 * ((channel_axis - (3.0 + cls * 5.0)) / 3.0) ** 2)
        spatial = spatial / max(float(spatial.max()), 1e-8)
        phase = rng.uniform(-np.pi, np.pi, size=n_per_class).astype(np.float32)
        amp = rng.normal(1.0, 0.08, size=n_per_class).astype(np.float32)
        noise = rng.normal(0.0, 0.28, size=(n_per_class, n_channels, n_samples)).astype(np.float32)
        oscillation = np.sin(
            2.0 * np.pi * frequencies[cls] * t[None, :] + phase[:, None]
        ).astype(np.float32)
        signal = (
            amp[:, None, None]
            * spatial[None, :, None]
            * oscillation[:, None, :]
        )
        start = cls * n_per_class
        X[start : start + n_per_class, 0] = noise + signal
    return X, y


def validate_mne_conversion_contract() -> dict[str, object]:
    """Exercise the MNE-to-NCHW conversion on a tiny synthetic EpochsArray."""
    import mne
    import pandas as pd

    sfreq = 250.0
    n_epochs, n_channels, n_samples = 8, 22, 751
    info = mne.create_info(
        ch_names=[f"EEG{i:02d}" for i in range(n_channels)],
        sfreq=sfreq,
        ch_types=["eeg"] * n_channels,
    )
    codes = np.tile(np.asarray([1, 2, 3, 4], dtype=int), 2)
    events = np.column_stack(
        [np.arange(n_epochs, dtype=int) * 1000 + 500, np.zeros(n_epochs, dtype=int), codes]
    )
    event_id = {"left_hand": 1, "right_hand": 2, "feet": 3, "tongue": 4}
    raw_data = np.random.default_rng(17).normal(
        0.0, 5e-6, size=(n_epochs, n_channels, n_samples)
    ).astype(np.float64)
    metadata = pd.DataFrame({"run": ["0"] * 4 + ["1"] * 4})
    epochs = mne.EpochsArray(
        raw_data,
        info,
        events=events,
        event_id=event_id,
        tmin=0.5,
        metadata=metadata,
        verbose="ERROR",
    )
    converted = epochs_to_eegnet_arrays(epochs)
    assert converted.X.shape == (n_epochs, 1, n_channels, n_samples)
    assert converted.y.tolist() == [0, 1, 2, 3, 0, 1, 2, 3]
    assert converted.groups is not None and converted.groups.tolist() == ["0"] * 4 + ["1"] * 4
    assert np.isclose(float(np.std(converted.X)), float(np.std(raw_data) * 1e6), rtol=1e-5)
    return {
        "shape": list(converted.X.shape),
        "label_mapping": dict(zip(event_id.keys(), range(4))),
        "run_groups_preserved": True,
        "volts_to_microvolts_conversion": True,
    }


def validate_real_epochs(path: Path) -> dict[str, object]:
    try:
        import mne
    except ImportError as exc:
        raise RuntimeError("MNE is required for --epochs-file validation") from exc
    epochs = mne.read_epochs(path, preload=False, verbose="ERROR")
    data_shape = [len(epochs), len(epochs.ch_names), len(epochs.times)]
    report = {
        "file": str(path),
        "n_epochs": len(epochs),
        "n_channels": len(epochs.ch_names),
        "sfreq": float(epochs.info["sfreq"]),
        "n_times": len(epochs.times),
        "tmin": float(epochs.tmin),
        "tmax": float(epochs.tmax),
        "data_shape_before_cnn_axis": data_shape,
        "expected_for_project": {
            "n_epochs": 288,
            "n_channels": 22,
            "sfreq": 250.0,
            "n_times": 751,
            "tmin": 0.5,
            "tmax": 3.5,
        },
    }
    checks = {
        "n_epochs_288": len(epochs) == 288,
        "channels_22": len(epochs.ch_names) == 22,
        "sfreq_250": bool(np.isclose(epochs.info["sfreq"], 250.0)),
        "samples_751": len(epochs.times) == 751,
        "time_window_0p5_3p5": bool(
            np.isclose(epochs.tmin, 0.5) and np.isclose(epochs.tmax, 3.5)
        ),
    }
    report["checks"] = checks
    report["all_checks_passed"] = all(checks.values())
    if not report["all_checks_passed"]:
        raise AssertionError(f"Real Epochs validation failed: {checks}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/milestone4_1_validation"))
    parser.add_argument("--epochs-file", type=Path, default=None)
    parser.add_argument(
        "--only-check-epochs",
        action="store_true",
        help="Only validate the dimensions/time window of --epochs-file; skip synthetic model tests.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.only_check_epochs:
        if args.epochs_file is None:
            parser.error("--only-check-epochs requires --epochs-file")
        epochs_report = validate_real_epochs(args.epochs_file)
        output_path = args.output_dir / "eegnet_epochs_input_validation.json"
        output_path.write_text(
            json.dumps(epochs_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(epochs_report, indent=2, ensure_ascii=False))
        print(f"\nEpoch input validation report saved to: {output_path}")
        return 0 if epochs_report["all_checks_passed"] else 1

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    set_global_seed(args.seed, deterministic=True)
    if device.type == "cpu":
        torch.set_num_threads(1)

    cfg = EEGNetConfig()
    model = EEGNet(cfg).to(device)
    report: dict[str, object] = {
        "validation_type": "technical only; synthetic data are not scientific results",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "mne": package_version("mne"),
        "device": str(device),
        "seed": args.seed,
        "model": model.architecture_summary(),
        "checks": {},
    }

    # 1) Tensor input contract and forward pass.
    xb = torch.randn(8, 1, cfg.n_channels, cfg.n_samples, device=device)
    logits = model(xb)
    assert tuple(logits.shape) == (8, cfg.n_classes), tuple(logits.shape)
    assert torch.isfinite(logits).all().item()
    report["checks"]["input_shape_and_forward_pass"] = "PASS"
    report["checks"]["logits_shape"] = list(logits.shape)

    try:
        model(torch.randn(8, cfg.n_channels, cfg.n_samples, device=device))
    except ValueError:
        report["checks"]["invalid_shape_rejected"] = "PASS"
    else:
        raise AssertionError("Malformed input shape was not rejected")

    # 2) Cross-entropy, backpropagation and one optimizer update.
    yb = torch.randint(0, cfg.n_classes, (8,), device=device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(xb), yb)
    assert torch.isfinite(loss).item()
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients, "No gradients were computed"
    assert all(torch.isfinite(g).all().item() for g in gradients), "Non-finite gradient"
    assert any(float(g.abs().sum()) > 0 for g in gradients), "All gradients are zero"
    before = next(model.parameters()).detach().clone()
    optimizer.step()
    model.project_constraints_()
    after = next(model.parameters()).detach()
    assert not torch.equal(before, after), "Optimizer did not update parameters"
    report["checks"]["backprop_and_optimizer_update"] = "PASS"
    report["checks"]["initial_cross_entropy"] = float(loss.detach().cpu())
    spatial_norms = model.spatial_depthwise.weight.detach().flatten(start_dim=1).norm(p=2, dim=1)
    classifier_norms = model.classifier.weight.detach().norm(p=2, dim=1)
    assert float(spatial_norms.max()) <= cfg.max_norm_spatial + 1e-6
    assert float(classifier_norms.max()) <= cfg.max_norm_classifier + 1e-6
    report["checks"]["max_norm_constraints"] = "PASS"
    report["checks"]["max_norm_observed"] = {
        "spatial_max": float(spatial_norms.max().cpu()),
        "classifier_max": float(classifier_norms.max().cpu()),
    }

    # 3) Short, learnable synthetic run.
    X_train, y_train = make_synthetic_eeg(16, seed=args.seed + 1)
    X_val, y_val = make_synthetic_eeg(8, seed=args.seed + 2)
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, drop_last=False)

    set_global_seed(args.seed, deterministic=True)
    train_model = EEGNet(cfg).to(device)
    train_cfg = TrainConfig(
        max_epochs=8,
        patience=4,
        min_delta=1e-4,
        learning_rate=1e-3,
        gradient_clip_norm=1.0,
    )
    fit_result = fit_with_early_stopping(
        train_model, train_loader, val_loader, config=train_cfg, device=device
    )
    history = fit_result["history"]
    assert history and all(
        np.isfinite(row[k])
        for row in history
        for k in ("train_loss", "validation_loss", "train_accuracy", "validation_accuracy")
    )
    report["checks"]["finite_training_dynamics"] = "PASS"
    report["synthetic_training"] = {
        "train_trials": len(train_ds),
        "validation_trials": len(val_ds),
        "epochs_run": fit_result["epochs_run"],
        "best_epoch": fit_result["best_epoch"],
        "best_validation_loss": fit_result["best_validation_loss"],
        "stopped_early": fit_result["stopped_early"],
        "final_epoch_train_loss": history[-1]["train_loss"],
        "final_epoch_validation_loss": history[-1]["validation_loss"],
        "note": "Synthetic software test only; no BNCI performance inference.",
    }

    # 4) Early stopping plateau check.
    set_global_seed(args.seed + 1, deterministic=True)
    X_overfit_train, y_overfit_train = make_synthetic_eeg(8, seed=args.seed + 11)
    X_overfit_val, y_overfit_val = make_synthetic_eeg(8, seed=args.seed + 12)
    y_overfit_val = np.random.default_rng(args.seed + 99).permutation(y_overfit_val)
    overfit_train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_overfit_train), torch.from_numpy(y_overfit_train)),
        batch_size=16,
        shuffle=True,
        drop_last=False,
    )
    overfit_val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_overfit_val), torch.from_numpy(y_overfit_val)),
        batch_size=16,
        shuffle=False,
        drop_last=False,
    )
    overfit_model = EEGNet(cfg).to(device)
    overfit_cfg = TrainConfig(
        max_epochs=80,
        patience=5,
        min_delta=1e-3,
        learning_rate=2e-3,
        gradient_clip_norm=1.0,
    )
    overfit_result = fit_with_early_stopping(
        overfit_model,
        overfit_train_loader,
        overfit_val_loader,
        config=overfit_cfg,
        device=device,
    )
    overfit_history = overfit_result["history"]
    train_loss_start = float(overfit_history[0]["train_loss"])
    train_loss_end = float(overfit_history[-1]["train_loss"])
    if not overfit_result["stopped_early"] or not train_loss_end < train_loss_start:
        raise AssertionError(
            "Early-stopping stress test did not show a training/validation divergence"
        )
    report["checks"]["early_stopping_detects_validation_plateau"] = "PASS"
    report["synthetic_overfit_control"] = {
        "train_trials": len(X_overfit_train),
        "validation_trials": len(X_overfit_val),
        "validation_labels_permuted": True,
        "epochs_run": overfit_result["epochs_run"],
        "maximum_epochs": overfit_cfg.max_epochs,
        "best_epoch": overfit_result["best_epoch"],
        "best_validation_loss": overfit_result["best_validation_loss"],
        "train_loss_first_epoch": train_loss_start,
        "train_loss_last_epoch": train_loss_end,
        "stopped_early": overfit_result["stopped_early"],
        "note": "Artificial stress test.",
    }

    # 5) MNE conversion contract check.
    report["mne_conversion_test"] = validate_mne_conversion_contract()
    report["checks"]["mne_to_eegnet_tensor_conversion"] = "PASS"

    # 6) Deterministic unit check of EarlyStopping.
    tiny = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        tiny.weight.fill_(0.0)
    stopper = EarlyStopping(patience=2, min_delta=0.0)
    validation_losses = [0.9, 0.7, 0.72, 0.75]
    stopped_at = None
    for epoch, val_loss in enumerate(validation_losses, start=1):
        with torch.no_grad():
            tiny.weight.fill_(float(epoch))
        should_stop = stopper.step(val_loss, tiny, epoch)
        if should_stop:
            stopped_at = epoch
            break
    assert stopped_at == 4, f"Early stopping triggered at {stopped_at}, expected 4"
    stopper.restore_best(tiny)
    restored_value = float(tiny.weight.item())
    assert stopper.best_epoch == 2 and np.isclose(restored_value, 2.0)
    report["checks"]["early_stopping_patience_and_best_checkpoint_restore"] = "PASS"
    report["early_stopping_unit_test"] = {
        "validation_loss_sequence": validation_losses,
        "patience": 2,
        "stopped_at_epoch": stopped_at,
        "best_epoch": stopper.best_epoch,
        "restored_parameter_value": restored_value,
    }

    if args.epochs_file is not None:
        report["real_epochs_file_check"] = validate_real_epochs(args.epochs_file)

    report["all_technical_checks_passed"] = all(
        value == "PASS"
        for value in report["checks"].values()
        if isinstance(value, str)
    )
    output_path = args.output_dir / "eegnet_technical_validation.json"
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nValidation report saved to: {output_path}")
    if not report["all_technical_checks_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
