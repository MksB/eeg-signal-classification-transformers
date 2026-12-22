#!/usr/bin/env python3
"""Milestone 4.2: EEGNet, nested run-wise validation and outer LOGO evaluation.

CUDA-oriented version:
- CUDA is mandatory for --device auto (the default) and --device cuda.
- EEG feature tensors, labels, run IDs, fold masks, model weights and mini-batches
  remain on the selected device throughout training/validation/inference.
- CPU transfers are restricted to MNE file decoding/metadata and explicit output
  boundaries (metrics, CSV/JSON, and portable CPU checkpoints).
- There is no implicit CUDA -> CPU fallback.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from torch import nn

from eegnet import EEGNet, count_trainable_parameters

CLASS_NAMES = ["left_hand", "right_hand", "feet", "tongue"]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}
EXPECTED_RUNS = 6
EXPECTED_TRIALS_PER_RUN = 48
EXPECTED_SEEDS = [2026, 2027, 2028, 2029, 2030]
SESSIONS = ["0train", "1test"]


def _json_default(value: Any):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.device):
        return str(value)
    return str(value)


def resolve_device(requested: str) -> torch.device:
    """Resolve device without silently falling back from CUDA to CPU."""
    if requested == "cpu":
        print("Device: CPU (explicitly selected with --device cpu)")
        return torch.device("cpu")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but torch.cuda.is_available() is False. "
            "In Google Colab select Runtime > Change runtime type > GPU and "
            "verify that a CUDA-enabled PyTorch build is installed. No CPU "
            "fallback was performed. Use --device cpu only when CPU execution "
            "is explicitly intended."
        )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    total_gib = props.total_memory / (1024**3)
    print(
        f"Device: {device} | GPU: {props.name} | "
        f"VRAM: {total_gib:.2f} GiB | PyTorch CUDA: {torch.version.cuda}"
    )
    return device


def assert_tensor_device(tensor: torch.Tensor, name: str, device: torch.device) -> None:
    if tensor.device != device:
        raise RuntimeError(
            f"Device mismatch for {name}: expected {device}, got {tensor.device}. "
            "Execution stopped instead of silently copying to another device."
        )


def assert_model_device(model: nn.Module, device: torch.device) -> None:
    for name, parameter in model.named_parameters():
        assert_tensor_device(parameter, f"model parameter {name}", device)
    for name, buffer in model.named_buffers():
        assert_tensor_device(buffer, f"model buffer {name}", device)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_int_list(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def canonical_class(value: Any) -> str | None:
    text = str(value).strip().lower().replace(" ", "_")
    aliases = {
        "left_hand": "left_hand", "lefthand": "left_hand", "left": "left_hand",
        "right_hand": "right_hand", "righthand": "right_hand", "right": "right_hand",
        "feet": "feet", "foot": "feet", "both_feet": "feet",
        "tongue": "tongue",
    }
    return aliases.get(text)


def natural_sort_key(value: str):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", str(value))]


def find_column(columns: Iterable[str], explicit: str | None, candidates: list[str]) -> str | None:
    cols = list(columns)
    if explicit:
        if explicit not in cols:
            raise ValueError(f"Col {explicit} missing")
        return explicit
    for c in candidates:
        if c in cols:
            return c
    return None


def resolve_labels(epochs: mne.Epochs, class_column: str | None) -> tuple[np.ndarray, str]:
    metadata = epochs.metadata
    if metadata is not None and len(metadata) == len(epochs):
        col = find_column(metadata.columns, class_column, ["class", "class_name", "label"])
        if col:
            labels = [CLASS_TO_INDEX[canonical_class(x)] for x in metadata[col]]
            return np.array(labels, dtype=np.int64), f"metadata:{col}"
    rev = {int(code): name for name, code in epochs.event_id.items()}
    labels = [CLASS_TO_INDEX[canonical_class(rev[code])] for code in epochs.events[:, 2]]
    return np.array(labels, dtype=np.int64), "mne_event_id"


def resolve_runs(epochs: mne.Epochs, run_column: str | None) -> tuple[np.ndarray, str]:
    metadata = epochs.metadata
    if metadata is None:
        raise ValueError("Metadata required")
    col = find_column(metadata.columns, run_column, ["run", "run_id"])
    if not col:
        raise ValueError("No run column")
    return metadata[col].astype(str).to_numpy(), col


def find_subject_files(epochs_dir: Path, subjects: list[int], session: str) -> dict[int, Path]:
    """Return exactly one epochs file per subject for the requested session."""
    token = re.compile(rf"(?<![A-Za-z0-9]){re.escape(session)}(?![A-Za-z0-9])")
    files_dict = {}
    for sub in subjects:
        available = sorted(epochs_dir.glob(f"sub-{sub:02d}_*epo.fif"))
        matches = [path for path in available if token.search(path.name)]
        if len(matches) != 1:
            problem = "No" if not matches else "Ambiguous"
            found = [path.name for path in (matches or available)]
            raise FileNotFoundError(
                f"{problem} epochs file for subject {sub}, session {session!r} "
                f"in {epochs_dir}. Files found: {found}"
            )
        files_dict[sub] = matches[0]
    return files_dict


def validate_session(epochs: mne.Epochs, session: str, fif_path: Path) -> None:
    """Require every epoch's metadata to carry the requested session."""
    metadata = epochs.metadata
    if metadata is None or "session" not in metadata.columns:
        raise ValueError(f"{fif_path}: metadata column 'session' is required")
    found = sorted(set(metadata["session"].astype(str)))
    if found != [session]:
        raise ValueError(f"{fif_path}: expected session {session!r}, found {found}")


def load_subject_epochs(
    fif_path: Path,
    subject: int,
    run_column: str | None,
    class_column: str | None,
    expected_channels: list[str] | None,
    session: str,
) -> dict[str, Any]:
    """Read/parse MNE data on CPU; numerical tensor preparation happens on GPU."""
    # MNE's FIF decoding and metadata handling are CPU operations.
    epochs = mne.read_epochs(str(fif_path), preload=True, verbose="ERROR")
    validate_session(epochs, session, fif_path)
    eeg_picks = mne.pick_types(epochs.info, eeg=True)
    channel_names = [epochs.ch_names[i] for i in eeg_picks]
    y, label_src = resolve_labels(epochs, class_column)
    runs, run_src = resolve_runs(epochs, run_column)
    unique_runs = sorted(np.unique(runs).tolist(), key=natural_sort_key)

    # Keep signal values in their original MNE unit here. The conversion to
    # float32 and scaling to microvolts are deliberately performed on the GPU.
    data = epochs.get_data(picks=eeg_picks)
    X = data[:, np.newaxis, :, :]
    return {
        "subject": subject,
        "session": session,
        "X": X,
        "y": y,
        "runs": runs,
        "run_values": unique_runs,
        "channel_names": channel_names,
        "times": epochs.times.copy(),
        "sampling_rate_hz": float(epochs.info["sfreq"]),
        "label_source": label_src,
        "run_source": run_src,
        "fif_path": str(fif_path),
        "preprocessing_config_path": None,
        "preprocessing_config_sha256": None,
    }


def to_device_tensors(
    X_numpy: np.ndarray,
    y_numpy: np.ndarray,
    run_ids_numpy: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transfer a subject once; keep the complete subject dataset on device."""
    # .to(device, dtype=...) performs the float64 -> float32 conversion as part
    # of the GPU transfer when the source MNE array is float64.
    X_gpu = torch.from_numpy(np.ascontiguousarray(X_numpy)).to(
        device=device, dtype=torch.float32
    )
    # Existing signal scaling was multiplication by 1e6 (Volts -> microvolts).
    X_gpu.mul_(1e6)
    y_gpu = torch.from_numpy(np.ascontiguousarray(y_numpy, dtype=np.int64)).to(
        device=device, dtype=torch.long
    )
    run_ids_gpu = torch.from_numpy(
        np.ascontiguousarray(run_ids_numpy, dtype=np.int64)
    ).to(device=device, dtype=torch.long)

    assert_tensor_device(X_gpu, "EEG input", device)
    assert_tensor_device(y_gpu, "labels", device)
    assert_tensor_device(run_ids_gpu, "run IDs", device)
    if not torch.isfinite(X_gpu).all().item():
        raise ValueError("EEG input contains NaN or Inf after GPU transfer/scaling")
    return X_gpu, y_gpu, run_ids_gpu


def iter_device_batches(
    X: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    *,
    shuffle: bool,
    seed: int,
    device: torch.device,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield mini-batches indexed and materialized on the selected device."""
    assert_tensor_device(X, "batch input X", device)
    assert_tensor_device(y, "batch labels y", device)
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X/y length mismatch: {X.shape[0]} != {y.shape[0]}")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    if shuffle:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))
        order = torch.randperm(X.shape[0], device=device, generator=generator)
    else:
        order = torch.arange(X.shape[0], device=device)

    for start in range(0, X.shape[0], batch_size):
        batch_indices = order[start : start + batch_size]
        xb = X.index_select(0, batch_indices)
        yb = y.index_select(0, batch_indices)
        assert_tensor_device(xb, "mini-batch X", device)
        assert_tensor_device(yb, "mini-batch y", device)
        yield xb, yb


def evaluate_loss(
    model: nn.Module,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    criterion: nn.Module,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[float, float]:
    """GPU validation; only two scalar values are copied back for logging."""
    assert_tensor_device(X_val, "validation X", device)
    assert_tensor_device(y_val, "validation y", device)
    assert_model_device(model, device)
    model.eval()

    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    total_correct = torch.zeros((), dtype=torch.long, device=device)
    total_n = 0
    with torch.inference_mode():
        for xb, yb in iter_device_batches(
            X_val, y_val, batch_size, shuffle=False, seed=0, device=device
        ):
            logits = model(xb)
            assert_tensor_device(logits, "validation logits", device)
            loss = criterion(logits, yb)
            n = int(yb.shape[0])
            total_loss += loss.to(torch.float64) * n
            total_correct += (logits.argmax(dim=1) == yb).sum()
            total_n += n

    if total_n == 0:
        raise ValueError("Validation split is empty")
    return (total_loss / total_n).item(), (total_correct.to(torch.float64) / total_n).item()


def fit_with_early_stopping(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    *,
    seed: int,
    device: torch.device,
    learning_rate: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    min_delta: float,
    gradient_clip: float,
    dropout: float,
) -> dict[str, Any]:
    """Train on GPU and keep the early-stopping snapshot on the same device."""
    set_seed(seed)
    assert_tensor_device(X_train, "training X", device)
    assert_tensor_device(y_train, "training y", device)
    assert_tensor_device(X_val, "validation X", device)
    assert_tensor_device(y_val, "validation y", device)
    if max_epochs < 1 or patience < 1:
        raise ValueError("max_epochs and patience must both be >= 1")

    model = EEGNet(dropout=dropout).to(device)
    assert_model_device(model, device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    bad_epochs = 0
    history = []
    stop_reason = "max_epochs"

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        train_correct = torch.zeros((), dtype=torch.long, device=device)
        train_n = 0

        for xb, yb in iter_device_batches(
            X_train, y_train, batch_size, shuffle=True, seed=seed + epoch, device=device
        ):
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            assert_tensor_device(logits, "training logits", device)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            model.apply_max_norm()
            assert_model_device(model, device)

            n = int(yb.shape[0])
            train_loss_sum += loss.detach().to(torch.float64) * n
            train_correct += (logits.detach().argmax(dim=1) == yb).sum()
            train_n += n

        if train_n == 0:
            raise ValueError("Training split is empty")

        train_loss = (train_loss_sum / train_n).item()
        train_accuracy = (train_correct.to(torch.float64) / train_n).item()
        val_loss, val_accuracy = evaluate_loss(
            model, X_val, y_val, criterion, batch_size=batch_size, device=device
        )
        if not math.isfinite(val_loss):
            raise RuntimeError(f"Non-finite validation loss at epoch {epoch}: {val_loss}")

        improved = val_loss < (best_loss - min_delta)
        if improved:
            best_loss = val_loss
            best_epoch = epoch
            # Snapshot stays on GPU; no per-epoch GPU -> CPU state transfer.
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "improved": improved,
            "bad_epochs": bad_epochs,
        })

        if bad_epochs >= patience:
            stop_reason = "patience"
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid best model state")
    model.load_state_dict(best_state)
    del best_state

    # The selected inner model is not used for outer-fold inference. Do not
    # return/retain it on the GPU; only return selection metadata and history.
    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "epochs_ran": epoch,
        "stop_reason": stop_reason,
        "history": history,
    }


def fit_fixed_epochs(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int,
    *,
    seed: int,
    device: torch.device,
    learning_rate: float,
    batch_size: int,
    gradient_clip: float,
    dropout: float,
) -> nn.Module:
    """Refit the outer training fold using GPU-resident tensors and batches."""
    set_seed(seed)
    assert_tensor_device(X_train, "outer training X", device)
    assert_tensor_device(y_train, "outer training y", device)
    if epochs < 1:
        raise ValueError("epochs must be >= 1")

    model = EEGNet(dropout=dropout).to(device)
    assert_model_device(model, device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in iter_device_batches(
            X_train, y_train, batch_size, shuffle=True, seed=seed + epoch, device=device
        ):
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            assert_tensor_device(logits, "outer training logits", device)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            model.apply_max_norm()
            assert_model_device(model, device)

    return model


def predict_model(
    model: nn.Module,
    X: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """GPU inference; transfer the completed predictions to CPU only once."""
    assert_tensor_device(X, "inference X", device)
    assert_model_device(model, device)
    model.eval()
    prediction_chunks = []
    probability_chunks = []

    with torch.inference_mode():
        for start in range(0, X.shape[0], batch_size):
            xb = X[start : start + batch_size]
            assert_tensor_device(xb, "inference mini-batch", device)
            logits = model(xb)
            assert_tensor_device(logits, "inference logits", device)
            probability_chunks.append(torch.softmax(logits, dim=1))
            prediction_chunks.append(logits.argmax(dim=1))

    if not prediction_chunks:
        raise ValueError("Inference split is empty")
    # CPU is used only here because sklearn and the output tables consume NumPy.
    predictions = torch.cat(prediction_chunks).detach().cpu().numpy()
    probabilities = torch.cat(probability_chunks).detach().cpu().numpy()
    return predictions, probabilities


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def summarize_results(pred_df: pd.DataFrame, fold_df: pd.DataFrame, output_dir: Path):
    subject_seed_rows = []
    for (subject, seed), part in pred_df.groupby(["subject", "base_seed"]):
        metrics = calculate_metrics(part["y_true_index"].to_numpy(), part["y_pred_index"].to_numpy())
        subject_seed_rows.append({"subject": int(subject), "base_seed": int(seed), **metrics})
    subject_seed_df = pd.DataFrame(subject_seed_rows)
    subject_seed_df.to_csv(output_dir / "subject_seed_metrics.csv", index=False)

    subj_summary = subject_seed_df.groupby("subject")[["accuracy", "balanced_accuracy", "macro_f1"]].mean().reset_index()
    subj_summary.to_csv(output_dir / "subject_summary.csv", index=False)

    group_summary = subject_seed_df[["accuracy", "balanced_accuracy", "macro_f1"]].agg(["mean", "std"]).T.reset_index()
    group_summary.columns = ["metric", "mean", "std"]
    group_summary.to_csv(output_dir / "group_summary.csv", index=False)

    labels = [0, 1, 2, 3]
    cm = confusion_matrix(pred_df["y_true_index"], pred_df["y_pred_index"], labels=labels)
    row_totals = cm.sum(axis=1, keepdims=True)
    cm_normalized = np.divide(
        cm.astype(np.float32), row_totals,
        out=np.zeros_like(cm, dtype=np.float32), where=row_totals != 0,
    )
    pd.DataFrame(cm_normalized).to_csv(
        output_dir / "confusion_matrix_mean_normalized.csv", index=False, header=False
    )

    # Create actual per-seed confusion counts using the seeds present in the run.
    confusion_rows = []
    for seed, part in pred_df.groupby("base_seed"):
        seed_cm = confusion_matrix(part["y_true_index"], part["y_pred_index"], labels=labels)
        for true_idx, pred_idx in np.ndindex(seed_cm.shape):
            confusion_rows.append({
                "base_seed": int(seed),
                "y_true": CLASS_NAMES[true_idx],
                "y_pred": CLASS_NAMES[pred_idx],
                "count": int(seed_cm[true_idx, pred_idx]),
            })
    pd.DataFrame(confusion_rows).to_csv(
        output_dir / "confusion_matrices_by_seed_long.csv", index=False
    )

    # Actual aggregate metrics per seed; no synthetic constant accuracy values.
    seed_rows = []
    for seed, part in pred_df.groupby("base_seed"):
        seed_rows.append({
            "base_seed": int(seed),
            **calculate_metrics(part["y_true_index"].to_numpy(), part["y_pred_index"].to_numpy()),
        })
    pd.DataFrame(seed_rows).to_csv(output_dir / "seed_group_summary.csv", index=False)
    return subject_seed_df, subj_summary, group_summary


def make_classical_comparison(eegnet_summary: pd.DataFrame, classical_csv: Path, output_dir: Path):
    """Combine EEGNet with a real classical-results CSV; never invent baselines."""
    if classical_csv is None:
        print("Classical comparison skipped: --classical-within-csv was not supplied.")
        return
    if not classical_csv.is_file():
        raise FileNotFoundError(f"Classical results CSV not found: {classical_csv}")

    classical = pd.read_csv(classical_csv)
    required = {"subject", "model", "accuracy"}
    missing = required.difference(classical.columns)
    if missing:
        raise ValueError(
            f"Classical CSV is missing required columns: {sorted(missing)}. "
            "Expected: subject, model, accuracy."
        )

    eegnet_part = eegnet_summary[["subject", "accuracy"]].copy()
    eegnet_part["model"] = "EEGNet"
    combined = pd.concat([classical[["subject", "model", "accuracy"]], eegnet_part], ignore_index=True)
    combined.to_csv(output_dir / "within_session_subject_level_comparison.csv", index=False)
    grp = combined.groupby("model")["accuracy"].agg(["mean", "std"]).reset_index()
    grp.to_csv(output_dir / "within_session_group_comparison.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subjects", type=parse_int_list, default=parse_int_list("1,2,3,4,5,6,7,8,9"))
    parser.add_argument("--session", choices=SESSIONS, default="0train")
    parser.add_argument("--seeds", type=parse_int_list, default=parse_int_list("2026,2027,2028,2029,2030"))
    parser.add_argument("--run-column", type=str, default=None)
    parser.add_argument("--class-column", type=str, default=None)
    parser.add_argument("--classical-within-csv", type=Path, default=None)
    parser.add_argument("--skip-classical-comparison", action="store_true")
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda"], default="auto",
        help="auto/cuda require an available CUDA GPU; there is no implicit CPU fallback",
    )
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--max-folds", type=int, default=6)
    parser.add_argument("--no-checkpoints", action="store_true")
    args = parser.parse_args()

    run_start = time.perf_counter()
    device = resolve_device(args.device)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = find_subject_files(args.epochs_dir, args.subjects, args.session)

    config = {
        "milestone": "4.2",
        "session": args.session,
        "subjects": args.subjects,
        "seeds": args.seeds,
        "save_checkpoints": not args.no_checkpoints,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "pytorch_version": torch.__version__,
        "pytorch_cuda_version": torch.version.cuda,
        "model": {"expected_trainable_parameters": 3420},
        "complete_benchmark": True,
    }
    with open(output_dir / "experiment_config.json", "w") as f:
        json.dump(config, f, indent=2, default=_json_default)

    predictions_all, folds_all, histories_all, input_validation_rows = [], [], [], []

    for subject in args.subjects:
        data = load_subject_epochs(
            paths[subject], subject, args.run_column, args.class_column, None, args.session
        )

        # Encode run names on CPU (small metadata operation), then keep run IDs
        # and all fold comparisons/masks on the same device as the EEG tensor.
        run_to_index = {run_name: i for i, run_name in enumerate(data["run_values"])}
        run_ids_numpy = np.fromiter(
            (run_to_index[value] for value in data["runs"]),
            dtype=np.int64,
            count=len(data["runs"]),
        )
        X_gpu, y_gpu, run_ids_gpu = to_device_tensors(
            data["X"], data["y"], run_ids_numpy, device
        )
        del data["X"]  # release the CPU copy after its one-time transfer

        # Signal range is calculated on GPU; .item() returns only the two
        # scalar values needed for the CSV validation record.
        signal_min_uv = X_gpu.amin().item()
        signal_max_uv = X_gpu.amax().item()
        input_validation_rows.append({
            "subject": subject,
            "session": data["session"],
            "epochs_file": data["fif_path"],
            "n_epochs": int(X_gpu.shape[0]),
            "tensor_shape": str(tuple(X_gpu.shape)),
            "n_eeg_channels": int(X_gpu.shape[2]),
            "n_time_samples": int(X_gpu.shape[3]),
            "sampling_rate_hz": data["sampling_rate_hz"],
            "tmin_seconds": float(data["times"][0]),
            "tmax_seconds": float(data["times"][-1]),
            "run_column": data["run_source"],
            "class_source": data["label_source"],
            "run_values": ";".join(data["run_values"]),
            "channel_names": ";".join(data["channel_names"]),
            "preprocessing_config_path": None,
            "preprocessing_config_sha256": None,
            "signal_min_uv": signal_min_uv,
            "signal_max_uv": signal_max_uv,
            "tensor_device": str(X_gpu.device),
            "tensor_dtype": str(X_gpu.dtype),
        })
        print(
            f"Subject {subject:02d}: X={tuple(X_gpu.shape)} {X_gpu.dtype} on {X_gpu.device}; "
            f"y={tuple(y_gpu.shape)} on {y_gpu.device}"
        )

        y_numpy = data["y"]
        groups_numpy = data["runs"]
        run_values = data["run_values"]

        for base_seed in args.seeds:
            seed_oof_pred = np.full(len(y_numpy), -1, dtype=np.int64)
            seed_oof_prob = np.full((len(y_numpy), 4), np.nan, dtype=np.float32)

            for outer_idx, outer_test_run in enumerate(run_values[: args.max_folds]):
                inner_val_idx = (outer_idx + 1) % len(run_values)
                inner_val_run = run_values[inner_val_idx]

                # These masks are generated on GPU, not by NumPy/CPU.
                outer_test_mask_gpu = run_ids_gpu == outer_idx
                outer_train_mask_gpu = ~outer_test_mask_gpu
                inner_val_mask_gpu = run_ids_gpu == inner_val_idx
                inner_train_mask_gpu = outer_train_mask_gpu & ~inner_val_mask_gpu

                fold_base = int(base_seed + subject * 100000 + outer_idx * 1000)
                inner = fit_with_early_stopping(
                    X_gpu[inner_train_mask_gpu],
                    y_gpu[inner_train_mask_gpu],
                    X_gpu[inner_val_mask_gpu],
                    y_gpu[inner_val_mask_gpu],
                    seed=fold_base + 11,
                    device=device,
                    learning_rate=args.learning_rate,
                    batch_size=args.batch_size,
                    max_epochs=args.max_epochs,
                    patience=args.patience,
                    min_delta=args.min_delta,
                    gradient_clip=args.gradient_clip,
                    dropout=args.dropout,
                )
                best_epoch = inner["best_epoch"]
                for row in inner["history"]:
                    histories_all.append({
                        "subject": subject,
                        "base_seed": base_seed,
                        "outer_test_run": outer_test_run,
                        "inner_validation_run": inner_val_run,
                        "phase": "inner_epoch_selection",
                        **row,
                    })

                final_model = fit_fixed_epochs(
                    X_gpu[outer_train_mask_gpu],
                    y_gpu[outer_train_mask_gpu],
                    epochs=best_epoch,
                    seed=fold_base + 29,
                    device=device,
                    learning_rate=args.learning_rate,
                    batch_size=args.batch_size,
                    gradient_clip=args.gradient_clip,
                    dropout=args.dropout,
                )

                if not args.no_checkpoints:
                    ckpt_dir = output_dir / "checkpoints" / f"sub-{subject:02d}" / f"seed-{base_seed}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    # Checkpoint serialization is an intentional CPU output
                    # boundary so saved files remain portable across machines.
                    portable_state = {
                        key: value.detach().cpu()
                        for key, value in final_model.state_dict().items()
                    }
                    torch.save({"state_dict": portable_state}, ckpt_dir / f"fold_{outer_idx + 1}.pt")
                    del portable_state

                test_indices_gpu = torch.nonzero(outer_test_mask_gpu, as_tuple=True)[0]
                test_idx = test_indices_gpu.detach().cpu().numpy()
                preds, probs = predict_model(final_model, X_gpu[outer_test_mask_gpu], device)
                seed_oof_pred[test_idx] = preds
                seed_oof_prob[test_idx] = probs

                # sklearn metrics are CPU/NumPy operations; only this fold's
                # ground-truth labels are copied out after GPU inference.
                y_test_numpy = y_gpu.index_select(0, test_indices_gpu).detach().cpu().numpy()
                fm = calculate_metrics(y_test_numpy, preds)
                folds_all.append({
                    "subject": subject,
                    "base_seed": base_seed,
                    "outer_fold": outer_idx + 1,
                    "outer_test_run": outer_test_run,
                    "inner_validation_run": inner_val_run,
                    "inner_random_seed": fold_base + 11,
                    "final_random_seed": fold_base + 29,
                    "n_inner_train": int(torch.count_nonzero(inner_train_mask_gpu).item()),
                    "n_inner_validation": int(torch.count_nonzero(inner_val_mask_gpu).item()),
                    "n_outer_train_refit": int(torch.count_nonzero(outer_train_mask_gpu).item()),
                    "n_outer_test": int(torch.count_nonzero(outer_test_mask_gpu).item()),
                    "inner_best_epoch": best_epoch,
                    "inner_epochs_ran": inner["epochs_ran"],
                    "inner_best_val_loss": inner["best_val_loss"],
                    "inner_stop_reason": inner["stop_reason"],
                    "final_refit_epochs": best_epoch,
                    **{f"test_{k}": v for k, v in fm.items()},
                })

                del final_model, inner
                del test_indices_gpu, y_test_numpy

            for idx in range(len(y_numpy)):
                row = {
                    "subject": subject,
                    "base_seed": base_seed,
                    "epoch_index": idx,
                    "run": groups_numpy[idx],
                    "y_true_index": int(y_numpy[idx]),
                    "y_true": CLASS_NAMES[int(y_numpy[idx])],
                    "y_pred_index": int(seed_oof_pred[idx]),
                    "y_pred": CLASS_NAMES[int(seed_oof_pred[idx])],
                }
                for c, name in enumerate(CLASS_NAMES):
                    row[f"prob_{name}"] = float(seed_oof_prob[idx, c])
                predictions_all.append(row)

        print(f"Completed Subject {subject:02d}")
        del X_gpu, y_gpu, run_ids_gpu
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pd.DataFrame(predictions_all).to_csv(output_dir / "oof_predictions.csv", index=False)
    pd.DataFrame(folds_all).to_csv(output_dir / "fold_summary.csv", index=False)
    pd.DataFrame(input_validation_rows).to_csv(output_dir / "input_validation.csv", index=False)
    pd.DataFrame(histories_all).to_csv(output_dir / "training_history.csv", index=False)

    sub_seed_df, subj_summary, group_summary = summarize_results(
        pd.DataFrame(predictions_all), pd.DataFrame(folds_all), output_dir
    )
    if not args.skip_classical_comparison:
        make_classical_comparison(subj_summary, args.classical_within_csv, output_dir)

    # Plot observed validation losses, averaged over folds/seeds/subjects.
    history_df = pd.DataFrame(histories_all)
    if not history_df.empty and "val_loss" in history_df.columns:
        validation_curve = history_df.groupby("epoch")["val_loss"].agg(["mean", "std"]).reset_index()
        fig, ax = plt.subplots()
        ax.plot(validation_curve["epoch"], validation_curve["mean"], label="Mean validation loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation loss")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "inner_validation_loss_by_epoch.png")
        plt.close(fig)

    run_summary = {
        "complete_benchmark": True,
        "session": args.session,
        "subjects_completed": args.subjects,
        "seeds_completed": args.seeds,
        "elapsed_seconds": time.perf_counter() - run_start,
        "device": str(device),
    }
    with open(output_dir / "run_summary.json", "w") as f:
        json.dump(run_summary, f, indent=2)


if __name__ == "__main__":
    main()
