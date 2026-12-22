#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Small, leakage-conscious PyTorch training utilities for EEGNet."""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    """Set Python, NumPy and PyTorch RNGs for repeatable same-stack runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=False)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


@dataclass
class EarlyStopping:
    """Track validation loss and restore the best model state.

    Improvement is defined as val_loss < best_loss - min_delta.
    Equal or higher losses consume patience. ``step`` returns True once the
    number of consecutive non-improving epochs reaches ``patience``.
    """

    patience: int = 30
    min_delta: float = 0.0
    best_loss: float = float("inf")
    best_epoch: int = 0
    bad_epochs: int = 0
    best_state: dict[str, torch.Tensor] | None = None

    def __post_init__(self) -> None:
        if self.patience < 1:
            raise ValueError("patience must be >=1")
        if self.min_delta < 0:
            raise ValueError("min_delta must be >=0")

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        if not np.isfinite(val_loss):
            raise FloatingPointError(f"Non-finite validation loss at epoch {epoch}: {val_loss}")
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = float(val_loss)
            self.best_epoch = int(epoch)
            self.bad_epochs = 0
            self.best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience

    def restore_best(self, model: nn.Module) -> None:
        if self.best_state is None:
            raise RuntimeError("No best model state exists; call step with a finite loss first")
        model.load_state_dict(self.best_state)


@dataclass
class TrainConfig:
    max_epochs: int = 300
    patience: int = 30
    min_delta: float = 1e-4
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    gradient_clip_norm: float = 1.0

    def validate(self) -> None:
        if self.max_epochs < 1 or self.patience < 1:
            raise ValueError("max_epochs and patience must be >=1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0 or self.gradient_clip_norm <= 0:
            raise ValueError("weight_decay must be >=0 and gradient_clip_norm >0")


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    gradient_clip_norm: float,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    correct = 0
    count = 0

    for xb, yb in loader:
        xb = xb.to(device=device, dtype=torch.float32, non_blocking=True)
        yb = yb.to(device=device, dtype=torch.long, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(xb)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Model produced non-finite logits")
            loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                raise FloatingPointError("Training/validation loss became non-finite")
            if training:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=gradient_clip_norm
                )
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError("Gradient norm became non-finite")
                optimizer.step()
                if hasattr(model, "project_constraints_"):
                    model.project_constraints_()
        batch_size = int(yb.shape[0])
        loss_sum += float(loss.detach().item()) * batch_size
        correct += int((logits.detach().argmax(dim=1) == yb).sum().item())
        count += batch_size

    if count == 0:
        raise ValueError("DataLoader produced no observations")
    return loss_sum / count, correct / count


def fit_with_early_stopping(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    *,
    config: TrainConfig | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, object]:
    """Train on train_loader, choose epoch on validation_loader, restore best.

    The caller is responsible for ensuring that the validation loader contains
    only a group/run drawn from the outer training partition, never the outer
    test run. This function never accesses an outer test set.
    """
    cfg = config or TrainConfig()
    cfg.validate()
    device = torch.device(device)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    stopper = EarlyStopping(patience=cfg.patience, min_delta=cfg.min_delta)
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg.max_epochs + 1):
        train_loss, train_accuracy = _run_epoch(
            model, train_loader, criterion, device, optimizer, cfg.gradient_clip_norm
        )
        val_loss, val_accuracy = _run_epoch(
            model, validation_loader, criterion, device, None, cfg.gradient_clip_norm
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "validation_loss": val_loss,
                "train_accuracy": train_accuracy,
                "validation_accuracy": val_accuracy,
            }
        )
        if stopper.step(val_loss, model, epoch):
            break

    stopper.restore_best(model)
    return {
        "history": history,
        "best_epoch": stopper.best_epoch,
        "best_validation_loss": stopper.best_loss,
        "epochs_run": len(history),
        "stopped_early": len(history) < cfg.max_epochs,
        "early_stopping": asdict(stopper) | {"best_state": None},
    }
