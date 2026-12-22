#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compact EEGNet implementation for the BNCI2014_001 motor-imagery task.

Input convention: (batch, 1, channels, time_samples)
Output: unnormalised class logits (batch, n_classes).

This is an EEGNet-8,2-style PyTorch implementation inspired by Lawhern et al.
(2018), with temporal kernels selected for the project's 250 Hz sampling rate.
It is not intended to be a bit-for-bit reproduction of the original Keras code.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class EEGNetConfig:
    n_channels: int = 22
    n_samples: int = 751
    n_classes: int = 4
    sfreq: float = 250.0
    f1: int = 8
    depth_multiplier: int = 2
    f2: int = 16
    temporal_kernel: int = 125  # 0.5 s at 250 Hz; must be odd for symmetric padding.
    separable_kernel: int = 16
    dropout_rate: float = 0.5
    max_norm_spatial: float = 1.0
    max_norm_classifier: float = 0.25

    def validate(self) -> None:
        if self.n_channels < 1 or self.n_samples < 32:
            raise ValueError("n_channels must be >=1 and n_samples >=32")
        if self.n_classes < 2:
            raise ValueError("n_classes must be >=2")
        if self.f1 < 1 or self.depth_multiplier < 1 or self.f2 < 1:
            raise ValueError("f1, depth_multiplier and f2 must be positive")
        if self.temporal_kernel < 3 or self.temporal_kernel % 2 == 0:
            raise ValueError("temporal_kernel must be an odd integer >=3")
        if self.separable_kernel < 2:
            raise ValueError("separable_kernel must be >=2")
        if not 0.0 <= self.dropout_rate < 1.0:
            raise ValueError("dropout_rate must be in [0, 1)")
        if self.sfreq <= 0:
            raise ValueError("sfreq must be positive")


class EEGNet(nn.Module):
    """EEGNet-style depthwise-separable CNN for multichannel EEG epochs.

    Architecture:
      1. Temporal convolution: 1 -> F1 feature maps.
      2. Depthwise spatial convolution across all EEG channels (F1 groups,
         depth multiplier D), followed by BN, ELU and average pooling by 4.
      3. Separable temporal convolution (depthwise temporal + pointwise),
         followed by BN, ELU and average pooling by 8.
      4. Linear classifier producing logits for CrossEntropyLoss.

    The max-norm constraints are projected after each optimizer step by
    ``project_constraints_``. The training loop must call that method after
    ``optimizer.step()``.
    """

    def __init__(self, config: EEGNetConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if config is not None and kwargs:
            raise TypeError("Pass either config or keyword arguments, not both")
        self.config = config if config is not None else EEGNetConfig(**kwargs)
        self.config.validate()
        c = self.config

        # Block 1: learn temporal filters, then spatial filters per temporal map.
        temporal_pad_left = (c.temporal_kernel - 1) // 2
        temporal_pad_right = (c.temporal_kernel - 1) - temporal_pad_left
        self.temporal_pad = nn.ZeroPad2d(
            (temporal_pad_left, temporal_pad_right, 0, 0)
        )
        self.temporal_conv = nn.Conv2d(
            in_channels=1,
            out_channels=c.f1,
            kernel_size=(1, c.temporal_kernel),
            stride=1,
            padding=0,
            bias=False,
        )
        self.temporal_bn = nn.BatchNorm2d(c.f1, eps=1e-3, momentum=0.01)

        self.spatial_depthwise = nn.Conv2d(
            in_channels=c.f1,
            out_channels=c.f1 * c.depth_multiplier,
            kernel_size=(c.n_channels, 1),
            stride=1,
            padding=0,
            groups=c.f1,
            bias=False,
        )
        self.spatial_bn = nn.BatchNorm2d(
            c.f1 * c.depth_multiplier, eps=1e-3, momentum=0.01
        )
        self.elu1 = nn.ELU()
        self.pool1 = nn.AvgPool2d(kernel_size=(1, 4), stride=(1, 4))
        self.dropout1 = nn.Dropout(p=c.dropout_rate)

        # Block 2: depthwise temporal convolution + pointwise feature mixing.
        depth_channels = c.f1 * c.depth_multiplier
        separable_pad_left = (c.separable_kernel - 1) // 2
        separable_pad_right = (c.separable_kernel - 1) - separable_pad_left
        self.separable_pad = nn.ZeroPad2d(
            (separable_pad_left, separable_pad_right, 0, 0)
        )
        self.separable_depthwise = nn.Conv2d(
            in_channels=depth_channels,
            out_channels=depth_channels,
            kernel_size=(1, c.separable_kernel),
            stride=1,
            padding=0,
            groups=depth_channels,
            bias=False,
        )
        self.separable_pointwise = nn.Conv2d(
            in_channels=depth_channels,
            out_channels=c.f2,
            kernel_size=(1, 1),
            stride=1,
            padding=0,
            bias=False,
        )
        self.separable_bn = nn.BatchNorm2d(c.f2, eps=1e-3, momentum=0.01)
        self.elu2 = nn.ELU()
        self.pool2 = nn.AvgPool2d(kernel_size=(1, 8), stride=(1, 8))
        self.dropout2 = nn.Dropout(p=c.dropout_rate)

        n_temporal_after_pool1 = c.n_samples // 4
        n_temporal_after_pool2 = n_temporal_after_pool1 // 8
        if n_temporal_after_pool2 < 1:
            raise ValueError("n_samples is too short for the two pooling stages")
        self.n_features = c.f2 * n_temporal_after_pool2
        self.classifier = nn.Linear(self.n_features, c.n_classes, bias=True)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                "EEGNet expects (batch, 1, channels, samples); "
                f"received tensor with shape {tuple(x.shape)}"
            )
        expected = (1, self.config.n_channels, self.config.n_samples)
        if tuple(x.shape[1:]) != expected:
            raise ValueError(
                f"Expected input shape (batch, {expected[0]}, {expected[1]}, "
                f"{expected[2]}), received {tuple(x.shape)}"
            )
        if not x.is_floating_point():
            raise TypeError(f"Input must be floating point, received {x.dtype}")

        x = self.temporal_pad(x)
        x = self.temporal_conv(x)
        x = self.temporal_bn(x)
        x = self.spatial_depthwise(x)
        x = self.spatial_bn(x)
        x = self.elu1(x)
        x = self.pool1(x)
        x = self.dropout1(x)

        x = self.separable_pad(x)
        x = self.separable_depthwise(x)
        x = self.separable_pointwise(x)
        x = self.separable_bn(x)
        x = self.elu2(x)
        x = self.pool2(x)
        x = self.dropout2(x)

        x = torch.flatten(x, start_dim=1)
        if x.shape[1] != self.n_features:
            raise RuntimeError(
                f"Internal feature-size mismatch: expected {self.n_features}, "
                f"received {x.shape[1]}"
            )
        return self.classifier(x)  # logits; do not apply softmax before CrossEntropyLoss.

    @torch.no_grad()
    def project_constraints_(self) -> None:
        """Apply EEGNet-style max-norm constraints after an optimizer step."""
        spatial = self.spatial_depthwise.weight
        spatial_norm = spatial.flatten(start_dim=1).norm(p=2, dim=1, keepdim=True)
        spatial_scale = (
            self.config.max_norm_spatial / spatial_norm.clamp_min(1e-12)
        ).clamp(max=1.0)
        spatial.mul_(spatial_scale.view(-1, 1, 1, 1))

        dense = self.classifier.weight
        dense_norm = dense.norm(p=2, dim=1, keepdim=True)
        dense_scale = (
            self.config.max_norm_classifier / dense_norm.clamp_min(1e-12)
        ).clamp(max=1.0)
        dense.mul_(dense_scale)

    def architecture_summary(self) -> dict[str, Any]:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "architecture": "EEGNet-8,2-style",
            "config": asdict(self.config),
            "input_shape_per_trial": [1, self.config.n_channels, self.config.n_samples],
            "output_shape_per_trial": [self.config.n_classes],
            "flattened_features": self.n_features,
            "trainable_parameters": trainable,
            "logits_not_softmax": True,
        }
