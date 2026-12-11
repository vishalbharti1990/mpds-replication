"""M7 — Siamese CNN Model (MPD-S Replication).

Implements the exact Table 2 architecture from Park et al. (2022):
- Shared 5-layer Conv2d-BatchNorm2d-ReLU branch + Flatten + Sigmoid (D13)
- Element-wise absolute difference |f_a - f_b|
- 3-layer Linear-BatchNorm1d-ReLU head producing a single logit (D14, D15)
Total trainable parameters: 406,335,280.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class SiameseBranch(nn.Module):
    """Shared CNN branch (Table 2: Conv2d-1..5 + BatchNorm2d-1..5 + ReLU + Flatten + Sigmoid)."""

    def __init__(self, model_cfg: dict[str, Any]) -> None:
        super().__init__()
        in_ch: int = int(model_cfg["in_channels"])
        conv_channels: list[int] = [int(c) for c in model_cfg["conv_channels"]]
        kernel_size: int = int(model_cfg["conv_kernel_size"])
        strides: list[int] = [int(s) for s in model_cfg["conv_strides"]]
        padding: int = int(model_cfg["conv_padding"])
        bias: bool = bool(model_cfg["conv_bias"])
        self.sigmoid_after_flatten: bool = bool(model_cfg["sigmoid_after_flatten"])

        layers: list[nn.Module] = []
        prev_ch = in_ch
        for out_ch, stride in zip(conv_channels, strides):
            layers.append(
                nn.Conv2d(
                    prev_ch,
                    out_ch,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    bias=bias,
                )
            )
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            prev_ch = out_ch

        self.conv_blocks = nn.Sequential(*layers)
        self.flatten = nn.Flatten(start_dim=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward a single batch of piano-roll images (B, 1, 128, 320) -> (B, 98560)."""
        x = self.conv_blocks(x)
        x = self.flatten(x)
        if self.sigmoid_after_flatten:
            x = self.sigmoid(x)
        return x


class SiameseHead(nn.Module):
    """Fully-connected head on |f_a - f_b| (Table 2: Linear-1..3 + BatchNorm1d-1..2 + ReLU)."""

    def __init__(self, model_cfg: dict[str, Any]) -> None:
        super().__init__()
        flatten_dim: int = int(model_cfg["flatten_dim"])
        fc_dims: list[int] = [int(d) for d in model_cfg["fc_dims"]]
        bias: bool = bool(model_cfg["fc_bias"])
        act_name: str = str(model_cfg.get("fc_activation", "relu")).lower()

        if len(fc_dims) != 3:
            raise ValueError(f"Expected 3 fc_dims in Table 2, got {fc_dims}")

        def _make_act() -> nn.Module:
            if act_name == "relu":
                return nn.ReLU(inplace=True)
            raise ValueError(f"Unsupported fc_activation: {act_name}")

        self.fc1 = nn.Linear(flatten_dim, fc_dims[0], bias=bias)
        self.bn1 = nn.BatchNorm1d(fc_dims[0])
        self.act1 = _make_act()

        self.fc2 = nn.Linear(fc_dims[0], fc_dims[1], bias=bias)
        self.bn2 = nn.BatchNorm1d(fc_dims[1])
        self.act2 = _make_act()

        self.fc3 = nn.Linear(fc_dims[1], fc_dims[2], bias=bias)

    def forward(self, diff: torch.Tensor) -> torch.Tensor:
        """Forward |f_a - f_b| of shape (B, 98560) -> logit of shape (B, 1)."""
        x = self.act1(self.bn1(self.fc1(diff)))
        x = self.act2(self.bn2(self.fc2(x)))
        logit = self.fc3(x)
        return logit


class MPDSiameseCNN(nn.Module):
    """MPD-S Siamese CNN model (Table 2)."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        model_cfg = config["model"]
        self.branch = SiameseBranch(model_cfg)
        self.head = SiameseHead(model_cfg)

    def forward_branch(self, x: torch.Tensor) -> torch.Tensor:
        """Compute flattened branch embedding f(x) of shape (B, 98560)."""
        return self.branch(x)

    def forward_head(self, f_a: torch.Tensor, f_b: torch.Tensor) -> torch.Tensor:
        """Compute similarity logit from cached branch embeddings f_a, f_b."""
        diff = torch.abs(f_a - f_b)
        return self.head(diff)

    def forward(self, img_a: torch.Tensor, img_b: torch.Tensor) -> torch.Tensor:
        """Compute similarity logit for image pair (img_a, img_b), shape (B, 1)."""
        f_a = self.forward_branch(img_a)
        f_b = self.forward_branch(img_b)
        return self.forward_head(f_a, f_b)

    @staticmethod
    def similarity_from_logit(logit: torch.Tensor) -> torch.Tensor:
        """Convert raw logit to similarity probability in [0, 1]."""
        return torch.sigmoid(logit)


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

