"""Unit tests for M7 (src/model.py) and M0 (src/bench.py) acceptance criteria."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torchinfo import summary

from src.bench import resolve_device_profile, seed_everything
from src.model import MPDSiameseCNN, count_trainable_parameters, load_config


@pytest.fixture(scope="module")
def config() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    return load_config(cfg_path)


def test_table2_parameter_count_and_layer_shapes(config: dict) -> None:
    """Verify exact 406,335,280 trainable parameters and every Table 2 layer shape & param count."""
    model = MPDSiameseCNN(config)
    total_params = count_trainable_parameters(model)
    assert total_params == 406_335_280, f"Expected 406,335,280 params, got {total_params}"

    # Verify per-layer parameter counts from Table 2
    conv_blocks = model.branch.conv_blocks
    expected_branch = [
        # (layer_idx, expected_params, expected_out_shape)
        (0, 144, (2, 16, 63, 159)),       # Conv2d-1
        (1, 32, (2, 16, 63, 159)),        # BatchNorm2d-1
        (3, 9_216, (2, 64, 31, 79)),      # Conv2d-2
        (4, 128, (2, 64, 31, 79)),        # BatchNorm2d-2
        (6, 73_728, (2, 128, 15, 39)),    # Conv2d-3
        (7, 256, (2, 128, 15, 39)),       # BatchNorm2d-3
        (9, 147_456, (2, 128, 13, 37)),   # Conv2d-4
        (10, 256, (2, 128, 13, 37)),      # BatchNorm2d-4
        (12, 294_912, (2, 256, 11, 35)),  # Conv2d-5
        (13, 512, (2, 256, 11, 35)),      # BatchNorm2d-5
    ]

    x = torch.zeros((2, 1, 128, 320), dtype=torch.float32)
    expected_map = {idx: (p, shp) for idx, p, shp in expected_branch}
    for idx, layer in enumerate(conv_blocks):
        x = layer(x)
        if idx in expected_map:
            exp_p, exp_shape = expected_map[idx]
            actual_p = sum(p.numel() for p in layer.parameters())
            assert actual_p == exp_p, f"Layer {idx} params {actual_p} != {exp_p}"
            assert tuple(x.shape) == exp_shape, f"Layer {idx} shape {tuple(x.shape)} != {exp_shape}"

    # Verify flatten shape (2, 98560)
    flat = model.branch.flatten(x)
    assert tuple(flat.shape) == (2, 98_560)

    # Verify Head parameter counts and output shapes from Table 2
    head = model.head
    assert sum(p.numel() for p in head.fc1.parameters()) == 403_701_760
    assert sum(p.numel() for p in head.bn1.parameters()) == 8_192
    assert sum(p.numel() for p in head.fc2.parameters()) == 2_097_152
    assert sum(p.numel() for p in head.bn2.parameters()) == 1_024
    assert sum(p.numel() for p in head.fc3.parameters()) == 512

    # Verify torchinfo summary runs and reports 406,335,280 trainable params
    info = summary(
        model,
        input_size=[(2, 1, 128, 320), (2, 1, 128, 320)],
        col_names=("input_size", "output_size", "num_params"),
        device="cpu",
        verbose=0,
    )
    assert info.trainable_params == 406_335_280


def test_m0_cpu_fallback_rejected(config: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify M0 exits with a clear error message when CUDA is unavailable (no silent CPU fallback)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="No silent CPU fallback is permitted"):
        resolve_device_profile(config)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for 64-pair overfit test")
def test_overfit_64_pairs(config: dict) -> None:
    """Verify M7 overfits a 64-pair synthetic subset to near-zero loss on GPU."""
    seed_everything(42)
    profile = resolve_device_profile(config)
    device = torch.device("cuda:0")

    model = MPDSiameseCNN(config).to(device)
    model.train()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["training"]["lr"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=profile.use_grad_scaler)
    amp_dtype = torch.float16 if profile.precision == "fp16" else torch.bfloat16

    # Create 64 distinct synthetic pairs (32 identical positive pairs, 32 distinct negative pairs)
    b = 64
    img_a = torch.randint(0, 2, (b, 1, 128, 320), device=device, dtype=torch.float32)
    img_b = img_a.clone()
    # Make first 32 pairs slightly edited positives (label=1), next 32 completely different negatives (label=0)
    img_b[:32, :, 40:45, 50:80] = 1.0 - img_b[:32, :, 40:45, 50:80]
    img_b[32:] = torch.randint(0, 2, (32, 1, 128, 320), device=device, dtype=torch.float32)
    labels = torch.cat(
        [torch.ones((32, 1), device=device), torch.zeros((32, 1), device=device)], dim=0
    )

    initial_loss = None
    final_loss = None
    for step in range(40):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
            logits = model(img_a, img_b)
            loss = criterion(logits, labels)
        if step == 0:
            initial_loss = float(loss.item())
        final_loss = float(loss.item())

        if profile.use_grad_scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

    assert initial_loss is not None and final_loss is not None
    assert final_loss < 0.05, f"Expected overfit loss < 0.05 after 40 steps, got {final_loss:.4f}"

