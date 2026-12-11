"""M0 — Hardware & Precision Benchmark (MPD-S Replication).

Builds the M7 model, runs 50 training steps on synthetic inputs at batch size 64
with the configured precision from device_profile, and writes results/bench_<gpu>.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.model import MPDSiameseCNN, count_trainable_parameters, load_config


@dataclass
class RuntimeProfile:
    """Resolved hardware and precision profile."""

    profile_name: str
    gpu_name: str
    compute_capability: tuple[int, int]
    precision: str  # "fp16" | "bf16" | "fp32"
    use_grad_scaler: bool
    allow_tf32: bool


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device_profile(config: dict[str, Any]) -> RuntimeProfile:
    """Detect GPU architecture and resolve precision & TF32 settings from config.yaml.

    Exits with a clear RuntimeError if CUDA is unavailable or if the GPU architecture
    is unsupported by the current PyTorch/CUDA build (no silent CPU fallback).
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for M0 benchmark, but torch.cuda.is_available() is False. "
            "No silent CPU fallback is permitted."
        )

    gpu_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)

    # Verify the GPU architecture can actually execute a CUDA kernel on this PyTorch build
    try:
        test_tensor = torch.zeros((2, 2), device="cuda")
        _ = (test_tensor + 1.0).sum().item()
    except Exception as exc:
        raise RuntimeError(
            f"Unsupported GPU architecture for {gpu_name} (capability {cap}) on "
            f"PyTorch {torch.__version__} / CUDA {torch.version.cuda}: {exc}"
        ) from exc

    cfg_profile = str(config.get("device_profile", "auto")).lower()
    name_lower = gpu_name.lower()

    if cfg_profile == "auto":
        if "t4" in name_lower:
            profile_name = "t4"
        elif "l4" in name_lower:
            profile_name = "l4"
        elif "a100" in name_lower:
            profile_name = "a100"
        elif "6000" in name_lower or "blackwell" in name_lower or "g4" in name_lower:
            profile_name = "g4"
        else:
            profile_name = "t4" if cap[0] < 8 else "a100"
    else:
        profile_name = cfg_profile

    cfg_precision = str(config.get("precision", "auto")).lower()
    if cfg_precision == "auto":
        if profile_name == "t4" or cap[0] < 8:
            precision = "fp16"
        else:
            precision = "bf16"
    else:
        precision = cfg_precision

    use_grad_scaler = precision == "fp16"
    allow_tf32 = bool(config.get("allow_tf32", True)) and (cap[0] >= 8)

    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32

    return RuntimeProfile(
        profile_name=profile_name,
        gpu_name=gpu_name,
        compute_capability=cap,
        precision=precision,
        use_grad_scaler=use_grad_scaler,
        allow_tf32=allow_tf32,
    )


def run_benchmark(
    config: dict[str, Any],
    seed: int = 42,
    num_steps: int = 50,
    warmup_steps: int = 5,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run M0 benchmark for `num_steps` steps at batch size 64 and write bench_<gpu>.json."""
    seed_everything(seed)
    profile = resolve_device_profile(config)
    device = torch.device("cuda:0")

    batch_size = int(config.get("batch_size", 64))
    height = int(config["rendering"]["height"])
    width = int(config["rendering"]["width"])
    lr = float(config["training"]["lr"])
    weight_decay = float(config["training"]["weight_decay"])

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = MPDSiameseCNN(config).to(device)
    model.train()
    param_count = count_trainable_parameters(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=profile.use_grad_scaler)

    amp_dtype = (
        torch.float16
        if profile.precision == "fp16"
        else (torch.bfloat16 if profile.precision == "bf16" else torch.float32)
    )
    use_autocast = profile.precision in ("fp16", "bf16")

    # Pre-allocate synthetic batch on GPU to measure pure training step bandwidth/compute
    img_a = torch.randint(0, 2, (batch_size, 1, height, width), device=device, dtype=torch.float32)
    img_b = torch.randint(0, 2, (batch_size, 1, height, width), device=device, dtype=torch.float32)
    labels = torch.randint(0, 2, (batch_size, 1), device=device, dtype=torch.float32)

    def _step() -> None:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_autocast):
            logits = model(img_a, img_b)
            loss = criterion(logits, labels)
        if profile.use_grad_scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

    # Warmup steps
    for _ in range(warmup_steps):
        _step()
    torch.cuda.synchronize(device)

    # Timed steps
    t0 = time.perf_counter()
    for _ in range(num_steps):
        _step()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    seconds_per_step = elapsed / float(num_steps)
    peak_vram_bytes = int(torch.cuda.max_memory_allocated(device))
    peak_vram_gb = peak_vram_bytes / (1024.0**3)

    # Estimated steps/epoch for full dataset (28,312 train items / batch_size 64 = 443 steps)
    est_steps_per_epoch = 28312 // batch_size
    est_seconds_per_epoch = seconds_per_step * est_steps_per_epoch

    result: dict[str, Any] = {
        "gpu_name": profile.gpu_name,
        "device_profile": profile.profile_name,
        "compute_capability": list(profile.compute_capability),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "precision": profile.precision,
        "use_grad_scaler": profile.use_grad_scaler,
        "allow_tf32": profile.allow_tf32,
        "batch_size": batch_size,
        "trainable_parameters": param_count,
        "num_steps": num_steps,
        "seconds_per_step": round(seconds_per_step, 5),
        "est_steps_per_epoch": est_steps_per_epoch,
        "est_seconds_per_epoch": round(est_seconds_per_epoch, 2),
        "peak_vram_bytes": peak_vram_bytes,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "seed": seed,
    }

    res_dir = Path(output_dir if output_dir is not None else config["paths"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    gpu_slug = profile.gpu_name.lower().replace(" ", "_")
    out_path = res_dir / f"bench_{gpu_slug}.json"
    out_path.write_text(json.dumps(result, indent=2))
    result["output_path"] = str(out_path)

    del model, optimizer, scaler, criterion, img_a, img_b, labels
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="M0 — MPD-S Hardware Benchmark")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    parser.add_argument("--dry_run", action="store_true", help="Run shorter 10-step benchmark")
    parser.add_argument("--steps", type=int, default=50, help="Number of timed steps (default: 50)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    steps = 10 if args.dry_run else args.steps

    try:
        res = run_benchmark(cfg, seed=seed, num_steps=steps)
        print(json.dumps(res, indent=2))
    except RuntimeError as err:
        print(f"[M0 ERROR] {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

