"""M8 — Training Loop & Checkpointing (`src/train.py`).

Implements:
- Optimizer: `torch.optim.Adam(lr=3e-4, weight_decay=6e-5)` — plain Adam, not AdamW.
- Loss: `BCEWithLogitsLoss` on the final logit (D15).
- Precision from `device_profile` (`resolve_device_profile`, or CPU fallback only when
  explicitly requested for unit testing).
- Resamples training negatives each epoch (`D11`), keeping validation negatives fixed
  at `epoch=0` for consistent model selection (`D17`).
- Logs per-epoch CSV (`train_log.csv`) with columns:
  `epoch,train_loss,val_loss,epoch_time_s,peak_vram_gb,gpu_name`
- Checkpoint scheme (Section 2.2):
  - `last.pt` (weights + optimizer + scaler + Python/NumPy/PyTorch/CUDA RNG states +
    epoch + best_val_loss), written every `checkpoint_every_epochs` (5) epochs and on
    the final epoch;
  - `best.pt` (weights only), written whenever `val_loss` improves (D17).
- Resume from `last.pt` restores exact RNG states so killing and resuming continues the
  exact same loss curve.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.bench import RuntimeProfile, resolve_device_profile, seed_everything
from src.data.pairs import SiamesePairDataset, build_dataloader
from src.model import MPDSiameseCNN, load_config


def resolve_num_workers(config: dict[str, Any]) -> int:
    """Resolve `num_workers` from config ('auto' -> max(0, os.cpu_count() - 1))."""
    val = config.get("num_workers", "auto")
    if str(val).lower() == "auto":
        cpus = os.cpu_count() or 2
        return max(0, cpus - 1)
    return max(0, int(val))


def capture_rng_states() -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and CUDA RNG states."""
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda"] = torch.cuda.get_rng_state_all()
    return states


def restore_rng_states(states: dict[str, Any]) -> None:
    """Restore Python, NumPy, PyTorch CPU, and CUDA RNG states."""
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    cpu_state = states["torch_cpu"]
    if not isinstance(cpu_state, torch.ByteTensor):
        cpu_state = cpu_state.to(dtype=torch.uint8, device="cpu")
    torch.set_rng_state(cpu_state)
    if torch.cuda.is_available() and "torch_cuda" in states:
        cuda_states = [
            s.to(dtype=torch.uint8, device="cpu") if not isinstance(s, torch.ByteTensor) else s
            for s in states["torch_cuda"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def train_one_epoch(
    model: MPDSiameseCNN,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    profile: RuntimeProfile,
    device: torch.device,
) -> float:
    """Run one training epoch and return mean batch loss."""
    model.train()
    amp_dtype = (
        torch.float16
        if profile.precision == "fp16"
        else (torch.bfloat16 if profile.precision == "bf16" else torch.float32)
    )
    use_autocast = device.type == "cuda" and profile.precision in ("fp16", "bf16")

    total_loss = 0.0
    num_batches = 0

    for batch in loader:
        img_a, img_b, labels, _ = batch[:4]
        img_a = img_a.to(device, non_blocking=True)
        img_b = img_b.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).unsqueeze(1)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_autocast):
            logits = model(img_a, img_b)
            loss = criterion(logits, labels)

        if profile.use_grad_scaler and device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += float(loss.detach().item())
        num_batches += 1

    return total_loss / float(max(1, num_batches))


@torch.no_grad()
def evaluate_loss(
    model: MPDSiameseCNN,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    profile: RuntimeProfile,
    device: torch.device,
) -> float:
    """Evaluate validation loss (`BCEWithLogitsLoss`) without gradient updates."""
    model.eval()
    amp_dtype = (
        torch.float16
        if profile.precision == "fp16"
        else (torch.bfloat16 if profile.precision == "bf16" else torch.float32)
    )
    use_autocast = device.type == "cuda" and profile.precision in ("fp16", "bf16")

    total_loss = 0.0
    num_batches = 0

    for batch in loader:
        img_a, img_b, labels, _ = batch[:4]
        img_a = img_a.to(device, non_blocking=True)
        img_b = img_b.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).unsqueeze(1)

        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_autocast):
            logits = model(img_a, img_b)
            loss = criterion(logits, labels)

        total_loss += float(loss.detach().item())
        num_batches += 1

    return total_loss / float(max(1, num_batches))


def run_training(
    config: dict[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    seed: int | None = None,
    epochs: int | None = None,
    checkpoints_dir: str | Path | None = None,
    log_csv_path: str | Path | None = None,
    resume: bool = True,
    num_workers: int | None = None,
    save_checkpoints: bool = True,
) -> dict[str, Any]:
    """Run M8 training loop with checkpointing (`last.pt`, `best.pt`) and deterministic resume."""
    actual_seed = int(seed if seed is not None else config.get("seed", 42))
    seed_everything(actual_seed)

    profile = resolve_device_profile(config)
    device = torch.device("cuda:0")

    train_cfg = config["training"]
    total_epochs = int(epochs if epochs is not None else train_cfg.get("epochs", 100))
    ckpt_every = int(train_cfg.get("checkpoint_every_epochs", 5))
    lr = float(train_cfg.get("lr", 3.0e-4))
    weight_decay = float(train_cfg.get("weight_decay", 6.0e-5))
    resample_negs = bool(config["pairs"].get("resample_negatives_each_epoch", True))

    ckpt_dir = Path(
        checkpoints_dir if checkpoints_dir is not None else config["paths"]["checkpoints_dir"]
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = ckpt_dir / "last.pt"
    best_ckpt_path = ckpt_dir / "best.pt"

    res_dir = Path(config["paths"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(log_csv_path if log_csv_path is not None else (res_dir / "train_log.csv"))
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    workers = resolve_num_workers(config) if num_workers is None else int(num_workers)

    train_ds = SiamesePairDataset(train_df, config=config, seed=actual_seed)
    val_ds = SiamesePairDataset(val_df, config=config, seed=actual_seed + 999)

    train_loader = build_dataloader(
        train_ds,
        config=config,
        seed=actual_seed,
        shuffle=True,
        drop_last=False,
        num_workers=workers,
    )
    val_loader = build_dataloader(
        val_ds,
        config=config,
        seed=actual_seed + 999,
        shuffle=False,
        drop_last=False,
        num_workers=workers,
    )

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = MPDSiameseCNN(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=profile.use_grad_scaler)

    start_epoch = 0
    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scaler_state_dict" in ckpt and profile.use_grad_scaler:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        history = list(ckpt.get("history", []))
        restore_rng_states(ckpt["rng_states"])
        del ckpt
        gc.collect()
        torch.cuda.empty_cache()

    for epoch in range(start_epoch, total_epochs):
        t0 = time.perf_counter()

        if resample_negs:
            train_ds.resample_negatives(epoch=epoch)
        if hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)  # type: ignore

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            scaler=scaler,
            profile=profile,
            device=device,
        )
        val_loss = evaluate_loss(
            model=model,
            loader=val_loader,
            criterion=criterion,
            profile=profile,
            device=device,
        )
        torch.cuda.synchronize(device)
        epoch_time = time.perf_counter() - t0
        peak_vram_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)

        row_dict = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "epoch_time_s": round(epoch_time, 3),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "gpu_name": profile.gpu_name,
        }
        history.append(row_dict)
        print(
            f"[M8] Epoch {epoch + 1}/{total_epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | time={epoch_time:.2f}s | vram={peak_vram_gb:.2f}GB",
            flush=True,
        )

        # Write full history to train_log.csv
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "epoch",
                    "train_loss",
                    "val_loss",
                    "epoch_time_s",
                    "peak_vram_gb",
                    "gpu_name",
                ],
            )
            writer.writeheader()
            writer.writerows(history)

        # D17: Save best.pt (weights only) whenever validation loss improves
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            if save_checkpoints:
                torch.save(
                    model.state_dict(),
                    best_ckpt_path,
                    _use_new_zipfile_serialization=False,
                )

        # Section 2.2: Save last.pt every `checkpoint_every_epochs` (5) epochs and on final epoch
        if save_checkpoints and (((epoch + 1) % ckpt_every == 0) or (epoch == total_epochs - 1)):
            last_state = {
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "rng_states": capture_rng_states(),
                "history": history,
                "seed": actual_seed,
                "gpu_name": profile.gpu_name,
            }
            torch.save(
                last_state,
                last_ckpt_path,
                _use_new_zipfile_serialization=False,
            )

    out_summary = {
        "history": history,
        "best_val_loss": best_val_loss,
        "last_checkpoint": str(last_ckpt_path),
        "best_checkpoint": str(best_ckpt_path),
        "log_csv": str(csv_path),
        "peak_vram_gb": history[-1]["peak_vram_gb"] if history else 0.0,
        "gpu_name": profile.gpu_name,
    }

    del model, optimizer, scaler, criterion
    gc.collect()
    torch.cuda.empty_cache()

    return out_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="M8 — Train MPD-S Siamese CNN")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    parser.add_argument("--dry_run", action="store_true", help="Run 4-epoch dry run")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--plag_parquet", type=str, default=None, help="Override plagiarized parquet")
    parser.add_argument("--splits_json", type=str, default=None, help="Override splits.json")
    parser.add_argument("--no_resume", action="store_true", help="Start fresh ignoring last.pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    res_dir = Path(cfg["paths"]["results_dir"])
    plag_path = Path(
        args.plag_parquet
        if args.plag_parquet is not None
        else (res_dir / "plagiarized_windows.parquet")
    )
    splits_path = Path(
        args.splits_json if args.splits_json is not None else (res_dir / "splits.json")
    )

    plag_df = pd.read_parquet(plag_path)
    splits = json.loads(splits_path.read_text())
    train_df = plag_df[plag_df["window_id"].isin(splits["window_ids"]["train"])].reset_index(
        drop=True
    )
    val_df = plag_df[plag_df["window_id"].isin(splits["window_ids"]["val"])].reset_index(drop=True)

    ep = 4 if args.dry_run and args.epochs is None else args.epochs
    summary = run_training(
        cfg,
        train_df=train_df,
        val_df=val_df,
        seed=args.seed,
        epochs=ep,
        resume=not args.no_resume,
    )
    print(f"[M8] Training finished. Best val_loss={summary['best_val_loss']:.4f}")


if __name__ == "__main__":
    main()

