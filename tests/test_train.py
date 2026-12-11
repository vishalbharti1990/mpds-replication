"""Unit tests for M8 (`src/train.py`) acceptance criteria."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch

from src.data.pairs import create_splits
from src.model import load_config
from src.train import run_training


@pytest.fixture(scope="module")
def config() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    return load_config(cfg_path)


def _build_trainable_plag_df(num_songs: int = 20, windows_per_song: int = 2) -> pd.DataFrame:
    """Create a synthetic dataset of 40 windows (32 train, 4 val, 4 test) for M8 GPU tests."""
    rows: list[dict[str, Any]] = []
    methods = ["remove", "reverse", "switch", "transfer"]
    wid = 0
    for s_idx in range(num_songs):
        song_id = f"song_{s_idx:03d}"
        for w_idx in range(windows_per_song):
            base_pitch = 30 + (s_idx * 4 + w_idx * 2) % 70
            orig = [
                {"onset": float(b * 4 + q), "duration": 1.0, "pitch": base_pitch + (b + q) % 8}
                for b in range(8)
                for q in range(4)
            ]
            # Plagiarized copy shares 7 of 8 bars with original so positive pairs are strongly related
            plag = [dict(e) for e in orig]
            plag[-1]["pitch"] = min(127, base_pitch + 11)
            rows.append(
                {
                    "window_id": wid,
                    "song_id": song_id,
                    "start_bar": w_idx * 4,
                    "orig_elements": orig,
                    "plag_elements": plag,
                    "method": methods[wid % 4],
                    "k": 1,
                }
            )
            wid += 1
    return pd.DataFrame(rows)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for M8 training tests")
def test_full_406m_model_loss_decreases_and_vram_under_limit(
    tmp_path: Path, config: dict
) -> None:
    """Acceptance (full 406.3M-parameter Table 2 model):
    1. Training loss decreases across epochs.
    2. Peak VRAM is logged and < 15.0 GB on T4.
    3. `train_log.csv` is written with 4 epoch rows.
    """
    cfg = copy.deepcopy(config)
    cfg["preload_images"] = True

    plag_df = _build_trainable_plag_df(num_songs=20, windows_per_song=2)
    splits = create_splits(plag_df, cfg, seed=42, output_json=tmp_path / "splits.json")
    train_df = plag_df[plag_df["window_id"].isin(splits["window_ids"]["train"])].reset_index(
        drop=True
    )
    val_df = plag_df[plag_df["window_id"].isin(splits["window_ids"]["val"])].reset_index(drop=True)

    ckpt_dir = tmp_path / "ckpt_full_406m"
    log_path = tmp_path / "train_log_406m.csv"
    res = run_training(
        cfg,
        train_df=train_df,
        val_df=val_df,
        seed=42,
        epochs=4,
        checkpoints_dir=ckpt_dir,
        log_csv_path=log_path,
        resume=False,
        num_workers=0,
        save_checkpoints=False,
    )
    hist = res["history"]
    assert len(hist) == 4
    assert hist[-1]["train_loss"] < hist[0]["train_loss"], (
        f"Expected train_loss to decrease: {hist}"
    )
    assert res["peak_vram_gb"] < 15.0
    assert log_path.exists()
    log_df = pd.read_csv(log_path)
    assert len(log_df) == 4
    assert set(
        ["epoch", "train_loss", "val_loss", "epoch_time_s", "peak_vram_gb", "gpu_name"]
    ).issubset(log_df.columns)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for M8 training tests")
def test_checkpoint_and_resume_matches_uninterrupted_curve(
    tmp_path: Path, config: dict
) -> None:
    """Acceptance (checkpointing + deterministic resume):
    1. Writes `best.pt` and `last.pt` (weights + optimizer + scaler + RNG states).
    2. Killing after epoch 2 and resuming from `last.pt` through epoch 4 continues the exact same
       loss curve as an uninterrupted 4-epoch run.
    """
    cfg = copy.deepcopy(config)
    cfg["training"]["checkpoint_every_epochs"] = 2
    cfg["preload_images"] = True
    # Use smaller FC head dimensions so checkpoints are ~80 MB instead of 4.85 GB per save
    # while exercising the exact same model, optimizer, scaler, and RNG checkpoint/resume code path.
    cfg["model"]["fc_dims"] = [64, 32, 1]

    plag_df = _build_trainable_plag_df(num_songs=20, windows_per_song=2)
    splits = create_splits(plag_df, cfg, seed=42, output_json=tmp_path / "splits.json")
    train_df = plag_df[plag_df["window_id"].isin(splits["window_ids"]["train"])].reset_index(
        drop=True
    )
    val_df = plag_df[plag_df["window_id"].isin(splits["window_ids"]["val"])].reset_index(drop=True)

    # 1. Uninterrupted 4-epoch run
    ckpt_full = tmp_path / "ckpt_full"
    log_full = tmp_path / "train_log_full.csv"
    res_full = run_training(
        cfg,
        train_df=train_df,
        val_df=val_df,
        seed=42,
        epochs=4,
        checkpoints_dir=ckpt_full,
        log_csv_path=log_full,
        resume=False,
        num_workers=0,
        save_checkpoints=True,
    )
    hist_full = res_full["history"]
    assert len(hist_full) == 4
    assert (ckpt_full / "last.pt").exists()
    assert (ckpt_full / "best.pt").exists()
    assert log_full.exists()

    # 2. Interrupted run: train 2 epochs (epochs 0, 1) -> saves last.pt -> resume to epoch 4 (epochs 2, 3)
    ckpt_res = tmp_path / "ckpt_resume"
    log_res = tmp_path / "train_log_resume.csv"
    run_training(
        cfg,
        train_df=train_df,
        val_df=val_df,
        seed=42,
        epochs=2,
        checkpoints_dir=ckpt_res,
        log_csv_path=log_res,
        resume=False,
        num_workers=0,
        save_checkpoints=True,
    )
    assert (ckpt_res / "last.pt").exists()
    assert (ckpt_res / "best.pt").exists()

    res_resumed = run_training(
        cfg,
        train_df=train_df,
        val_df=val_df,
        seed=42,
        epochs=4,
        checkpoints_dir=ckpt_res,
        log_csv_path=log_res,
        resume=True,
        num_workers=0,
        save_checkpoints=True,
    )
    hist_resumed = res_resumed["history"]
    assert len(hist_resumed) == 4

    # Verify loss curve of resumed run matches uninterrupted run
    for ep in range(4):
        assert hist_resumed[ep]["train_loss"] == pytest.approx(
            hist_full[ep]["train_loss"], abs=5e-3
        )
        assert hist_resumed[ep]["val_loss"] == pytest.approx(hist_full[ep]["val_loss"], abs=5e-3)

