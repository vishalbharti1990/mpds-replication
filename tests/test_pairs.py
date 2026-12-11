"""Unit tests for M6 (`src/data/pairs.py`) acceptance criteria."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch

from src.data.pairs import (
    SiamesePairDataset,
    build_dataloader,
    create_splits,
)
from src.model import load_config


@pytest.fixture(scope="module")
def config() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    return load_config(cfg_path)


def _build_synthetic_plag_df(num_songs: int = 30, windows_per_song: int = 4) -> pd.DataFrame:
    """Create a synthetic `plagiarized_windows` DataFrame with `num_songs * windows_per_song` rows."""
    rows: list[dict[str, Any]] = []
    methods = ["remove", "reverse", "switch", "transfer"]
    wid = 0
    for s_idx in range(num_songs):
        song_id = f"song_{s_idx:03d}"
        for w_idx in range(windows_per_song):
            orig = [
                {"onset": float(b * 4), "duration": 2.0, "pitch": 50 + (s_idx + b) % 24}
                for b in range(8)
            ]
            plag = [
                {"onset": float(b * 4), "duration": 2.0, "pitch": 52 + (s_idx + b) % 24}
                for b in range(8)
            ]
            rows.append(
                {
                    "window_id": wid,
                    "song_id": song_id,
                    "start_bar": w_idx * 4,
                    "orig_elements": orig,
                    "plag_elements": plag,
                    "method": methods[wid % 4],
                    "k": (wid % 4) + 1,
                }
            )
            wid += 1
    return pd.DataFrame(rows)


def test_no_song_id_in_two_splits(tmp_path: Path, config: dict) -> None:
    """Acceptance: no song ID appears in two splits when split_by == 'song' (D12)."""
    plag_df = _build_synthetic_plag_df(num_songs=30, windows_per_song=4)
    splits_path = tmp_path / "splits.json"
    splits = create_splits(plag_df, config, seed=42, output_json=splits_path)

    assert splits_path.exists()
    train_songs = set(splits["songs"]["train"])
    val_songs = set(splits["songs"]["val"])
    test_songs = set(splits["songs"]["test"])

    assert len(train_songs) == 24
    assert len(val_songs) == 3
    assert len(test_songs) == 3
    assert train_songs.isdisjoint(val_songs)
    assert train_songs.isdisjoint(test_songs)
    assert val_songs.isdisjoint(test_songs)

    # Also verify window IDs are disjoint and cover all 120 windows
    train_w = set(splits["window_ids"]["train"])
    val_w = set(splits["window_ids"]["val"])
    test_w = set(splits["window_ids"]["test"])
    assert train_w.isdisjoint(val_w)
    assert train_w.isdisjoint(test_w)
    assert val_w.isdisjoint(test_w)
    assert len(train_w) + len(val_w) + len(test_w) == len(plag_df)


def test_balanced_batches_and_no_same_song_negative_pairs(tmp_path: Path, config: dict) -> None:
    """Acceptance: each batch is 1:1 balanced; no negative pair comes from one song; pixels in [0, 1]."""
    plag_df = _build_synthetic_plag_df(num_songs=20, windows_per_song=4)
    splits = create_splits(plag_df, config, seed=42, output_json=tmp_path / "splits.json")
    train_df = plag_df[plag_df["window_id"].isin(splits["window_ids"]["train"])].reset_index(
        drop=True
    )

    ds = SiamesePairDataset(
        train_df,
        config=config,
        seed=42,
        preload=True,
        return_song_ids=True,
    )
    loader = build_dataloader(ds, config=config, seed=42, shuffle=True, drop_last=False)

    neg_orig_count = 0
    neg_plag_count = 0

    for batch in loader:
        img_a, img_b, labels, methods, songs_a, songs_b = batch
        b_size = labels.shape[0]
        assert b_size % 2 == 0

        # Verify pixel scaling in [0, 1] and tensor shape (B, 1, 128, 320)
        assert img_a.shape == (b_size, 1, 128, 320)
        assert img_b.shape == (b_size, 1, 128, 320)
        assert float(img_a.min()) >= 0.0 and float(img_a.max()) <= 1.0
        assert float(img_b.min()) >= 0.0 and float(img_b.max()) <= 1.0

        # Verify exact 1:1 positive:negative balance in every batch
        pos_mask = labels == 1.0
        neg_mask = labels == 0.0
        assert int(pos_mask.sum().item()) == b_size // 2
        assert int(neg_mask.sum().item()) == b_size // 2

        # Verify positive pairs come from the same song and negative pairs NEVER come from the same song
        for i in range(b_size):
            if float(labels[i].item()) == 1.0:
                assert songs_a[i] == songs_b[i]
            else:
                assert songs_a[i] != songs_b[i], (
                    f"Negative pair came from same song {songs_a[i]}!"
                )
                if methods[i] == "neg_orig":
                    neg_orig_count += 1
                elif methods[i] == "neg_plag":
                    neg_plag_count += 1

    # Verify D10 mixes both original and plagiarized negatives across the split
    assert neg_orig_count > 0 and neg_plag_count > 0

    # Verify D11 negative resampling across epochs produces new negative pairings
    old_negs = list(ds.negatives)
    ds.resample_negatives(epoch=1)
    assert ds.negatives != old_negs
    for anchor_i, partner_j, _ in ds.negatives:
        assert ds.song_ids[anchor_i] != ds.song_ids[partner_j]

