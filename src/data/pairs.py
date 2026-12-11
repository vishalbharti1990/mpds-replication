"""M6 — Splits and Siamese Pair Dataset (`src/data/pairs.py`).

Implements:
- D12: 80/10/10 train/val/test split by `song` (default, no song ID in two splits)
       or by `item` (`window_id`, E2 paper-style random split). A window and its
       plagiarized copy always share a split. Writes `results/splits.json`.
- D10: Negative pairs draw a window from *another song* in the same split:
       50% its original copy, 50% its plagiarized copy.
- D11: 1:1 negative:positive ratio, with negatives resampled each epoch via
       `resample_negatives(epoch)` and batches constructed to be 1:1 balanced.
- Dataset items return `(img_a, img_b, label, method, song_a, song_b)` (or the 4-tuple
  `(img_a, img_b, label, method)` by default) with pixel values scaled to `[0.0, 1.0]`
  (`torch.float32` of shape `(1, 128, 320)`). Supports optional RAM preloading
  (`preload_images` in `config.yaml`).
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from src.data.render import render_from_config
from src.model import load_config


def should_preload_images(config: dict[str, Any]) -> bool:
    """Resolve `preload_images` setting ('auto' checks if system RAM > 30 GB)."""
    setting = config.get("preload_images", "auto")
    if isinstance(setting, bool):
        return setting
    if str(setting).lower() == "auto":
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            ram_gb = (page_size * phys_pages) / (1024.0**3)
            return ram_gb > 30.0
        except Exception:
            return False
    return str(setting).lower() in ("true", "1", "yes")


def create_splits(
    plag_df: pd.DataFrame,
    config: dict[str, Any],
    seed: int | None = None,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Partition windows into train/val/test according to D12 and write `splits.json`."""
    actual_seed = int(seed if seed is not None else config.get("seed", 42))
    rng = random.Random(actual_seed)

    pairs_cfg = config["pairs"]
    split_by = str(pairs_cfg.get("split_by", "song")).lower()
    ratios = [float(r) for r in pairs_cfg.get("split_ratios", [0.80, 0.10, 0.10])]
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-4:
        raise ValueError(f"Expected 3 split_ratios summing to 1.0, got {ratios}")

    if split_by == "song":
        songs = sorted(plag_df["song_id"].astype(str).unique().tolist())
        rng.shuffle(songs)
        n_total = len(songs)
        n_train = max(1, int(round(n_total * ratios[0])))
        n_val = max(1, int(round(n_total * ratios[1])))
        if n_train + n_val >= n_total and n_total >= 3:
            n_train = max(1, n_total - 2)
            n_val = 1

        train_songs = set(songs[:n_train])
        val_songs = set(songs[n_train : n_train + n_val])
        test_songs = set(songs[n_train + n_val :])

        train_wids = sorted(
            plag_df[plag_df["song_id"].astype(str).isin(train_songs)]["window_id"]
            .astype(int)
            .tolist()
        )
        val_wids = sorted(
            plag_df[plag_df["song_id"].astype(str).isin(val_songs)]["window_id"]
            .astype(int)
            .tolist()
        )
        test_wids = sorted(
            plag_df[plag_df["song_id"].astype(str).isin(test_songs)]["window_id"]
            .astype(int)
            .tolist()
        )
    elif split_by == "item":
        wids = sorted(plag_df["window_id"].astype(int).unique().tolist())
        rng.shuffle(wids)
        n_total = len(wids)
        n_train = max(1, int(round(n_total * ratios[0])))
        n_val = max(1, int(round(n_total * ratios[1])))
        if n_train + n_val >= n_total and n_total >= 3:
            n_train = max(1, n_total - 2)
            n_val = 1

        train_wids = sorted(wids[:n_train])
        val_wids = sorted(wids[n_train : n_train + n_val])
        test_wids = sorted(wids[n_train + n_val :])

        train_songs = set(
            plag_df[plag_df["window_id"].isin(train_wids)]["song_id"].astype(str).tolist()
        )
        val_songs = set(
            plag_df[plag_df["window_id"].isin(val_wids)]["song_id"].astype(str).tolist()
        )
        test_songs = set(
            plag_df[plag_df["window_id"].isin(test_wids)]["song_id"].astype(str).tolist()
        )
    else:
        raise ValueError(f"Unsupported split_by: {split_by}")

    splits_data: dict[str, Any] = {
        "split_by": split_by,
        "seed": actual_seed,
        "ratios": ratios,
        "counts": {
            "train_windows": len(train_wids),
            "val_windows": len(val_wids),
            "test_windows": len(test_wids),
            "train_items": 2 * len(train_wids),
            "val_items": 2 * len(val_wids),
            "test_items": 2 * len(test_wids),
        },
        "songs": {
            "train": sorted(train_songs),
            "val": sorted(val_songs),
            "test": sorted(test_songs),
        },
        "window_ids": {
            "train": train_wids,
            "val": val_wids,
            "test": test_wids,
        },
    }

    res_dir = Path(config["paths"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(output_json if output_json is not None else (res_dir / "splits.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(splits_data, indent=2))
    return splits_data


class BalancedPairBatchSampler(Sampler[list[int]]):
    """Yields batches with exact 1:1 positive:negative balance (`batch_size // 2` each).

    Assumes the dataset has `N` positive pairs at indices `[0 .. N-1]` and
    `N` negative pairs at indices `[N .. 2N-1]`.
    """

    def __init__(
        self,
        num_positives: int,
        batch_size: int = 64,
        seed: int = 42,
        shuffle: bool = True,
        drop_last: bool = False,
    ) -> None:
        if batch_size < 2 or batch_size % 2 != 0:
            raise ValueError(f"batch_size must be an even integer >= 2, got {batch_size}")
        self.num_positives = int(num_positives)
        self.batch_size = int(batch_size)
        self.half_batch = self.batch_size // 2
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set current epoch seed offset for deterministic shuffling."""
        self.epoch = int(epoch)

    def __iter__(self):
        pos_indices = list(range(0, self.num_positives))
        neg_indices = list(range(self.num_positives, 2 * self.num_positives))

        if self.shuffle:
            rng = random.Random(self.seed + self.epoch * 10007)
            rng.shuffle(pos_indices)
            rng.shuffle(neg_indices)

        for start in range(0, self.num_positives, self.half_batch):
            p_chunk = pos_indices[start : start + self.half_batch]
            n_chunk = neg_indices[start : start + self.half_batch]
            if len(p_chunk) < self.half_batch:
                if self.drop_last:
                    continue
                if len(p_chunk) == 0:
                    continue
            # Interleave positive and negative items so any even slice is 1:1 balanced
            batch: list[int] = []
            for p_idx, n_idx in zip(p_chunk, n_chunk):
                batch.append(p_idx)
                batch.append(n_idx)
            yield batch

    def __len__(self) -> int:
        if self.drop_last:
            return self.num_positives // self.half_batch
        return (self.num_positives + self.half_batch - 1) // self.half_batch


class SiamesePairDataset(Dataset):
    """Dataset of positive (`label=1`) and negative (`label=0`) melody pairs (M6).

    - Positive pair `i` (`0 <= i < N`): `(orig_i, plag_i, 1.0, method_i)` from the same window.
    - Negative pair `N + i` (`0 <= i < N`): `(orig_i, other_j, 0.0, neg_source)` where `j`
      is drawn strictly from a *different song* in the same split (`D10`), with probability
      `negative_plag_prob` (0.50) of using `plag_j` and `1 - negative_plag_prob` of using `orig_j`.
    """

    def __init__(
        self,
        split_df: pd.DataFrame,
        config: dict[str, Any],
        seed: int = 42,
        preload: bool | None = None,
        return_song_ids: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.seed = int(seed)
        self.return_song_ids = bool(return_song_ids)

        df = split_df.reset_index(drop=True)
        self.num_windows = len(df)
        self.window_ids: list[int] = [int(w) for w in df["window_id"].tolist()]
        self.song_ids: list[str] = [str(s) for s in df["song_id"].tolist()]
        self.methods: list[str] = [str(m) for m in df["method"].tolist()]
        self.orig_elements: list[list[dict[str, Any]]] = [
            [dict(e) for e in elems] for elems in df["orig_elements"].tolist()
        ]
        self.plag_elements: list[list[dict[str, Any]]] = [
            [dict(e) for e in elems] for elems in df["plag_elements"].tolist()
        ]

        # Build lookup of candidate indices from other songs for each song_id
        unique_songs = set(self.song_ids)
        if len(unique_songs) < 2 and self.num_windows > 0:
            raise ValueError(
                "Split must contain at least 2 distinct songs to build cross-song negative pairs (D10)."
            )

        self.other_song_indices: dict[str, list[int]] = {}
        for s in unique_songs:
            self.other_song_indices[s] = [
                idx for idx, sid in enumerate(self.song_ids) if sid != s
            ]

        self.negative_plag_prob = float(config["pairs"].get("negative_plag_prob", 0.50))
        self.preload = should_preload_images(config) if preload is None else bool(preload)

        self._orig_cache: list[np.ndarray] | None = None
        self._plag_cache: list[np.ndarray] | None = None
        if self.preload:
            self._orig_cache = [
                render_from_config(elems, self.config) for elems in self.orig_elements
            ]
            self._plag_cache = [
                render_from_config(elems, self.config) for elems in self.plag_elements
            ]

        # Negative pairs list: (anchor_idx, neg_partner_idx, use_plag_bool)
        self.negatives: list[tuple[int, int, bool]] = []
        self.resample_negatives(epoch=0)

    def resample_negatives(self, epoch: int = 0) -> None:
        """Resample 1:1 negative pairs for `epoch` strictly across different songs (D10, D11)."""
        rng = random.Random(self.seed + int(epoch) * 7919)
        neg_list: list[tuple[int, int, bool]] = []
        for idx in range(self.num_windows):
            sid = self.song_ids[idx]
            candidates = self.other_song_indices[sid]
            partner_idx = rng.choice(candidates)
            use_plag = rng.random() < self.negative_plag_prob
            neg_list.append((idx, partner_idx, use_plag))
        self.negatives = neg_list

    def _get_orig_tensor(self, idx: int) -> torch.Tensor:
        if self._orig_cache is not None:
            arr = self._orig_cache[idx]
        else:
            arr = render_from_config(self.orig_elements[idx], self.config)
        return torch.from_numpy(arr).unsqueeze(0).to(dtype=torch.float32) / 255.0

    def _get_plag_tensor(self, idx: int) -> torch.Tensor:
        if self._plag_cache is not None:
            arr = self._plag_cache[idx]
        else:
            arr = render_from_config(self.plag_elements[idx], self.config)
        return torch.from_numpy(arr).unsqueeze(0).to(dtype=torch.float32) / 255.0

    def __len__(self) -> int:
        return 2 * self.num_windows

    def __getitem__(self, index: int):
        if index < self.num_windows:
            # Positive pair: (original_i, plagiarized_i), label = 1.0
            img_a = self._get_orig_tensor(index)
            img_b = self._get_plag_tensor(index)
            label = torch.tensor(1.0, dtype=torch.float32)
            method = self.methods[index]
            song_a = self.song_ids[index]
            song_b = self.song_ids[index]
        else:
            # Negative pair: (original_i, other_song_j), label = 0.0
            neg_idx = index - self.num_windows
            anchor_i, partner_j, use_plag = self.negatives[neg_idx]
            img_a = self._get_orig_tensor(anchor_i)
            img_b = (
                self._get_plag_tensor(partner_j)
                if use_plag
                else self._get_orig_tensor(partner_j)
            )
            label = torch.tensor(0.0, dtype=torch.float32)
            method = "neg_plag" if use_plag else "neg_orig"
            song_a = self.song_ids[anchor_i]
            song_b = self.song_ids[partner_j]

        if self.return_song_ids:
            return img_a, img_b, label, method, song_a, song_b
        return img_a, img_b, label, method


def build_dataloader(
    dataset: SiamesePairDataset,
    config: dict[str, Any],
    seed: int = 42,
    shuffle: bool = True,
    drop_last: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """Create a DataLoader with `BalancedPairBatchSampler` so every batch is 1:1 balanced."""
    batch_size = int(config.get("batch_size", 64))
    sampler = BalancedPairBatchSampler(
        num_positives=dataset.num_windows,
        batch_size=batch_size,
        seed=seed,
        shuffle=shuffle,
        drop_last=drop_last,
    )
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="M6 — Splits & Pair Dataset")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    parser.add_argument("--dry_run", action="store_true", help="Run on dry-run plagiarized parquet")
    parser.add_argument("--input", type=str, default=None, help="Override plagiarized_windows.parquet")
    parser.add_argument("--output", type=str, default=None, help="Override splits.json path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    res_dir = Path(cfg["paths"]["results_dir"])
    in_path = Path(
        args.input if args.input is not None else (res_dir / "plagiarized_windows.parquet")
    )
    plag_df = pd.read_parquet(in_path)
    splits = create_splits(plag_df, cfg, seed=args.seed, output_json=args.output)
    print(f"[M6] Created splits ({splits['split_by']}): {splits['counts']}")


if __name__ == "__main__":
    main()

