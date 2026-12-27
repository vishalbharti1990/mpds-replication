"""Phase 2, step 0, part 2: how many "not a copy" training pairs were really the same music?

Training redrew these pairs every epoch from the seed (`src/train.py`, `src/data/pairs.py`).
They were never saved, so they are redrawn here with the original class.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.pairs import SiamesePairDataset

TRAIN_SEED = 42
VAL_SEED = TRAIN_SEED + 999


def find_best_epoch(train_log: Path) -> tuple[int, list[int]]:
    """Epoch `best.pt` came from (numbered from 0), and every epoch tied for lowest loss.

    The log rounds losses to 6 decimals. On a tie the latest epoch is used, so no
    epoch that may have counted is left out.
    """
    log = pd.read_csv(train_log)
    if log["epoch"].astype(int).tolist() != list(range(len(log))):
        raise ValueError("The training log does not list every epoch from 0")
    tied = log.loc[log["val_loss"] == log["val_loss"].min(), "epoch"].astype(int).tolist()
    return max(tied), tied


def make_pair_dataset(plag_df: pd.DataFrame, config: dict[str, Any], seed: int) -> SiamesePairDataset:
    """The original dataset class, without the notes, which do not affect the drawing."""
    df = plag_df[["window_id", "song_id", "method"]].copy()
    df["orig_elements"] = [[] for _ in range(len(df))]
    df["plag_elements"] = [[] for _ in range(len(df))]
    return SiamesePairDataset(df, config=config, seed=seed, preload=False)


class PairLookup:
    """Fast check of whether window pairs are on the match list."""

    def __init__(self, info: pd.DataFrame, matches: pd.DataFrame) -> None:
        self.base = int(info["window_id"].max()) + 1
        other = matches[~matches["same_song"]]
        self.all = np.unique(self._key(other["window_a"], other["window_b"]))
        exact = other[other["exact"]]
        self.exact = np.unique(self._key(exact["window_a"], exact["window_b"]))
        self.eligible = info.loc[info["eligible"], "window_id"].to_numpy(dtype=np.int64)

    def _key(self, a: Any, b: Any) -> np.ndarray:
        a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
        return np.minimum(a, b) * self.base + np.maximum(a, b)

    def check(self, dataset: SiamesePairDataset) -> dict[str, np.ndarray]:
        ids = np.asarray(dataset.window_ids, dtype=np.int64)
        anchor = ids[[n[0] for n in dataset.negatives]]
        partner = ids[[n[1] for n in dataset.negatives]]
        key = self._key(anchor, partner)
        return {
            "anchor": anchor,
            "partner": partner,
            "edited_copy": np.array([n[2] for n in dataset.negatives], dtype=bool),
            "matching": np.isin(key, self.all),
            "exact": np.isin(key, self.exact),
            "both_eligible": np.isin(anchor, self.eligible) & np.isin(partner, self.eligible),
        }


def _counts(r: dict[str, np.ndarray]) -> dict[str, Any]:
    n = len(r["anchor"])
    return {
        "pairs": n,
        "both_eligible": int(r["both_eligible"].sum()),
        "matching": int(r["matching"].sum()),
        "exact": int(r["exact"].sum()),
        "percent_matching": 100.0 * float(r["matching"].sum()) / n,
    }


def check_training_labels(
    info: pd.DataFrame,
    matches: pd.DataFrame,
    links: pd.DataFrame,
    plag_df: pd.DataFrame,
    splits: dict[str, Any],
    config: dict[str, Any],
    train_log: Path,
    n_examples: int = 10,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Count wrong labels in each epoch, up to the epoch `best.pt` came from."""
    if not config["pairs"].get("resample_negatives_each_epoch", True):
        raise ValueError("Expected pairs to be redrawn each epoch, as in training")
    best_epoch, tied = find_best_epoch(train_log)

    def part(name: str) -> pd.DataFrame:  # same row selection as the E1 training cell
        return plag_df[plag_df["window_id"].isin(splits["window_ids"][name])].reset_index(drop=True)

    lookup = PairLookup(info, matches)
    dataset = make_pair_dataset(part("train"), config, TRAIN_SEED)
    rows, wrong = [], []
    for epoch in range(best_epoch + 1):
        dataset.resample_negatives(epoch=epoch)
        r = lookup.check(dataset)
        rows.append({"epoch": epoch, **_counts(r)})
        for i in np.flatnonzero(r["matching"]):
            wrong.append((epoch, int(r["anchor"][i]), int(r["partner"][i]), bool(r["edited_copy"][i])))
    by_epoch = pd.DataFrame(rows)

    val = lookup.check(make_pair_dataset(part("val"), config, VAL_SEED))
    total, matching = int(by_epoch["pairs"].sum()), int(by_epoch["matching"].sum())
    worst = by_epoch.loc[by_epoch["matching"].idxmax()]

    by_id = info.set_index("window_id")
    examples = [
        {
            "epoch": epoch,
            "partner_was_edited_copy": edited,
            "original": {"window_id": a, "song_id": by_id.at[a, "song_id"], "tokens_b": str(list(by_id.at[a, "tokens_b"]))},
            "partner": {"window_id": b, "song_id": by_id.at[b, "song_id"], "tokens_b": str(list(by_id.at[b, "tokens_b"]))},
        }
        for epoch, a, b, edited in random.Random(42).sample(wrong, min(n_examples, len(wrong)))
    ]  # fmt: skip

    tt = links[(links["split_a"] == "train") & (links["split_b"] == "train") & links["linked_50"].astype(bool)]
    mm = matches[~matches["same_song"] & (matches["split_a"] == "train") & (matches["split_b"] == "train")]
    train = info[info["split"] == "train"]
    summary = {
        "pairs_were": "redrawn every epoch (training); fixed (validation)",
        "best_epoch": best_epoch,
        "epochs_tied_for_lowest_val_loss": tied,
        "epochs_counted": best_epoch + 1,
        "total_pairs": total,
        "total_both_eligible": int(by_epoch["both_eligible"].sum()),
        "total_matching": matching,
        "total_exact": int(by_epoch["exact"].sum()),
        "percent_matching": 100.0 * matching / total,
        "worst_epoch": {
            "epoch": int(worst["epoch"]),
            "matching": int(worst["matching"]),
            "percent_matching": float(worst["percent_matching"]),
        },
        "validation_pairs": _counts(val),
        "training_songs": int(train["song_id"].nunique()),
        "training_songs_duplicating_another": len(set(tt["song_a"]) | set(tt["song_b"])),
        "training_windows": len(train),
        "training_windows_matching_another_song": len(set(mm["window_a"]) | set(mm["window_b"])),
        "examples": examples,
    }
    return by_epoch, summary
