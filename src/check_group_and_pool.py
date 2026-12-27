"""Phase 2, step 0: two diagnostics run AFTER seeing the step 0 results.

1. Look inside the largest duplicate group, and see how it would split under a
   stricter pitch-step rule.
2. Pool-size control: how much do scores rise just from having fewer candidates?

Reads saved files only and never changes the clean dataset.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.baselines import _compute_edit_distance_matrix
from src.check_baseline_timing import (
    _load_cnn_scores,
    compute_per_query_expected_top1,
    tokenize_elements,
)
from src.dedup import APPLIED_PERCENT, SEED, SPLITS, clean_windows, group_songs, link_songs

MIN_PITCHES = 3
N_DRAWS = 200


# ----------------------------------------------------------------------
# Inside the largest group
# ----------------------------------------------------------------------


def few_pitch_step_match(info: pd.DataFrame, matches: pd.DataFrame, min_pitches: int = MIN_PITCHES) -> np.ndarray:
    """True for matches found by pitch steps only, where a window has too few different pitches."""
    pitches = info.set_index("window_id")["pitches"]
    few = (pitches.loc[matches["window_a"]].to_numpy() < min_pitches) | (
        pitches.loc[matches["window_b"]].to_numpy() < min_pitches
    )
    return (matches["match_type"] == "steps").to_numpy() & few


def sample_group_links(
    info: pd.DataFrame, matches: pd.DataFrame, links: pd.DataFrame, groups: pd.DataFrame,
    group_id: int = 0, n: int = 15,
) -> dict[str, Any]:  # fmt: skip
    """Random links inside one group, each with one random matching window pair."""
    members = set(groups.loc[groups["group_id"] == group_id, "song_id"])
    inside = links[
        links[f"linked_{APPLIED_PERCENT}"].astype(bool)
        & links["song_a"].isin(members)
        & links["song_b"].isin(members)
    ].reset_index(drop=True)

    other = matches[~matches["same_song"]].copy()
    other["weak"] = few_pitch_step_match(info, other)
    lo = np.where(other["song_a"] < other["song_b"], other["song_a"], other["song_b"])
    hi = np.where(other["song_a"] < other["song_b"], other["song_b"], other["song_a"])
    by_songs = dict(tuple(other.groupby([lo, hi], sort=False)))

    only_weak = sum(bool(by_songs[(a, b)]["weak"].all()) for a, b in zip(inside["song_a"], inside["song_b"]))
    rng = random.Random(SEED)
    by_id = info.set_index("window_id")
    samples = []
    for i in rng.sample(range(len(inside)), min(n, len(inside))):
        link = inside.iloc[i]
        rows = by_songs[(link["song_a"], link["song_b"])]
        row = rows.iloc[rng.randrange(len(rows))]
        samples.append(
            {
                "match_type": row["match_type"],
                "matched_windows": f"{int(link['matched_a'])} of {int(link['eligible_a'])} and "
                f"{int(link['matched_b'])} of {int(link['eligible_b'])}",
                "windows": [
                    {
                        "window_id": int(w),
                        "song_id": by_id.at[w, "song_id"],
                        "split": by_id.at[w, "split"],
                        "different_pitches": int(by_id.at[w, "pitches"]),
                        "tokens_b": str(list(by_id.at[w, "tokens_b"])),
                    }
                    for w in (int(row["window_a"]), int(row["window_b"]))
                ],
            }
        )
    return {
        "group_id": group_id,
        "songs": len(members),
        "links": len(inside),
        "links_resting_only_on_weak_pitch_step_matches": int(only_weak),
        "samples": samples,
    }


def split_group(
    info: pd.DataFrame, matches: pd.DataFrame, groups: pd.DataFrame, status: pd.DataFrame,
    group_id: int = 0,
) -> dict[str, Any]:  # fmt: skip
    """Redo rules 2 to 5 in memory with the stricter pitch-step rule, and compare."""
    members = set(groups.loc[groups["group_id"] == group_id, "song_id"])
    strict = matches[~few_pitch_step_match(info, matches)]
    new_groups = group_songs(info, link_songs(info, strict), APPLIED_PERCENT)
    new_status, _ = clean_windows(info, strict, new_groups)

    of_member = new_groups[new_groups["song_id"].isin(members)]
    sizes = []
    for gid, part in of_member.groupby("group_id"):
        everyone = new_groups[new_groups["group_id"] == gid]
        sizes.append({"songs": len(everyone), **{s: int((everyone["split"] == s).sum()) for s in SPLITS}})
    ungrouped = members - set(of_member["song_id"])

    old = status.set_index("window_id")["kept"].astype(bool)
    new = new_status.set_index("window_id")["kept"].astype(bool).loc[old.index]
    where = info.set_index("window_id").loc[old.index, ["song_id", "split"]]

    def change(mask: pd.Series) -> dict[str, dict[str, int]]:
        out = {}
        for s in SPLITS:
            in_split = where["split"] == s
            songs_old = set(where.loc[in_split & old, "song_id"])
            songs_new = set(where.loc[in_split & new, "song_id"])
            chosen = set(where.loc[in_split & mask, "song_id"])
            out[s] = {
                "songs_back": len((songs_new - songs_old) & chosen),
                "windows_back": int((in_split & mask & new & ~old).sum()),
                "windows_newly_dropped": int((in_split & mask & old & ~new).sum()),
            }
        return out

    return {
        "rule": f"pitch-step-only matches need at least {MIN_PITCHES} different pitches in both windows",
        "note": "Chosen after seeing the step 0 results. Diagnostic only.",
        "group_id": group_id,
        "old_group_songs": len(members),
        "new_groups_from_old_group": sorted(sizes, key=lambda x: -x["songs"]),
        "old_group_songs_no_longer_grouped": len(ungrouped),
        "change_for_old_group_songs": change(where["song_id"].isin(members)),
        "change_for_whole_dataset": change(pd.Series(True, index=old.index)),
        "clean_windows_under_stricter_rule": {s: int((new & (where["split"] == s)).sum()) for s in SPLITS},
    }


# ----------------------------------------------------------------------
# Pool-size control
# ----------------------------------------------------------------------


def draw_songs(songs: np.ndarray, target: int, rng: np.random.Generator) -> np.ndarray:
    """Rows of whole songs, taken in random order, with a window count closest to `target`."""
    names, codes, counts = np.unique(songs, return_inverse=True, return_counts=True)
    order = rng.permutation(len(names))
    total = np.cumsum(counts[order])
    cut = int(np.searchsorted(total, target))
    if cut >= len(total):
        cut = len(total) - 1
    elif cut > 0 and target - total[cut - 1] <= total[cut] - target:
        cut -= 1
    return np.flatnonzero(np.isin(codes, order[: cut + 1]))


def pool_control(results_dir: Path, target_windows: int, n_draws: int = N_DRAWS) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Scores on random song subsets of the ORIGINAL test set (no duplicates removed)."""
    results_dir = Path(results_dir)
    splits = pd.read_json(results_dir / "splits.json", typ="series")
    plag = pd.read_parquet(results_dir / "plagiarized_windows.parquet")
    test = plag[plag["window_id"].isin(splits["window_ids"]["test"])].reset_index(drop=True)
    cnn, note = _load_cnn_scores(
        results_dir / "phase1" / "e1_fp32_scores.npy", results_dir / "phase1" / "e1_fp32_rows.csv", test
    )
    if cnn is None:
        raise FileNotFoundError(note)
    copies = [tokenize_elements(list(e), "A_round_001") for e in test["plag_elements"]]
    originals = [tokenize_elements(list(e), "A_round_001") for e in test["orig_elements"]]
    ed = np.empty((len(test), len(test)), dtype=np.float32)
    _compute_edit_distance_matrix(copies, originals, ed)
    full = {
        "edit_distance": float(compute_per_query_expected_top1(ed).mean()),
        "cnn": float(compute_per_query_expected_top1(cnn).mean()),
    }

    songs = test["song_id"].astype(str).to_numpy()
    rng = np.random.default_rng(SEED)
    rows = []
    for draw in range(n_draws):
        idx = draw_songs(songs, target_windows, rng)
        square = np.ix_(idx, idx)
        a = float(compute_per_query_expected_top1(ed[square]).mean())
        b = float(compute_per_query_expected_top1(cnn[square]).mean())
        rows.append({"draw": draw, "songs": len(set(songs[idx])), "windows": len(idx),
                     "edit_distance": a, "cnn": b, "gap": a - b})  # fmt: skip
    draws = pd.DataFrame(rows)
    summary = {
        "draws": n_draws,
        "seed": SEED,
        "target_windows": int(target_windows),
        "original_test_windows": len(test),
        "full_pool": {**full, "gap": full["edit_distance"] - full["cnn"]},
        **{
            c: {"mean": float(draws[c].mean()), "min": float(draws[c].min()), "max": float(draws[c].max())}
            for c in ("songs", "windows", "edit_distance", "cnn", "gap")
        },
    }
    return draws, summary
