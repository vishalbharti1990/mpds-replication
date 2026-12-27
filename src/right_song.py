"""Phase 2: the exact-window and right-song scores, side by side (CPU only).

Exact window: the true original must come first. Right song: any window from the query's song
counts. Both are averaged over ties. The right-song score was added after seeing the step 1
results (docs/decision_log.md).

Scored on the original Phase 1 test set and on clean versions 1 and 2, with the saved CNN
scores. Nothing is retrained and no earlier file is changed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.baselines import _compute_edit_distance_matrix
from src.check_baseline_timing import (
    _load_cnn_scores,
    cluster_bootstrap_ci,
    compute_per_query_expected_top1,
    tokenize_elements,
)
from src.dedup import read_json
from src.score_clean_baseline import EDITS

SEED = 42
N_RESAMPLES = 2000
CLEAN = {"clean version 1": "step0", "clean version 2": "step0_v2"}


def right_song_expected(scores: np.ndarray, songs: np.ndarray) -> np.ndarray:
    """Per query: the share of the top-scoring windows that come from the query's song."""
    is_top = scores == scores.max(axis=1, keepdims=True)
    same = songs[:, None] == songs[None, :]
    return (is_top & same).sum(axis=1) / is_top.sum(axis=1)


def both_scores(ed: np.ndarray, cnn: np.ndarray, songs: list[str], n_resamples: int = N_RESAMPLES) -> dict[str, Any]:
    """Edit distance, CNN and their gap, each with a 95% interval by song."""
    keys = ("point_estimate", "ci95_low", "ci95_high")
    e = cluster_bootstrap_ci(ed, songs, n_resamples=n_resamples, seed=SEED, compare_scores=cnn)
    c = cluster_bootstrap_ci(cnn, songs, n_resamples=n_resamples, seed=SEED)
    return {
        "edit_distance": {k: e[k] for k in keys},
        "cnn": {k: c[k] for k in keys},
        "gap": {k: e["gap_vs_ref"][k] for k in keys},
    }


def score_set(
    ed: np.ndarray, cnn: np.ndarray, songs: np.ndarray, edits: np.ndarray, n_resamples: int = N_RESAMPLES
) -> dict[str, Any]:
    """Both metrics for one test set, overall and by edit type."""
    per_query = {
        "exact window": (compute_per_query_expected_top1(ed), compute_per_query_expected_top1(cnn)),
        "right song": (right_song_expected(ed, songs), right_song_expected(cnn, songs)),
    }
    out: dict[str, Any] = {"windows": len(songs), "songs": len(set(songs.tolist()))}
    for metric, (e, c) in per_query.items():
        result = both_scores(e, c, songs.tolist(), n_resamples)
        result["by_edit"] = {}
        for edit in EDITS:
            mask = edits == edit
            if mask.any():
                result["by_edit"][edit] = {
                    "windows": int(mask.sum()),
                    **both_scores(e[mask], c[mask], songs[mask].tolist(), n_resamples),
                }
        out[metric] = result
    return out


def score_all_sets(results_dir: Path, n_resamples: int = N_RESAMPLES) -> dict[str, Any]:
    """The original test set and both clean versions, each ranked within its own windows."""
    results_dir = Path(results_dir)
    status = {}
    for name, folder in CLEAN.items():
        s = pd.read_csv(results_dir / "phase2" / folder / "window_status.csv", dtype={"song_id": str})
        status[name] = s[s["split"] == "test"].sort_values("original_test_row").reset_index(drop=True)

    ids = status["clean version 2"]["window_id"].astype(int).tolist()
    if status["clean version 1"]["window_id"].astype(int).tolist() != ids:
        raise ValueError("The two versions do not list the same test windows")
    plag = pd.read_parquet(results_dir / "plagiarized_windows.parquet")
    test = plag[plag["window_id"].isin(set(ids))].reset_index(drop=True)
    if test["window_id"].astype(int).tolist() != ids:
        raise ValueError("Test rows are not in the expected order")

    cnn, note = _load_cnn_scores(
        results_dir / "phase1" / "e1_fp32_scores.npy", results_dir / "phase1" / "e1_fp32_rows.csv", test
    )
    if cnn is None:
        raise FileNotFoundError(note)
    copies = [tokenize_elements(list(e), "A_round_001") for e in test["plag_elements"]]
    originals = [tokenize_elements(list(e), "A_round_001") for e in test["orig_elements"]]
    ed = np.empty((len(test), len(test)), dtype=np.float32)
    _compute_edit_distance_matrix(copies, originals, ed)

    songs = test["song_id"].astype(str).to_numpy()
    edits = test["method"].astype(str).to_numpy()
    keeps = {"original": np.arange(len(test))}
    keeps |= {name: np.flatnonzero(s["kept"].to_numpy(dtype=bool)) for name, s in status.items()}
    return {
        name: score_set(ed[np.ix_(k, k)], cnn[np.ix_(k, k)], songs[k], edits[k], n_resamples)
        for name, k in keeps.items()
    }


def checks(results_dir: Path, result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The scores must agree with what was already reported."""
    phase2 = Path(results_dir) / "phase2"
    expected = {("original", "exact window"): (96.96, 83.26)}
    for name, folder in CLEAN.items():
        base = read_json(phase2 / folder / "clean_baseline.json")
        expected[name, "exact window"] = tuple(
            round(100 * base[k]["point_estimate"], 2) for k in ("edit_distance", "cnn")
        )
    step1 = read_json(phase2 / "step1" / "summary.json")["methods"]
    expected["clean version 2", "right song"] = tuple(
        round(100 * step1[m]["top1"]["any window of the song"]["point_estimate"], 2) for m in ("ed", "cnn")
    )
    out = {}
    for (name, metric), want in expected.items():
        got = tuple(round(100 * result[name][metric][k]["point_estimate"], 2) for k in ("edit_distance", "cnn"))
        out[f"{name}, {metric} (edit distance, CNN)"] = {"got": got, "expected": want, "passed": got == want}
    return out


def _interval(d: dict[str, float]) -> str:
    return f"{100 * d['point_estimate']:.2f} ({100 * d['ci95_low']:.2f} to {100 * d['ci95_high']:.2f})"


def report(result: dict[str, Any]) -> str:
    out = ["# Exact-window and right-song scores", "",
           "Expected top-1 in percent, gaps in points, with 95% intervals by song. The right-song score "
           "was added after seeing the step 1 results. On the original test set the same music can appear "
           "under two song IDs, and the other ID counts as wrong.", ""]  # fmt: skip
    for title, edits in (("All queries", ("all",)), ("By edit type", EDITS)):
        out += [f"## {title}", "",
                "| Test set | Score | Edit | Windows | Edit distance | CNN | Gap |",
                "|" + " --- |" * 7]  # fmt: skip
        for name, data in result.items():
            for metric in ("exact window", "right song"):
                for edit in edits:
                    r = data[metric] if edit == "all" else data[metric]["by_edit"].get(edit)
                    if r is None:
                        continue
                    windows = data["windows"] if edit == "all" else r["windows"]
                    out.append(
                        f"| {name} | {metric} | {edit} | {windows} | {_interval(r['edit_distance'])} "
                        f"| {_interval(r['cnn'])} | {_interval(r['gap'])} |"
                    )
        out.append("")
    return "\n".join(out)
