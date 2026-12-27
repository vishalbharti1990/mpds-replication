"""Phase 2, step 0, part 3: Phase 1 checks, the new baseline and the report (CPU only).

The CNN is not run. Its saved Phase 1 scores are cut down to the clean test windows.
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
from src.check_rest_and_duplicates import _evaluate_filtered_pool, run_cross_split_duplicate_check
from src.dedup import SONG_PERCENTS, SPLITS, read_json

N_RESAMPLES = 2000
SEED = 42
EDITS = ("remove", "reverse", "switch", "transfer")
# The 12 test copies whose edit label is wrong (docs/phase1_summary.md, section 5)
MISLABELED = {793, 4943, 9070, 18517, 18519, 20998, 22427, 22445, 29268, 29272, 29283, 29567}


def phase1_checks(config: dict[str, Any], out_json: Path) -> dict[str, dict[str, Any]]:
    """Rerun the unchanged Phase 1 code, saving to a new path, and compare with its results."""
    if not out_json.exists():
        out_json.parent.mkdir(parents=True, exist_ok=True)
        run_cross_split_duplicate_check(config, output_json=out_json, seed=SEED, n_bootstrap=N_RESAMPLES)
    data = read_json(out_json)
    full = data["full_pool_reference"]
    if full["cnn_song_bootstrap_ci"] is None:
        raise FileNotFoundError(f"Saved CNN scores were not found: {data['cnn_status']}")
    got = {
        "Phase 1 duplicate windows": (data["union_clean_pool"]["num_removed_windows"], 999),
        "Edit distance, full test, %": (round(100 * full["ed_a_song_bootstrap_ci"]["point_estimate"], 2), 96.96),
        "CNN, full test, %": (round(100 * full["cnn_song_bootstrap_ci"]["point_estimate"], 2), 83.26),
    }
    return {k: {"got": g, "expected": e, "passed": g == e} for k, (g, e) in got.items()}


def score_clean_test(
    results_dir: Path, status: pd.DataFrame, n_resamples: int = N_RESAMPLES
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Score both methods with dropped windows removed as queries and as candidates."""
    results_dir = Path(results_dir)
    test_status = status[status["split"] == "test"].sort_values("original_test_row")
    plag = pd.read_parquet(results_dir / "plagiarized_windows.parquet")
    test = plag[plag["window_id"].isin(set(test_status["window_id"]))].reset_index(drop=True)
    if test["window_id"].astype(int).tolist() != test_status["window_id"].astype(int).tolist():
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

    keep = np.flatnonzero(test_status["kept"].to_numpy(dtype=bool))
    overall = _evaluate_filtered_pool(
        keep.tolist(), test["song_id"].astype(str).tolist(), ed, cnn, n_resamples, SEED
    )

    square = np.ix_(keep, keep)
    clean = test.iloc[keep]
    per_query = pd.DataFrame(
        {
            "window_id": clean["window_id"].astype(int).to_numpy(),
            "song_id": clean["song_id"].astype(str).to_numpy(),
            "method": clean["method"].astype(str).to_numpy(),
            "k": clean["k"].astype(int).to_numpy(),
            "original_test_row": keep,
            "ed_expected": compute_per_query_expected_top1(ed[square]),
            "cnn_expected": compute_per_query_expected_top1(cnn[square]),
        }
    )
    by_edit = {}
    for edit in EDITS:
        q = per_query[per_query["method"] == edit]
        if len(q):
            ci = cluster_bootstrap_ci(
                q["ed_expected"].to_numpy(), q["song_id"].tolist(), n_resamples=n_resamples,
                seed=SEED, compare_scores=q["cnn_expected"].to_numpy(),
            )  # fmt: skip
            by_edit[edit] = {
                "windows": len(q),
                "edit_distance": float(q["ed_expected"].mean()),
                "cnn": float(q["cnn_expected"].mean()),
                "gap": ci["gap_vs_ref"],
            }

    ed_ci = overall["ed_a_song_bootstrap_ci"]
    result = {
        "metric": "expected top-1, averaged over ties",
        "bootstrap": {"resamples": n_resamples, "by": "song", "seed": SEED},
        "windows": overall["num_kept_windows"],
        "songs": overall["num_kept_songs"],
        "edit_distance": {k: ed_ci[k] for k in ("point_estimate", "ci95_low", "ci95_high")},
        "cnn": {k: overall["cnn_song_bootstrap_ci"][k] for k in ("point_estimate", "ci95_low", "ci95_high")},
        "gap": ed_ci["gap_vs_ref"],
        "tie_rate": {"edit_distance": overall["ed_a_tie_rate"], "cnn": overall["cnn_tie_rate"]},
        "by_edit": by_edit,
        "mislabeled_copies_left": len(MISLABELED & set(per_query["window_id"])),
    }
    return result, per_query


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def _range(d: dict[str, float], unit: str = "%") -> str:
    return f"{100 * d['ci95_low']:.2f} to {100 * d['ci95_high']:.2f}{unit}"


def _table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def build_report(out_dir: Path, changed_files: list[str], phase1: dict[str, Any]) -> str:
    """The step 0 report, built only from saved files."""
    d = Path(out_dir)
    m, g = read_json(d / "match_summary.json"), read_json(d / "group_summary.json")
    counts = pd.read_csv(d / "cleaning_counts.csv")
    groups = pd.read_csv(d / "song_groups.csv")
    checks = read_json(d / "clean_checks.json")
    short = pd.read_csv(d / "short_exact_matches.csv")
    labels, base = read_json(d / "label_check.json"), read_json(d / "clean_baseline.json")
    examples = read_json(d / "example_pairs.json")
    extra = m["extra_from_whole_number_cutoff"]["different_songs"]
    first, last = counts[counts["stage"] == "before"], counts[counts["stage"] == "rule5"]

    out = ["# Phase 2 step 0 report: duplicate-free dataset", ""]
    out += ["Built from the saved result files. Plan: `docs/roadmap/phase2_step0_plan.md`.", ""]
    out += ["## Checks", "", _table(
        ["Check", "Result"],
        [[f"{k} (expected {v['expected']})", f"{v['got']}, {'PASS' if v['passed'] else 'FAIL'}"] for k, v in phase1.items()]
        + [[k, "PASS" if v else "FAIL"] for k, v in checks.items()]
        + [["original files unchanged", "PASS" if not changed_files else f"FAIL: {changed_files}"]],
    ), ""]  # fmt: skip

    out += ["## Before and after", "", _table(
        ["Split", "Songs before", "Songs after", "Windows before", "Windows after"],
        [[s, *(int(t.loc[t["split"] == s, c].iloc[0]) for c in ("songs", "windows") for t in (first, last))] for s in SPLITS],
    ), "", "Removed by each rule (songs / windows):", ""]  # fmt: skip
    stages = [s for s in counts["stage"].unique() if s != "before"]
    out += [_table(["Rule", *SPLITS], [
        [st, *(f"{int(r.songs_removed)} / {int(r.windows_removed)}" for s in SPLITS
               for r in counts[(counts["stage"] == st) & (counts["split"] == s)].itertuples())]
        for st in stages
    ]), ""]  # fmt: skip

    out += ["## Matching windows, different songs", "", _table(["What", "Pairs"], [
        ["All", m["different_song_pairs"]],
        ["Exact", m["different_song_exact"]],
        ["Near", m["different_song_near"]],
        ["Pitch steps only", m["pitch_step_only_pairs"]],
        ["Pitch steps only, with 2 or fewer different pitches", m["pitch_step_only_with_2_or_fewer_pitches"]],
        ["Matching only at exactly 90% (missed by the Phase 1 decimal check)", extra["pairs_matching_only_because_of_cutoff"]],
    ]), "", f"Windows that match only because of the whole-number cutoff: {extra['windows_matching_only_because_of_cutoff']}.", ""]  # fmt: skip

    out += ["## Duplicate songs", "", _table(
        ["Cutoff", "Links", "Links prevented by the 2-window minimum", "Groups", "Songs removed", "Removed songs not linked directly to the kept song"],
        [[f"{p}%{' (used)' if p == 50 else ''}", g[str(p)]["links"], g[str(p)]["links_prevented_by_2_window_minimum"],
          g[str(p)]["groups"], sum(g[str(p)]["songs_removed"].values()),
          g[str(p)]["removed_songs_not_linked_directly_to_kept_song"]] for p in SONG_PERCENTS],
    ), "", "The 10 largest groups:", ""]  # fmt: skip
    big = groups[groups["group_id"] < 10].groupby("group_id")
    out += [_table(["Group", "Songs", *SPLITS, "Windows", "Song kept"], [
        [gid, len(x), *(int((x["split"] == s).sum()) for s in SPLITS), int(x["windows"].sum()), x["kept_song_id"].iloc[0]]
        for gid, x in big
    ]), ""]  # fmt: skip

    out += ["## Exact matches left in windows under 8 notes", ""]
    if len(short):
        names = ["-".join(sorted(p, key=SPLITS.index)) for p in zip(short["split_a"], short["split_b"])]
        out += [_table(["Between", "Pairs"], [[k, v] for k, v in pd.Series(names).value_counts().items()]), ""]
    else:
        out += ["None.", ""]

    w, v = labels["worst_epoch"], labels["validation_pairs"]
    out += ["## Wrong \"not a copy\" labels in the old training", "",
        f"Pairs were {labels['pairs_were']}. Counted over epochs 0 to {labels['best_epoch']}, the epoch `best.pt` came from.", "",
        _table(["What", "Value"], [
            ["Wrong pairs", f"{labels['total_matching']:,} of {labels['total_pairs']:,} ({labels['percent_matching']:.4f}%)"],
            ["Exact matches among them", f"{labels['total_exact']:,}"],
            ["Pairs where both windows have 8+ notes", f"{labels['total_both_eligible']:,}"],
            ["Worst epoch", f"epoch {w['epoch']}: {w['matching']} ({w['percent_matching']:.4f}%)"],
            ["Validation pairs", f"{v['matching']} of {v['pairs']:,} ({v['percent_matching']:.4f}%)"],
            ["Training songs duplicating another training song", f"{labels['training_songs_duplicating_another']:,} of {labels['training_songs']:,}"],
            ["Training windows matching another training song", f"{labels['training_windows_matching_another_song']:,} of {labels['training_windows']:,}"],
        ]), ""]  # fmt: skip

    out += ["## New baseline: light edits, clean test set", "",
        f"{base['windows']:,} windows, {base['songs']} songs. Top-1 is averaged over ties. Intervals are 95%, resampled by song.", "",
        _table(["Method", "Top-1", "95% interval", "Tie rate"], [
            ["Edit distance (version A)", _pct(base["edit_distance"]["point_estimate"]), _range(base["edit_distance"]), _pct(base["tie_rate"]["edit_distance"])],
            ["CNN", _pct(base["cnn"]["point_estimate"]), _range(base["cnn"]), _pct(base["tie_rate"]["cnn"])],
            ["Gap (edit distance - CNN)", f"{100 * base['gap']['point_estimate']:.2f} points", _range(base["gap"], " points"), ""],
        ]), "",
        _table(["Edit", "Windows", "Edit distance", "CNN", "Gap", "95% interval"], [
            [e, x["windows"], _pct(x["edit_distance"]), _pct(x["cnn"]), f"{100 * x['gap']['point_estimate']:.2f}", _range(x["gap"], "")]
            for e, x in base["by_edit"].items()
        ]), "", f"Mislabeled copies still in the test set: {base['mislabeled_copies_left']} of 12.", ""]  # fmt: skip

    out += ["## 10 random duplicate pairs", ""]
    for i, p in enumerate(examples, 1):
        out += [f"**{i}. Group {p['group_id']}**, version B similarity {p['sim_version_b']}, pitch steps {p['sim_pitch_steps']}", ""]
        for side in ("a", "b"):
            x = p[side]
            out += [f"- Window {x['window_id']}, song {x['song_id']} ({x['split']})", f"  - Tokens: `{x['tokens_b']}`", f"  - Pitch steps: `{x['pitch_steps']}`"]
        out += [""]
    out += ["## 10 wrong training pairs", ""]
    for i, p in enumerate(labels["examples"], 1):
        out += [f"**{i}. Epoch {p['epoch']}**" + (", partner was an edited copy (its original is shown)" if p["partner_was_edited_copy"] else ""), ""]
        for side in ("original", "partner"):
            out += [f"- Window {p[side]['window_id']}, song {p[side]['song_id']}: `{p[side]['tokens_b']}`"]
        out += [""]
    return "\n".join(out)
