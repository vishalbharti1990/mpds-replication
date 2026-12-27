"""Phase 2, step 1: study the mistakes of the CNN and of edit distance (CPU only).

Uses the version 2 clean test set and the saved CNN scores. Nothing is retrained and no
earlier file is changed. Everything is written to `results/phase2/step1/`.

In every score matrix, row i is copy i and column j is original j.
The definitions are fixed in `docs/decision_log.md`.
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
from src.data.render import render_from_config
from src.dedup import _write_new, read_json
from src.score_clean_baseline import EDITS, MISLABELED

SEED = 42
N_RESAMPLES = 2000
METHODS = ("cnn", "ed")
NAMES = {"cnn": "CNN", "ed": "Edit distance"}
HALF_WINDOW = 16.0  # 4 bars of 4 quarters
RANKS = ("tied 1st", "2nd", "3rd-5th", "6th-10th", "11th or lower")
NOTE_BINS = ((1, 7, "1-7"), (8, 15, "8-15"), (16, 30, "16-30"), (31, 45, "31-45"), (46, 10**9, "46+"))
PITCH_GROUPS = ("1-2", "3+")


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------


def load_clean_test(results_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """The clean version 2 test windows in score order, and their saved CNN scores."""
    results_dir = Path(results_dir)
    status = pd.read_csv(results_dir / "phase2" / "step0_v2" / "window_status.csv", dtype={"song_id": str})
    status = status[status["split"] == "test"].sort_values("original_test_row")
    plag = pd.read_parquet(results_dir / "plagiarized_windows.parquet")
    test = plag[plag["window_id"].isin(set(status["window_id"]))].reset_index(drop=True)
    if test["window_id"].astype(int).tolist() != status["window_id"].astype(int).tolist():
        raise ValueError("Test rows are not in the expected order")

    cnn, note = _load_cnn_scores(
        results_dir / "phase1" / "e1_fp32_scores.npy", results_dir / "phase1" / "e1_fp32_rows.csv", test
    )
    if cnn is None:
        raise FileNotFoundError(note)
    keep = np.flatnonzero(status["kept"].to_numpy(dtype=bool))
    return test.iloc[keep].reset_index(drop=True), cnn[np.ix_(keep, keep)]


def edit_matrices(test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Version A similarity: copies against originals, and originals against originals."""
    copies = [tokenize_elements(list(e), "A_round_001") for e in test["plag_elements"]]
    originals = [tokenize_elements(list(e), "A_round_001") for e in test["orig_elements"]]
    ed = np.empty((len(test), len(test)), dtype=np.float32)
    sim = np.empty((len(test), len(test)), dtype=np.float32)
    _compute_edit_distance_matrix(copies, originals, ed)
    _compute_edit_distance_matrix(originals, originals, sim)
    return ed, sim


def check_scores(results_dir: Path, ed: np.ndarray, cnn: np.ndarray) -> dict[str, dict[str, Any]]:
    """The rebuilt scores must equal the saved version 2 baseline."""
    saved = read_json(Path(results_dir) / "phase2" / "step0_v2" / "clean_baseline.json")
    out = {}
    for name, matrix, key in (("Edit distance", ed, "edit_distance"), ("CNN", cnn, "cnn")):
        got = float(compute_per_query_expected_top1(matrix).mean())
        expected = float(saved[key]["point_estimate"])
        out[name] = {
            "got": round(100 * got, 2),
            "expected": round(100 * expected, 2),
            "passed": len(matrix) == saved["windows"] and abs(got - expected) < 1e-9,
        }
    return out


# ----------------------------------------------------------------------
# Small pieces
# ----------------------------------------------------------------------


def _notes_between(elements: list[dict[str, Any]], start: float, end: float) -> list[tuple[float, float, int]]:
    return sorted(
        (round(float(e["onset"]) - start, 3), round(float(e["duration"]), 3), int(e["pitch"]))
        for e in elements
        if int(e["pitch"]) >= 0 and start - 1e-6 <= float(e["onset"]) < end - 1e-6
    )


def shares_four_bars(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Same song, start bars 4 apart, and the notes in the shared 4 bars really match."""
    if a["song_id"] != b["song_id"] or abs(int(a["start_bar"]) - int(b["start_bar"])) != 4:
        return False
    first, second = (a, b) if int(a["start_bar"]) < int(b["start_bar"]) else (b, a)
    tail = _notes_between(list(first["orig_elements"]), HALF_WINDOW, 2 * HALF_WINDOW)
    head = _notes_between(list(second["orig_elements"]), 0.0, HALF_WINDOW)
    return bool(tail) and tail == head


def picture_cells(elements: list[dict[str, Any]], config: dict[str, Any]) -> np.ndarray:
    """Positions of the note cells in the piano roll."""
    return np.flatnonzero(render_from_config(elements, config))


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Shared note cells divided by all note cells in either picture."""
    shared = len(np.intersect1d(a, b, assume_unique=True))
    total = len(a) + len(b) - shared
    return shared / total if total else 0.0


def rank_label(higher: int) -> str:
    """Where a missed original ranks, from the number of windows scoring above it."""
    rank = higher + 1
    if rank == 1:
        return "tied 1st"
    if rank == 2:
        return "2nd"
    if rank <= 5:
        return "3rd-5th"
    return "6th-10th" if rank <= 10 else "11th or lower"


def note_bin(notes: int) -> str:
    return next(name for low, high, name in NOTE_BINS if low <= notes <= high)


# ----------------------------------------------------------------------
# One pass over all queries
# ----------------------------------------------------------------------


def study(
    test: pd.DataFrame, ed: np.ndarray, cnn: np.ndarray, sim: np.ndarray, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-query results, and one row for every top wrong pick of every mistake.

    Tied top wrong picks each get the weight 1 / number tied, so row order never matters.
    """
    n = len(test)
    rows = test.to_dict("records")
    songs = np.array([str(r["song_id"]) for r in rows])
    originals = [picture_cells(list(r["orig_elements"]), config) for r in rows]
    matrices = {"cnn": cnn, "ed": ed}

    queries, picks = [], []
    for i, row in enumerate(rows):
        pitched = [int(e["pitch"]) for e in row["orig_elements"] if int(e["pitch"]) >= 0]
        wrong = np.ones(n, dtype=bool)
        wrong[i] = False
        same = (songs == songs[i]) & wrong
        other = (songs != songs[i]) & wrong
        similar = sim[i].astype(np.float64)
        wrong_sims = np.sort(similar[wrong])
        q = {
            "window_id": int(row["window_id"]),
            "song_id": songs[i],
            "edit": str(row["method"]),
            "k": int(row["k"]),
            "notes": len(pitched),
            "note_bin": note_bin(len(pitched)),
            "pitch_group": PITCH_GROUPS[0] if len(set(pitched)) <= 2 else PITCH_GROUPS[1],
            "mislabeled": int(row["window_id"]) in MISLABELED,
            "chance_same_song": same.sum() / (n - 1),
            "random_sim_all": similar[wrong].mean(),
            "random_sim_same": similar[same].mean() if same.any() else np.nan,
            "random_sim_diff": similar[other].mean() if other.any() else np.nan,
        }
        for m, matrix in matrices.items():
            scores = matrix[i]
            true = scores[i]
            best_wrong = scores[wrong].max()
            status = "loss" if best_wrong > true else "tie" if best_wrong == true else "right"
            top = np.flatnonzero((scores == best_wrong) & wrong)
            first = np.flatnonzero(scores == scores.max())
            q[f"{m}_status"] = status
            q[f"{m}_top1"] = 0.0 if status == "loss" else 1.0 / len(first)
            q[f"{m}_song_top1"] = float(np.mean(songs[first] == songs[i]))
            q[f"{m}_rank"] = "" if status == "right" else rank_label(int((scores[wrong] > true).sum()))

            if m == "cnn":
                copy = picture_cells(list(row["plag_elements"]), config)
                true_overlap = overlap(copy, originals[i])
                pick_overlaps = np.array([overlap(copy, originals[j]) for j in top])
                q["overlap_true"] = true_overlap
                q["overlap_pick"] = float(pick_overlaps.mean())
                q["pick_overlaps_more"] = float(np.mean(pick_overlaps > true_overlap))
                q["pick_overlaps_equal"] = float(np.mean(pick_overlaps == true_overlap))

            if status == "right":
                continue
            for j in top:
                value = similar[j]
                greater = len(wrong_sims) - np.searchsorted(wrong_sims, value, side="right")
                equal = np.searchsorted(wrong_sims, value, side="right") - np.searchsorted(wrong_sims, value)
                rank = 1 + greater + (equal - 1) / 2  # tied windows share the middle rank
                picks.append(
                    {
                        "method": m,
                        "window_id": q["window_id"],
                        "pick_window_id": int(rows[j]["window_id"]),
                        "weight": 1.0 / len(top),
                        "same_song": bool(songs[j] == songs[i]),
                        "shares_4_bars": shares_four_bars(row, rows[j]),
                        "similarity": value,
                        "random_all": q["random_sim_all"],
                        "random_same": q["random_sim_same"],
                        "random_diff": q["random_sim_diff"],
                        "lookalike_rank": rank,
                        "lookalike_share": rank / (n - 1),
                        "chance_same_song": q["chance_same_song"],
                    }  # fmt: skip
                )
        queries.append(q)

    columns = [
        "method", "window_id", "pick_window_id", "weight", "same_song", "shares_4_bars", "similarity",
        "random_all", "random_same", "random_diff", "lookalike_rank", "lookalike_share", "chance_same_song",
    ]  # fmt: skip
    return pd.DataFrame(queries), pd.DataFrame(picks, columns=columns)


# ----------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------


def _mean(values: pd.Series, weights: pd.Series) -> float | None:
    total = float(weights.sum())
    return float((values * weights).sum() / total) if total else None


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float | None:
    """The middle value. If the weight splits exactly in half, the average of the two sides."""
    if not len(values):
        return None
    order = np.argsort(values, kind="stable")
    values, total = values[order], np.cumsum(weights[order])
    half = total[-1] / 2
    low = values[np.searchsorted(total, half - 1e-9)]
    high = values[min(np.searchsorted(total, half + 1e-9), len(values) - 1)]
    return float((low + high) / 2)


def _wrong_counts(q: pd.DataFrame, m: str) -> dict[str, Any]:
    losses = int((q[f"{m}_status"] == "loss").sum())
    ties = int((q[f"{m}_status"] == "tie").sum())
    return {
        "queries": len(q),
        "clear_losses": losses,
        "ties": ties,
        "mistakes": losses + ties,
        "mistake_percent": 100.0 * (losses + ties) / len(q) if len(q) else None,
    }


def summarize(queries: pd.DataFrame, picks: pd.DataFrame, n_resamples: int = N_RESAMPLES) -> dict[str, Any]:
    """Every number of step 1, from the per-query and per-pick tables."""
    picks = picks.astype({"same_song": bool, "shares_4_bars": bool})  # also right when empty
    out: dict[str, Any] = {"queries": len(queries), "methods": {}}
    groups = (
        ("edit type", "edit", EDITS),
        ("notes in the original", "note_bin", tuple(b[2] for b in NOTE_BINS)),
        ("different pitches", "pitch_group", PITCH_GROUPS),
    )
    for m in METHODS:
        wrong = queries[queries[f"{m}_status"] != "right"]
        p = picks[picks["method"] == m]
        same = p[p["same_song"]]
        r: dict[str, Any] = _wrong_counts(queries, m)  # item 1

        queries_with_same = float(same["weight"].sum())
        r["same_song"] = {  # item 2
            "weighted_queries": queries_with_same,
            "percent_of_mistakes": 100.0 * queries_with_same / len(wrong) if len(wrong) else None,
            "chance_percent": 100.0 * float(wrong["chance_same_song"].mean()) if len(wrong) else None,
            "weighted_sharing_4_bars": float(same.loc[same["shares_4_bars"], "weight"].sum()),
            "percent_of_same_song_sharing_4_bars": (
                100.0 * float(same.loc[same["shares_4_bars"], "weight"].sum()) / queries_with_same
                if queries_with_same else None
            ),
        }  # fmt: skip

        r["similarity"] = {}  # item 3
        r["lookalike_rank"] = {}
        for name, part, random in (
            ("all", p, "random_all"), ("same song", same, "random_same"), ("different song", p[~p["same_song"]], "random_diff"),
        ):  # fmt: skip
            weight = part["weight"]
            r["similarity"][name] = {
                "weighted_queries": float(weight.sum()),
                "wrong_pick": _mean(part["similarity"], weight),
                "random_wrong": _mean(part[random], weight),
            }
            r["lookalike_rank"][name] = {
                "weighted_queries": float(weight.sum()),
                "median_rank": weighted_median(part["lookalike_rank"].to_numpy(), weight.to_numpy()),
                "percent_in_top_1": None if not len(part) else 100.0 * _mean(part["lookalike_share"] <= 0.01, weight),
                "percent_in_top_10": None if not len(part) else 100.0 * _mean(part["lookalike_share"] <= 0.10, weight),
            }

        r["true_rank"] = {label: int((wrong[f"{m}_rank"] == label).sum()) for label in RANKS}  # item 4

        songs = queries["song_id"].astype(str).tolist()  # item 5
        r["top1"] = {}
        for name, column in (("own window", f"{m}_top1"), ("any window of the song", f"{m}_song_top1")):
            ci = cluster_bootstrap_ci(queries[column].to_numpy(), songs, n_resamples=n_resamples, seed=SEED)
            r["top1"][name] = {k: ci[k] for k in ("point_estimate", "ci95_low", "ci95_high")}

        r["groups"] = {  # item 6
            title: {v: _wrong_counts(queries[queries[column] == v], m) for v in values}
            for title, column, values in groups
        }
        r["mislabeled"] = {
            "in_test_set": int(queries["mislabeled"].sum()),
            "among_mistakes": int(wrong["mislabeled"].sum()),
        }
        out["methods"][m] = r

    bad_cnn, bad_ed = queries["cnn_status"] != "right", queries["ed_status"] != "right"
    out["overlap_of_mistakes"] = {  # item 7
        "both wrong": int((bad_cnn & bad_ed).sum()),
        "only the CNN wrong": int((bad_cnn & ~bad_ed).sum()),
        "only edit distance wrong": int((~bad_cnn & bad_ed).sum()),
        "both right": int((~bad_cnn & ~bad_ed).sum()),
    }

    rows = []  # picture overlap
    for result, mask in (("CNN wrong", bad_cnn), ("CNN right", ~bad_cnn)):
        for edit in ("all", *EDITS):
            part = queries[mask & ((queries["edit"] == edit) if edit != "all" else True)]
            have = len(part) > 0
            rows.append(
                {
                    "queries_where": result,
                    "edit": edit,
                    "queries": len(part),
                    "true_original": float(part["overlap_true"].mean()) if have else None,
                    "top_wrong_pick": float(part["overlap_pick"].mean()) if have else None,
                    "percent_pick_higher": 100.0 * float(part["pick_overlaps_more"].mean()) if have else None,
                    "percent_pick_equal": 100.0 * float(part["pick_overlaps_equal"].mean()) if have else None,
                }
            )
    out["picture_overlap"] = rows
    return out


# ----------------------------------------------------------------------
# Piano rolls and report
# ----------------------------------------------------------------------


def choose_examples(queries: pd.DataFrame, picks: pd.DataFrame, k: int = 10) -> list[dict[str, Any]]:
    """Random CNN clear losses, each from a different song. A tied pick is chosen at random."""
    rng = np.random.default_rng(SEED)
    losses = queries[queries["cnn_status"] == "loss"].sort_values("window_id").reset_index(drop=True)
    cnn = picks[picks["method"] == "cnn"]
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for i in rng.permutation(len(losses)):
        q = losses.iloc[int(i)]
        if q["song_id"] in seen:
            continue
        seen.add(q["song_id"])
        options = cnn[cnn["window_id"] == q["window_id"]].sort_values("pick_window_id")
        pick = options.iloc[int(rng.integers(len(options)))]
        out.append(
            {
                "window_id": int(q["window_id"]),
                "pick_window_id": int(pick["pick_window_id"]),
                "edit": q["edit"],
                "k": int(q["k"]),
                "same_song": bool(pick["same_song"]),
                "shares_4_bars": bool(pick["shares_4_bars"]),
            }
        )
        if len(out) == k:
            break
    return out


def plot_examples(
    test: pd.DataFrame, cnn: np.ndarray, examples: list[dict[str, Any]], out_png: Path,
    config: dict[str, Any],
) -> None:  # fmt: skip
    """One row per mistake: copy, true original, wrong pick. Each row is zoomed to the pitches used."""
    if not examples:
        raise ValueError("No mistakes to plot")
    import matplotlib.pyplot as plt

    row_of = {int(w): i for i, w in enumerate(test["window_id"])}
    fig, axes = plt.subplots(len(examples), 3, figsize=(15, 2.2 * len(examples)), squeeze=False)
    for n, (ax_row, e) in enumerate(zip(axes, examples), 1):
        i, j = row_of[e["window_id"]], row_of[e["pick_window_id"]]
        images = [
            render_from_config(list(test["plag_elements"].iloc[i]), config),
            render_from_config(list(test["orig_elements"].iloc[i]), config),
            render_from_config(list(test["orig_elements"].iloc[j]), config),
        ]
        used = np.flatnonzero(np.any([im.any(axis=1) for im in images], axis=0))
        height = images[0].shape[0]
        low, high = max(0, height - 1 - used.max() - 2), min(height - 1, height - 1 - used.min() + 2)
        where = "same song" if e["same_song"] else "other song"
        if e["shares_4_bars"]:
            where += ", shares 4 bars"
        titles = (
            f"{n}. copy of window {e['window_id']} ({e['edit']}, k={e['k']})",
            f"true original | CNN score {cnn[i, i]:.4f}",
            f"wrong pick {e['pick_window_id']} ({where}) | CNN score {cnn[i, j]:.4f}",
        )
        for ax, image, title in zip(ax_row, images, titles):
            ax.imshow(image[::-1], origin="lower", aspect="auto", cmap="gray_r", interpolation="nearest")
            ax.set_ylim(low - 0.5, high + 0.5)
            ax.set_title(title, fontsize=9)
            ax.set_ylabel("pitch", fontsize=8)
            ax.tick_params(labelsize=7)
    axes[-1][1].set_xlabel("time (tenths of a beat)", fontsize=8)
    fig.tight_layout()
    _write_new(Path(out_png), lambda p: fig.savefig(p, dpi=120, format="png"))
    plt.close(fig)


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join("-" if v is None else str(v) for v in row) + " |" for row in rows]
    return lines + [""]


def _num(x: float | None, digits: int = 2) -> str:
    return "-" if x is None or pd.isna(x) else f"{x:.{digits}f}"


def report(s: dict[str, Any]) -> str:
    """The step 1 report as Markdown, built only from the summary."""
    m = s["methods"]
    names = [NAMES[k] for k in METHODS]
    out = ["# Phase 2 step 1: the mistakes", "",
           f"Clean version 2 test set, {s['queries']:,} queries. A mistake is a query where a wrong window "
           "beats or ties the true original. Tied top wrong picks are counted in equal parts.", ""]  # fmt: skip

    out += ["## 1. How many mistakes", ""]
    out += _table(["Method", "Clear losses", "Ties", "All mistakes", "% of queries"],
                  [[NAMES[k], m[k]["clear_losses"], m[k]["ties"], m[k]["mistakes"], _num(m[k]["mistake_percent"])]
                   for k in METHODS])  # fmt: skip

    out += ["## 2. Top wrong picks from the same song", ""]
    out += _table(["Measure", *names],
                  [[label, *[_num(m[k]["same_song"][key]) for k in METHODS]] for label, key in (
                      ("Mistakes with a same-song pick (weighted count)", "weighted_queries"),
                      ("% of mistakes", "percent_of_mistakes"),
                      ("% expected if the wrong pick were random", "chance_percent"),
                      ("Of those, sharing 4 bars (weighted count)", "weighted_sharing_4_bars"),
                      ("% of same-song picks sharing 4 bars", "percent_of_same_song_sharing_4_bars"))])  # fmt: skip

    out += ["## 3. Similarity of the wrong pick to the true original (version A)", "",
            "Compare each pick with the random column in the same row. For edit distance this is close to "
            "circular: its picks are chosen with the same measure.", ""]  # fmt: skip
    out += _table(["Method", "Picks", "Weighted mistakes", "Wrong pick", "Random wrong window"],
                  [[NAMES[k], name, _num(v["weighted_queries"]), _num(v["wrong_pick"], 3), _num(v["random_wrong"], 3)]
                   for k in METHODS for name, v in m[k]["similarity"].items()])  # fmt: skip

    out += ["## Lookalike rank of the wrong pick", "",
            "Rank of the pick among all wrong windows by edit similarity to the true original. 1 is the most similar.", ""]  # fmt: skip
    out += _table(["Method", "Picks", "Weighted mistakes", "Median rank", "% in top 1%", "% in top 10%"],
                  [[NAMES[k], name, _num(v["weighted_queries"]), _num(v["median_rank"], 1),
                    _num(v["percent_in_top_1"]), _num(v["percent_in_top_10"])]
                   for k in METHODS for name, v in m[k]["lookalike_rank"].items()])  # fmt: skip

    out += ["## 4. Rank of the true original in the mistakes", ""]
    out += _table(["Rank", *names], [[label, *[m[k]["true_rank"][label] for k in METHODS]] for label in RANKS])

    out += ["## 5. Top-1 if any window of the correct song counts", ""]
    out += _table(["Method", "Counts as correct", "Top-1 %", "95% interval"],
                  [[NAMES[k], name, _num(100 * v["point_estimate"]),
                    f"{100 * v['ci95_low']:.2f} to {100 * v['ci95_high']:.2f}"]
                   for k in METHODS for name, v in m[k]["top1"].items()])  # fmt: skip

    out += ["## 6. Mistakes by group", ""]
    for title in m["cnn"]["groups"]:
        out += [f"**By {title}**", ""]
        rows = []
        for value, c in m["cnn"]["groups"][title].items():
            e = m["ed"]["groups"][title][value]
            rows.append([value, c["queries"], c["clear_losses"], c["ties"], _num(c["mistake_percent"]),
                         e["clear_losses"], e["ties"], _num(e["mistake_percent"])])  # fmt: skip
        out += _table(["Group", "Queries", "CNN losses", "CNN ties", "CNN %", "ED losses", "ED ties", "ED %"], rows)
    out += [f"Mislabeled copies in the test set: {m['cnn']['mislabeled']['in_test_set']}. Among CNN mistakes: "
            f"{m['cnn']['mislabeled']['among_mistakes']}. Among edit distance mistakes: "
            f"{m['ed']['mislabeled']['among_mistakes']}.", ""]  # fmt: skip

    out += ["## 7. Who gets what wrong", ""]
    out += _table(["Queries", "Count"], [[k, v] for k, v in s["overlap_of_mistakes"].items()])

    out += ["## Picture overlap with the copy", "",
            "Shared note cells divided by all note cells in either piano roll. The wrong pick is the CNN's "
            "highest-scoring wrong window, also for queries it gets right.", ""]  # fmt: skip
    out += _table(["Queries where", "Edit", "Queries", "True original", "Top wrong pick",
                   "% pick overlaps more", "% equal"],
                  [[r["queries_where"], r["edit"], r["queries"], _num(r["true_original"], 3),
                    _num(r["top_wrong_pick"], 3), _num(r["percent_pick_higher"]), _num(r["percent_pick_equal"])]
                   for r in s["picture_overlap"]])  # fmt: skip
    out += ["## Limits", "",
            "- This can show that the CNN picks lookalikes, not why. Step 5 tests causes.",
            "- \"Shares 4 bars\" needs start bars exactly 4 apart. Songs with skipped bars may be undercounted.",
            ""]  # fmt: skip
    return "\n".join(out)
