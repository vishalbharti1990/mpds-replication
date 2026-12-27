"""Phase 2, step 3: score every method on all 16 conditions.

The queries are the step 2 copies, the candidates all version 2 clean test originals. The
definitions are fixed in `docs/decision_log.md` and `docs/roadmap/phase2_step3_plan.md`.
Everything is written to `results/phase2/step3/`, one file per condition, so a restart
continues where it stopped. Right song is the main score, exact window the second.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import numba
import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from src import harder_copies as hc
from src.baselines import extract_ngrams
from src.check_baseline_timing import tokenize_elements
from src.check_rest_and_duplicates import _encode_seqs_to_strings, elements_to_intervals
from src.data.render import render_from_config
from src.dedup import _write_new, read_json, write_csv

# numba's own thread pool: a second OpenMP runtime beside torch's can abort the process.
numba.config.THREADING_LAYER = "workqueue"

# Fixed before scoring.
SEED = 42
N_RESAMPLES = 2000
MATCH, MISMATCH, GAP = 2, -1, -1
NGRAM = 3
SCORE_TOLERANCE = 0.001  # CNN logits, control against Phase 1
ACCURACY_TOLERANCE = 0.1  # points

CPU_METHODS = (
    "ed_raw", "ed_steps", "ed_pitch", "combined", "ngram_raw", "ngram_steps", "section_notes", "section_steps",
)  # fmt: skip
METHODS = CPU_METHODS + ("cnn",)
LABELS = {
    "ed_raw": "1 ED raw notes",
    "ed_steps": "2 ED pitch steps",
    "ed_pitch": "3 ED pitches only (added after step 2)",
    "combined": "4 combined 1+2 (added after step 2)",
    "ngram_raw": "5 3-grams raw notes",
    "ngram_steps": "6 3-grams pitch steps",
    "section_notes": "7 best section notes",
    "section_steps": "8 best section pitch steps",
    "cnn": "9 CNN",
}
SCORES = ("right_song", "exact")  # main score first
SCORE_NAMES = {"right_song": "Right song (main)", "exact": "Exact window"}
SETS = {
    "all": "All built copies",
    "all_16": "Queries with all 16 copies",
    "new_picture": "Without copies whose picture is identical to the original",
}
RHYTHM = ("rhythm_10", "rhythm_25", "rhythm_50")
GROUPS = ("shorter only", "longer only", "both")


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------


def load_inputs(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The candidates (version 2 clean test windows) and the step 2 copies."""
    phase2 = Path(results_dir) / "phase2"
    test = hc.load_windows(phase2 / "step0_v2" / "clean_v2", "test")
    copies = pd.read_parquet(phase2 / "step2" / "copies.parquet")
    missing = set(copies["window_id"].astype(int)) - set(test["window_id"])
    if missing:
        raise ValueError(f"{len(missing)} queries are not among the candidates")
    return test, copies


def built(copies: pd.DataFrame, condition: str) -> tuple[list[int], list[hc.Window]]:
    """Query IDs and copies of one condition, without the skipped ones."""
    part = copies[(copies["condition"] == condition) & (copies["skipped"] == "")].sort_values("window_id")
    return part["window_id"].astype(int).tolist(), [hc.as_window(e) for e in part["elements"]]


def originals(test: pd.DataFrame) -> list[hc.Window]:
    return [hc.as_window(e) for e in test["orig_elements"]]


def stem(condition: str) -> str:
    return f"{hc.NUMBER[condition]:02d}_{condition}"


# ----------------------------------------------------------------------
# The CPU methods
# ----------------------------------------------------------------------


def tokens(windows: list[hc.Window], kind: str) -> list[list[Any]]:
    """raw: notes and rests with lengths. steps: pitch differences. pitch: note pitches.
    notes: (pitch, length) without rests."""
    if kind == "raw":
        return [tokenize_elements(w, "A_round_001") for w in windows]
    if kind == "steps":
        return [elements_to_intervals(w, min_notes=2) or [] for w in windows]
    if kind == "pitch":
        return [[int(e["pitch"]) for e in w if int(e["pitch"]) >= 0] for w in windows]
    if kind == "notes":
        return [[(p, d) for p, d in tokenize_elements(w, "A_round_001") if p >= 0] for w in windows]
    raise ValueError(f"Unknown token kind {kind!r}")


def _zero_empty(sim: np.ndarray, a: list[list[Any]], b: list[list[Any]]) -> np.ndarray:
    """A window with nothing to compare is similar to nothing."""
    sim[np.array([not x for x in a]), :] = 0.0
    sim[:, np.array([not x for x in b])] = 0.0
    return sim


def edit_similarity(a: list[list[Any]], b: list[list[Any]]) -> np.ndarray:
    """1 - edits / longer length, every query against every candidate."""
    sa, sb = _encode_seqs_to_strings(a, b)
    sim = process.cdist(sa, sb, scorer=Levenshtein.normalized_similarity, workers=-1, dtype=np.float64)
    return _zero_empty(np.array(sim), a, b)


def ngram_similarity(a: list[list[Any]], b: list[list[Any]]) -> np.ndarray:
    """Phase 1's Ukkonen 3-gram similarity, for a different number of queries and candidates."""
    ca, cb = [extract_ngrams(x, NGRAM) for x in a], [extract_ngrams(x, NGRAM) for x in b]
    postings: dict[Any, list[tuple[int, int]]] = defaultdict(list)
    for j, c in enumerate(cb):
        for gram, n in c.items():
            postings[gram].append((j, n))
    arrays = {g: (np.array([j for j, _ in p]), np.array([n for _, n in p])) for g, p in postings.items()}
    totals = np.array([sum(c.values()) for c in cb], dtype=np.float64)

    sim = np.empty((len(a), len(b)), dtype=np.float64)
    for i, c in enumerate(ca):
        shared = np.zeros(len(b))
        for gram, n in c.items():
            if gram in arrays:
                j, m = arrays[gram]
                shared[j] += np.minimum(n, m)
        total = sum(c.values()) + totals
        sim[i] = 1.0 - (total - 2.0 * shared) / np.maximum(total, 1.0)
    return _zero_empty(sim, a, b)


def _pack(seqs: list[list[Any]], ids: dict[Any, int]) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.array([len(s) for s in seqs], dtype=np.int64)
    out = np.zeros((len(seqs), max(1, int(lengths.max(initial=0)))), dtype=np.int32)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = [ids.setdefault(t, len(ids)) for t in s]
    return out, lengths


@numba.njit(parallel=True, cache=False)
def _align(a, na, b, nb):
    """Smith-Waterman score of the best matching pair of sections."""
    out = np.zeros((a.shape[0], b.shape[0]), dtype=np.int32)
    for i in numba.prange(a.shape[0]):
        row = np.zeros(b.shape[1] + 1, dtype=np.int32)
        for j in range(b.shape[0]):
            row[:] = 0
            best = 0
            for x in range(na[i]):
                diagonal = 0
                for y in range(1, nb[j] + 1):
                    score = diagonal + (MATCH if a[i, x] == b[j, y - 1] else MISMATCH)
                    score = max(score, row[y] + GAP, row[y - 1] + GAP, 0)
                    diagonal = row[y]
                    row[y] = score
                    best = max(best, score)
            out[i, j] = best
    return out


def section_scores(a: list[list[Any]], b: list[list[Any]]) -> np.ndarray:
    """Local alignment score, with no length correction."""
    ids: dict[Any, int] = {}
    pa, na = _pack(a, ids)
    pb, nb = _pack(b, ids)
    return _align(pa, na, pb, nb).astype(np.float64)


def cpu_matrices(queries: list[hc.Window], candidates: list[hc.Window]) -> dict[str, np.ndarray]:
    """One (queries x candidates) score table per CPU method."""
    q = {k: tokens(queries, k) for k in ("raw", "steps", "pitch", "notes")}
    c = {k: tokens(candidates, k) for k in q}
    out = {
        "ed_raw": edit_similarity(q["raw"], c["raw"]),
        "ed_steps": edit_similarity(q["steps"], c["steps"]),
        "ed_pitch": edit_similarity(q["pitch"], c["pitch"]),
        "ngram_raw": ngram_similarity(q["raw"], c["raw"]),
        "ngram_steps": ngram_similarity(q["steps"], c["steps"]),
        "section_notes": section_scores(q["notes"], c["notes"]),
        "section_steps": section_scores(q["steps"], c["steps"]),
    }
    out["combined"] = np.maximum(out["ed_raw"], out["ed_steps"])
    return {m: out[m] for m in CPU_METHODS}


def per_query(scores: np.ndarray, query_ids: list[int], test: pd.DataFrame) -> pd.DataFrame:
    """Expected top-1 per query, ties averaged: right song and exact window."""
    ids, songs = test["window_id"].to_numpy(), test["song_id"].astype(str).to_numpy()
    row_of = {int(w): i for i, w in enumerate(ids)}
    own = np.array([row_of[w] for w in query_ids])
    is_top = scores == scores.max(axis=1, keepdims=True)
    n_top = is_top.sum(axis=1)
    return pd.DataFrame(
        {
            "window_id": query_ids,
            "right_song": (is_top & (songs[None, :] == songs[own][:, None])).sum(axis=1) / n_top,
            "exact": is_top[np.arange(len(own)), own] / n_top,
        }
    )


def run_cpu(out_dir: Path, test: pd.DataFrame, copies: pd.DataFrame, log: Callable[[str], None] = print) -> None:
    """Score methods 1-8, one file per condition. Finished conditions are skipped."""
    candidates = originals(test)
    for condition in hc.CONDITIONS:
        path = Path(out_dir) / "cpu" / f"{stem(condition)}.csv"
        if path.exists():
            log(f"{stem(condition)}: done earlier")
            continue
        query_ids, queries = built(copies, condition)
        frames = [per_query(s, query_ids, test).assign(method=m) for m, s in cpu_matrices(queries, candidates).items()]
        write_csv(path, pd.concat(frames, ignore_index=True))
        log(f"{stem(condition)}: {len(query_ids)} queries scored")


# ----------------------------------------------------------------------
# The CNN
# ----------------------------------------------------------------------


def load_cnn(config: dict[str, Any], checkpoint: Path, device: Any) -> Any:
    import torch

    from src.model import MPDSiameseCNN

    model = MPDSiameseCNN(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    return model.to(device).eval()


def cnn_features(model: Any, windows: list[hc.Window], config: dict[str, Any], profile: Any, device: Any) -> Any:
    from src.eval_ranking import extract_branch_features

    return extract_branch_features(model, windows, config, profile, device, eval_precision="fp32")


def cnn_scores(model: Any, f_copies: Any, f_originals: Any, profile: Any, device: Any) -> np.ndarray:
    from src.eval_ranking import compute_head_similarity_matrix

    return compute_head_similarity_matrix(model, f_copies, f_originals, profile, device, eval_precision="fp32")


def cnn_path(out_dir: Path, condition: str) -> Path:
    return Path(out_dir) / "cnn" / f"{stem(condition)}.npz"


def save_cnn(path: Path, scores: np.ndarray, query_ids: list[int], test: pd.DataFrame) -> None:
    def write(tmp: Path) -> None:
        with open(tmp, "wb") as f:
            np.savez(f, scores=scores, query_ids=np.array(query_ids), candidate_ids=test["window_id"].to_numpy())

    _write_new(path, write)


def load_cnn_scores(path: Path, test: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    with np.load(path) as z:
        if z["candidate_ids"].tolist() != test["window_id"].tolist():
            raise ValueError(f"{path.name}: saved for other candidates")
        return z["scores"], z["query_ids"].tolist()


def check_control(
    scores: np.ndarray, query_ids: list[int], test: pd.DataFrame, saved_test: pd.DataFrame, saved: np.ndarray
) -> dict[str, Any]:
    """New control scores against the saved Phase 1 scores for the same queries and candidates.

    `saved_test` and `saved` come from `study_mistakes.load_clean_test`."""
    row_of = {int(w): i for i, w in enumerate(saved_test["window_id"])}
    if set(row_of) != set(test["window_id"].tolist()):
        raise ValueError("The saved scores are for a different set of test windows")
    old = saved[np.ix_([row_of[w] for w in query_ids], [row_of[w] for w in test["window_id"]])]
    diff = np.abs(scores.astype(np.float64) - old.astype(np.float64))
    new_q, old_q = per_query(scores, query_ids, test), per_query(old, query_ids, test)
    changed = new_q[(new_q["right_song"] != old_q["right_song"]) | (new_q["exact"] != old_q["exact"])]
    accuracy = {
        s: {"new": 100 * float(new_q[s].mean()), "phase1": 100 * float(old_q[s].mean())} for s in SCORES
    }
    scores_ok = bool(diff.max() <= SCORE_TOLERANCE)
    accuracy_ok = all(abs(a["new"] - a["phase1"]) <= ACCURACY_TOLERANCE for a in accuracy.values())
    return {
        "queries": len(query_ids),
        "pairs": int(diff.size),
        "difference": {
            "max": float(diff.max()),
            "mean": float(diff.mean()),
            "p99": float(np.percentile(diff, 99)),
            "p99.9": float(np.percentile(diff, 99.9)),
        },
        "pairs_over": {str(t): int((diff > t).sum()) for t in (1e-4, 1e-3, 1e-2, 1e-1)},
        "queries_with_a_pair_over_limit": int((diff > SCORE_TOLERANCE).any(axis=1).sum()),
        "accuracy": accuracy,
        "changed_queries": changed["window_id"].tolist(),
        "scores_ok": scores_ok,
        "accuracy_ok": accuracy_ok,
        "passed": scores_ok and accuracy_ok,
    }


def control_report(c: dict[str, Any]) -> str:
    d = c["difference"]
    out = [
        f"{'PASS' if c['scores_ok'] else 'STOP'}  every control score within {SCORE_TOLERANCE} of Phase 1: "
        f"{c['queries']} queries, {c['pairs']:,} pairs",
        f"      differences: max {d['max']:.6f}, mean {d['mean']:.6f}, "
        f"99th percentile {d['p99']:.6f}, 99.9th {d['p99.9']:.6f}",
        "      pairs over: " + ", ".join(f"{t}: {n:,}" for t, n in c["pairs_over"].items()),
        f"      queries with a pair over the limit: {c['queries_with_a_pair_over_limit']}",
    ]
    for s, a in c["accuracy"].items():
        ok = abs(a["new"] - a["phase1"]) <= ACCURACY_TOLERANCE
        out.append(f"{'PASS' if ok else 'STOP'}  {SCORE_NAMES[s]}: {a['new']:.2f}% (Phase 1 scores {a['phase1']:.2f}%)")
    out.append(f"Queries whose result changed: {c['changed_queries'] or 'none'}")
    if c["accuracy_ok"] and not c["scores_ok"]:
        out.append("Accuracies agree but the score limit failed. Stop and send this output. The limit is not changed.")
    return "\n".join(out)


def expected_minutes(
    copies: pd.DataFrame, n_candidates: int, seconds_per_picture: float, seconds_per_pair: float
) -> dict[str, float]:
    n_copies = int((copies["skipped"] == "").sum())
    pictures, pairs = n_copies + n_candidates, n_copies * n_candidates
    return {
        "pictures": pictures,
        "pairs": pairs,
        "minutes": (pictures * seconds_per_picture + pairs * seconds_per_pair) / 60,
    }


# ----------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------


def load_results(out_dir: Path, test: pd.DataFrame, methods: tuple[str, ...] = METHODS) -> pd.DataFrame:
    """Per-query scores of the finished files: condition, window_id, method, right_song, exact."""
    frames = []
    for condition in hc.CONDITIONS:
        cpu = pd.read_csv(Path(out_dir) / "cpu" / f"{stem(condition)}.csv")
        frames.append(cpu.assign(condition=condition))
        if "cnn" in methods:
            scores, query_ids = load_cnn_scores(cnn_path(out_dir, condition), test)
            if sorted(query_ids) != sorted(set(cpu["window_id"])):
                raise ValueError(f"{condition}: the CNN and CPU files have different queries")
            frames.append(per_query(scores, query_ids, test).assign(method="cnn", condition=condition))
    return pd.concat(frames, ignore_index=True)


def same_picture(copies: pd.DataFrame, test: pd.DataFrame, config: dict[str, Any]) -> set[tuple[str, int]]:
    """(condition, query) of every copy that draws the same picture as its original."""
    original = {int(w): hc.as_window(e) for w, e in zip(test["window_id"], test["orig_elements"])}
    pictures: dict[int, np.ndarray] = {}
    out = set()
    for row in copies[copies["skipped"] == ""].itertuples(index=False):
        wid = int(row.window_id)
        if wid not in pictures:
            pictures[wid] = render_from_config(original[wid], config)
        if np.array_equal(render_from_config(hc.as_window(row.elements), config), pictures[wid]):
            out.add((row.condition, wid))
    return out


def check_same_picture(results_dir: Path, same: set[tuple[str, int]]) -> dict[str, Any]:
    """The identical pictures must be the ones step 2 counted."""
    step2 = read_json(Path(results_dir) / "phase2" / "step2" / "summary.json")["conditions"]
    want = {c["condition"]: c["same_picture"] for c in step2 if c["same_picture"]}
    got = dict(Counter(c for c, _ in same))
    return {"expected": want, "got": got, "passed": got == want}


def query_set(results: pd.DataFrame, name: str, same: set[tuple[str, int]]) -> pd.DataFrame:
    if name == "all":
        return results
    if name == "all_16":
        n = results.groupby("window_id")["condition"].nunique()
        return results[results["window_id"].isin(n[n == len(hc.CONDITIONS)].index)]
    if name == "new_picture":
        drop = [(c, w) in same for c, w in zip(results["condition"], results["window_id"])]
        return results[~np.array(drop)]
    raise ValueError(f"Unknown query set {name!r}")


def song_bootstrap(values: np.ndarray, songs: list[str], n_resamples: int = N_RESAMPLES) -> np.ndarray:
    """Resampled means of the columns of `values`, the same songs for every column.

    Draws the same resamples as `cluster_bootstrap_ci` in Phase 1."""
    unique = sorted(set(songs))
    index = {s: i for i, s in enumerate(unique)}
    s = np.array([index[x] for x in songs])
    counts = np.bincount(s, minlength=len(unique)).astype(np.float64)
    sums = np.zeros((len(unique), values.shape[1]))
    np.add.at(sums, s, values)
    rng = np.random.default_rng(SEED)
    weights = np.stack(
        [
            np.bincount(rng.integers(0, len(unique), size=len(unique)), minlength=len(unique))
            for _ in range(n_resamples)
        ]
    ).astype(np.float64)
    return (weights @ sums) / (weights @ counts)[:, None]


def _wide(part: pd.DataFrame, score: str) -> pd.DataFrame:
    wide = part.pivot(index="window_id", columns="method", values=score)
    if wide.isna().any().any():
        raise ValueError("A method is missing some queries")
    return wide[[m for m in METHODS if m in wide.columns]]


def compare(part: pd.DataFrame, score: str, songs_of: dict[int, str], n_resamples: int) -> list[dict[str, Any]]:
    """Every method on the same queries: accuracy, gap to the best, and gap to the CNN."""
    wide = _wide(part, score)
    methods = list(wide.columns)
    values = wide.to_numpy(dtype=np.float64)
    boot = song_bootstrap(values, [songs_of[int(w)] for w in wide.index], n_resamples)
    means = values.mean(axis=0)
    best = int(np.argmax(means))
    out = []
    for i, m in enumerate(methods):
        lo, hi = np.percentile(boot[:, i], [2.5, 97.5])
        best_lo, best_hi = np.percentile(boot[:, i] - boot[:, best], [2.5, 97.5])
        row = {
            "method": m, "queries": len(wide),
            "accuracy": 100 * means[i], "low": 100 * lo, "high": 100 * hi,
            "best_mark": bool(i == best or best_lo <= 0 <= best_hi),
        }  # fmt: skip
        if "cnn" in methods:
            c = methods.index("cnn")
            g_lo, g_hi = np.percentile(boot[:, i] - boot[:, c], [2.5, 97.5])
            row |= {"gap_cnn": 100 * (means[i] - means[c]), "gap_low": 100 * g_lo, "gap_high": 100 * g_hi}
        out.append(row)
    return out


def summarize(
    results: pd.DataFrame, test: pd.DataFrame, same: set[tuple[str, int]], n_resamples: int = N_RESAMPLES,
    sets: tuple[str, ...] = tuple(SETS),
) -> pd.DataFrame:  # fmt: skip
    """One row per query set, score, condition and method."""
    songs_of = dict(zip(test["window_id"].astype(int), test["song_id"].astype(str)))
    rows = []
    for name in sets:
        subset = query_set(results, name, same)
        for condition in hc.CONDITIONS:
            part = subset[subset["condition"] == condition]
            if not len(part):
                continue
            for score in SCORES:
                head = {"set": name, "score": score, "number": hc.NUMBER[condition], "condition": condition}
                rows += [head | r for r in compare(part, score, songs_of, n_resamples)]
    return pd.DataFrame(rows)


def rhythm_groups(copies: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per rhythm copy: were the chosen notes made shorter, longer, or some of each."""
    groups, notes = [], []
    part = copies[copies["condition"].isin(RHYTHM) & (copies["skipped"] == "")]
    for row in part.itertuples(index=False):
        multipliers = [float(m) for _, m in json.loads(row.changes)["notes"]]
        shorter, longer = sum(m < 1 for m in multipliers), sum(m > 1 for m in multipliers)
        group = "both" if shorter and longer else "shorter only" if shorter else "longer only"
        groups.append({"condition": row.condition, "window_id": int(row.window_id), "group": group})
        notes.append({"condition": row.condition, "shorter": shorter, "longer": longer})
    counts = pd.DataFrame(notes).groupby("condition", sort=False)[["shorter", "longer"]].sum().reset_index()
    return pd.DataFrame(groups), counts


def rhythm_split(
    results: pd.DataFrame, test: pd.DataFrame, copies: pd.DataFrame, n_resamples: int = N_RESAMPLES
) -> pd.DataFrame:
    songs_of = dict(zip(test["window_id"].astype(int), test["song_id"].astype(str)))
    groups, _ = rhythm_groups(copies)
    merged = results.merge(groups, on=["condition", "window_id"])
    rows = []
    for condition in RHYTHM:
        for group in GROUPS:
            part = merged[(merged["condition"] == condition) & (merged["group"] == group)]
            if not len(part):
                continue
            for score in SCORES:
                head = {"condition": condition, "group": group, "score": score}
                rows += [head | r for r in compare(part, score, songs_of, n_resamples)]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------


def _markdown(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)] + [
        "| " + " | ".join(r) + " |" for r in rows
    ]


def _table(part: pd.DataFrame, keys: list[str], cell: Callable[[Any], str]) -> list[str]:
    """Rows are `keys` (and the query count), columns are methods."""
    methods = [m for m in METHODS if m in set(part["method"])]
    rows = []
    for key, group in part.groupby(keys, sort=False):
        by_method = {r.method: r for r in group.itertuples(index=False)}
        rows.append([*map(str, key), str(by_method[methods[0]].queries), *(cell(by_method[m]) for m in methods)])
    return _markdown([*keys, "queries", *(LABELS[m] for m in methods)], rows)


def _accuracy_cell(r: Any) -> str:
    text = f"{r.accuracy:.2f} ({r.low:.2f} to {r.high:.2f})"
    return f"**{text}**" if r.best_mark else text


def _gap_cell(r: Any) -> str:
    return "0" if r.method == "cnn" else f"{r.gap_cnn:+.2f} ({r.gap_low:+.2f} to {r.gap_high:+.2f})"


def report(summary: pd.DataFrame, split: pd.DataFrame, notes: pd.DataFrame) -> str:
    has_cnn = "cnn" in set(summary["method"])
    out = [
        "# Phase 2, step 3: every method on the 16 conditions", "",
        "Expected top-1 in percent with 95% intervals by song, ties averaged. Right song is the main score. "
        "**Bold:** the best method for that condition, and any method whose gap to it has a 95% interval "
        "that includes zero." + (" Gaps are method minus CNN, in points." if has_cnn else " CNN not included yet."),
    ]  # fmt: skip
    for name in [s for s in SETS if s in set(summary["set"])]:
        out += ["", f"## {SETS[name]}"]
        for score in SCORES:
            part = summary[(summary["set"] == name) & (summary["score"] == score)]
            out += ["", f"### {SCORE_NAMES[score]}", ""] + _table(part, ["number", "condition"], _accuracy_cell)
            if has_cnn:
                out += ["", f"### {SCORE_NAMES[score]}: gap to the CNN", ""]
                out += _table(part, ["number", "condition"], _gap_cell)
    out += ["", "## Rhythm changes: shorter and longer notes", "", "Notes chosen to change:", ""]
    out += _markdown(
        ["condition", "made shorter", "made longer"],
        [[r.condition, str(r.shorter), str(r.longer)] for r in notes.itertuples(index=False)],
    )
    for score in SCORES:
        part = split[split["score"] == score]
        out += ["", f"### {SCORE_NAMES[score]} by group", ""] + _table(part, ["condition", "group"], _accuracy_cell)
        if has_cnn:
            out += ["", f"### {SCORE_NAMES[score]} by group: gap to the CNN", ""]
            out += _table(part, ["condition", "group"], _gap_cell)
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------

# Colour is the kind of matching; line style and marker are what is compared.
_BLUE, _GREEN, _YELLOW, _RED = "#257de0", "#008a17", "#f2a600", "#ec4647"
STYLES = {
    "ed_raw": (_BLUE, "-", "o"), "ed_steps": (_BLUE, "--", "s"), "ed_pitch": (_BLUE, ":", "^"),
    "combined": (_BLUE, "-.", "D"), "ngram_raw": (_GREEN, "-", "o"), "ngram_steps": (_GREEN, "--", "s"),
    "section_notes": (_YELLOW, "-", "o"), "section_steps": (_YELLOW, "--", "s"), "cnn": (_RED, "-", "X"),
}  # fmt: skip
FAMILIES = {
    "key": ("Key change", "semitones", {"key_2": 2, "key_5": 5}),
    "pitch": ("Pitch change", "% of notes", {"pitch_10": 10, "pitch_25": 25, "pitch_50": 50}),
    "rhythm": ("Rhythm change", "% of notes", {"rhythm_10": 10, "rhythm_25": 25, "rhythm_50": 50}),
    "shift": ("Time shift", "beats later", {"shift_0.5": 0.5, "shift_2": 2}),
    "partial": ("Partial copy (hollow: 4 bars moved)", "bars copied", {"partial_2": 2, "partial_4": 4, "partial_6": 6}),
}
CHARTS = (*FAMILIES, "control_combined")


def plot_chart(summary: pd.DataFrame, name: str, path: Path) -> None:
    """One family of edits, both scores side by side, one line or marker per method."""
    import matplotlib.pyplot as plt

    part = summary[summary["set"] == "all"]
    value = part.set_index(["score", "condition", "method"])["accuracy"]
    methods = [m for m in METHODS if m in set(part["method"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, score in zip(axes, SCORES):
        for k, m in enumerate(methods):
            colour, line, marker = STYLES[m]
            look = {"color": colour, "marker": marker, "markersize": 7, "label": LABELS[m]}
            if name == "control_combined":
                y = [value[score, c, m] for c in ("control", "combined")]
                ax.plot([0 + 0.07 * (k - 4), 1 + 0.07 * (k - 4)], y, linestyle="none", **look)
                continue
            levels = FAMILIES[name][2]
            ax.plot(list(levels.values()), [value[score, c, m] for c in levels], linestyle=line, linewidth=2, **look)
            if name == "partial":
                ax.plot([4], [value[score, "partial_4_moved", m]], linestyle="none", color=colour, marker=marker,
                        markersize=9, markerfacecolor="none", markeredgewidth=2)  # fmt: skip
        if name == "control_combined":
            ax.set_xticks([0, 1], ["control", "combined"])
            ax.set_xlim(-0.5, 1.5)
        else:
            ax.set_xticks(list(FAMILIES[name][2].values()))
            ax.set_xlabel(FAMILIES[name][1])
        ax.set_title(SCORE_NAMES[score])
        ax.set_ylim(-3, 103)
        ax.grid(axis="y", color="#e5e4e0", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Expected top-1 (%)")
    fig.suptitle("Control and combined edit" if name == "control_combined" else FAMILIES[name][0])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, handlelength=3)
    fig.tight_layout(rect=(0, 0.16, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fig.savefig(tmp, format="png", dpi=150, facecolor="white")
    plt.close(fig)
    tmp.replace(path)
