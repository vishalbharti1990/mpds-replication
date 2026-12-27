"""Phase 2, step 4: how the size of the candidate pool changes the scores (CPU only).

The definitions are fixed in `docs/decision_log.md` and `docs/roadmap/phase2_step4_plan.md`.
Each pool holds the true original. Smaller pools are inside larger ones, every method gets the
same pools, and ties are averaged exactly. CNN scores are the saved ones; nothing is rescored
on a GPU. Everything is written to `results/phase2/step4/`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src import harder_copies as hc
from src import score_methods as sc
from src import study_mistakes as sm
from src.dedup import _write_new

# Fixed before running.
SEED = 42
DRAWS = 20
SIZES = (10, 100, 1000)  # "all" is added as the last pool
FORMULA_LIMIT = 0.5  # points
BASELINE = {"exact": {"ed_raw": 98.12, "cnn": 85.88}, "right_song": {"ed_raw": 99.58, "cnn": 96.69}}
CHART_CONDITIONS = {"control": "Control", "key_5": "Key change, 5 semitones", "partial_2": "Partial copy, 2 bars"}


def pool_names(sizes: tuple[int, ...] = SIZES) -> list[str]:
    return [f"{k:,}" for k in sizes] + ["all"]


# ----------------------------------------------------------------------
# Pools
# ----------------------------------------------------------------------


def make_pools(window_ids: list[int], sizes: tuple[int, ...] = SIZES, draws: int = DRAWS) -> np.ndarray:
    """(draws, candidates, largest size - 1) candidate positions, for every possible query.

    Row q of draw d is a random order of all candidates except q. A pool of size k is q plus
    the first k - 1 of them. It depends only on the seed, the draw and the query's window."""
    n, width = len(window_ids), max(sizes) - 1
    if width >= n:
        raise ValueError("The largest pool is not smaller than the candidate set")
    out = np.empty((draws, n, width), dtype=np.int32)
    for d in range(draws):
        for q, wid in enumerate(window_ids):
            order = np.random.default_rng([SEED, d, int(wid)]).permutation(n - 1)[:width]
            out[d, q] = order + (order >= q)
    return out


def check_pools(pools: np.ndarray, window_ids: list[int], sizes: tuple[int, ...] = SIZES) -> dict[str, bool]:
    n = len(window_ids)
    own = np.arange(n)[None, :, None]
    ordered = np.sort(pools, axis=2)
    again = make_pools(window_ids, sizes, 1)
    return {
        "no pool holds the true original twice": bool((pools != own).all()),
        "no repeats, so smaller pools are nested inside larger ones": bool((np.diff(ordered, axis=2) > 0).all()),
        "every candidate position is valid": bool(pools.min() >= 0 and pools.max() < n),
        "the same seed gives the same pools for every method": bool(np.array_equal(again[0], pools[0])),
        "the draws differ": bool(len(pools) < 2 or not np.array_equal(pools[0], pools[1])),
    }


def exact_formula(scores: np.ndarray, own: np.ndarray, sizes: tuple[int, ...] = SIZES) -> np.ndarray:
    """(pools, queries): expected exact-window top-1 over all possible pools.

    With L other candidates below the true original and T tied with it, a pool of size k gives
    [C(L+T+1, k) - C(L, k)] / [(T+1) C(N-1, k-1)]."""
    n_q, n = scores.shape
    true = scores[np.arange(n_q), own][:, None]
    tied = (scores == true).sum(axis=1) - 1
    lower = (scores < true).sum(axis=1)
    logs = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])  # log(m!)

    def ratio(a: np.ndarray, k: int) -> np.ndarray:  # C(a, k) / C(N-1, k-1)
        ok = a >= k
        safe = np.where(ok, a, k)
        value = logs[safe] - logs[k] - logs[safe - k] - (logs[n - 1] - logs[k - 1] - logs[n - k])
        return np.where(ok, np.exp(value), 0.0)

    return np.stack([(ratio(lower + tied + 1, k) - ratio(lower, k)) / (tied + 1) for k in (*sizes, n)])


def score_pools(
    scores: np.ndarray, query_ids: list[int], test: pd.DataFrame, pools: np.ndarray, sizes: tuple[int, ...] = SIZES
) -> tuple[np.ndarray, np.ndarray]:
    """Values (pools, draws, queries, scores in `sc.SCORES` order) and the formula (pools, queries)."""
    ids = test["window_id"].to_numpy()
    songs = pd.factorize(test["song_id"].astype(str))[0]
    row_of = {int(w): i for i, w in enumerate(ids)}
    own = np.array([row_of[w] for w in query_ids])
    n_q, draws = len(own), len(pools)
    rows = np.arange(n_q)
    out = np.empty((len(sizes) + 1, draws, n_q, len(sc.SCORES)))

    def top1(values: np.ndarray, same: np.ndarray) -> np.ndarray:
        """Column 0 is the true original."""
        is_top = values == values.max(axis=1, keepdims=True)
        n_top = is_top.sum(axis=1)
        return np.stack([(is_top & same).sum(axis=1) / n_top, is_top[:, 0] / n_top], axis=1)

    for d in range(draws):
        members = np.concatenate([own[:, None], pools[d][own]], axis=1)
        values = scores[rows[:, None], members]
        same = songs[members] == songs[own][:, None]
        for p, k in enumerate(sizes):
            out[p, d] = top1(values[:, :k], same[:, :k])
    full = np.argsort(np.arange(len(ids))[None, :] != own[:, None], axis=1, kind="stable")  # true original first
    out[len(sizes)] = top1(scores[rows[:, None], full], songs[full] == songs[own][:, None])
    return out, exact_formula(scores, own, sizes)


# ----------------------------------------------------------------------
# Running
# ----------------------------------------------------------------------


def save(path: Path, methods: list[str], query_ids: list[int], values: np.ndarray, formula: np.ndarray) -> None:
    """values: (methods, pools, draws, queries, scores). formula: (methods, pools, queries)."""

    def write(tmp: Path) -> None:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, methods=np.array(methods), query_ids=np.array(query_ids), values=values, formula=formula)

    _write_new(path, write)


def load(path: Path) -> dict[str, Any]:
    with np.load(path) as z:
        return {k: z[k] for k in ("methods", "query_ids", "values", "formula")}


def part_a_path(out_dir: Path) -> Path:
    return Path(out_dir) / "part_a.npz"


def part_b_path(out_dir: Path, condition: str) -> Path:
    return Path(out_dir) / "part_b" / f"{sc.stem(condition)}.npz"


def light_edit_scores(results_dir: Path, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Edit distance (version A) and the saved CNN scores for the light edits, in `test` order."""
    saved_test, cnn = sm.load_clean_test(results_dir)
    row_of = {int(w): i for i, w in enumerate(saved_test["window_id"])}
    if set(row_of) != set(test["window_id"].tolist()):
        raise ValueError("The saved scores are for a different set of test windows")
    order = [row_of[w] for w in test["window_id"]]
    copies = [hc.as_window(e) for e in test["plag_elements"]]
    ed = sc.edit_similarity(sc.tokens(copies, "raw"), sc.tokens(sc.originals(test), "raw"))
    return {"ed_raw": ed, "cnn": cnn[np.ix_(order, order)].astype(np.float64)}


def score_all(
    matrices: dict[str, np.ndarray], query_ids: list[int], test: pd.DataFrame, pools: np.ndarray,
    sizes: tuple[int, ...] = SIZES,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    scored = [score_pools(m, query_ids, test, pools, sizes) for m in matrices.values()]
    return np.stack([v for v, _ in scored]), np.stack([f for _, f in scored])


def check_part_a(methods: list[str], values: np.ndarray) -> dict[str, dict[str, Any]]:
    """The full pool must give the version 2 baseline."""
    out = {}
    for s, score in enumerate(sc.SCORES):
        for m, method in enumerate(methods):
            got = round(100 * float(values[m, -1, 0, :, s].mean()), 2)
            want = BASELINE[score][method]
            out[f"{sc.SCORE_NAMES[score]}, {sc.LABELS[method]}"] = {"got": got, "expected": want, "passed": got == want}
    return out


def run_part_a(out_dir: Path, results_dir: Path, test: pd.DataFrame, pools: np.ndarray,
               log: Callable[[str], None] = print) -> None:  # fmt: skip
    path = part_a_path(out_dir)
    if path.exists():
        log("Part A: done earlier")
    else:
        matrices = light_edit_scores(results_dir, test)
        query_ids = test["window_id"].astype(int).tolist()
        values, formula = score_all(matrices, query_ids, test, pools)
        checks = check_part_a(list(matrices), values)
        for name, c in checks.items():
            log(f"{'PASS' if c['passed'] else 'STOP'}  full pool, {name}: {c['got']:.2f}% (expected {c['expected']:.2f}%)")
        if not all(c["passed"] for c in checks.values()):
            raise RuntimeError("STOP: the version 2 baseline was not reproduced. Nothing was saved.")
        save(path, list(matrices), query_ids, values, formula)


def check_step3(step3: Path, condition: str, methods: list[str], query_ids: list[int], values: np.ndarray) -> list[str]:
    """Differences between the full pool and step 3: every query for the CPU methods."""
    problems = []
    old = pd.read_csv(Path(step3) / "cpu" / f"{sc.stem(condition)}.csv")
    totals = pd.read_csv(Path(step3) / "results.csv")
    totals = totals[(totals["set"] == "all") & (totals["condition"] == condition)]
    for m, method in enumerate(methods):
        for s, score in enumerate(sc.SCORES):
            new = values[m, -1, 0, :, s]
            if method != "cnn":
                saved = old[old["method"] == method].set_index("window_id")[score].reindex(query_ids).to_numpy()
                wrong = int((~np.isclose(new, saved, rtol=0, atol=1e-9)).sum())
                if wrong:
                    problems.append(f"{method}, {score}: {wrong} queries differ")
            saved_total = totals[(totals["method"] == method) & (totals["score"] == score)]["accuracy"]
            if len(saved_total) != 1 or abs(100 * new.mean() - float(saved_total.iloc[0])) > 1e-6:
                problems.append(f"{method}, {score}: accuracy differs from step 3")
    return problems


def run_part_b(out_dir: Path, step3: Path, test: pd.DataFrame, copies: pd.DataFrame, pools: np.ndarray,
               log: Callable[[str], None] = print, sizes: tuple[int, ...] = SIZES) -> None:  # fmt: skip
    """One file per condition, written only after it matches step 3. Finished ones are skipped."""
    candidates = sc.originals(test)
    for condition in hc.CONDITIONS:
        path = part_b_path(out_dir, condition)
        if path.exists():
            log(f"{sc.stem(condition)}: done earlier")
            continue
        query_ids, queries = sc.built(copies, condition)
        matrices = sc.cpu_matrices(queries, candidates)
        cnn, cnn_ids = sc.load_cnn_scores(sc.cnn_path(step3, condition), test)
        if cnn_ids != query_ids:
            raise ValueError(f"{condition}: the saved CNN scores are for other queries")
        matrices["cnn"] = cnn.astype(np.float64)
        values, formula = score_all(matrices, query_ids, test, pools, sizes)
        problems = check_step3(step3, condition, list(matrices), query_ids, values)
        if problems:
            raise RuntimeError(f"STOP: {condition} does not match step 3: {problems}")
        save(path, list(matrices), query_ids, values, formula)
        log(f"{sc.stem(condition)}: {len(query_ids)} queries, matches step 3")


# ----------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------


def _group(
    data: dict[str, Any], songs_of: dict[int, str], sizes: tuple[int, ...], n_resamples: int, head: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rows per (score, pool, method), and what is needed to find changes of winner."""
    methods = [str(m) for m in data["methods"]]
    songs = [songs_of[int(w)] for w in data["query_ids"]]
    cnn = methods.index("cnn")
    rows, ranks = [], []
    for s, score in enumerate(sc.SCORES):
        rank = {**head, "score": score, "methods": methods, "means": [], "beats": [], "best": []}
        for p, pool in enumerate(pool_names(sizes)):
            per_draw = data["values"][:, p, :, :, s]  # methods, draws, queries
            values = per_draw.mean(axis=1).T  # queries, methods
            draws = 100 * per_draw.mean(axis=2)  # methods, draws
            boot = sc.song_bootstrap(values, songs, n_resamples)
            means = values.mean(axis=0)
            top = int(np.argmax(means))
            low = np.percentile(boot[:, :, None] - boot[:, None, :], 2.5, axis=0)  # a minus b
            high = np.percentile(boot[:, :, None] - boot[:, None, :], 97.5, axis=0)
            best = [bool(i == top or low[i, top] <= 0 <= high[i, top]) for i in range(len(methods))]
            rank["means"].append(means)
            rank["beats"].append((low > 1e-12) & (means[:, None] > means[None, :]))
            rank["best"].append(best)
            for i, m in enumerate(methods):
                lo, hi = np.percentile(boot[:, i], [2.5, 97.5])
                row = {
                    **head, "score": score, "pool": pool, "method": m, "queries": len(songs),
                    "accuracy": 100 * means[i], "low": 100 * lo, "high": 100 * hi, "best_mark": best[i],
                    "gap_cnn": 100 * (means[i] - means[cnn]), "gap_low": 100 * low[i, cnn], "gap_high": 100 * high[i, cnn],
                    "draw_sd": float(draws[i].std(ddof=1)) if p < len(sizes) else 0.0,
                    "draw_min": float(draws[i].min()), "draw_max": float(draws[i].max()),
                }  # fmt: skip
                if score == "exact":
                    row["formula"] = 100 * float(data["formula"][i, p].mean())
                    row["from_formula"] = row["accuracy"] - row["formula"]
                rows.append(row)
        ranks.append(rank)
    return rows, ranks


def summarize(
    out_dir: Path, test: pd.DataFrame, sizes: tuple[int, ...] = SIZES, n_resamples: int = sc.N_RESAMPLES,
    conditions: tuple[str, ...] = hc.CONDITIONS,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    songs_of = dict(zip(test["window_id"].astype(int), test["song_id"].astype(str)))
    groups = [({"part": "A", "number": 0, "condition": "light edits"}, part_a_path(out_dir))]
    groups += [({"part": "B", "number": hc.NUMBER[c], "condition": c}, part_b_path(out_dir, c)) for c in conditions]
    rows, ranks = [], []
    for head, path in groups:
        r, k = _group(load(path), songs_of, sizes, n_resamples, head)
        rows += r
        ranks += k
    return pd.DataFrame(rows), ranks


def winner_changes(ranks: list[dict[str, Any]], sizes: tuple[int, ...] = SIZES) -> dict[str, list[dict[str, Any]]]:
    pools = pool_names(sizes)
    out: dict[str, list[dict[str, Any]]] = {"clear": [], "weak": [], "cnn_clear": [], "cnn_weak": []}
    for g in ranks:
        names, beats, best, means = g["methods"], g["beats"], g["best"], g["means"]
        head = {"part": g["part"], "condition": g["condition"], "score": g["score"]}
        clear = False
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                a_at = [pools[p] for p in range(len(pools)) if best[p][a] and beats[p][a, b]]
                b_at = [pools[p] for p in range(len(pools)) if best[p][b] and beats[p][b, a]]
                if a_at and b_at:
                    clear = True
                    out["clear"].append({**head, "a": names[a], "a_at": a_at, "b": names[b], "b_at": b_at})
        tops = [{names[i] for i in np.flatnonzero(m >= m.max() - 1e-12)} for m in means]
        if not clear and not set.intersection(*tops):
            out["weak"].append({**head, "tops": {p: sorted(t, key=names.index) for p, t in zip(pools, tops)}})

        c = names.index("cnn")
        for a, name in enumerate(names):
            if a == c:
                continue
            a_at = [pools[p] for p in range(len(pools)) if beats[p][a, c]]
            c_at = [pools[p] for p in range(len(pools)) if beats[p][c, a]]
            gaps = [m[a] - m[c] for m in means]
            row = {**head, "method": name}
            if a_at and c_at:
                out["cnn_clear"].append({**row, "method_at": a_at, "cnn_at": c_at})
            elif max(gaps) > 1e-12 and min(gaps) < -1e-12:
                out["cnn_weak"].append({
                    **row,
                    "method_at": [pools[p] for p, x in enumerate(gaps) if x > 1e-12],
                    "cnn_at": [pools[p] for p, x in enumerate(gaps) if x < -1e-12],
                })  # fmt: skip
    return out


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------


def _ci(value: float, low: float, high: float, sign: bool = False) -> str:
    fmt = "+.2f" if sign else ".2f"
    return f"{value:{fmt}} ({low:{fmt}} to {high:{fmt}})"


def main_table(table: pd.DataFrame) -> list[str]:
    """Right song on the light edits: the main result."""
    part = table[(table["part"] == "A") & (table["score"] == "right_song")]
    rows = []
    for pool, g in part.groupby("pool", sort=False):
        by = {r.method: r for r in g.itertuples(index=False)}
        e, c = by["ed_raw"], by["cnn"]
        rows.append([pool, _ci(e.accuracy, e.low, e.high), _ci(c.accuracy, c.low, c.high),
                     _ci(e.gap_cnn, e.gap_low, e.gap_high, True)])  # fmt: skip
    return sc._markdown(["Pool", "Edit distance (version A)", "CNN", "Gap, points"], rows)


def formula_lines(table: pd.DataFrame) -> list[str]:
    part = table[(table["score"] == "exact") & (table["pool"] != "all")]
    worst = part.loc[part["from_formula"].abs().idxmax()]
    over = part[part["from_formula"].abs() > FORMULA_LIMIT]
    out = [
        f"Largest difference between the 20-draw average and the exact formula (exact window): "
        f"{abs(worst.from_formula):.3f} points ({sc.LABELS[worst.method]}, {worst.condition}, pool {worst['pool']}).",
    ]  # fmt: skip
    if not len(over):
        return out + [f"No difference is over {FORMULA_LIMIT} points."]
    out += ["", f"**{len(over)} differences are over {FORMULA_LIMIT} points.** The number of draws was not changed.", ""]
    return out + sc._markdown(
        ["Part", "Condition", "Method", "Pool", "20 draws", "Formula", "Difference"],
        [[r.part, r.condition, sc.LABELS[r.method], r.pool, f"{r.accuracy:.2f}", f"{r.formula:.2f}",
          f"{r.from_formula:+.2f}"] for r in over.itertuples(index=False)],
    )  # fmt: skip


def change_lines(changes: dict[str, list[dict[str, Any]]]) -> list[str]:
    def label(c: dict[str, Any]) -> str:
        return f"Part {c['part']}, {c['condition']}, {sc.SCORE_NAMES[c['score']]}"

    def at(pools: list[str]) -> str:
        return "pool " + ", ".join(pools)

    out = ["### Clear changes of the winning method", ""]
    out += [
        f"- {label(c)}: {sc.LABELS[c['a']]} wins at {at(c['a_at'])}; {sc.LABELS[c['b']]} wins at {at(c['b_at'])}."
        for c in changes["clear"]
    ] or ["None."]
    out += ["", "### Weak changes (the top method changes, without clear evidence)", ""]
    out += [
        f"- {label(c)}: " + "; ".join(f"pool {p}: {', '.join(sc.LABELS[m] for m in t)}" for p, t in c["tops"].items())
        for c in changes["weak"]
    ] or ["None."]
    for key, title in (("cnn_clear", "Clear changes against the CNN"), ("cnn_weak", "Weak changes against the CNN")):
        out += ["", f"### {title}", ""]
        out += [
            f"- {label(c)}: {sc.LABELS[c['method']]} ahead at {at(c['method_at'])}; CNN ahead at {at(c['cnn_at'])}."
            for c in changes[key]
        ] or ["None."]
    out += ["", "With this many comparisons, a few clear changes could be chance."]
    return out


def _tables(part: pd.DataFrame, cell: Callable[[Any], str]) -> list[str]:
    """Rows are condition and pool, columns are methods."""
    methods = [m for m in sc.METHODS if m in set(part["method"])]
    rows = []
    for (number, condition, pool), g in part.groupby(["number", "condition", "pool"], sort=False):
        by = {r.method: r for r in g.itertuples(index=False)}
        name = condition if number == 0 else f"{number} {condition}"
        rows.append([name, pool, str(by[methods[0]].queries), *(cell(by[m]) for m in methods)])
    return sc._markdown(["Condition", "Pool", "Queries", *(sc.LABELS[m] for m in methods)], rows)


def report(table: pd.DataFrame, changes: dict[str, list[dict[str, Any]]]) -> str:
    def accuracy(r: Any) -> str:
        text = _ci(r.accuracy, r.low, r.high)
        return f"**{text}**" if r.best_mark else text

    def gap(r: Any) -> str:
        return "0" if r.method == "cnn" else _ci(r.gap_cnn, r.gap_low, r.gap_high, True)

    def spread(r: Any) -> str:
        return f"{r.draw_sd:.2f} ({r.draw_min:.2f} to {r.draw_max:.2f})"

    out = [
        "# Phase 2, step 4: pool size", "",
        "## Main result: right song on the light edits", "",
        "3,929 queries. Expected top-1 in percent, gap as edit distance minus CNN, with 95% intervals by song. "
        "Each pool holds the true original; 20 draws.", "",
        *main_table(table), "",
        "## Are 20 draws enough?", "",
        *formula_lines(table), "",
        "## Where the winner changes", "",
        *change_lines(changes),
    ]  # fmt: skip
    for name, title in (("A", "Part A: light edits"), ("B", "Part B: the 16 conditions")):
        out += ["", f"## {title}", "",
                "**Bold:** the best method at that pool size, and any method whose gap to it has a 95% interval "
                "that includes zero. In small pools, right song is nearly the same as exact window."]  # fmt: skip
        for score in sc.SCORES:
            part = table[(table["part"] == name) & (table["score"] == score)]
            out += ["", f"### {sc.SCORE_NAMES[score]}", ""] + _tables(part, accuracy)
            out += ["", f"### {sc.SCORE_NAMES[score]}: gap to the CNN", ""] + _tables(part, gap)
            out += ["", f"### {sc.SCORE_NAMES[score]}: spread between draws, standard deviation (lowest to highest)", ""]
            out += _tables(part[part["pool"] != "all"], spread)
    return "\n".join(out) + "\n"


def plot_chart(table: pd.DataFrame, n_all: int, path: Path, sizes: tuple[int, ...] = SIZES) -> None:
    """Accuracy against pool size: three conditions across, the two scores down."""
    import matplotlib.pyplot as plt

    part = table[table["part"] == "B"]
    value = part.set_index(["score", "condition", "pool", "method"])["accuracy"]
    methods = [m for m in sc.METHODS if m in set(part["method"])]
    x, pools = [*sizes, n_all], pool_names(sizes)
    fig, axes = plt.subplots(2, len(CHART_CONDITIONS), figsize=(13, 8), sharex=True, sharey=True, squeeze=False)
    for row, score in zip(axes, sc.SCORES):
        for ax, (condition, title) in zip(row, CHART_CONDITIONS.items()):
            for m in methods:
                colour, line, marker = sc.STYLES[m]
                ax.plot(x, [value[score, condition, p, m] for p in pools], color=colour, linestyle=line,
                        marker=marker, markersize=6, linewidth=2, label=sc.LABELS[m])  # fmt: skip
            ax.set_xscale("log")
            ax.set_xticks(x, [*pools[:-1], f"all\n{n_all:,}"])
            ax.minorticks_off()
            ax.set_ylim(-3, 103)
            ax.set_title(f"{title}: {sc.SCORE_NAMES[score].lower()}", fontsize=10)
            ax.grid(axis="y", color="#e5e4e0", linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
        row[0].set_ylabel("Expected top-1 (%)")
    for ax in axes[-1]:
        ax.set_xlabel("Pool size")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, handlelength=3)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fig.savefig(tmp, format="png", dpi=150, facecolor="white")
    plt.close(fig)
    tmp.replace(path)
