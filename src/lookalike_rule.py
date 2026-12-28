"""Phase 2, step 5: choose how lookalikes are found and which song pairs are too similar.

Training windows and the current CNN only, on the CPU. Test windows are read for one report
(`test_report`) and never affect the choice. The procedure is fixed in `docs/decision_log.md`:

1. Every pair of songs gets three numbers: its most similar window pair on raw notes, on
   pitches only and on pitch steps.
2. The user marks example pairs that are the same tune. That sets one cutoff.
3. A song pair at or above the cutoff on any of the three is left out completely.
4. The way of finding lookalikes whose pairs the current CNN most often takes for copies wins.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numba
import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from src import hard_pairs as hp
from src import score_methods as sc
from src.data.render import render_from_config
from src.dedup import _write_new

numba.config.THREADING_LAYER = "workqueue"

MEASURES = ("raw", "pitch", "steps")  # raw notes, pitches only, pitch steps
NAMES = {"raw": "raw notes", "pitch": "pitches only", "steps": "pitch steps"}
WAYS = ("raw", "pitch", "picture")
WAY_NAMES = {"raw": "current (raw notes)", "pitch": "pitches only", "picture": "picture overlap"}
LEVELS = tuple((lo / 100, (lo + 5) / 100) for lo in range(75, 40, -5))
CUTOFFS = (0.80,) + tuple(lo for lo, _ in LEVELS)
PER_LEVEL = 5
RANDOM_PAIRS = 200_000
CLOSE_PERCENTILE = 99.9  # "close" means closer than 999 of 1,000 random pairs
N_SAMPLE = 1000
EPS = 1e-6


# ----------------------------------------------------------------------
# Comparing windows
# ----------------------------------------------------------------------


@numba.njit(parallel=True, cache=False)
def _overlaps(a, cells_a, b, cells_b):
    """Shared note cells / note cells in either picture. One pitch per column, 255 for none."""
    out = np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    for i in numba.prange(a.shape[0]):
        for j in range(b.shape[0]):
            shared = 0
            for c in range(a.shape[1]):
                shared += (a[i, c] == b[j, c]) & (a[i, c] != 255)
            total = cells_a[i] + cells_b[j] - shared
            out[i, j] = shared / total if total else 0.0
    return out


class Notes:
    """The windows that can be lookalikes, sorted by song, ready to compare."""

    def __init__(self, windows: hp.Windows, vocabulary: dict[str, dict[Any, int]] | None = None) -> None:
        rows = np.flatnonzero((windows.notes >= hp.MIN_NOTES) & (windows.pitches >= hp.MIN_PITCHES))
        self.windows = windows
        self.rows = rows[np.lexsort((rows, windows.songs[rows]))]
        self.songs, self.starts, self.song = np.unique(windows.songs[self.rows], return_index=True, return_inverse=True)
        self.ends = np.append(self.starts[1:], len(self.rows))
        self.vocabulary = vocabulary if vocabulary is not None else {m: {} for m in MEASURES}
        kept = [windows.originals[r] for r in self.rows]
        self.text = {m: self._strings(sc.tokens(kept, m), self.vocabulary[m]) for m in MEASURES}
        self.columns = np.full((len(kept), int(windows.config["rendering"]["width"])), 255, dtype=np.uint8)
        for i, w in enumerate(kept):
            row, column = np.nonzero(render_from_config(w, windows.config))
            self.columns[i, column] = 127 - row
        self.cells = (self.columns != 255).sum(axis=1)

    def __len__(self) -> int:
        return len(self.rows)

    @staticmethod
    def _strings(sequences: list[list[Any]], ids: dict[Any, int]) -> list[str]:
        codes = [[33 + ids.setdefault(t, len(ids)) for t in s] for s in sequences]
        return ["".join(chr(c if c < 0xD800 else c + 0x800) for c in s) for s in codes]

    def compare(self, measure: str, picks: Any, other: "Notes") -> np.ndarray:
        """Similarity of some of these windows with every window of `other`."""
        picks = np.arange(len(self))[picks]
        if measure == "picture":
            return _overlaps(self.columns[picks], self.cells[picks], other.columns, other.cells)
        a = [self.text[measure][i] for i in picks]
        return np.asarray(
            process.cdist(a, other.text[measure], scorer=Levenshtein.normalized_similarity, dtype=np.float32, workers=-1)
        )

    def pair(self, measure: str, i: int, j: int, other: "Notes | None" = None) -> float:
        other = other or self
        return float(Levenshtein.normalized_similarity(self.text[measure][i], other.text[measure][j]))


def random_levels(notes: Notes, n: int = RANDOM_PAIRS) -> dict[str, float]:
    """For each way, the similarity that only 1 in 1,000 random pairs from different songs exceeds."""
    rng = np.random.default_rng(hp.SEED)
    i, j = rng.integers(0, len(notes), (2, n))
    keep = notes.song[i] != notes.song[j]
    i, j = i[keep], j[keep]
    out = {m: float(np.percentile([notes.pair(m, a, b) for a, b in zip(i, j)], CLOSE_PERCENTILE)) for m in ("raw", "pitch")}
    a, b = notes.columns[i], notes.columns[j]
    shared = ((a == b) & (a != 255)).sum(axis=1)
    out["picture"] = float(np.percentile(shared / (notes.cells[i] + notes.cells[j] - shared), CLOSE_PERCENTILE))
    return out


def compare_songs(
    a: Notes, b: Notes, close: dict[str, float] | None = None, chunk: int = 512, log: Callable[[str], None] = print
) -> dict[str, np.ndarray]:
    """For every song of `a` against every song of `b`, the most similar window pair per measure.

    With `close`, also how many windows of each song of `b` are close to each window of `a`."""
    best = {m: np.zeros((len(a.songs), len(b.songs)), dtype=np.float32) for m in MEASURES}
    counts = {w: np.zeros((len(a), len(b.songs)), dtype=np.uint16) for w in (WAYS if close else ())}
    for n, start in enumerate(range(0, len(a), chunk)):
        part = slice(start, min(start + chunk, len(a)))
        for m in MEASURES + (("picture",) if close else ()):
            sims = a.compare(m, part, b)
            if m in best:
                np.maximum.at(best[m], a.song[part], np.maximum.reduceat(sims, b.starts, axis=1))
            if m in counts:
                counts[m][part] = np.add.reduceat(sims > close[m], b.starts, axis=1, dtype=np.uint16)
        if n % 10 == 0:
            log(f"{part.stop:,} of {len(a):,} windows")
    return {f"best_{m}": x for m, x in best.items()} | {f"close_{w}": x for w, x in counts.items()}


def linked_table(a: Notes, b: Notes) -> np.ndarray:
    """Song pairs that are the same song or share a listed match."""
    column = {s: j for j, s in enumerate(b.songs)}
    out = np.zeros((len(a.songs), len(b.songs)), dtype=bool)
    for i, s in enumerate(a.songs):
        for t in a.windows._linked.get(s, frozenset((s,))):
            if t in column:
                out[i, column[t]] = True
    return out


def closest(songs: dict[str, np.ndarray]) -> np.ndarray:
    """The highest of the three measures for each song pair."""
    return np.maximum.reduce([songs[f"best_{m}"] for m in MEASURES])


def left_out(songs: dict[str, np.ndarray], linked: np.ndarray, cutoff: float) -> np.ndarray:
    """Song pairs that may not be lookalikes: linked, or at or above the cutoff on any measure."""
    return linked | (closest(songs) >= cutoff - EPS)


# ----------------------------------------------------------------------
# 1. Examples to mark
# ----------------------------------------------------------------------


def _best_pair(a: Notes, b: Notes, i: int, j: int, measure: str) -> dict[str, Any]:
    options = [(x, y) for x in range(a.starts[i], a.ends[i]) for y in range(b.starts[j], b.ends[j])]
    x, y = max(options, key=lambda p: a.pair(measure, *p, b))
    return {
        "window_a": int(a.windows.ids[a.rows[x]]), "window_b": int(b.windows.ids[b.rows[y]]),
        "song_a": str(a.songs[i]), "song_b": str(b.songs[j]), "highest_on": measure,
        **{m: a.pair(m, x, y, b) for m in MEASURES},
    }  # fmt: skip


def choose_examples(
    a: Notes, b: Notes, songs: dict[str, np.ndarray], linked: np.ndarray,
    levels: tuple[tuple[float, float], ...] = LEVELS, per_level: int = PER_LEVEL, letters: str = "ABCDEFG",
) -> pd.DataFrame:  # fmt: skip
    """Random song pairs per level, each shown by its most similar window pair.

    The level is the highest of the three measures, which is what the cutoff applies to. The measure
    that puts the pair there rotates, so each one is seen. A song appears once per level."""
    rng = np.random.default_rng(hp.SEED)
    top = np.where(linked, -1.0, closest(songs))
    if a is b:
        top = np.triu(top, 1) - np.tril(np.ones_like(top))
    measure_of = np.argmax([songs[f"best_{m}"] for m in MEASURES], axis=0)
    rows = []
    for letter, (low, high) in zip(letters, levels):
        inside = (top >= low - EPS) & (top < high - EPS)
        queues = {}
        for k in range(len(MEASURES)):
            found = np.argwhere(inside & (measure_of == k))
            queues[k] = found[rng.permutation(len(found))[:500]].tolist()
        used: set[str] = set()
        number, k = 0, 0
        while number < per_level and any(queues.values()):
            if queues[k % 3]:
                i, j = queues[k % 3].pop()
                names = {f"a{a.songs[i]}", f"b{b.songs[j]}"} if a is not b else {a.songs[i], b.songs[j]}
                if names & used:
                    continue
                used |= names
                number += 1
                rows.append({"label": f"{letter}{number}", "low": low, "high": high,
                             **_best_pair(a, b, i, j, MEASURES[k % 3])})  # fmt: skip
            k += 1
    return pd.DataFrame(rows)


def plot_examples(a: hp.Windows, b: hp.Windows, examples: pd.DataFrame, path: Path) -> None:
    pairs = []
    for r in examples.itertuples(index=False):
        pairs.append((
            a.originals[a.row_of[r.window_a]], f"{r.label} | window {r.window_a}, song {r.song_a}",
            b.originals[b.row_of[r.window_b]],
            f"{r.label} | window {r.window_b}, song {r.song_b}\n"
            f"raw notes {r.raw:.2f}, pitches only {r.pitch:.2f}, pitch steps {r.steps:.2f}",
        ))  # fmt: skip
    hp._plot_pairs(pairs, path)


MEANING = {
    "raw": "same notes with the same lengths, in the same order",
    "pitch": "same notes in the same order, lengths ignored",
    "steps": "same moves up and down, in any key, lengths ignored",
}


def shared_notes(a: list[dict[str, Any]], b: list[dict[str, Any]], measure: str) -> dict[str, Any]:
    """Which notes the measure lines up. `a` and `b` are positions in the windows' lists."""
    ta, tb = sc.tokens([a], measure)[0], sc.tokens([b], measure)[0]
    ids: dict[Any, int] = {}
    sa, sb = Notes._strings([ta, tb], ids)
    index = [[i for i, e in enumerate(w) if measure == "raw" or e["pitch"] >= 0] for w in (a, b)]
    extra = 1 if measure == "steps" else 0  # a step joins two notes
    if len(index[0]) != len(ta) + extra or len(index[1]) != len(tb) + extra:
        raise ValueError("The notes and the compared values do not line up")
    found: tuple[set[int], set[int]] = (set(), set())
    longest = rests = 0
    for block in Levenshtein.opcodes(sa, sb):
        if block.tag != "equal":
            continue
        for side, (w, start, end) in enumerate(((a, block.src_start, block.src_end), (b, block.dest_start, block.dest_end))):
            notes = [i for i in index[side][start : end + extra] if w[i]["pitch"] >= 0]
            found[side].update(notes)
            if side == 0 and measure == "raw":
                rests += end - start - len(notes)
            longest = max(longest, len(notes))
    return {"a": sorted(found[0]), "b": sorted(found[1]), "longest": longest, "rests": rests,
            "pitches": len({a[i]["pitch"] for i in found[0]})}  # fmt: skip


def note_name(pitch: float) -> str:
    return "C C# D D# E F F# G G# A A# B".split()[int(pitch) % 12] + str(int(pitch) // 12 - 1)


def describe_pair(r: Any, a: list[dict[str, Any]], b: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    """A caption in plain words, and the notes to colour."""
    s = shared_notes(a, b, r.highest_on)
    counts = [sum(e["pitch"] >= 0 for e in w) for w in (a, b)]
    text = (f"{r.label}: {100 * getattr(r, r.highest_on):.0f}% alike on {NAMES[r.highest_on]} ({MEANING[r.highest_on]})\n"
            f"Orange: {len(s['a'])} of {counts[0]} notes on the left, {len(s['b'])} of {counts[1]} on the right. "
            f"Longest matching run: {s['longest']} notes. Different pitches in orange, left: {s['pitches']}")  # fmt: skip
    if s["rests"]:
        text += f". Matching silences: {s['rests']}"
    return text, s


def plot_explained(a: hp.Windows, b: hp.Windows, examples: pd.DataFrame, path: Path) -> list[str]:
    """One pair per row, side by side, with the notes that the measure lines up in orange."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14, 3.3 * len(examples)), layout="constrained")
    rows = np.atleast_1d(fig.subfigures(len(examples), 1))
    captions = []
    for sub, r in zip(rows, examples.itertuples(index=False)):
        windows = a.originals[a.row_of[r.window_a]], b.originals[b.row_of[r.window_b]]
        text, shared = describe_pair(r, *windows)
        captions.append(text)
        sub.suptitle(text, fontsize=10, x=0.01, ha="left")
        ranges = [[e["pitch"] for e in w if e["pitch"] >= 0] for w in windows]
        span = max(12, *(max(p) - min(p) + 2 for p in ranges))  # the same height on both sides
        for ax, w, side, p, number in zip(sub.subplots(1, 2), windows, "ab", ranges, (r.window_a, r.window_b)):
            for i, e in enumerate(w):
                if e["pitch"] >= 0:
                    ax.barh(e["pitch"], e["duration"], left=e["onset"], height=0.8, edgecolor="white", linewidth=0.5,
                            color="#d95f02" if i in shared[side] else "#8a8a8a")  # fmt: skip
            middle = (max(p) + min(p)) / 2
            ax.set_ylim(middle - span / 2, middle + span / 2)
            ticks = [x for x in range(128) if abs(x - middle) <= span / 2 and x % 12 in (0, 4, 7)]
            ax.set_yticks(ticks, [note_name(x) for x in ticks], fontsize=8)
            ax.set_xlim(0, 32)
            ax.set_xticks([4 * x + 2 for x in range(8)], [str(x + 1) for x in range(8)], fontsize=8)
            ax.tick_params(length=0)
            for x in range(4, 32, 4):
                ax.axvline(x, color="#dddddd", linewidth=0.7, zorder=0)
            ax.set_xlabel("bar", fontsize=8)
            ax.set_title(f"{'Left' if side == 'a' else 'Right'}: window {number}", fontsize=9, loc="left")
    _write_new(Path(path), lambda f: fig.savefig(f, dpi=90, format="png"))
    plt.close(fig)
    return captions


# ----------------------------------------------------------------------
# 4 and 5. Counts
# ----------------------------------------------------------------------


def song_pair_table(songs: dict[str, np.ndarray], linked: np.ndarray) -> pd.DataFrame:
    """How many unlinked song pairs each cutoff leaves out, by each measure alone and by any."""
    keep = ~linked & np.triu(np.ones_like(linked), 1)
    rows = []
    for cutoff in CUTOFFS:
        row: dict[str, Any] = {"cutoff": cutoff}
        for m in MEASURES:
            row[NAMES[m]] = int((keep & (songs[f"best_{m}"] >= cutoff - EPS)).sum())
        row["any"] = int((keep & (closest(songs) >= cutoff - EPS)).sum())
        row["any, % of song pairs"] = round(100 * row["any"] / keep.sum(), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def window_table(
    notes: Notes, songs: dict[str, np.ndarray], linked: np.ndarray, k: int = hp.N_LOOKALIKES
) -> pd.DataFrame:
    """Training windows with at least k windows left, and with at least k close ones, per way and cutoff."""
    sizes = np.bincount(notes.song)
    rows = []
    for cutoff in CUTOFFS:
        allowed = ~left_out(songs, linked, cutoff)
        row: dict[str, Any] = {"cutoff": cutoff, f"{k}+ windows left": int(((allowed @ sizes)[notes.song] >= k).sum())}
        for w in WAYS:
            close = np.empty(len(notes), dtype=np.int64)
            for s in range(len(notes.songs)):
                part = slice(notes.starts[s], notes.ends[s])
                close[part] = songs[f"close_{w}"][part][:, allowed[s]].sum(axis=1)
            row[f"{k}+ close: {WAY_NAMES[w]}"] = int((close >= k).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def test_report(train: Notes, test: Notes, songs: dict[str, np.ndarray], linked: np.ndarray) -> pd.DataFrame:
    """Train and test song pairs by their most similar window pair. For the report only."""
    top = closest(songs)
    levels = ((0.90, 1.01), (0.85, 0.90), (0.80, 0.85)) + LEVELS
    rows = []
    for low, high in levels:
        inside = (top >= low - EPS) & (top < high - EPS)
        rows.append({
            "level": f"{100 * low:.0f}% and over" if high > 1 else f"{100 * low:.0f}-{100 * high:.0f}%",
            "song pairs": int(inside.sum()), "of these, already share a listed match": int((inside & linked).sum()),
            "test songs": int(inside.any(axis=0).sum()), "test songs at this level or higher": int((top >= low - EPS).any(axis=0).sum()),
        })  # fmt: skip
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 3. Which way fools the current CNN most
# ----------------------------------------------------------------------


def sample_pairs(
    notes: Notes, songs: dict[str, np.ndarray], linked: np.ndarray, cutoff: float, n: int = N_SAMPLE, k: int = hp.N_LOOKALIKES
) -> pd.DataFrame:
    """The same n training windows for every way, each with one of its k lookalikes, and with a random window."""
    allowed = ~left_out(songs, linked, cutoff)
    sizes = np.bincount(notes.song)
    options = np.flatnonzero((allowed @ sizes)[notes.song] >= k)
    if len(options) < n:
        raise ValueError(f"Only {len(options)} windows have {k} possible lookalikes")
    rng = np.random.default_rng(hp.SEED)
    anchors = np.sort(rng.choice(options, size=n, replace=False))
    place = rng.integers(0, k, size=n)
    rows = []
    ok = allowed[notes.song[anchors]][:, notes.song]
    for w in WAYS:
        for start in range(0, n, 200):
            sims = np.where(ok[start : start + 200], notes.compare(w, anchors[start : start + 200], notes), -1.0)
            order = np.argsort(-sims, axis=1, kind="stable")[:, :k]
            for x, (i, ranks) in enumerate(zip(anchors[start : start + 200], order), start):
                j = int(ranks[place[x]])
                rows.append((w, int(i), j, int(place[x]) + 1, float(sims[x - start, j])))
    for x, i in enumerate(anchors):
        rows.append(("random", int(i), int(rng.choice(np.flatnonzero(ok[x]))), 0, np.nan))
    out = pd.DataFrame(rows, columns=["way", "i", "j", "rank", "similarity"])
    ids = notes.windows.ids[notes.rows]
    names = notes.songs[notes.song]
    return out.assign(window_a=ids[out["i"]], window_b=ids[out["j"]], song_a=names[out["i"]], song_b=names[out["j"]],
                      **{m: [notes.pair(m, i, j) for i, j in zip(out["i"], out["j"])] for m in MEASURES})  # fmt: skip


def final_lookalikes(
    notes: Notes, songs: dict[str, np.ndarray], linked: np.ndarray, cutoff: float, way: str,
    k: int = hp.N_LOOKALIKES, chunk: int = 512,
) -> pd.DataFrame:  # fmt: skip
    """The k closest windows from allowed songs for every window, in the format `hard_pairs.PairSet` reads."""
    allowed = ~left_out(songs, linked, cutoff)
    ids = notes.windows.ids[notes.rows]
    order_bias = np.arange(len(notes)) * 1e-12  # equal similarity: the first window in song order
    parts = []
    for start in range(0, len(notes), chunk):
        picks = np.arange(start, min(start + chunk, len(notes)))
        sims = np.where(allowed[notes.song[picks]][:, notes.song], notes.compare(way, picks, notes), -1.0).astype(np.float64)
        key = order_bias - sims
        size = min(k, len(notes))
        best = np.argpartition(key, size - 1, axis=1)[:, :size]
        best = np.take_along_axis(best, np.argsort(np.take_along_axis(key, best, axis=1), axis=1), axis=1)
        found = np.take_along_axis(sims, best, axis=1)
        keep = found >= 0
        parts.append(pd.DataFrame({
            "window_id": np.repeat(ids[picks], size)[keep.ravel()], "rank": np.tile(np.arange(1, size + 1), len(picks))[keep.ravel()],
            "other_id": ids[best].ravel()[keep.ravel()], "similarity": found.ravel()[keep.ravel()],
        }))  # fmt: skip
    return pd.concat(parts, ignore_index=True)


def final_problems(notes: Notes, table: pd.DataFrame, cutoff: float, n: int = 5000) -> list[str]:
    """Recheck saved lookalikes: song links for all of them, and all three measures for n random ones."""
    w = notes.windows
    place = {int(w.ids[r]): x for x, r in enumerate(notes.rows)}
    i = np.array([place[int(x)] for x in table["window_id"]])
    j = np.array([place[int(x)] for x in table["other_id"]])
    bad = {
        "same or linked song": sum(w.songs[notes.rows[b]] in w.linked(int(notes.rows[a])) for a, b in zip(i, j)),
        "listed match": sum((int(notes.rows[a]), int(notes.rows[b])) in w.matched for a, b in zip(i, j)),
        "repeated": int(table.duplicated(["window_id", "other_id"]).sum()),
    }
    sample = np.random.default_rng(hp.SEED).permutation(len(table))[:n]
    bad["at or above the cutoff"] = sum(max(notes.pair(m, i[x], j[x]) for m in MEASURES) >= cutoff - EPS for x in sample)
    return [f"{name}: {count}" for name, count in bad.items() if count]


def score_pairs(
    model: Any, notes: Notes, pairs: pd.DataFrame, device: Any, batch: int = 50, log: Callable[[str], None] = print
) -> np.ndarray:
    """Current CNN score of every pair of originals, in fp32. Above 0 means it says "copy"."""
    import torch

    config, originals = notes.windows.config, notes.windows.originals
    model.eval()

    def features(rows: np.ndarray) -> Any:
        pictures = np.stack([render_from_config(originals[notes.rows[r]], config) for r in rows])
        x = torch.from_numpy(pictures).unsqueeze(1).to(device=device, dtype=torch.float32) / 255.0
        return model.forward_branch(x)

    out = []
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            for start in range(0, len(pairs), batch):
                part = pairs.iloc[start : start + batch]
                scores = model.forward_head(features(part["i"].to_numpy()), features(part["j"].to_numpy()))
                out.append(scores.squeeze(1).float().cpu().numpy())
                if start // batch % 20 == 0:
                    log(f"{start + len(part):,} of {len(pairs):,} pairs")
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    return np.concatenate(out)


def rank_ways(pairs: pd.DataFrame, n_resamples: int = 2000) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Mistakes per way. The winner has the most; an exact tie goes to the higher median score."""
    order = list(WAYS) + ["random"]
    logits = pairs.pivot(index="i", columns="way", values="logit")[order]
    wrong = (logits > 0).to_numpy(dtype=np.float64)
    songs = pairs.drop_duplicates("i").set_index("i").loc[logits.index, "song_a"].tolist()
    boot = 100 * sc.song_bootstrap(wrong, songs, n_resamples)
    rows = []
    for c, w in enumerate(order):
        low, high = np.percentile(boot[:, c], [2.5, 97.5])
        rows.append({"way": w, "pairs": len(wrong), "taken for copies": int(wrong[:, c].sum()), "percent": 100 * wrong[:, c].mean(),
                     "low": low, "high": high, "median score": float(logits[w].median())})  # fmt: skip
    table = pd.DataFrame(rows)
    ranked = sorted(range(len(WAYS)), key=lambda c: (-rows[c]["percent"], -rows[c]["median score"]))
    first, second = ranked[:2]
    low, high = np.percentile(boot[:, first] - boot[:, second], [2.5, 97.5])
    choice = {"best": order[first], "second": order[second], "gap": rows[first]["percent"] - rows[second]["percent"],
              "gap_low": float(low), "gap_high": float(high), "clear": bool(low > 0)}  # fmt: skip
    return table, choice


def plot_mistakes(windows: hp.Windows, pairs: pd.DataFrame, path: Path, per_way: int = 6) -> pd.DataFrame:
    """The pairs of each way that the CNN is most sure are copies, to check that no same tune is left."""
    top = pairs[pairs["way"] != "random"].sort_values(["way", "logit"], ascending=[True, False]).groupby("way").head(per_way)
    shown = []
    for r in top.itertuples(index=False):
        shown.append((windows.originals[windows.row_of[r.window_a]], f"{WAY_NAMES[r.way]} | window {r.window_a}, song {r.song_a}",
                      windows.originals[windows.row_of[r.window_b]],
                      f"window {r.window_b}, song {r.song_b}, CNN score {r.logit:.1f}\n"
                      f"raw notes {r.raw:.2f}, pitches only {r.pitch:.2f}, pitch steps {r.steps:.2f}"))  # fmt: skip
    hp._plot_pairs(shown, path)
    return top


def save_songs(path: Path, notes: Notes, songs: dict[str, np.ndarray]) -> None:
    def write(tmp: Path) -> None:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, songs=notes.songs.astype(str), **songs)

    _write_new(path, write)


def load_songs(path: Path, notes: Notes) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        if z["songs"].tolist() != notes.songs.astype(str).tolist():
            raise ValueError(f"{Path(path).name}: saved for other songs")
        return {k: z[k] for k in z.files if k != "songs"}
