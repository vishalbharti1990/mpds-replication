"""Phase 2, step 5: the training pairs of models 1a, 1b and 2.

The rules are fixed in `docs/roadmap/phase2_step5_plan.md` and `docs/decision_log.md`.

    model   copies               non-copies
    1a      light                random
    1b      light                half lookalikes
    2       light and harder     half lookalikes

Every draw depends only on the seed, the epoch and the window, so a resumed run sees the
same pairs. An impossible edit is drawn again and counted. It is never replaced silently.
"""

from __future__ import annotations

import hashlib
import random
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from torch.utils.data import Dataset

from src import harder_copies as hc
from src.check_baseline_timing import tokenize_elements
from src.check_rest_and_duplicates import elements_to_intervals
from src.data.render import render_from_config

# Fixed before any retraining.
SEED = 42
VAL_SEED = SEED + 999  # the original training used the same rule
MODELS = {
    "1a": {"lookalikes": False, "harder": False},
    "1b": {"lookalikes": True, "harder": False},
    "2": {"lookalikes": True, "harder": True},
}
MIN_NOTES, MIN_PITCHES = 8, 3
N_LOOKALIKES = 20
TOO_SIMILAR = 0.80
LOOKALIKE_SHARE = 0.5
COPY_SHARE = 0.5  # how often a non-copy shows the other song's copy
KINDS = ("light", "key", "pitch", "rhythm", "shift", "partial", "two")
SHARES = (0.25, 0.15, 0.10, 0.10, 0.10, 0.20, 0.10)
MAX_KEY, MAX_PITCH_STEP = 7, 6
PERCENT = (5.0, 60.0)
MAX_DELAY_TENTHS = 40
BARS_COPIED = (2, 6)
MAX_REDRAWS = 20
SHORT_KINDS = ("light", "key")
UNEVEN_KINDS = ("light", "key", "pitch")
N_TEST_QUERIES = 300

INFO = ("kind", "redraws", "lookalike", "key", "pitch_notes", "host", "picture")
_COPY, _NON_COPY = 0, 1  # which side of training a copy was drawn for


# ----------------------------------------------------------------------
# Windows of one split
# ----------------------------------------------------------------------


def linked_songs(matches: pd.DataFrame) -> dict[str, frozenset[str]]:
    """For each song, itself and every song it shares a listed match with."""
    out: dict[str, set[str]] = defaultdict(set)
    for a, b in zip(matches["song_a"].astype(str), matches["song_b"].astype(str)):
        out[a] |= {a, b}
        out[b] |= {a, b}
    return {s: frozenset(v) for s, v in out.items()}


class Windows:
    """The clean windows of one split, with what the pair rules need to know about them."""

    def __init__(
        self, df: pd.DataFrame, matches: pd.DataFrame, config: dict[str, Any],
        not_hosts: set[int] = frozenset(), pictures: bool = True,
    ) -> None:  # fmt: skip
        self.config = config
        self.ids = df["window_id"].to_numpy(dtype=np.int64)
        self.songs = df["song_id"].astype(str).to_numpy()
        self.originals = [hc.as_window(e) for e in df["orig_elements"]]
        self.light = [hc.as_window(e) for e in df["plag_elements"]]
        self.row_of = {int(w): i for i, w in enumerate(self.ids)}
        self.notes = np.array([len(hc.note_ids(w)) for w in self.originals])
        self.pitches = np.array([len({e["pitch"] for e in w if e["pitch"] >= 0}) for w in self.originals])
        self.even = np.array([hc.bars_filled(w) for w in self.originals])
        allowed = np.array([int(w) not in not_hosts for w in self.ids])
        self.hosts = np.flatnonzero((self.notes >= MIN_NOTES) & self.even & allowed)
        self._linked = linked_songs(matches)
        self.matched = {
            (self.row_of[int(a)], self.row_of[int(b)])
            for x, y in (("window_a", "window_b"), ("window_b", "window_a"))
            for a, b in zip(matches[x], matches[y])
            if int(a) in self.row_of and int(b) in self.row_of
        }
        self.pictures = {k: self._draw(w) for k, w in (("original", self.originals), ("light", self.light))} if pictures else {}

    def __len__(self) -> int:
        return len(self.ids)

    def _draw(self, windows: list[hc.Window]) -> np.ndarray:
        r = self.config["rendering"]
        out = np.zeros((len(windows), int(r["height"]), int(r["width"])), dtype=np.uint8)
        for i, w in enumerate(windows):
            out[i] = render_from_config(w, self.config)
        return out

    def linked(self, row: int) -> frozenset[str]:
        song = self.songs[row]
        return self._linked.get(song, frozenset((song,)))

    def fingerprint(self) -> str:
        """Changes if any window or picture of this split changes."""
        h = hashlib.sha256(self.ids.tobytes())
        for name in ("original", "light"):
            h.update(self.pictures[name].tobytes())
        h.update(self.ids[self.hosts].tobytes())
        return h.hexdigest()


def load_split(clean: Path, split: str) -> pd.DataFrame:
    if split == "test":
        raise ValueError("The test set is never used for training or validation")
    return hc.load_windows(clean, split)


def step2_hosts(copies: pd.DataFrame) -> set[int]:
    """Validation windows that step 2 put inside the test copies."""
    return set(copies.loc[copies["host_window_id"] >= 0, "host_window_id"].astype(int))


# ----------------------------------------------------------------------
# Lookalikes
# ----------------------------------------------------------------------


def _strings(sequences: list[list[Any]]) -> list[str]:
    """One character per token, skipping the code points that are not allowed in strings."""
    ids: dict[Any, int] = {}
    out = []
    for s in sequences:
        codes = [33 + ids.setdefault(t, len(ids)) for t in s]
        out.append("".join(chr(c if c < 0xD800 else c + 0x800) for c in codes))
    return out


def _similar(a: str, b: str) -> bool:
    return Levenshtein.normalized_similarity(a, b) >= TOO_SIMILAR - 1e-9


def find_lookalikes(
    windows: Windows, k: int = N_LOOKALIKES, chunk: int = 512, log: Callable[[str], None] = print
) -> pd.DataFrame:
    """The k most similar windows (version A) from songs without a listed match, for each window.

    Every listed match is between linked songs, so leaving those song pairs out covers it."""
    rows = np.flatnonzero((windows.notes >= MIN_NOTES) & (windows.pitches >= MIN_PITCHES))
    kept = [windows.originals[r] for r in rows]
    a = _strings([tokenize_elements(w, "A_round_001") for w in kept])
    b = _strings([tokenize_elements(w, "B_round_01") for w in kept])
    steps = _strings([elements_to_intervals(w, min_notes=2) or [] for w in kept])
    songs = windows.songs[rows]
    rows_of_song = {s: np.flatnonzero(songs == s) for s in set(songs)}
    order_bias = np.arange(len(rows)) * 1e-9  # equal similarity: the lower window first

    out: dict[str, list[Any]] = {"window_id": [], "rank": [], "other_id": [], "similarity": []}
    for start in range(0, len(rows), chunk):
        sims = process.cdist(
            a[start : start + chunk], a, scorer=Levenshtein.normalized_similarity, dtype=np.float32, workers=-1
        )
        for i, sim in enumerate(np.asarray(sims, dtype=np.float64), start):
            sim = np.where(sim >= TOO_SIMILAR - 1e-6, -1.0, sim)
            for s in windows.linked(int(rows[i])):
                if s in rows_of_song:
                    sim[rows_of_song[s]] = -1.0
            key, found, size = sim - order_bias, [], min(4 * k, len(rows))
            while True:
                best = np.argpartition(-key, size - 1)[:size]
                best = best[np.argsort(-key[best])]
                best = best[sim[best] >= 0]
                found = [j for j in best if not _similar(b[i], b[j]) and not _similar(steps[i], steps[j])][:k]
                if len(found) == k or size == len(rows) or len(best) < size:
                    break
                size = min(4 * size, len(rows))
            out["window_id"] += [int(windows.ids[rows[i]])] * len(found)
            out["rank"] += range(1, len(found) + 1)
            out["other_id"] += [int(windows.ids[rows[j]]) for j in found]
            out["similarity"] += [float(sim[j]) for j in found]
        if (start // chunk) % 10 == 0:
            log(f"{min(start + chunk, len(rows)):,} of {len(rows):,} windows")
    return pd.DataFrame(out)


def lookalike_problems(windows: Windows, table: pd.DataFrame) -> list[str]:
    """Recheck saved lookalikes against the rules, one pair at a time."""
    bad = Counter()
    tokens: dict[int, tuple[Any, ...]] = {}

    def of(row: int) -> tuple[Any, ...]:
        if row not in tokens:
            w = windows.originals[row]
            tokens[row] = (tokenize_elements(w, "A_round_001"), tokenize_elements(w, "B_round_01"),
                           elements_to_intervals(w, min_notes=2) or [])  # fmt: skip
        return tokens[row]

    for wid, other, sim in zip(table["window_id"], table["other_id"], table["similarity"]):
        i, j = windows.row_of[int(wid)], windows.row_of[int(other)]
        bad["same or linked song"] += windows.songs[j] in windows.linked(i)
        bad["listed match"] += (i, j) in windows.matched
        bad["too few notes or pitches"] += min(windows.notes[[i, j]]) < MIN_NOTES or min(windows.pitches[[i, j]]) < MIN_PITCHES
        s = [Levenshtein.normalized_similarity(x, y) for x, y in zip(of(i), of(j))]
        bad["80% or more similar"] += max(s) >= TOO_SIMILAR - 1e-9
        bad["wrong similarity"] += abs(s[0] - sim) > 1e-5
    return [f"{name}: {n}" for name, n in bad.items() if n]


def lookalike_report(windows: Windows, table: pd.DataFrame, name: str) -> str:
    first = table[table["rank"] == 1]["similarity"]
    used = table["other_id"].value_counts()
    per_window = table.groupby("window_id").size()
    q = table["similarity"].quantile([0.05, 0.5, 0.95])
    return "\n".join(
        [
            f"{name}: {len(per_window):,} of {len(windows):,} windows have lookalikes, {len(windows) - len(per_window):,} have none",
            f"  windows with fewer than {N_LOOKALIKES}: {int((per_window < N_LOOKALIKES).sum()):,}",
            f"  similarity of all: median {q[0.5]:.3f}, middle 90% {q[0.05]:.3f} to {q[0.95]:.3f}",
            f"  similarity of the closest: median {first.median():.3f}, highest {first.max():.3f}",
            f"  different windows used: {len(used):,}. The most-used one is a lookalike of {int(used.iloc[0]):,} windows",
        ]
    )


# ----------------------------------------------------------------------
# Harder copies
# ----------------------------------------------------------------------


def _count(rng: np.random.Generator, notes: int) -> int:
    return hc.level_count(notes, rng.uniform(*PERCENT))


def _random_key(w: hc.Window, rng: np.random.Generator) -> tuple[hc.Window, int]:
    shift = int(rng.integers(1, MAX_KEY + 1)) * int(rng.choice((-1, 1)))
    pitches = [e["pitch"] for e in w if e["pitch"] >= 0]
    if min(pitches) + shift < 0 or max(pitches) + shift > 127:
        raise hc.Skip("the new key leaves the pitch range")
    return hc.shift_key(w, shift), shift


def _random_pitch(w: hc.Window, rng: np.random.Generator) -> tuple[hc.Window, int]:
    notes = hc.note_ids(w)
    plan = []
    for i in rng.choice(notes, size=_count(rng, len(notes)), replace=False):
        steps = [s for s in range(-MAX_PITCH_STEP, MAX_PITCH_STEP + 1) if s and 0 <= w[i]["pitch"] + s <= 127]
        plan.append((int(i), int(rng.choice(steps))))
    return hc.change_pitches(w, plan), len(plan)


def _random_rhythm(w: hc.Window, rng: np.random.Generator) -> tuple[hc.Window, int]:
    notes = hc.note_ids(w)
    target = _count(rng, len(notes))
    chosen: dict[int, float] = {}
    copy = w
    for i in rng.permutation(notes):
        for _ in range(3):
            trial = {**chosen, int(i): float(2.0 ** rng.uniform(-1, 1))}
            made = hc.change_rhythm(w, trial)
            if made is not None:
                chosen, copy = trial, made[0]
                break
        if len(chosen) == target:
            return copy, target
    raise hc.Skip("too few notes can change length")


def _random_shift(w: hc.Window, rng: np.random.Generator) -> tuple[hc.Window, float]:
    delay = int(rng.integers(1, MAX_DELAY_TENTHS + 1)) / 10
    return hc.shift_time(w, delay)[0], delay


def _random_partial(
    w: hc.Window, rng: np.random.Generator, windows: Windows, banned: frozenset[str]
) -> tuple[hc.Window, dict[str, int]]:
    size = int(rng.integers(BARS_COPIED[0], BARS_COPIED[1] + 1))
    per_bar = hc.notes_per_bar(w)
    starts = [s for s in range(hc.BARS - size + 1) if per_bar[s : s + size].sum() >= hc.NOTES_PER_BAR * size]
    if not starts:
        raise hc.Skip(f"no {size} bars with {hc.NOTES_PER_BAR} notes per bar")
    start = to = int(rng.choice(starts))
    if rng.random() < 0.5:
        to = int(rng.choice([s for s in range(hc.BARS - size + 1) if s != start]))
    row = int(rng.choice(windows.hosts))
    if windows.songs[row] in banned:
        raise hc.Skip("the host is from a song that is not allowed here")
    host = windows.originals[row]
    if not hc.host_notes_outside(host, size, to):
        raise hc.Skip("no host notes outside the copied bars")
    return hc.paste_bars(w, host, size, start, to), {"bars": size, "from_bar": start, "to_bar": to, "host_row": row}


def draw_copy(windows: Windows, row: int, rng: np.random.Generator, banned: frozenset[str]) -> dict[str, Any]:
    """One random copy of a window: its notes, the edit really made, and how often it was redrawn.

    `banned` holds the songs a partial copy must not use as its host."""
    w = windows.originals[row]
    shares = dict(zip(KINDS, SHARES))
    if windows.notes[row] < MIN_NOTES:
        shares = {k: shares[k] for k in SHORT_KINDS}
    elif not windows.even[row]:
        shares = {k: shares[k] for k in UNEVEN_KINDS}

    redraws = 0
    while True:
        names = list(shares)
        p = np.array([shares[k] for k in names])
        kind = names[int(rng.choice(len(names), p=p / p.sum()))]
        # A key change is never combined with a pitch change.
        picked = str(rng.choice(("rhythm", "shift", "partial"))) if kind == "two" else ""
        for _ in range(MAX_REDRAWS):
            made = {"kind": kind, "second": "", "key": 0, "pitch_notes": 0, "rhythm_notes": 0, "delay": 0.0, "partial": None}
            if kind == "light":
                return made | {"elements": windows.light[row], "redraws": redraws}
            try:
                copy, second = w, kind
                if kind in ("key", "two"):
                    copy, made["key"] = _random_key(copy, rng)
                if kind == "two":
                    second = made["second"] = picked
                if second == "pitch":
                    copy, made["pitch_notes"] = _random_pitch(copy, rng)
                elif second == "rhythm":
                    copy, made["rhythm_notes"] = _random_rhythm(copy, rng)
                elif second == "shift":
                    copy, made["delay"] = _random_shift(copy, rng)
                elif second == "partial":
                    copy, made["partial"] = _random_partial(copy, rng, windows, banned)
                if hc._same(copy, w):
                    raise hc.Skip("same as the original")
                return made | {"elements": copy, "redraws": redraws}
            except hc.Skip:
                redraws += 1
        del shares[kind]


def copy_problem(windows: Windows, row: int, c: dict[str, Any], banned: frozenset[str]) -> str:
    """Why a copy is not what its label says. Empty if it is."""
    w, copy, kind = windows.originals[row], c["elements"], c["kind"]
    if kind == "light":
        return "" if copy == windows.light[row] else "not the existing copy"
    if c["key"] and c["pitch_notes"]:
        return "key change together with pitch change"
    if bool(c["key"]) != (kind in ("key", "two")) or bool(c["pitch_notes"]) != (kind == "pitch"):
        return "the label does not fit the edit"
    if any(not (e["pitch"] == -1 or 0 <= e["pitch"] <= 127) or e["duration"] <= 0 for e in copy):
        return "bad pitch or length"
    moved = hc.shift_key(w, c["key"]) if c["key"] else w
    second = c["second"] or kind
    if second in ("rhythm", "shift", "partial"):
        now = 0.0
        for e in copy:
            if abs(e["onset"] - now) > hc.TOLERANCE:
                return "gap or overlap"
            now = e["onset"] + e["duration"]
        if abs(now - hc.WINDOW) > hc.TOLERANCE + 1e-6:
            return "does not last 8 bars"
    if second == "key":
        return "" if copy == moved and 1 <= abs(c["key"]) <= MAX_KEY else "wrong key change"
    if second == "pitch":
        same_times = [(e["onset"], e["duration"]) for e in copy] == [(e["onset"], e["duration"]) for e in w]
        steps = [abs(x["pitch"] - y["pitch"]) for x, y in zip(copy, w) if x["pitch"] != y["pitch"]]
        ok = same_times and len(steps) == c["pitch_notes"] and max(steps) <= MAX_PITCH_STEP
        return "" if ok else "wrong pitch change"
    if second == "rhythm":
        return "" if [e["pitch"] for e in copy] == [e["pitch"] for e in moved] else "pitches changed"
    if second == "shift":
        first = copy[0] == hc._el(0.0, c["delay"], -1)
        rest = all(
            x["pitch"] == y["pitch"] and abs(x["onset"] - y["onset"] - c["delay"]) < 1e-5 for x, y in zip(copy[1:], moved)
        )
        return "" if first and rest and 0.1 <= c["delay"] <= MAX_DELAY_TENTHS / 10 else "wrong time shift"
    p = c["partial"]
    host_row = p["host_row"]
    if windows.songs[host_row] in banned or host_row not in windows.hosts:
        return "host not allowed"
    inside = hc._same_bars(hc._bars(copy, p["to_bar"], p["bars"]), hc._bars(moved, p["from_bar"], p["bars"]))
    outside = [b for b in range(hc.BARS) if not p["to_bar"] <= b < p["to_bar"] + p["bars"]]
    host_ok = all(hc._same_bars(hc._bars(copy, b, 1), hc._bars(windows.originals[host_row], b, 1)) for b in outside)
    return "" if inside and host_ok else "wrong bars"


# ----------------------------------------------------------------------
# Pairs
# ----------------------------------------------------------------------


class PairSet(Dataset):
    """N copies (items 0 to N-1) and N non-copies (N to 2N-1) for the current epoch.

    Items are (original picture, other picture, label, info). `anchors` limits which windows
    get pairs; non-copies and hosts still come from the whole split."""

    def __init__(
        self, windows: Windows, model: str, lookalikes: pd.DataFrame | None, seed: int, anchors: np.ndarray | None = None
    ) -> None:
        self.windows, self.model, self.seed = windows, model, int(seed)
        self.rules = MODELS[model]
        self.anchors = np.arange(len(windows)) if anchors is None else np.asarray(anchors)
        self.table: dict[int, np.ndarray] = {}
        if self.rules["lookalikes"]:
            if lookalikes is None:
                raise ValueError(f"Model {model} needs the lookalikes")
            others = np.array([windows.row_of[int(w)] for w in lookalikes["other_id"]])
            for wid, idx in lookalikes.groupby("window_id").indices.items():
                self.table[windows.row_of[int(wid)]] = others[np.sort(idx)]
        self.num_windows = len(self.anchors)
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        """Draw the non-copies of this epoch. The random ones are the same for every model."""
        self.epoch = int(epoch)
        w, n = self.windows, len(self.windows)
        rng = random.Random(self.seed + self.epoch * 7919)
        close = np.random.default_rng([self.seed, self.epoch, 71])
        self.partners = np.empty(self.num_windows, dtype=np.int64)
        self.use_copy = np.empty(self.num_windows, dtype=bool)
        self.is_lookalike = np.zeros(self.num_windows, dtype=bool)
        for i, row in enumerate(self.anchors):
            row = int(row)
            while True:
                other = rng.randrange(n)
                if w.songs[other] != w.songs[row] and (row, other) not in w.matched:
                    break
            self.partners[i], self.use_copy[i] = other, rng.random() < COPY_SHARE
            if self.rules["lookalikes"]:
                coin, place = close.random(2)
                options = self.table.get(row)
                if options is not None and coin < LOOKALIKE_SHARE:
                    self.partners[i], self.is_lookalike[i] = options[int(place * len(options))], True

    def __len__(self) -> int:
        return 2 * self.num_windows

    def plan(self, index: int) -> dict[str, Any]:
        """What this item shows, without drawing it."""
        i = index % self.num_windows
        row, partner = int(self.anchors[i]), int(self.partners[i])
        is_copy = index < self.num_windows
        shown = row if is_copy else partner
        out = {"anchor": row, "partner": partner, "shown": shown, "is_copy": is_copy, "copy": None,
               "lookalike": -1 if is_copy else int(self.is_lookalike[i]), "banned": frozenset()}  # fmt: skip
        if is_copy or self.use_copy[i]:
            # The host may not come from either song of the pair, nor be this window's "not a copy".
            out["banned"] = self.windows.linked(row) | self.windows.linked(partner)
            if self.rules["harder"]:
                side = _COPY if is_copy else _NON_COPY
                rng = np.random.default_rng([self.seed, self.epoch, side, int(self.windows.ids[row])])
                out["copy"] = draw_copy(self.windows, shown, rng, out["banned"])
            else:
                out["copy"] = {"kind": "light", "key": 0, "pitch_notes": 0, "redraws": 0, "partial": None}
        return out

    def __getitem__(self, index: int):
        p, pictures = self.plan(index), self.windows.pictures
        c = p["copy"]
        if c is None:
            picture = pictures["original"][p["shown"]]
        elif c["kind"] == "light":
            picture = pictures["light"][p["shown"]]
        else:
            picture = render_from_config(c["elements"], self.windows.config)
        host = c["partial"]["host_row"] if c and c["partial"] else -1
        info = [KINDS.index(c["kind"]) if c else -1, c["redraws"] if c else 0, p["lookalike"], c["key"] if c else 0,
                c["pitch_notes"] if c else 0, host, zlib.crc32(picture.tobytes())]  # fmt: skip
        return (
            torch.from_numpy(pictures["original"][p["anchor"]]).unsqueeze(0),
            torch.from_numpy(picture).unsqueeze(0),
            torch.tensor(1.0 if p["is_copy"] else 0.0),
            torch.tensor(info, dtype=torch.int64),
        )


def tally(info: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Shares and redraws of one epoch, from the info of its items. Stops on a forbidden pair of edits."""
    kind, redraws, look, key, pitch = info[:, 0], info[:, 1], info[:, 2], info[:, 3], info[:, 4]
    if np.any((key != 0) & (pitch != 0)):
        raise RuntimeError("STOP: a key change and a pitch change were used together")
    copies = labels == 1
    return {
        "copy_kinds": {k: int((kind[copies] == i).sum()) for i, k in enumerate(KINDS)},
        "non_copy_kinds": {k: int((kind[~copies] == i).sum()) for i, k in enumerate(KINDS)},
        "non_copies": int((~copies).sum()),
        "lookalikes": int((look == 1).sum()),
        "redraws": int(redraws.sum()),
    }


def check_epoch(pairs: PairSet, epoch: int = 0) -> dict[str, Any]:
    """Check every pair of one epoch against the rules, and count what was drawn."""
    pairs.set_epoch(epoch)
    w = pairs.windows
    bad: Counter[str] = Counter()
    info, labels = [], []
    kinds_two: Counter[str] = Counter()
    for index in range(len(pairs)):
        p = pairs.plan(index)
        c = p["copy"]
        if w.songs[p["anchor"]] == w.songs[p["partner"]]:
            bad["non-copy from the same song"] += 1
        if (p["anchor"], p["partner"]) in w.matched:
            bad["non-copy is a listed match"] += 1
        if p["lookalike"] == 1 and w.songs[p["partner"]] in w.linked(p["anchor"]):
            bad["lookalike from a linked song"] += 1
        host = -1
        if c is not None and "elements" in c:
            problem = copy_problem(w, p["shown"], c, p["banned"])
            bad[problem] += bool(problem)
            kinds_two[c["second"]] += 1
            if c["partial"]:
                host = c["partial"]["host_row"]
                if w.songs[host] in (w.songs[p["partner"]], w.songs[p["anchor"]]):
                    bad["host song is in the pair, or is its non-copy"] += 1
        info.append([KINDS.index(c["kind"]) if c else -1, c["redraws"] if c else 0, p["lookalike"],
                     c["key"] if c else 0, c["pitch_notes"] if c else 0, host, 0])  # fmt: skip
        labels.append(p["is_copy"])
    out = tally(np.array(info), np.array(labels, dtype=int))
    return out | {"second_edits": {k: n for k, n in kinds_two.items() if k}, "problems": {k: n for k, n in bad.items() if n}}


def epoch_report(name: str, c: dict[str, Any]) -> str:
    n, m = sum(c["copy_kinds"].values()), sum(c["non_copy_kinds"].values())
    lines = [f"{'PASS' if not c['problems'] else 'STOP'}  {name}: {n:,} copies and {c['non_copies']:,} non-copies checked"]
    lines += [f"      {k}: {v}" for k, v in c["problems"].items()]
    lines.append(f"      lookalikes: {100 * c['lookalikes'] / c['non_copies']:.1f}% of non-copies")
    lines.append("      copies: " + ", ".join(f"{k} {100 * v / n:.1f}%" for k, v in c["copy_kinds"].items() if v))
    lines.append(f"      non-copies that show a copy: {100 * m / c['non_copies']:.1f}%")
    if c["second_edits"]:
        lines.append("      two edits, key plus: " + ", ".join(f"{k} {v:,}" for k, v in sorted(c["second_edits"].items())))
        lines.append(f"      redraws: {c['redraws']:,}")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# The 300 test queries
# ----------------------------------------------------------------------


def choose_test_queries(copies: pd.DataFrame, test: pd.DataFrame, n: int = N_TEST_QUERIES) -> dict[str, Any]:
    """Queries that have all 16 copies, one per song in turn, seed 42."""
    built = copies[copies["skipped"] == ""].groupby("window_id")["condition"].nunique()
    full = set(built[built == len(hc.CONDITIONS)].index.astype(int))
    pool = test[test["window_id"].isin(full)]
    if len(pool) < n:
        raise ValueError(f"Only {len(pool)} queries have all copies")
    chosen = sorted(hc.round_robin(pool, np.random.default_rng(SEED))[:n])
    songs = pool.set_index("window_id").loc[chosen, "song_id"]
    return {"seed": SEED, "with_all_copies": len(pool), "songs": int(songs.nunique()), "queries": chosen}


# ----------------------------------------------------------------------
# Pictures to check by eye
# ----------------------------------------------------------------------


def _piano_roll(ax: Any, w: hc.Window, title: str) -> list[int]:
    for e in w:
        if e["pitch"] >= 0:
            ax.barh(e["pitch"], e["duration"], left=e["onset"], height=0.8, color="#222222")
    ax.set_title(title, fontsize=8, loc="left")
    ax.set_xticks(range(0, 33, 4), [str(b) for b in range(1, 9)] + [""], fontsize=6)
    ax.set_xlim(0, 32)
    ax.grid(axis="x", color="#dddddd", linewidth=0.5)
    ax.tick_params(labelsize=6)
    return [e["pitch"] for e in w if e["pitch"] >= 0]


def _plot_pairs(pairs: list[tuple[hc.Window, str, hc.Window, str]], path: Path) -> None:
    import matplotlib.pyplot as plt

    from src.dedup import _write_new

    lines = (len(pairs) + 1) // 2
    fig, axes = plt.subplots(2 * lines, 2, figsize=(14, 3.4 * lines), squeeze=False)
    for ax in axes.flat[:]:
        ax.set_visible(False)
    for n, (top, top_title, bottom, bottom_title) in enumerate(pairs):
        a, b = axes[2 * (n // 2)][n % 2], axes[2 * (n // 2) + 1][n % 2]
        a.set_visible(True), b.set_visible(True)
        pitches = _piano_roll(a, top, top_title) + _piano_roll(b, bottom, bottom_title)
        for ax in (a, b):
            ax.set_ylim(min(pitches) - 2, max(pitches) + 2)
    fig.tight_layout()
    _write_new(Path(path), lambda p: fig.savefig(p, dpi=90, format="png"))
    plt.close(fig)


def plot_lookalikes(windows: Windows, table: pd.DataFrame, path: Path, n: int = 20) -> None:
    """10 of the closest pairs in the whole table and 10 random ones."""
    rng = np.random.default_rng(SEED)
    ordered = table.sort_values(["similarity", "window_id", "other_id"], ascending=[False, True, True])
    closest, seen = [], set()
    for r in ordered.itertuples(index=False):
        key = frozenset((r.window_id, r.other_id))
        if key not in seen:
            seen.add(key)
            closest.append(r)
        if len(closest) == n // 2:
            break
    others = [r for r in table.iloc[rng.permutation(len(table))[:n]].itertuples(index=False)]
    others = [r for r in others if frozenset((r.window_id, r.other_id)) not in seen][: n - len(closest)]
    pairs = []
    for label, group in (("closest", closest), ("random", others)):
        for r in group:
            i, j = windows.row_of[int(r.window_id)], windows.row_of[int(r.other_id)]
            pairs.append((windows.originals[i], f"{label} | window {r.window_id}", windows.originals[j],
                          f"lookalike {r.other_id}, rank {r.rank}, similarity {r.similarity:.2f}"))  # fmt: skip
    _plot_pairs(pairs, path)


def describe(windows: Windows, c: dict[str, Any]) -> str:
    parts = [c["kind"]]
    if c["key"]:
        parts.append(f"key {c['key']:+d}")
    if c["pitch_notes"]:
        parts.append(f"{c['pitch_notes']} pitches changed")
    if c["rhythm_notes"]:
        parts.append(f"{c['rhythm_notes']} lengths changed")
    if c["delay"]:
        parts.append(f"{c['delay']:g} beats later")
    if c["partial"]:
        p = c["partial"]
        parts.append(f"bars {p['from_bar'] + 1}-{p['from_bar'] + p['bars']} at {p['to_bar'] + 1}-{p['to_bar'] + p['bars']}"
                     f" of host {windows.ids[p['host_row']]}")  # fmt: skip
    return ", ".join(parts)


def plot_copies(pairs: PairSet, path: Path, per_kind: int = 2) -> None:
    """Two copies of each harder kind, from epoch 0."""
    pairs.set_epoch(0)
    w = pairs.windows
    found: dict[str, list[Any]] = {k + s: [] for k, s in [(k, "") for k in KINDS[1:-1]] + [("two", x) for x in ("rhythm", "shift", "partial")]}
    for index in np.random.default_rng(SEED).permutation(pairs.num_windows):
        p = pairs.plan(int(index))
        key = p["copy"]["kind"] + p["copy"].get("second", "")
        if key in found and len(found[key]) < per_kind:
            found[key].append((w.originals[p["shown"]], f"original {w.ids[p['shown']]}", p["copy"]["elements"], describe(w, p["copy"])))
        if all(len(v) == per_kind for v in found.values()):
            break
    _plot_pairs([x for v in found.values() for x in v], path)
