"""Phase 2, step 2: build the harder copies (CPU only, no CNN scoring).

1,000 clean test windows, 16 conditions each. The definitions are fixed in
`docs/decision_log.md`. Everything is written to `results/phase2/step2/`.

An edit that cannot be made raises `Skip` with a reason, and the query is recorded as
skipped for that condition. No edit is ever replaced by another kind of edit.
A window is a list of {"onset", "duration", "pitch"} in beats. Rests have pitch -1.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from src.check_baseline_timing import tokenize_elements
from src.check_rest_and_duplicates import _encode_seqs_to_strings, elements_to_intervals
from src.data.render import render_from_config
from src.dedup import _write_new, read_json
from src.score_clean_baseline import MISLABELED

# Fixed before running.
SEED = 42
N_QUERIES = 1000
MIN_NOTES = 8
BARS, BAR, WINDOW = 8, 4.0, 32.0
TOLERANCE = 0.05  # beats
LEVELS = (10, 25, 50)
KEYS = (2, 5)
DELAYS = (0.5, 2.0)
SPANS = (2, 4, 6)
NOTES_PER_BAR = 2
MULTIPLIERS = (0.5, 1.5, 2.0)
MIN_CHANGE = 0.1  # a note must change by this much, and stay this long
MIN_REST = 0.01

CONDITIONS = (
    "control", "key_2", "key_5", "pitch_10", "pitch_25", "pitch_50", "rhythm_10", "rhythm_25", "rhythm_50",
    "shift_0.5", "shift_2", "partial_2", "partial_4", "partial_6", "combined", "partial_4_moved",
)  # fmt: skip
NUMBER = {c: i for i, c in enumerate(CONDITIONS, 1)}
STREAM = {"key": 1, "pitch": 2, "rhythm": 3, "partial": 4, "moved": 5}

Window = list[dict[str, Any]]


class Skip(Exception):
    """This edit is impossible for this window. The message is the reason."""


# ----------------------------------------------------------------------
# Basics
# ----------------------------------------------------------------------


def _el(onset: float, duration: float, pitch: int) -> dict[str, Any]:
    return {"onset": round(float(onset), 6), "duration": round(float(duration), 6), "pitch": int(pitch)}


def as_window(elements: Any) -> Window:
    return [_el(e["onset"], e["duration"], e["pitch"]) for e in elements]


def note_ids(w: Window) -> list[int]:
    return [i for i, e in enumerate(w) if e["pitch"] >= 0]


def bar_of(e: dict[str, Any]) -> int:
    return int((e["onset"] + 1e-6) // BAR)


def bars_filled(w: Window) -> bool:
    """Every bar is filled from start to end, without gaps or overflow, within the tolerance."""
    for b in range(BARS):
        now, inside = b * BAR, [e for e in w if bar_of(e) == b]
        if not inside:
            return False
        for e in inside:
            if abs(e["onset"] - now) > TOLERANCE:
                return False
            now = e["onset"] + e["duration"]
        if abs(now - (b + 1) * BAR) > TOLERANCE:
            return False
    return all(bar_of(e) < BARS for e in w) and [e["onset"] for e in w] == sorted(e["onset"] for e in w)


def level_count(notes: int, percent: int) -> int:
    """Rounded number of notes to change, at least 1."""
    return max(1, int(np.floor(notes * percent / 100 + 0.5)))


def rng_for(window_id: int, edit: str) -> np.random.Generator:
    """Each query and edit type has its own random stream."""
    return np.random.default_rng([SEED, int(window_id), STREAM[edit]])


# ----------------------------------------------------------------------
# Choosing the queries and the hosts
# ----------------------------------------------------------------------


def eligible_windows(df: pd.DataFrame, exclude: set[int] = frozenset()) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Windows that may be used, with the windows and songs left after each filter."""
    df = df.assign(window=[as_window(e) for e in df["orig_elements"]])
    counts = [{"after": "clean version 2", "windows": len(df), "songs": df["song_id"].nunique()}]
    for name, keep in (
        (f"{MIN_NOTES} or more notes", lambda r: len(note_ids(r.window)) >= MIN_NOTES),
        ("every bar fills 4 beats", lambda r: bars_filled(r.window)),
        ("not a known mislabeled copy", lambda r: int(r.window_id) not in exclude),
    ):
        df = df[[keep(r) for r in df.itertuples(index=False)]]
        last = counts[-1]
        now = {"after": name, "windows": len(df), "songs": df["song_id"].nunique()}
        now["windows_removed"] = last["windows"] - now["windows"]
        now["songs_removed"] = last["songs"] - now["songs"]
        counts.append(now)
    return df.reset_index(drop=True), counts


def round_robin(df: pd.DataFrame, rng: np.random.Generator) -> list[int]:
    """All window IDs, one per song in turn, in random order: as even across songs as possible."""
    queues = []
    for _, ids in sorted((s, sorted(g["window_id"].astype(int))) for s, g in df.groupby("song_id")):
        queues.append([ids[i] for i in rng.permutation(len(ids))])
    out: list[int] = []
    while queues:
        out += [queues[i].pop() for i in rng.permutation(len(queues))]
        queues = [q for q in queues if q]
    return out


def load_windows(clean: Path, split: str) -> pd.DataFrame:
    ids = set(read_json(Path(clean) / "splits.json")["window_ids"][split])
    df = pd.read_parquet(Path(clean) / "plagiarized_windows.parquet")
    df = df[df["window_id"].isin(ids)].sort_values("window_id").reset_index(drop=True)
    return df.assign(window_id=df["window_id"].astype(int), song_id=df["song_id"].astype(str))


def choose_queries(test: pd.DataFrame, val: pd.DataFrame, n: int = N_QUERIES) -> dict[str, Any]:
    """The query IDs, the order in which hosts are tried, and the filter counts."""
    queries, q_counts = eligible_windows(test, MISLABELED)
    hosts, h_counts = eligible_windows(val)
    rng = np.random.default_rng(SEED)
    chosen = round_robin(queries, rng)[:n]
    per_song = queries.set_index("window_id").loc[chosen, "song_id"].value_counts()
    return {
        "enough": len(chosen) == n and len(hosts) >= n,
        "queries": chosen,
        "host_order": round_robin(hosts, rng),
        "query_counts": q_counts,
        "host_counts": h_counts,
        "songs_used": int(len(per_song)),
        "windows_per_song": {int(k): int(v) for k, v in per_song.value_counts().sort_index().items()},
    }


# ----------------------------------------------------------------------
# Edits. Each returns the copy and a record of what was changed.
# ----------------------------------------------------------------------


def key_plan(w: Window, window_id: int) -> dict[int, int]:
    """Signed shift for 2 and 5 semitones, in the same direction whenever both fit."""
    pitches = [w[i]["pitch"] for i in note_ids(w)]

    def fits(shift: int) -> bool:
        return min(pitches) + shift >= 0 and max(pitches) + shift <= 127

    first = int(rng_for(window_id, "key").choice([-1, 1]))
    both = [d for d in (first, -first) if all(fits(d * k) for k in KEYS)]
    if both:
        return {k: both[0] * k for k in KEYS}
    return {k: d * k for k in KEYS for d in (-first, first) if fits(d * k)}


def shift_key(w: Window, semitones: int) -> Window:
    return [_el(e["onset"], e["duration"], e["pitch"] + semitones if e["pitch"] >= 0 else -1) for e in w]


def pitch_plan(w: Window, window_id: int) -> list[tuple[int, int]]:
    """Notes in random order, each with its shift of 1 to 4 semitones."""
    rng = rng_for(window_id, "pitch")
    plan = []
    for i in rng.permutation(note_ids(w)):
        options = [s for s in (-4, -3, -2, -1, 1, 2, 3, 4) if 0 <= w[i]["pitch"] + s <= 127]
        plan.append((int(i), int(rng.choice(options))))
    return plan


def change_pitches(w: Window, plan: list[tuple[int, int]]) -> Window:
    shifts = dict(plan)
    return [_el(e["onset"], e["duration"], e["pitch"] + shifts.get(i, 0)) for i, e in enumerate(w)]


def change_rhythm(w: Window, chosen: dict[int, float]) -> tuple[Window, list[int]] | None:
    """Give the chosen notes new lengths. The next unchosen element absorbs the difference.

    Returns the copy and the elements that absorbed, or None if something would get too short.
    """
    out, absorbed, moved = [], [], 0.0
    for i, e in enumerate(w):
        start = e["onset"] + moved
        if i in chosen:
            length = e["duration"] * chosen[i]
            if length < MIN_CHANGE - 1e-9 or abs(length - e["duration"]) < MIN_CHANGE - 1e-9:
                return None
            moved += length - e["duration"]
        else:
            length = e["duration"] - moved
            if abs(moved) > 1e-9:
                if length < (MIN_CHANGE if e["pitch"] >= 0 else MIN_REST) - 1e-9:
                    return None
                absorbed.append(i)
            moved = 0.0
        out.append(_el(start, length, e["pitch"]))
    return None if abs(moved) > 1e-9 else (out, absorbed)


def rhythm_plan(w: Window, window_id: int, target: int) -> list[tuple[int, float]]:
    """Notes in random order with their multipliers. The first n notes work for every n."""
    rng = rng_for(window_id, "rhythm")
    waiting = [int(i) for i in rng.permutation(note_ids(w))]
    plan: list[tuple[int, float]] = []
    added = True
    while added and len(plan) < target:
        added, later = False, []
        for i in waiting:
            fits = None
            if len(plan) < target:
                for m in rng.permutation(MULTIPLIERS):
                    if change_rhythm(w, {**dict(plan), i: float(m)}) is not None:
                        fits = float(m)
                        break
            if fits is None:
                later.append(i)
            else:
                plan.append((i, fits))
                added = True
        waiting = later
    return plan


def shift_time(w: Window, delay: float) -> tuple[Window, dict[str, Any]]:
    """Add one rest at the start and cut what runs past 8 bars."""
    out, cut, shortened = [_el(0.0, delay, -1)], [], []
    for i, e in enumerate(w):
        start, end = e["onset"] + delay, e["onset"] + e["duration"] + delay
        if start >= WINDOW - 1e-3:
            cut.append(i)
            continue
        if end > WINDOW + 1e-6:
            shortened.append(i)
        out.append(_el(start, min(end, WINDOW) - start, e["pitch"]))
    if not note_ids(out):
        raise Skip("no notes left after the delay")
    return out, {
        "delay": delay,
        "cut": cut,
        "shortened": shortened,
        "notes_cut": sum(w[i]["pitch"] >= 0 for i in cut),
    }


def notes_per_bar(w: Window) -> np.ndarray:
    return np.bincount([bar_of(w[i]) for i in note_ids(w)], minlength=BARS)


def span_plan(w: Window, window_id: int) -> dict[int, int]:
    """First copied bar for 2, 4 and 6 bars, each span inside the longer one."""
    per_bar = notes_per_bar(w)

    def ok(size: int, start: int) -> bool:
        return per_bar[start : start + size].sum() >= NOTES_PER_BAR * size

    rng = rng_for(window_id, "partial")
    for sizes in ((6, 4, 2), (4, 2), (2,)):
        chains: list[tuple[int, ...]] = [()]
        for size in sizes:
            chains = [
                (*c, s)
                for c in chains
                for s in range(BARS - size + 1)
                if ok(size, s) and (not c or c[-1] <= s <= c[-1] + 2)
            ]
        if chains:
            return dict(zip(sizes, chains[int(rng.integers(len(chains)))]))
    return {}


def paste_bars(w: Window, host: Window, size: int, start: int, to: int) -> Window:
    """Replace `size` bars of the host, from bar `to`, with the bars of `w` from bar `start`."""
    out = [e for e in host if bar_of(e) < to]
    move = (to - start) * BAR
    out += [_el(e["onset"] + move, e["duration"], e["pitch"]) for e in w if start <= bar_of(e) < start + size]
    return out + [e for e in host if bar_of(e) >= to + size]


def moved_start(host: Window, start: int, window_id: int) -> int | None:
    """A random other starting bar for the 4 copied bars that leaves host notes outside them."""
    options = [s for s in range(BARS - 4 + 1) if s != start and host_notes_outside(host, 4, s)]
    return int(rng_for(window_id, "moved").choice(options)) if options else None


def host_notes_outside(host: Window, size: int, to: int) -> int:
    per_bar = notes_per_bar(host)
    return int(per_bar.sum() - per_bar[to : to + size].sum())


def host_fits(host: Window, spans: dict[int, int], window_id: int) -> bool:
    if not all(host_notes_outside(host, size, s) for size, s in spans.items()):
        return False
    return 4 not in spans or moved_start(host, spans[4], window_id) is not None


# ----------------------------------------------------------------------
# All conditions for one query
# ----------------------------------------------------------------------


def build_query(
    w: Window, control: Window, method: str, k: int, window_id: int,
    host: Window | None, host_id: int | None, spans: dict[int, int],
) -> list[dict[str, Any]]:  # fmt: skip
    """One row per condition: the copy and what was changed, or the reason it was skipped."""
    rows = []

    def add(name: str, make: Any) -> None:
        row = {"window_id": window_id, "condition": name, "number": NUMBER[name], "skipped": ""}
        try:
            copy, changes = make()
        except Skip as reason:
            copy, changes, row["skipped"] = [], {}, str(reason)
        partial = name.startswith("partial") and not row["skipped"]
        rows.append({**row, "host_window_id": host_id if partial else -1, "elements": copy, "changes": json.dumps(changes)})

    n = len(note_ids(w))
    keys = key_plan(w, window_id)
    pitches = pitch_plan(w, window_id)
    rhythm = rhythm_plan(w, window_id, level_count(n, max(LEVELS)))

    add("control", lambda: (control, {"method": method, "k": k}))

    def key(size: int) -> Any:
        if size not in keys:
            raise Skip("key change leaves pitches 0-127")
        return shift_key(w, keys[size]), {"semitones": keys[size]}

    def pitch(level: int) -> Any:
        plan = pitches[: level_count(n, level)]
        return change_pitches(w, plan), {"notes": plan}

    def rhythms(level: int) -> Any:
        need = level_count(n, level)
        if len(rhythm) < need:
            raise Skip("too few notes can change length")
        copy, absorbed = change_rhythm(w, dict(rhythm[:need]))  # type: ignore[misc]
        return copy, {"notes": rhythm[:need], "absorbed": absorbed}

    def partial(size: int, moved: bool = False) -> Any:
        if size not in spans:
            raise Skip(f"no {size} bars with {NOTES_PER_BAR} notes per bar")
        start = spans[size]
        to = moved_start(host, start, window_id) if moved else start
        return paste_bars(w, host, size, start, to), {"bars": size, "from_bar": start, "to_bar": to}

    def combined() -> Any:
        if 5 not in keys:
            raise Skip("key change leaves pitches 0-127")
        plan = pitches[: level_count(n, 25)]
        copy = shift_key(change_pitches(w, plan), keys[5])
        if any(not 0 <= copy[i]["pitch"] <= 127 for i in note_ids(w)):
            raise Skip("key and pitch change together leave pitches 0-127")
        return copy, {"semitones": keys[5], "notes": plan}

    for size in KEYS:
        add(f"key_{size}", lambda size=size: key(size))
    for level in LEVELS:
        add(f"pitch_{level}", lambda level=level: pitch(level))
    for level in LEVELS:
        add(f"rhythm_{level}", lambda level=level: rhythms(level))
    for delay in DELAYS:
        add(f"shift_{delay:g}", lambda delay=delay: shift_time(w, delay))
    for size in SPANS:
        add(f"partial_{size}", lambda size=size: partial(size))
    add("combined", combined)
    add("partial_4_moved", lambda: partial(4, moved=True))
    return rows


def build_all(test: pd.DataFrame, val: pd.DataFrame, chosen: dict[str, Any]) -> pd.DataFrame:
    """Every condition for every query. Each query gets the first unused host that fits."""
    source = test.set_index("window_id")
    host_of = {int(r.window_id): as_window(r.orig_elements) for r in val.itertuples(index=False)}
    unused = list(chosen["host_order"])
    rows = []
    for window_id in chosen["queries"]:
        r = source.loc[window_id]
        w = as_window(r["orig_elements"])
        spans = span_plan(w, window_id)
        host_id = None
        if spans:
            host_id = next((h for h in unused if host_fits(host_of[h], spans, window_id)), None)
            if host_id is None:
                raise RuntimeError(f"STOP: no host window left for query {window_id}")
            unused.remove(host_id)
        rows += build_query(
            w, as_window(r["plag_elements"]), str(r["method"]), int(r["k"]), window_id,
            host_of.get(host_id), host_id, spans,
        )  # fmt: skip
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Checks: rebuilt from the saved record, without using the edit functions
# ----------------------------------------------------------------------


def _same(a: Window, b: Window) -> bool:
    return len(a) == len(b) and all(
        x["pitch"] == y["pitch"]
        and abs(x["onset"] - y["onset"]) < 1e-5
        and abs(x["duration"] - y["duration"]) < 1e-5
        for x, y in zip(a, b)
    )


def _bars(w: Window, first: int, size: int) -> list[tuple[float, float, int]]:
    """Contents of some bars, with onsets counted from the first of them."""
    low, high = first * BAR - 1e-5, (first + size) * BAR - 1e-5
    return [(e["onset"] - first * BAR, e["duration"], e["pitch"]) for e in w if low <= e["onset"] < high]


def _same_bars(a: list[tuple[float, float, int]], b: list[tuple[float, float, int]]) -> bool:
    """Same pitches, with onsets and lengths equal to 0.00001 beat. Rounding first would give false alarms."""
    return len(a) == len(b) and all(
        x[2] == y[2] and abs(x[0] - y[0]) < 1e-5 and abs(x[1] - y[1]) < 1e-5 for x, y in zip(a, b)
    )


def problem(row: dict[str, Any], w: Window, control: Window, host: Window | None) -> str:
    """Why this copy is not exactly what its label says. Empty if it is."""
    name, copy, ch = row["condition"], row["elements"], json.loads(row["changes"])
    if name == "control":
        return "" if _same(copy, control) else "not the existing copy"
    if _same(copy, w):
        return "same as the original"
    if any(not (e["pitch"] == -1 or 0 <= e["pitch"] <= 127) or e["duration"] <= 0 for e in copy):
        return "bad pitch or length"
    now = 0.0
    for e in copy:
        if abs(e["onset"] - now) > TOLERANCE:
            return "gap or overlap"
        now = e["onset"] + e["duration"]
    if abs(now - WINDOW) > TOLERANCE + 1e-6:
        return "does not last 8 bars"

    kind, _, size = name.partition("_")
    same_times = len(copy) == len(w) and all(
        a["onset"] == b["onset"] and a["duration"] == b["duration"] for a, b in zip(copy, w)
    )
    n = len(note_ids(w))
    if kind in ("key", "pitch", "combined"):
        if not same_times:
            return "timing changed"
        key = ch.get("semitones", 0)
        if kind != "pitch" and abs(key) != (int(size) if kind == "key" else 5):
            return "wrong key change"
        shifts = {i: s for i, s in ch.get("notes", [])}
        if kind != "key":
            if len(shifts) != level_count(n, int(size or 25)):
                return "wrong number of notes"
            if any(not 1 <= abs(s) <= 4 for s in shifts.values()):
                return "wrong size of pitch change"
        for i, (a, b) in enumerate(zip(w, copy)):
            want = -1 if a["pitch"] < 0 else a["pitch"] + key + shifts.get(i, 0)
            if b["pitch"] != want:
                return "unrecorded pitch change"
    elif kind == "rhythm":
        chosen, absorbed = {i: m for i, m in ch["notes"]}, set(ch["absorbed"])
        if [e["pitch"] for e in copy] != [e["pitch"] for e in w]:
            return "pitches changed"
        if len(chosen) != level_count(n, int(size)) or absorbed & set(chosen):
            return "wrong number of notes"
        for i, (a, b) in enumerate(zip(w, copy)):
            if i in chosen:
                longer = b["duration"] / a["duration"]
                if a["pitch"] < 0 or chosen[i] not in MULTIPLIERS or abs(longer - chosen[i]) > 1e-3:
                    return "wrong new length"
                if abs(b["duration"] - a["duration"]) < MIN_CHANGE - 1e-5:
                    return "change too small"
            elif i in absorbed:
                if abs((a["onset"] + a["duration"]) - (b["onset"] + b["duration"])) > 1e-5:
                    return "a later note moved"
            elif a != b:
                return "unrecorded change"
    elif kind == "shift":
        delay = float(size)
        if copy[0] != _el(0, delay, -1):
            return "no rest at the start"
        kept = [e for i, e in enumerate(w) if i not in set(ch["cut"])]
        if len(kept) != len(copy) - 1 or any(
            a["pitch"] != b["pitch"]
            or abs(b["onset"] - a["onset"] - delay) > 1e-5
            or abs(b["duration"] - min(a["duration"], WINDOW - a["onset"] - delay)) > 1e-5
            for a, b in zip(kept, copy[1:])
        ):
            return "more than a delay"
        if any(w[i]["onset"] + delay < WINDOW - 1e-3 - 1e-6 for i in ch["cut"]):
            return "cut too much"
    else:
        size, start, to = ch["bars"], ch["from_bar"], ch["to_bar"]
        copied = _bars(w, start, size)
        if size != int(name.split("_")[1]) or (to != start) != name.endswith("moved"):
            return "wrong size or place"
        if not _same_bars(_bars(copy, to, size), copied):
            return "copied bars differ from the original"
        if not _same_bars(_bars(copy, 0, to), _bars(host, 0, to)) or not _same_bars(
            _bars(copy, to + size, 8), _bars(host, to + size, 8)
        ):
            return "other bars differ from the host"
        if sum(p >= 0 for *_, p in copied) < NOTES_PER_BAR * size:
            return "too few copied notes"
        if not any(p >= 0 for *_, p in _bars(host, 0, to) + _bars(host, to + size, 8)):
            return "no host notes left"
    return ""


def nesting_problems(copies: pd.DataFrame) -> list[str]:
    """Levels must contain each other, and related conditions must share their choices."""
    bad = []
    for wid, g in copies[copies["skipped"] == ""].groupby("window_id"):
        ch = {c: json.loads(x) for c, x in zip(g["condition"], g["changes"])}
        for kind in ("pitch", "rhythm"):
            levels = [ch[f"{kind}_{p}"]["notes"] for p in LEVELS if f"{kind}_{p}" in ch]
            if any(b[: len(a)] != a for a, b in zip(levels, levels[1:])):
                bad.append(f"{wid}: {kind} levels are not nested")
        spans = [ch[f"partial_{s}"] for s in SPANS if f"partial_{s}" in ch]
        for a, b in zip(spans, spans[1:]):
            if not b["from_bar"] <= a["from_bar"] <= a["from_bar"] + a["bars"] <= b["from_bar"] + b["bars"]:
                bad.append(f"{wid}: copied bars are not nested")
        if "partial_4_moved" in ch and ch["partial_4_moved"]["from_bar"] != ch["partial_4"]["from_bar"]:
            bad.append(f"{wid}: the moved copy uses other bars")
        if "combined" in ch and (
            ch["combined"]["semitones"] != ch["key_5"]["semitones"] or ch["combined"]["notes"] != ch["pitch_25"]["notes"]
        ):
            bad.append(f"{wid}: combined is not key 5 plus pitch 25%")
        hosts = set(g.loc[g["host_window_id"] >= 0, "host_window_id"])
        if len(hosts) > 1:
            bad.append(f"{wid}: more than one host")
    hosts = copies[copies["host_window_id"] >= 0].groupby("host_window_id")["window_id"].nunique()
    return bad + [f"host {h} used twice" for h in hosts[hosts > 1].index]


def check_copies(copies: pd.DataFrame, test: pd.DataFrame, val: pd.DataFrame, chosen: dict[str, Any]) -> dict[str, Any]:
    originals = {int(r.window_id): r for r in test.itertuples(index=False)}
    hosts = {int(r.window_id): r for r in val.itertuples(index=False)}
    bad = []
    for row in copies[copies["skipped"] == ""].to_dict("records"):
        r, host_id = originals[row["window_id"]], row["host_window_id"]
        host = as_window(hosts[host_id].orig_elements) if host_id >= 0 else None
        why = problem(
            {**row, "elements": as_window(row["elements"])}, as_window(r.orig_elements), as_window(r.plag_elements), host
        )
        if host_id >= 0 and hosts[host_id].song_id == r.song_id:
            why = "host is from the same song"
        if why:
            bad.append(f"window {row['window_id']}, {row['condition']}: {why}")
    nested = nesting_problems(copies)
    per_query = copies.groupby("window_id")["condition"].apply(list)
    complete = sorted(per_query.index) == sorted(chosen["queries"]) and all(c == list(CONDITIONS) for c in per_query)
    return {
        "each copy differs only as its label says": {"passed": not bad, "problems": bad[:20]},
        "levels are nested and hosts used once": {"passed": not nested, "problems": nested[:20]},
        "every query has all 16 rows, built or skipped": {"passed": bool(complete), "problems": []},
    }


# ----------------------------------------------------------------------
# Distances and counts
# ----------------------------------------------------------------------


def _tokens(windows: list[Window], kind: str) -> list[list[Any]]:
    if kind == "raw notes":
        return [tokenize_elements(w, "A_round_001") for w in windows]
    return [elements_to_intervals(w, min_notes=1) or [] for w in windows]


def distances(copies: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """For every copy: edits and similarity to its original and to the closest window of a wrong song."""
    pool = [as_window(e) for e in test["orig_elements"]]
    pool_songs = test["song_id"].astype(str).to_numpy()
    row_of = {int(w): i for i, w in enumerate(test["window_id"])}
    built = copies[copies["skipped"] == ""]
    out = []
    for kind in ("raw notes", "pitch steps"):
        pool_tokens = _tokens(pool, kind)
        for name in CONDITIONS:
            part = built[built["condition"] == name]
            if not len(part):
                continue
            tokens = _tokens([as_window(e) for e in part["elements"]], kind)
            a, b = _encode_seqs_to_strings(tokens, pool_tokens)
            edits = process.cdist(a, b, scorer=Levenshtein.distance, workers=-1, dtype=np.int32)
            longer = np.maximum(np.array([len(x) for x in a])[:, None], np.array([len(x) for x in b])[None, :])
            sim = np.where(longer > 0, 1.0 - edits / np.maximum(longer, 1), 0.0)
            for n, wid in enumerate(part["window_id"].astype(int)):
                own = row_of[wid]
                wrong = np.flatnonzero(pool_songs != pool_songs[own])
                best = sim[n, wrong].max()
                out.append(
                    {
                        "tokens": kind, "condition": name, "window_id": wid,
                        "edits_original": int(edits[n, own]), "sim_original": float(sim[n, own]),
                        "edits_wrong_song": int(edits[n, wrong][sim[n, wrong] == best].min()),
                        "sim_wrong_song": float(best),
                    }  # fmt: skip
                )
    return pd.DataFrame(out)


def summarize(copies: pd.DataFrame, dist: pd.DataFrame, test: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    original = {int(r.window_id): as_window(r.orig_elements) for r in test.itertuples(index=False)}
    ids = copies["window_id"].unique()
    pitches = {int(i): len({original[int(i)][j]["pitch"] for j in note_ids(original[int(i)])}) for i in ids}
    pictures = {int(i): render_from_config(original[int(i)], config) for i in ids}
    conditions = []
    for name in CONDITIONS:
        part = copies[copies["condition"] == name]
        built = part[part["skipped"] == ""]
        row: dict[str, Any] = {
            "number": NUMBER[name], "condition": name, "built": len(built), "skipped": len(part) - len(built),
            "skip_reasons": {str(k): int(v) for k, v in part.loc[part["skipped"] != "", "skipped"].value_counts().items()},
            "with_1_or_2_pitches": int(sum(pitches[int(i)] <= 2 for i in built["window_id"])),
            "same_picture": int(sum(
                np.array_equal(render_from_config(as_window(e), config), pictures[int(i)])
                for i, e in zip(built["window_id"], built["elements"])
            )),
        }  # fmt: skip
        changes = [json.loads(c) for c in built["changes"]]
        if name.startswith("shift"):
            row["copies_that_lost_notes"] = sum(c["notes_cut"] > 0 for c in changes)
        if name.startswith("rhythm"):
            row["mean_other_notes_absorbing"] = float(np.mean([
                sum(original[int(i)][j]["pitch"] >= 0 for j in c["absorbed"]) for i, c in zip(built["window_id"], changes)
            ])) if changes else None  # fmt: skip
        for kind in ("raw notes", "pitch steps"):
            d = dist[(dist["tokens"] == kind) & (dist["condition"] == name)]
            row[kind] = None if not len(d) else {
                "median_edits_original": float(d["edits_original"].median()),
                "median_sim_original": float(d["sim_original"].median()),
                "median_edits_wrong_song": float(d["edits_wrong_song"].median()),
                "median_sim_wrong_song": float(d["sim_wrong_song"].median()),
                "percent_wrong_song_closer": 100.0 * float((d["sim_wrong_song"] > d["sim_original"]).mean()),
                "percent_equally_close": 100.0 * float((d["sim_wrong_song"] == d["sim_original"]).mean()),
            }  # fmt: skip
        conditions.append(row)
    built_per_query = copies[copies["skipped"] == ""].groupby("window_id").size()
    return {
        "queries": int(len(ids)),
        "queries_with_1_or_2_pitches": int(sum(p <= 2 for p in pitches.values())),
        "queries_with_all_16_copies": int((built_per_query == len(CONDITIONS)).sum()),
        "conditions": conditions,
    }


# ----------------------------------------------------------------------
# Report and piano rolls
# ----------------------------------------------------------------------


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return lines + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows] + [""]


def selection_report(c: dict[str, Any]) -> str:
    out = []
    for title, counts in (("Queries (test)", c["query_counts"]), ("Hosts (validation)", c["host_counts"])):
        out += [f"**{title}**", ""]
        out += _table(["After", "Windows", "Removed", "Songs", "Songs removed"],
                      [[r["after"], r["windows"], r.get("windows_removed", "-"), r["songs"], r.get("songs_removed", "-")]
                       for r in counts])  # fmt: skip
    spread = ", ".join(f"{v} songs with {k}" for k, v in c["windows_per_song"].items())
    return "\n".join([*out, f"Chosen: {len(c['queries'])} queries from {c['songs_used']} songs ({spread} windows).", ""])


def report(chosen: dict[str, Any], s: dict[str, Any], checks: dict[str, Any]) -> str:
    out = ["# Phase 2 step 2: harder copies", "", "No CNN scoring. The conditions were fixed before this ran.", "",
           "## Queries and hosts", "", selection_report(chosen),
           f"Queries with 1-2 different pitches: {s['queries_with_1_or_2_pitches']}. "
           f"Queries with all 16 copies: {s['queries_with_all_16_copies']}.", "",
           "## Checks", "", *[f"- {'PASS' if c['passed'] else 'STOP'}: {k}" for k, c in checks.items()], "",
           "## Copies built and skipped", ""]  # fmt: skip
    out += _table(["#", "Condition", "Built", "Skipped", "Reasons", "1-2 pitches", "Same picture as original"],
                  [[c["number"], c["condition"], c["built"], c["skipped"],
                    "; ".join(f"{k}: {v}" for k, v in c["skip_reasons"].items()) or "-",
                    c["with_1_or_2_pitches"], c["same_picture"]] for c in s["conditions"]])  # fmt: skip
    for c in s["conditions"]:
        if "copies_that_lost_notes" in c:
            out.append(f"- {c['condition']}: {c['copies_that_lost_notes']} copies lost notes at the end.")
        if c.get("mean_other_notes_absorbing") is not None:
            out.append(f"- {c['condition']}: {c['mean_other_notes_absorbing']:.2f} other notes per copy absorbed a change.")
    out.append("")
    for kind in ("raw notes", "pitch steps"):
        out += [f"## Edit distance on {kind}", "",
                "Medians, as edits (similarity). The wrong song is the closest window of any other song in the clean test set.", ""]  # fmt: skip
        out += _table(["#", "Condition", "To the original", "To the closest wrong song", "% wrong song closer", "% equally close"],
                      [[c["number"], c["condition"],
                        f"{d['median_edits_original']:g} ({d['median_sim_original']:.3f})",
                        f"{d['median_edits_wrong_song']:g} ({d['median_sim_wrong_song']:.3f})",
                        f"{d['percent_wrong_song_closer']:.1f}", f"{d['percent_equally_close']:.1f}"]
                       for c in s["conditions"] if (d := c[kind])])  # fmt: skip
    out += ["## Limits", "",
            "- Time shift: rests and notes are not re-split at the new bar lines. This is a best case for edit distance on raw notes.",
            "- Partial copies in conditions 12-14 stay at their original position. This is a best case for the CNN.",
            "- Windows with bars that do not fill 4 beats are left out.",
            "- `control` copies are the existing ones, so `remove` copies are shorter than 8 bars.",
            "- Conditions skip different queries. Compare them on the queries that have all 16 copies.",
            ""]  # fmt: skip
    return "\n".join(out)


def marks(row: dict[str, Any], w: Window) -> dict[str, set[int]]:
    """Which notes to color, in the original and in the copy."""
    name, copy, ch = row["condition"], row["elements"], json.loads(row["changes"])
    none: dict[str, set[int]] = {"original": set(), "copy": set(), "absorbed": set()}
    if name == "control":
        a, b = ({(e["onset"], e["duration"], e["pitch"]) for e in x} for x in (w, copy))
        none["original"] = {i for i, e in enumerate(w) if (e["onset"], e["duration"], e["pitch"]) not in b}
        none["copy"] = {i for i, e in enumerate(copy) if (e["onset"], e["duration"], e["pitch"]) not in a}
    elif name.startswith("key"):
        none["original"] = none["copy"] = set(range(len(w)))
    elif name.startswith("shift"):
        none["original"] = set(ch["cut"]) | set(ch["shortened"])
        first = len(copy) - len(ch["shortened"])
        none["copy"] = set(range(first, len(copy)))
    elif "notes" in ch:
        none["original"] = none["copy"] = {i for i, _ in ch["notes"]}
        none["absorbed"] = set(ch.get("absorbed", []))
    return none


def choose_examples(copies: pd.DataFrame, k: int = 2) -> dict[str, list[int]]:
    out = {}
    for name in CONDITIONS:
        ids = sorted(copies.loc[(copies["condition"] == name) & (copies["skipped"] == ""), "window_id"].astype(int))
        rng = np.random.default_rng([SEED, NUMBER[name]])
        out[name] = [ids[i] for i in rng.permutation(len(ids))[:k]]
    return out


def plot_examples(
    copies: pd.DataFrame, test: pd.DataFrame, examples: dict[str, list[int]], names: tuple[str, ...],
    out_png: Path, config: dict[str, Any],
) -> None:  # fmt: skip
    """Original above copy, two examples side by side per condition. Uses the CNN's own pictures."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    black, changed, side, from_original, from_host = "#222222", "#D55E00", "#0072B2", "#CDE8D8", "#E4E4E4"
    source = test.set_index("window_id")
    rows_of = {(int(r["window_id"]), r["condition"]): r for r in copies.to_dict("records")}
    fig, axes = plt.subplots(2 * len(names), 2, figsize=(15, 4.0 * len(names) + 0.8), squeeze=False)

    def draw(ax: Any, w: Window, red: set[int], blue: set[int], title: str) -> list[int]:
        picture = np.full((128, 320, 3), 1.0)
        shown = np.zeros((128, 320), dtype=bool)
        for color, keep in ((black, None), (side, blue), (changed, red)):
            part = w if keep is None else [e for i, e in enumerate(w) if i in keep]
            cells = render_from_config(part, config) > 0
            picture[cells] = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
            shown |= cells
        ax.imshow(np.dstack([picture, shown.astype(float)])[::-1], origin="lower", aspect="auto", interpolation="nearest", zorder=2)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xticks(range(0, 321, 40), [str(b) for b in range(1, 9)] + [""], fontsize=7)
        ax.grid(axis="x", color="#BBBBBB", linewidth=0.5, zorder=1)
        ax.set_xlim(0, 320)
        ax.tick_params(labelsize=7)
        return [e["pitch"] for e in w if e["pitch"] >= 0]

    for n, name in enumerate(names):
        for col in range(2):
            top, bottom = axes[2 * n][col], axes[2 * n + 1][col]
            if col >= len(examples[name]):
                top.axis("off")
                bottom.axis("off")
                continue
            wid = examples[name][col]
            row = rows_of[wid, name]
            row = {**row, "elements": as_window(row["elements"])}
            w, ch, m = as_window(source.loc[wid, "orig_elements"]), json.loads(row["changes"]), marks(row, as_window(source.loc[wid, "orig_elements"]))
            detail = {
                "control": lambda: f"{ch['method']}, k={ch['k']}",
                "key": lambda: f"{ch['semitones']:+d} semitones",
                "combined": lambda: f"all notes {ch['semitones']:+d}, colored notes also changed pitch",
                "pitch": lambda: f"{len(ch['notes'])} notes changed",
                "rhythm": lambda: f"{len(ch['notes'])} notes changed",
                "shift": lambda: f"+{ch['delay']:g} beats, {ch['notes_cut']} notes cut",
                "partial": lambda: f"original bars {ch['from_bar'] + 1}-{ch['from_bar'] + ch['bars']}, placed at bars "
                                   f"{ch['to_bar'] + 1}-{ch['to_bar'] + ch['bars']} of host {row['host_window_id']}",
            }[name.split("_")[0]]()  # fmt: skip
            pitches = draw(top, w, m["original"], m["absorbed"], f"{NUMBER[name]}. {name} | original {wid}")
            pitches += draw(bottom, row["elements"], m["copy"], m["absorbed"], f"copy: {detail}")
            if name.startswith("partial"):
                width = 40 * ch["bars"]
                top.axvspan(40 * ch["from_bar"], 40 * ch["from_bar"] + width, color=from_original, zorder=0)
                bottom.axvspan(0, 320, color=from_host, zorder=0)
                bottom.axvspan(40 * ch["to_bar"], 40 * ch["to_bar"] + width, color=from_original, zorder=0.5)
            for ax in (top, bottom):
                ax.set_ylim(min(pitches) - 2.5, max(pitches) + 2.5)
                ax.set_ylabel("pitch", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("bar", fontsize=8)
    fig.legend(
        handles=[Patch(color=black, label="unchanged note"), Patch(color=changed, label="changed, cut or shortened note"),
                 Patch(color=side, label="note that absorbed a rhythm change"),
                 Patch(color=from_original, label="bars from the original"), Patch(color=from_host, label="bars from the host")],
        loc="upper center", ncol=5, fontsize=9, frameon=False,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (4.0 * len(names) + 0.8)))
    _write_new(Path(out_png), lambda p: fig.savefig(p, dpi=100, format="png"))
    plt.close(fig)
