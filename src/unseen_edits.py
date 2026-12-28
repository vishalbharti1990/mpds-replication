"""Phase 2, step 5b: score edits that model 2 never trained on. No training.

The definitions and reading rules are fixed in `docs/decision_log.md` (step 5b). The 300
queries, the candidates and the simple methods are those of steps 3 and 5. Everything is
written to `results/phase2/step5b/`. An impossible edit is skipped with its reason.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src import hard_pairs as hp
from src import harder_copies as hc
from src import retrain as rt
from src import retrain_score as rs
from src import score_methods as sc
from src.dedup import _write_new, write_csv

# Fixed before building or scoring.
SPEED = 1.25
LEVELS = (10, 25)
MIN_SPLIT = 0.2  # a note must be this long, in beats, to be cut in half
OCTAVE = 12
UNSEEN = ("tempo_fast", "tempo_slow", "added_10", "added_25", "octave_25")
SEEN = ("partial_4_key_5",)
CONDITIONS = UNSEEN + SEEN
MAX_SKIPPED = 30
STREAM = {"added": 6, "octave": 7}  # step 2 used 1 to 5
LIGHT_METHODS = {"remove", "reverse", "switch", "transfer"}
CHECK_EPOCHS = (0, 15, 30, 45, 60)  # counted from 0, as in training
MODELS = ("2", "1b", "current")
POINTS = 15.0
HANDLES, PARTLY = 85.0, 50.0
EPS = 1e-9


def stem(condition: str) -> str:
    return f"{CONDITIONS.index(condition) + 1:02d}_{condition}"


def rng_for(window_id: int, edit: str) -> np.random.Generator:
    return np.random.default_rng([hc.SEED, int(window_id), STREAM[edit]])


# ----------------------------------------------------------------------
# Edits
# ----------------------------------------------------------------------


def change_tempo(w: hc.Window, factor: float) -> tuple[hc.Window, list[int]]:
    """Every start and length times `factor`, cut at 8 bars. Also returns the notes that were lost."""
    out, lost = [], []
    for i, e in enumerate(w):
        start, end = e["onset"] * factor, (e["onset"] + e["duration"]) * factor
        if start >= hc.WINDOW - 1e-3:
            if e["pitch"] >= 0:
                lost.append(i)
            continue
        out.append(hc._el(start, min(end, hc.WINDOW) - start, e["pitch"]))
    if not hc.note_ids(out):
        raise hc.Skip("no notes left")
    return out, lost


def added_plan(w: hc.Window, window_id: int) -> list[tuple[int, int]]:
    """Notes that can be cut in half, in random order, each with the pitch of the new note."""
    rng = rng_for(window_id, "added")
    plan = []
    for i in rng.permutation([i for i in hc.note_ids(w) if w[i]["duration"] >= MIN_SPLIT - EPS]):
        pitch = w[int(i)]["pitch"]
        options = [pitch + s for s in (-4, -3, -2, -1, 1, 2, 3, 4) if 0 <= pitch + s <= 127]
        plan.append((int(i), int(rng.choice(options))))
    return plan


def add_notes(w: hc.Window, plan: list[tuple[int, int]]) -> hc.Window:
    """The new note takes the second half of the chosen note, so nothing else moves."""
    new = dict(plan)
    out = []
    for i, e in enumerate(w):
        if i not in new:
            out.append(hc._el(e["onset"], e["duration"], e["pitch"]))
            continue
        half = e["duration"] / 2
        out += [hc._el(e["onset"], half, e["pitch"]), hc._el(e["onset"] + half, half, new[i])]
    return out


def octave_plan(w: hc.Window, window_id: int, notes: list[int]) -> list[tuple[int, int]]:
    rng = rng_for(window_id, "octave")
    return [(i, int(rng.choice([s for s in (-OCTAVE, OCTAVE) if 0 <= w[i]["pitch"] + s <= 127]))) for i in notes]


def build_query(w: hc.Window, window_id: int, step2: dict[str, dict[str, Any]], host: hc.Window) -> list[dict[str, Any]]:
    """One row per condition. `step2` holds this query's saved changes of pitch_25, key_5 and partial_4."""
    n = len(hc.note_ids(w))
    extra = added_plan(w, window_id)

    def tempo(factor: float) -> Any:
        copy, lost = change_tempo(w, factor)
        return copy, {"factor": factor, "lost": lost}

    def added(level: int) -> Any:
        need = hc.level_count(n, level)
        if len(extra) < need:
            raise hc.Skip("too few notes are long enough to cut in half")
        return add_notes(w, extra[:need]), {"notes": extra[:need]}

    def octave() -> Any:
        plan = octave_plan(w, window_id, [int(i) for i, _ in step2["pitch_25"]["notes"]])
        return hc.change_pitches(w, plan), {"notes": plan}

    def partial() -> Any:
        p, shift = step2["partial_4"], int(step2["key_5"]["semitones"])
        copy = hc.paste_bars(hc.shift_key(w, shift), host, p["bars"], p["from_bar"], p["to_bar"])
        return copy, {**p, "semitones": shift}

    makers = {
        "tempo_fast": lambda: tempo(1 / SPEED), "tempo_slow": lambda: tempo(SPEED),
        "added_10": lambda: added(10), "added_25": lambda: added(25),
        "octave_25": octave, "partial_4_key_5": partial,
    }  # fmt: skip
    rows = []
    for name in CONDITIONS:
        reason = ""
        try:
            copy, changes = makers[name]()
        except hc.Skip as e:
            copy, changes, reason = [], {}, str(e)
        rows.append({"window_id": int(window_id), "condition": name, "skipped": reason,
                     "host_window_id": step2["host"] if name in SEEN and not reason else -1,
                     "elements": copy, "changes": json.dumps(changes)})  # fmt: skip
    return rows


def _sources(step2_copies: pd.DataFrame, queries: list[int]) -> dict[int, dict[str, Any]]:
    """The saved step 2 changes that the new copies reuse."""
    part = rs.chosen_copies(step2_copies, queries)
    out: dict[int, dict[str, Any]] = {int(q): {} for q in queries}
    for r in part[part["condition"].isin(("pitch_25", "key_5", "partial_4"))].itertuples(index=False):
        out[int(r.window_id)][r.condition] = json.loads(r.changes)
        if r.condition == "partial_4":
            out[int(r.window_id)]["host"] = int(r.host_window_id)
    return out


def _windows_of(df: pd.DataFrame, ids: set[int]) -> dict[int, hc.Window]:
    return {int(w): hc.as_window(e) for w, e in zip(df["window_id"], df["orig_elements"]) if int(w) in ids}


def build_all(test: pd.DataFrame, val: pd.DataFrame, step2_copies: pd.DataFrame, queries: list[int]) -> pd.DataFrame:
    sources = _sources(step2_copies, queries)
    own, hosts = _windows_of(test, set(sources)), _windows_of(val, {s["host"] for s in sources.values()})
    return pd.DataFrame([r for q in sorted(sources) for r in build_query(own[q], q, sources[q], hosts[sources[q]["host"]])])


# ----------------------------------------------------------------------
# Checks: each copy against its label, without using the edit functions
# ----------------------------------------------------------------------


def problem(row: dict[str, Any], w: hc.Window, host: hc.Window, step2: dict[str, Any]) -> str:
    """Why this copy is not what its label says. Empty if it is."""
    name, copy, ch = row["condition"], hc.as_window(row["elements"]), json.loads(row["changes"])
    if hc._same(copy, w):
        return "same as the original"
    if any(not (e["pitch"] == -1 or 0 <= e["pitch"] <= 127) or e["duration"] <= 0 for e in copy):
        return "bad pitch or length"
    if any(e["onset"] + e["duration"] > hc.WINDOW + hc.TOLERANCE for e in copy):
        return "runs past 8 bars"
    notes = [i for i, e in enumerate(w) if e["pitch"] >= 0]

    if name.startswith("tempo"):
        ratio = 0.8 if name == "tempo_fast" else 1.25
        if [e["pitch"] for e in copy] != [e["pitch"] for e in w[: len(copy)]]:
            return "pitches changed"
        if any(abs(a["onset"] - ratio * b["onset"]) > 1e-4 for a, b in zip(copy, w)):
            return "wrong starts"
        if any(abs(a["duration"] - min(ratio * b["duration"], 32 - a["onset"])) > 1e-4 for a, b in zip(copy, w)):
            return "wrong lengths"
        return "" if all(ratio * e["onset"] >= 32 - 2e-3 for e in w[len(copy) :]) else "a note is missing"

    if name.startswith("added"):
        extra = len([e for e in copy if e["pitch"] >= 0]) - len(notes)
        want = max(1, int(len(notes) * int(name[-2:]) / 100 + 0.5))
        if extra != want or len(ch["notes"]) != want:
            return "wrong number of new notes"
        left = {(round(e["onset"], 4), e["pitch"]): e for e in copy}
        if any((round(e["onset"], 4), e["pitch"]) not in left for e in w):
            return "an original note moved"
        cut = {int(i): p for i, p in ch["notes"]}
        k = 0
        for i, e in enumerate(w):
            parts = copy[k : k + 1 + (i in cut)]
            k += len(parts)
            if abs(sum(p["duration"] for p in parts) - e["duration"]) > 1e-4:
                return "wrong lengths"
            if i in cut and (parts[1]["pitch"] != cut[i] or not 1 <= abs(cut[i] - e["pitch"]) <= 4 or e["duration"] < 0.2 - 1e-6):
                return "wrong new note"
        return ""

    if name == "octave_25":
        if [(e["onset"], e["duration"]) for e in copy] != [(e["onset"], e["duration"]) for e in w]:
            return "times changed"
        moved = {i: copy[i]["pitch"] - w[i]["pitch"] for i in range(len(w)) if copy[i]["pitch"] != w[i]["pitch"]}
        if set(moved) != {int(i) for i, _ in step2["pitch_25"]["notes"]}:
            return "not the notes of pitch_25"
        return "" if set(map(abs, moved.values())) == {12} else "not an octave"

    p, shift = step2["partial_4"], step2["key_5"]["semitones"]
    if abs(shift) != 5 or p["bars"] != 4 or p["from_bar"] != p["to_bar"] or int(row["host_window_id"]) != step2["host"]:
        return "not the bars, host or key of step 2"
    inside = [(a, b, q + shift if q >= 0 else q) for a, b, q in hc._bars(w, p["from_bar"], 4)]
    if not hc._same_bars(hc._bars(copy, p["to_bar"], 4), inside):
        return "wrong copied bars"
    outside = [b for b in range(hc.BARS) if not p["to_bar"] <= b < p["to_bar"] + 4]
    return "" if all(hc._same_bars(hc._bars(copy, b, 1), hc._bars(host, b, 1)) for b in outside) else "the host changed"


def check_copies(
    copies: pd.DataFrame, test: pd.DataFrame, val: pd.DataFrame, step2_copies: pd.DataFrame, queries: list[int], config: dict[str, Any]
) -> dict[str, Any]:  # fmt: skip
    """Check every copy, and count what was built, skipped, lost or invisible to the CNN."""
    sources = _sources(step2_copies, queries)
    own, hosts = _windows_of(test, set(sources)), _windows_of(val, {s["host"] for s in sources.values()})
    if sorted(zip(copies["window_id"], copies["condition"])) != sorted((q, c) for q in sources for c in CONDITIONS):
        raise ValueError("STOP: not one row per query and condition")
    problems, changes = [], {}
    for r in copies[copies["skipped"] == ""].to_dict("records"):
        q = int(r["window_id"])
        changes[q, r["condition"]] = json.loads(r["changes"])
        if why := problem(r, own[q], hosts[sources[q]["host"]], sources[q]):
            problems.append(f"{r['condition']} of {q}: {why}")
    for q in sources:
        few, many = ({tuple(x) for x in changes.get((q, f"added_{n}"), {}).get("notes", [])} for n in LEVELS)
        if many and not few <= many:
            problems.append(f"added notes of {q} are not nested")
    same = Counter(c for c, _ in sc.same_picture(copies, test, config))
    rows = []
    for c in CONDITIONS:
        part = copies[copies["condition"] == c]
        lost = [len(changes[q, c]["lost"]) / len(hc.note_ids(own[q])) for q in sources if "lost" in changes.get((q, c), {})]
        rows.append({
            "condition": c, "built": int((part["skipped"] == "").sum()), "skipped": int((part["skipped"] != "").sum()),
            "reasons": dict(Counter(part.loc[part["skipped"] != "", "skipped"])), "same_picture": same.get(c, 0),
            "notes_lost": 100 * float(np.mean(lost)) if lost else 0.0,
        })  # fmt: skip
    return {"passed": not problems, "problems": problems, "conditions": rows,
            "enough": all(r["skipped"] <= MAX_SKIPPED for r in rows)}  # fmt: skip


def copies_report(c: dict[str, Any]) -> str:
    rows = [[r["condition"], str(r["built"]), str(r["skipped"]), "; ".join(f"{k}: {n}" for k, n in r["reasons"].items()) or "-",
             str(r["same_picture"]), f"{r['notes_lost']:.1f}%"] for r in c["conditions"]]  # fmt: skip
    out = sc._markdown(["condition", "built", "skipped", "reasons", "same picture as the original", "notes cut off (average)"], rows)
    out += ["", "PASS  every copy is what its label says" if c["passed"] else f"STOP  {len(c['problems'])} problems: {c['problems'][:10]}"]
    if not c["enough"]:
        out.append(f"STOP  a condition skips more than {MAX_SKIPPED} queries")
    return "\n".join(out)


# ----------------------------------------------------------------------
# Were these edits really never in training?
# ----------------------------------------------------------------------


def tempo_ratio(copy: hc.Window, w: hc.Window) -> float | None:
    """The ratio if the copy is the whole melody faster or slower (in any key, its end may be cut)."""
    a, b = ([e for e in x if e["pitch"] >= 0] for x in (w, copy))
    m = len(b)
    if m < 4 or m > len(a) or m < 0.6 * len(a) or len({y["pitch"] - x["pitch"] for x, y in zip(a, b)}) != 1:
        return None
    if a[m - 1]["onset"] <= 0:
        return None
    ratio = b[-1]["onset"] / a[m - 1]["onset"]
    if abs(ratio - 1) <= 0.02 or any(abs(y["onset"] - ratio * x["onset"]) > 0.02 for x, y in zip(a, b)):
        return None
    return ratio if all(abs(y["duration"] - ratio * x["duration"]) <= 0.02 for x, y in zip(a[: m - 1], b)) else None


def octave_share(copy: hc.Window, w: hc.Window) -> float:
    """Share of notes that kept their time and moved exactly an octave."""
    if [(e["onset"], e["duration"]) for e in copy] != [(e["onset"], e["duration"]) for e in w]:
        return 0.0
    moved = sum(abs(x["pitch"] - y["pitch"]) == OCTAVE and min(x["pitch"], y["pitch"]) >= 0 for x, y in zip(copy, w))
    return moved / max(1, len(hc.note_ids(w)))


def _forbidden(copy: hc.Window, w: hc.Window) -> str:
    if len(hc.note_ids(copy)) > len(hc.note_ids(w)):
        return "added notes"
    return "whole-melody tempo change" if tempo_ratio(copy, w) is not None else ""


def _octaves(shares: list[float]) -> dict[str, Any]:
    s = np.array(shares)
    some = s[s > 0]
    return {"copies": len(s), "with_octave": len(some), "share_with_octave": 100 * len(some) / max(1, len(s)),
            "notes_affected": 100 * float(some.mean()) if len(some) else 0.0,
            "notes_affected_all": 100 * float(s.mean()) if len(s) else 0.0,
            "a_quarter_or_more": int((s >= 0.25).sum())}  # fmt: skip


def check_light(windows: hp.Windows, methods: list[str]) -> dict[str, Any]:
    """Every light copy of one split. These are all the copies that 1b saw, and a quarter of model 2's."""
    if set(methods) - LIGHT_METHODS:
        raise RuntimeError(f"STOP: unknown light edits {sorted(set(methods) - LIGHT_METHODS)}")
    found, shares = [], []
    for wid, w, copy in zip(windows.ids, windows.originals, windows.light):
        if why := _forbidden(copy, w):
            found.append(f"{why}, light copy of {wid}")
        shares.append(octave_share(copy, w))
    by = {m: _octaves([s for s, x in zip(shares, methods) if x == m]) for m in sorted(set(methods))}
    return {"found": found, "all light": _octaves(shares), **by}


def check_drawn(pairs: hp.PairSet, epochs: tuple[int, ...] = CHECK_EPOCHS, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Every copy that model 2 was shown in a few of its real epochs, as copies and as non-copies."""
    found, shares, kinds = [], [], Counter()
    for epoch in epochs:
        t = time.time()
        pairs.set_epoch(epoch)
        for index in range(len(pairs)):
            p = pairs.plan(index)
            c = p["copy"]
            if c is None:
                continue
            w = pairs.windows.originals[p["shown"]]
            copy = pairs.windows.light[p["shown"]] if c["kind"] == "light" else c["elements"]
            kinds[c["second"] and f"key + {c['second']}" or c["kind"]] += 1
            # In a partial copy the notes of the host come and go. Its copied bars must be exact.
            why = hp.copy_problem(pairs.windows, p["shown"], {**c, "elements": copy}, p["banned"])
            if not c["partial"]:
                why = why or _forbidden(copy, w)
                shares.append(octave_share(copy, w))
            else:
                shares.append(0.0)
            if why:
                found.append(f"{why}, {c['kind']} copy of {pairs.windows.ids[p['shown']]} in epoch {epoch + 1}")
        log(f"Epoch {epoch + 1}: checked in {time.time() - t:.0f} s")
    return {"found": found, "kinds": dict(kinds), "all copies": _octaves(shares)}


def training_report(light: dict[str, dict[str, Any]], drawn: dict[str, Any]) -> str:
    rows = [(f"{split}, {k}", v) for split, part in light.items() for k, v in part.items() if k != "found"]
    rows.append((f"model 2, all copies of {len(CHECK_EPOCHS)} epochs", drawn["all copies"]))
    out = sc._markdown(
        ["copies", "number", "with an octave jump", "notes affected in those", "notes affected over all", "a quarter of the notes or more"],
        [[k, f"{v['copies']:,}", f"{v['with_octave']:,} ({v['share_with_octave']:.2f}%)", f"{v['notes_affected']:.1f}%",
          f"{v['notes_affected_all']:.2f}%", f"{v['a_quarter_or_more']:,}"] for k, v in rows])  # fmt: skip
    total = sum(drawn["kinds"].values())
    out += ["", "Copies model 2 saw: " + ", ".join(f"{k} {100 * n / total:.1f}%" for k, n in sorted(drawn["kinds"].items()))]
    found = [x for part in (*light.values(), drawn) for x in part["found"]]
    out.append(f"STOP  found in training ({len(found)}): {found[:10]}" if found
               else "PASS  no whole-melody tempo change and no added notes in any checked training copy")  # fmt: skip
    return "\n".join(out)


# ----------------------------------------------------------------------
# Examples to check by eye
# ----------------------------------------------------------------------


def choose_examples(copies: pd.DataFrame, k: int = 2) -> dict[str, list[int]]:
    out = {}
    for n, name in enumerate(CONDITIONS, 1):
        ids = sorted(copies.loc[(copies["condition"] == name) & (copies["skipped"] == ""), "window_id"].astype(int))
        out[name] = [ids[i] for i in np.random.default_rng([hc.SEED, 100 + n]).permutation(len(ids))[:k]]
    return out


def _orange(name: str, w: hc.Window, copy: hc.Window, ch: dict[str, Any]) -> tuple[set[int], set[int], str]:
    """The notes to color on each side, and what was done in words."""
    if name.startswith("tempo"):
        word = "faster" if name == "tempo_fast" else "slower"
        text = f"1.25 times {word}. " + ("The end stays empty" if word == "faster" else f"Orange: {len(ch['lost'])} notes cut off")
        return set(ch["lost"]), set(), text
    if name.startswith("added"):
        cut = sorted(int(i) for i, _ in ch["notes"])
        return set(cut), {i + 1 + n for n, i in enumerate(cut)}, f"{len(cut)} new notes. Orange: notes cut in half (left), new notes (right)"
    if name == "octave_25":
        moved = {int(i) for i, _ in ch["notes"]}
        return moved, moved, f"{len(moved)} notes moved an octave (orange)"
    bars = range(ch["from_bar"], ch["from_bar"] + ch["bars"])
    a, b = ({i for i, e in enumerate(x) if hc.bar_of(e) in bars} for x in (w, copy))
    return a, b, f"bars {bars[0] + 1} to {bars[-1] + 1} (orange) moved {ch['semitones']:+d} semitones, inside another melody (gray)"


def plot_examples(copies: pd.DataFrame, test: pd.DataFrame, examples: dict[str, list[int]], names: tuple[str, ...], path: Path) -> None:
    """One example per row: the original on the left, the copy on the right, on the same scales."""
    import matplotlib.pyplot as plt

    from src.lookalike_rule import note_name

    shown = [(n, q) for n in names for q in examples[n]]
    own = _windows_of(test, {q for _, q in shown})
    rows_of = {(r["condition"], int(r["window_id"])): r for r in copies.to_dict("records")}
    fig = plt.figure(figsize=(14, 3.1 * len(shown)), layout="constrained")
    for sub, (name, q) in zip(np.atleast_1d(fig.subfigures(len(shown), 1)), shown):
        w, copy, ch = own[q], hc.as_window(rows_of[name, q]["elements"]), json.loads(rows_of[name, q]["changes"])
        left, right, text = _orange(name, w, copy, ch)
        sub.suptitle(f"{name}: {text}", fontsize=10, x=0.01, ha="left")
        pitches = [e["pitch"] for e in (*w, *copy) if e["pitch"] >= 0]
        low, high = min(pitches) - 2, max(max(pitches) + 2, min(pitches) + 10)
        for ax, x, color, title in zip(sub.subplots(1, 2), (w, copy), (left, right), (f"Original {q}", "Copy")):
            for i, e in enumerate(x):
                if e["pitch"] >= 0:
                    ax.barh(e["pitch"], e["duration"], left=e["onset"], height=0.8, edgecolor="white", linewidth=0.5,
                            color="#d95f02" if i in color else "#6f6f6f")  # fmt: skip
            ax.set_ylim(low, high)
            ticks = [p for p in range(low, high + 1) if p % 12 in (0, 4, 7)]
            ax.set_yticks(ticks, [note_name(p) for p in ticks], fontsize=8)
            ax.set_xlim(0, hc.WINDOW)
            ax.set_xticks([4 * b + 2 for b in range(8)], [str(b + 1) for b in range(8)], fontsize=8)
            ax.tick_params(length=0)
            for b in range(4, 32, 4):
                ax.axvline(b, color="#dddddd", linewidth=0.7, zorder=0)
            ax.set_xlabel("bar", fontsize=8)
            ax.set_title(title, fontsize=9, loc="left")
    _write_new(Path(path), lambda f: fig.savefig(f, dpi=90, format="png"))
    plt.close(fig)


# ----------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------


def run_cpu(out_dir: Path, test: pd.DataFrame, copies: pd.DataFrame, log: Callable[[str], None] = print) -> None:
    """The 8 simple methods, one file per condition. Run again to continue."""
    candidates = sc.originals(test)
    for c in CONDITIONS:
        path = Path(out_dir) / "cpu" / f"{stem(c)}.csv"
        if path.exists():
            log(f"{stem(c)}: done earlier")
            continue
        t = time.time()
        ids, windows = sc.built(copies, c)
        frames = [sc.per_query(s, ids, test).assign(method=m) for m, s in sc.cpu_matrices(windows, candidates).items()]
        write_csv(path, pd.concat(frames, ignore_index=True))
        log(f"{stem(c)}: {len(ids)} queries scored in {time.time() - t:.0f} s")


def cnn_path(out_dir: Path, model: str, condition: str) -> Path:
    return Path(out_dir) / "cnn" / model / f"{stem(condition)}.npz"


def n_left(out_dir: Path) -> int:
    return sum(not cnn_path(out_dir, m, c).exists() for m in MODELS for c in CONDITIONS)


def score_cnn(
    name: str, weights: Path, sha256: str, saved: Path, out_dir: Path, test: pd.DataFrame, copies: pd.DataFrame,
    step2_part: pd.DataFrame, config: dict[str, Any], profile: Any, device: Any, log: Callable[[str], None] = print,
) -> None:  # fmt: skip
    """Repeat 20 control scores saved in `saved`, then score the new conditions in fp32, one file each."""
    folder = Path(out_dir) / "cnn" / name
    folder.mkdir(parents=True, exist_ok=True)
    note = folder / "weights.json"
    if not note.exists():
        if any(folder.glob("*.npz")):
            raise RuntimeError("STOP: scores exist, but not which weights made them")
        rt._write_json(note, {"sha256": sha256})
    if rs.read(note)["sha256"] != sha256:
        raise RuntimeError("STOP: the saved scores were made with other weights")
    left = [c for c in CONDITIONS if not cnn_path(out_dir, name, c).exists()]
    if not left:
        log(f"{name}: all conditions done earlier")
        return
    model = sc.load_cnn(config, weights, device)
    f_all = sc.cnn_features(model, sc.originals(test), config, profile, device)
    difference = rs.check_current_cnn(model, f_all, test, step2_part, saved, config, profile, device)
    if not difference <= sc.SCORE_TOLERANCE:
        raise RuntimeError(f"STOP: {name} does not repeat its saved control scores (largest difference {difference:.6f})")
    log(f"PASS  {name} repeats its saved control scores: largest difference {difference:.6f}")
    for c in left:
        t = time.time()
        ids, windows = sc.built(copies, c)
        scores = sc.cnn_scores(model, sc.cnn_features(model, windows, config, profile, device), f_all, profile, device)
        if not np.isfinite(scores).all():
            raise RuntimeError(f"STOP: {name}, {c} has scores that are not numbers")
        sc.save_cnn(cnn_path(out_dir, name, c), scores, ids, test)
        log(f"{name}, {stem(c)}: {len(ids)} queries scored in {time.time() - t:.0f} s")
    del model, f_all
    rs.s5.free_memory()


# ----------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------


def load_all(out_dir: Path, test: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for c in CONDITIONS:
        cpu = pd.read_csv(Path(out_dir) / "cpu" / f"{stem(c)}.csv")
        frames.append(cpu.assign(condition=c))
        for m in MODELS:
            scores, ids = sc.load_cnn_scores(cnn_path(out_dir, m, c), test)
            if set(ids) != set(cpu["window_id"]):
                raise ValueError(f"{c}: {m} and the simple methods have different queries")
            frames.append(sc.per_query(scores, ids, test).assign(method=m, condition=c))
    return pd.concat(frames, ignore_index=True)


def compare(results: pd.DataFrame, test: pd.DataFrame, n_resamples: int = sc.N_RESAMPLES) -> pd.DataFrame:
    """Accuracy of every method, and the gap model 2 minus that method."""
    return rs.compare_with(results, "2", test, n_resamples, CONDITIONS, UNSEEN)


def own_level(accuracy: float) -> str:
    return "handles it" if accuracy >= HANDLES - EPS else "partly" if accuracy >= PARTLY - EPS else "fails"


def reading(gap: float, low: float, other: float, seen: bool) -> str:
    """Model 2 against 1b, by the rules fixed before scoring."""
    if gap <= -POINTS + EPS:
        return "FLAG: 15 or more points below 1b"
    if gap >= POINTS - EPS and low > 0:
        return "large gain (seen in training)" if seen else "carries over"
    return "no room to show a gain" if other > HANDLES + EPS else "no clear gain"


def results_report(table: pd.DataFrame) -> str:
    names = {"2": "model 2", "1b": "model 1b", "current": "current CNN", **{m: sc.LABELS[m] for m in sc.CPU_METHODS}}
    cell = {(r.score, r.condition, r.method): r for r in table.itertuples(index=False)}

    def with_interval(r: Any) -> str:
        return f"{r.accuracy:.2f} ({r.low:.2f} to {r.high:.2f})"

    def gap(r: Any) -> str:
        mark = " *" if abs(r.gap) >= POINTS - EPS and (r.gap_low > 0 or r.gap_high < 0) else ""
        return f"{r.gap:+.2f} ({r.gap_low:+.2f} to {r.gap_high:+.2f}){mark}"

    out = ["# Phase 2, step 5b: edits model 2 never trained on", "",
           "Expected top-1 in percent, 95% intervals by song. One training run per model, so a gap may also be run-to-run "
           "variation, which the intervals do not cover. Reading rules: `docs/decision_log.md`, step 5b."]  # fmt: skip
    for title, conditions in (("Unseen edits, right song (main)", UNSEEN), ("Seen in training, right song", SEEN)):
        rows = []
        for c in conditions:
            a, b = cell["right_song", c, "2"], cell["right_song", c, "1b"]
            rows.append([c, str(a.queries), with_interval(a), own_level(a.accuracy), with_interval(b), gap(b),
                         reading(b.gap, b.gap_low, b.accuracy, c in SEEN)])  # fmt: skip
        out += ["", f"## {title}", ""]
        out += sc._markdown(["condition", "queries", "model 2", "model 2 alone", "model 1b", "gap", "against 1b"], rows)
    label = [f"{c} (seen)" if c in SEEN else c for c in CONDITIONS]
    for score in sc.SCORES:
        out += ["", f"## {sc.SCORE_NAMES[score]}: every method", ""]
        out += sc._markdown(["method", *label], [[n, *(with_interval(cell[score, c, m]) for c in CONDITIONS)] for m, n in names.items()])
        out += ["", f"## {sc.SCORE_NAMES[score]}: model 2 minus each method", "",
                "\\* 15 points or more, with an interval that leaves out zero.", ""]  # fmt: skip
        out += sc._markdown(["method", *label], [[n, *(gap(cell[score, c, m]) for c in CONDITIONS)] for m, n in names.items() if m != "2"])
    return "\n".join(out) + "\n"
