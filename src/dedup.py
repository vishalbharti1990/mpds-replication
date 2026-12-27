"""Phase 2, step 0, part 1: build a duplicate-free dataset (CPU only).

Rules and definitions: `docs/roadmap/phase2_step0_plan.md`.

The original files are only read. Everything is written to `results/phase2/step0/`.
Each stage saves its output once. On a rerun it loads that output instead of
overwriting it. To redo a stage on purpose, move the old folder away first.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from src.check_baseline_timing import tokenize_elements
from src.check_rest_and_duplicates import _encode_seqs_to_strings, elements_to_intervals

# Fixed before running. Do not change after seeing results.
MIN_NOTES = 8
MIN_MATCHED_WINDOWS = 2
# Version 2 only: a pitch-step match needs this many different pitches in both windows.
# Added after seeing the version 1 results (see docs/decision_log.md).
MIN_STEP_PITCHES = 3
SONG_PERCENTS = (30, 50, 70)
APPLIED_PERCENT = 50
MIN_TEST_SONGS = 200
MIN_TEST_WINDOWS = 3000
SEED = 42

SPLITS = ("train", "val", "test")
SPLIT_RANK = {s: i for i, s in enumerate(SPLITS)}
RULES = ("rule3", "rule4_train", "rule4_val_test", "rule4_test_test", "rule5")

ORIGINAL_FILES = (
    "results/manifest.csv",
    "results/extracted_elements.parquet",
    "results/windows.parquet",
    "results/plagiarized_windows.parquet",
    "results/splits.json",
    "results/train_log_e1_seed42.csv",
    "checkpoints/e1_seed42/best.pt",
)
ORIGINAL_FOLDERS = ("results/phase0", "results/phase1")


# ----------------------------------------------------------------------
# Safe writing
# ----------------------------------------------------------------------


def _write_new(path: Path, write: Any) -> None:
    """Write through a temporary file, and never replace an existing file."""
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def write_json(path: Path, data: Any) -> None:
    _write_new(path, lambda p: p.write_text(json.dumps(data, indent=2), encoding="utf-8"))


def write_csv(path: Path, df: pd.DataFrame) -> None:
    _write_new(path, lambda p: df.to_csv(p, index=False))


def write_parquet(path: Path, df: pd.DataFrame) -> None:
    _write_new(path, lambda p: df.to_parquet(p, index=False))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------
# Checksums
# ----------------------------------------------------------------------


def checksum_originals(drive_root: Path) -> dict[str, dict[str, Any]]:
    """SHA-256 of every original file. Raises if a listed file is missing."""
    root = Path(drive_root)
    paths = [root / f for f in ORIGINAL_FILES]
    for folder in ORIGINAL_FOLDERS:
        if not (root / folder).is_dir():
            raise FileNotFoundError(f"Missing folder: {root / folder}")
        paths += sorted(p for p in (root / folder).rglob("*") if p.is_file())
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing original files: {missing}")
    out = {}
    for p in paths:
        with open(p, "rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        out[str(p.relative_to(root))] = {"size": p.stat().st_size, "sha256": digest}
    return out


def compare_checksums(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Names of files that were changed, added or removed."""
    return sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------


def load_window_info(windows_path: Path, splits: dict[str, Any]) -> pd.DataFrame:
    """One row per window, sorted by window_id, with split, note count and both token types."""
    df = pd.read_parquet(windows_path)
    split_of: dict[int, str] = {}
    for name in SPLITS:
        for w in splits["window_ids"][name]:
            if int(w) in split_of:
                raise ValueError(f"Window {w} is in two splits")
            split_of[int(w)] = name
    ids = df["window_id"].astype(int)
    if ids.duplicated().any():
        raise ValueError("Duplicate window_id in windows file")
    if set(ids) != set(split_of):
        raise ValueError("Windows file and splits file do not list the same windows")

    rows = []
    for wid, sid, elements in zip(ids, df["song_id"].astype(str), df["elements"]):
        elements = list(elements)
        notes = sum(1 for e in elements if int(e["pitch"]) >= 0)
        rows.append(
            {
                "window_id": wid,
                "song_id": sid,
                "split": split_of[wid],
                "notes": notes,
                "eligible": notes >= MIN_NOTES,
                "pitches": len({int(e["pitch"]) for e in elements if int(e["pitch"]) >= 0}),
                "tokens_b": tuple(tokenize_elements(elements, "B_round_01")),
                "steps": tuple(elements_to_intervals(elements, min_notes=1) or ()),
            }
        )
    info = pd.DataFrame(rows).sort_values("window_id").reset_index(drop=True)
    if (info.groupby("song_id")["split"].nunique() > 1).any():
        raise ValueError("A song appears in more than one split")
    return info


# ----------------------------------------------------------------------
# Rule 1: matching windows
# ----------------------------------------------------------------------


def is_match(dist: Any, longer: Any) -> Any:
    """Similarity of at least 0.9, in whole numbers. Works on numbers and arrays."""
    return 10 * dist <= longer


def phase1_is_match(dist: np.ndarray, longer: np.ndarray) -> np.ndarray:
    """The Phase 1 decimal check, which rejects pairs that are exactly 90% similar."""
    sim = (1.0 - np.asarray(dist) / np.asarray(longer)).astype(np.float32)
    return sim.astype(np.float64) >= 0.9


def _candidate_pairs(strings: list[str], chunk: int) -> tuple[np.ndarray, np.ndarray]:
    """All i < j that could be a match. The cutoff is loose; exact checking comes later."""
    left, right = [], []
    for start in range(0, len(strings), chunk):
        sims = process.cdist(
            strings[start : start + chunk],
            strings[start:],
            scorer=Levenshtein.normalized_similarity,
            score_cutoff=0.89,
            dtype=np.float32,
            workers=-1,
        )
        i, j = np.nonzero(sims >= 0.89)
        keep = j > i
        left.append(i[keep] + start)
        right.append(j[keep] + start)
    if not left:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(left), np.concatenate(right)


def _distances(strings: list[str], a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.fromiter(
        (Levenshtein.distance(strings[i], strings[j]) for i, j in zip(a, b)),
        dtype=np.int64,
        count=len(a),
    )


def find_matches(info: pd.DataFrame, chunk: int = 512, min_step_pitches: int = 0) -> pd.DataFrame:
    """Every pair of eligible windows that matches on version B tokens or pitch steps.

    `min_step_pitches` = 0 is version 1. Version 2 uses `MIN_STEP_PITCHES`.
    """
    el = info[info["eligible"]].reset_index(drop=True)
    str_b, _ = _encode_seqs_to_strings(el["tokens_b"].tolist(), [])
    str_s, _ = _encode_seqs_to_strings(el["steps"].tolist(), [])

    n = max(1, len(el))
    keys = [i * n + j for i, j in (_candidate_pairs(s, chunk) for s in (str_b, str_s))]
    pairs = np.unique(np.concatenate(keys))
    a, b = pairs // n, pairs % n

    len_b = np.array([len(s) for s in str_b], dtype=np.int64)
    len_s = np.array([len(s) for s in str_s], dtype=np.int64)
    dist_b, longer_b = _distances(str_b, a, b), np.maximum(len_b[a], len_b[b])
    dist_s, longer_s = _distances(str_s, a, b), np.maximum(len_s[a], len_s[b])
    match_b, match_s = is_match(dist_b, longer_b), is_match(dist_s, longer_s)
    old_b, old_s = phase1_is_match(dist_b, longer_b), phase1_is_match(dist_s, longer_s)
    if min_step_pitches:
        pitches = el["pitches"].to_numpy()
        varied = (pitches[a] >= min_step_pitches) & (pitches[b] >= min_step_pitches)
        match_s, old_s = match_s & varied, old_s & varied

    def col(name: str, idx: np.ndarray) -> np.ndarray:
        return el[name].to_numpy()[idx]

    out = pd.DataFrame(
        {
            "window_a": col("window_id", a),
            "window_b": col("window_id", b),
            "song_a": col("song_id", a),
            "song_b": col("song_id", b),
            "split_a": col("split", a),
            "split_b": col("split", b),
            "notes_a": col("notes", a),
            "notes_b": col("notes", b),
            "dist_b": dist_b,
            "len_b": longer_b,
            "sim_b": 1.0 - dist_b / longer_b,
            "dist_steps": dist_s,
            "len_steps": longer_s,
            "sim_steps": 1.0 - dist_s / longer_s,
            "match_type": np.where(match_b & match_s, "both", np.where(match_b, "b", "steps")),
            "exact": (dist_b == 0) | (match_s & (dist_s == 0)),
            "only_at_exactly_0.9": ~(old_b | old_s),
            "same_song": col("song_id", a) == col("song_id", b),
        }
    )
    return out[match_b | match_s].reset_index(drop=True)


def summarize_matches(info: pd.DataFrame, matches: pd.DataFrame) -> dict[str, Any]:
    """Counts for cell 5, including the effect of the whole-number cutoff."""
    other = matches[~matches["same_song"]]
    pair_name = [
        "-".join(sorted((x, y), key=SPLIT_RANK.get))
        for x, y in zip(other["split_a"], other["split_b"])
    ]
    by_split = {
        str(k): {"pairs": int(len(g)), "exact": int(g["exact"].sum())}
        for k, g in other.groupby(pd.Series(pair_name, index=other.index, dtype=object))
    }

    def extra(m: pd.DataFrame) -> dict[str, int]:
        new_b = is_match(m["dist_b"], m["len_b"]) & ~phase1_is_match(m["dist_b"], m["len_b"])
        new_s = is_match(m["dist_steps"], m["len_steps"]) & ~phase1_is_match(
            m["dist_steps"], m["len_steps"]
        )
        new_s &= m["match_type"] != "b"  # in version 2 a step match can be ruled out
        flag = m["only_at_exactly_0.9"]
        old_windows = set(m.loc[~flag, "window_a"]) | set(m.loc[~flag, "window_b"])
        new_windows = (set(m.loc[flag, "window_a"]) | set(m.loc[flag, "window_b"])) - old_windows
        return {
            "version_b_pairs": int(new_b.sum()),
            "pitch_step_pairs": int(new_s.sum()),
            "pairs_matching_only_because_of_cutoff": int(flag.sum()),
            "windows_matching_only_because_of_cutoff": len(new_windows),
        }

    pitches = info.set_index("window_id")["pitches"]
    steps_only = other[other["match_type"] == "steps"]
    few = (pitches.loc[steps_only["window_a"]].to_numpy() <= 2) | (
        pitches.loc[steps_only["window_b"]].to_numpy() <= 2
    )
    return {
        "eligible_windows": {s: int(info.loc[info["split"] == s, "eligible"].sum()) for s in SPLITS},
        "all_windows": {s: int((info["split"] == s).sum()) for s in SPLITS},
        "different_song_pairs": int(len(other)),
        "different_song_exact": int(other["exact"].sum()),
        "different_song_near": int((~other["exact"]).sum()),
        "different_song_by_type": {k: int(v) for k, v in other["match_type"].value_counts().items()},
        "different_song_by_split": by_split,
        "same_song_pairs": int(matches["same_song"].sum()),
        "extra_from_whole_number_cutoff": {"different_songs": extra(other), "all": extra(matches)},
        "pitch_step_only_pairs": int(len(steps_only)),
        "pitch_step_only_with_2_or_fewer_pitches": int(few.sum()),
    }


# ----------------------------------------------------------------------
# Rule 2: duplicate songs
# ----------------------------------------------------------------------


def link_songs(info: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """One row per pair of songs with at least one matching window."""
    columns = [
        "song_a", "song_b", "split_a", "split_b", "eligible_a", "eligible_b",
        "matched_a", "matched_b", "share_of_smaller",
        *(f"linked_{p}" for p in SONG_PERCENTS),
        *(f"prevented_{p}" for p in SONG_PERCENTS),
    ]  # fmt: skip
    eligible = info.groupby("song_id")["eligible"].sum().to_dict()
    split = info.groupby("song_id")["split"].first().to_dict()
    windows: dict[tuple[str, str], tuple[set[int], set[int]]] = defaultdict(lambda: (set(), set()))
    other = matches[~matches["same_song"]]
    for wa, wb, sa, sb in zip(other["window_a"], other["window_b"], other["song_a"], other["song_b"]):
        if sa > sb:
            wa, wb, sa, sb = wb, wa, sb, sa
        windows[(sa, sb)][0].add(wa)
        windows[(sa, sb)][1].add(wb)

    rows = []
    for (sa, sb), (in_a, in_b) in sorted(windows.items()):
        ea, eb, ma, mb = int(eligible[sa]), int(eligible[sb]), len(in_a), len(in_b)
        if ea != eb:
            matched, base = (ma, ea) if ea < eb else (mb, eb)
        else:
            matched, base = max(ma, mb), ea
        row = {
            "song_a": sa, "song_b": sb, "split_a": split[sa], "split_b": split[sb],
            "eligible_a": ea, "eligible_b": eb, "matched_a": ma, "matched_b": mb,
            "share_of_smaller": matched / base,
        }  # fmt: skip
        for p in SONG_PERCENTS:
            enough = 100 * matched >= p * base
            row[f"linked_{p}"] = enough and matched >= MIN_MATCHED_WINDOWS
            row[f"prevented_{p}"] = enough and matched < MIN_MATCHED_WINDOWS
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def group_songs(info: pd.DataFrame, links: pd.DataFrame, percent: int) -> pd.DataFrame:
    """Rules 2 and 3: groups of linked songs, and the one song kept in each."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    linked = links[links[f"linked_{percent}"].astype(bool)]
    for a, b in zip(linked["song_a"], linked["song_b"]):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    members: dict[str, list[str]] = defaultdict(list)
    for s in list(parent):
        members[find(s)].append(s)

    stats = info.groupby("song_id").agg(
        split=("split", "first"), windows=("window_id", "size"), eligible_windows=("eligible", "sum")
    )
    direct = set(zip(linked["song_a"], linked["song_b"]))
    rows = []
    # Largest group first
    for gid, (_, songs) in enumerate(sorted(members.items(), key=lambda kv: (-len(kv[1]), kv[0]))):
        order = sorted(
            songs, key=lambda s: (SPLIT_RANK[stats.at[s, "split"]], -stats.at[s, "windows"], s)
        )
        kept = order[0]
        for s in order:
            rows.append(
                {
                    "group_id": gid,
                    "song_id": s,
                    "split": stats.at[s, "split"],
                    "windows": int(stats.at[s, "windows"]),
                    "eligible_windows": int(stats.at[s, "eligible_windows"]),
                    "kept": s == kept,
                    "kept_song_id": kept,
                    "linked_to_kept": s == kept or (min(s, kept), max(s, kept)) in direct,
                }
            )
    return pd.DataFrame(
        rows,
        columns=["group_id", "song_id", "split", "windows", "eligible_windows", "kept",
                 "kept_song_id", "linked_to_kept"],
    )  # fmt: skip


def summarize_groups(info: pd.DataFrame, links: pd.DataFrame) -> dict[str, Any]:
    """Links, groups and removals at 30%, 50% and 70%."""
    out = {}
    for p in SONG_PERCENTS:
        g = group_songs(info, links, p)
        gone = g[~g["kept"].astype(bool)]
        out[str(p)] = {
            "links": int(links[f"linked_{p}"].sum()),
            "links_prevented_by_2_window_minimum": int(links[f"prevented_{p}"].sum()),
            "groups": int(g["group_id"].nunique()),
            "songs_removed": {s: int((gone["split"] == s).sum()) for s in SPLITS},
            "windows_removed": {s: int(gone.loc[gone["split"] == s, "windows"].sum()) for s in SPLITS},
            "removed_songs_not_linked_directly_to_kept_song": int(
                (~gone["linked_to_kept"].astype(bool)).sum()
            ),
        }
    return out


# ----------------------------------------------------------------------
# Rules 3 to 5: decide what to drop
# ----------------------------------------------------------------------


def clean_windows(
    info: pd.DataFrame, matches: pd.DataFrame, groups: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply rules 3 to 5. Returns the status of every window, and counts after each rule."""
    song = dict(zip(info["window_id"], info["song_id"]))
    split = dict(zip(info["window_id"], info["split"]))
    tokens = dict(zip(info["window_id"], info["tokens_b"]))
    dropped_by: dict[int, str] = {}
    because_of: dict[int, int] = {}
    counts: list[dict[str, Any]] = []

    def record(stage: str) -> None:
        left = info[~info["window_id"].isin(dropped_by)]
        for s in SPLITS:
            part = left[left["split"] == s]
            now = {"split": s, "stage": stage, "songs": part["song_id"].nunique(), "windows": len(part)}
            before = next((c for c in reversed(counts) if c["split"] == s), None)
            now["songs_removed"] = before["songs"] - now["songs"] if before else 0
            now["windows_removed"] = before["windows"] - now["windows"] if before else 0
            counts.append(now)

    def visiting_order() -> list[int]:
        """Test windows still present: smallest song first, then song ID, then window ID."""
        present = [w for w in song if split[w] == "test" and w not in dropped_by]
        size: dict[str, int] = defaultdict(int)
        for w in present:
            size[song[w]] += 1
        return sorted(present, key=lambda w: (size[song[w]], song[w], w))

    record("before")

    # Rule 3: whole songs
    gone = set(groups.loc[~groups["kept"].astype(bool), "song_id"])
    for w, s in song.items():
        if s in gone:
            dropped_by[w] = "rule3"
    record("rule3")

    # Rule 4: leftover windows, different songs only
    neighbors: dict[int, set[int]] = defaultdict(set)
    other = matches[~matches["same_song"]]
    for a, b in zip(other["window_a"].tolist(), other["window_b"].tolist()):
        neighbors[a].add(b)
        neighbors[b].add(a)

    def drop_if_matching(rule: str, drop_from: Iterable[str], against: str) -> None:
        hits = {}
        for w in song:
            if split[w] in drop_from and w not in dropped_by:
                found = [n for n in neighbors.get(w, ()) if split[n] == against and n not in dropped_by]
                if found:
                    hits[w] = min(found)
        for w, cause in hits.items():
            dropped_by[w], because_of[w] = rule, cause
        record(rule)

    drop_if_matching("rule4_train", ("val", "test"), "train")
    drop_if_matching("rule4_val_test", ("val",), "test")

    kept: set[int] = set()
    for w in visiting_order():
        found = neighbors.get(w, set()) & kept
        if found:
            dropped_by[w], because_of[w] = "rule4_test_test", min(found)
        else:
            kept.add(w)
    record("rule4_test_test")

    # Rule 5: identical test windows, any length, even within one song
    first_seen: dict[Any, int] = {}
    for w in visiting_order():
        first = first_seen.setdefault(tokens[w], w)
        if first != w:
            dropped_by[w], because_of[w] = "rule5", first
    record("rule5")

    status = info[["window_id", "song_id", "split", "notes", "eligible"]].copy()
    status["kept"] = ~status["window_id"].isin(dropped_by)
    status["dropped_by"] = status["window_id"].map(dropped_by)
    status["matched_window_id"] = status["window_id"].map(because_of).astype("Int64")
    test_ids = status.loc[status["split"] == "test", "window_id"].tolist()
    row_of = {w: i for i, w in enumerate(test_ids)}
    status["original_test_row"] = status["window_id"].map(row_of).astype("Int64")
    return status, pd.DataFrame(counts)


def stop_rule(status: pd.DataFrame) -> dict[str, Any]:
    test = status[(status["split"] == "test") & status["kept"].astype(bool)]
    songs, windows = int(test["song_id"].nunique()), len(test)
    return {
        "test_songs": songs,
        "test_windows": windows,
        "passed": songs >= MIN_TEST_SONGS and windows >= MIN_TEST_WINDOWS,
    }


# ----------------------------------------------------------------------
# Saving the clean data (rule 6)
# ----------------------------------------------------------------------


def _filter_table(path: Path, keep: set[int]) -> pa.Table:
    """Keep the chosen rows. Works on the raw table, so values and layout stay identical."""
    table = pq.read_table(path)
    return table.filter(pa.array([int(w) in keep for w in table["window_id"].to_pylist()]))


def save_clean_data(
    results_dir: Path, out_dir: Path, status: pd.DataFrame, name: str = "clean_v1"
) -> Path:
    """Write the clean data. The splits file comes last, so it marks a complete save."""
    if not stop_rule(status)["passed"]:
        raise RuntimeError("STOP: too little test data left. The clean data was not saved.")
    clean = Path(out_dir) / name
    kept = status[status["kept"].astype(bool)]
    keep = set(kept["window_id"].astype(int))
    for name in ("windows.parquet", "plagiarized_windows.parquet"):
        if not (clean / name).exists():
            table = _filter_table(Path(results_dir) / name, keep)
            _write_new(clean / name, lambda p, t=table: pq.write_table(t, p))
    if not (clean / "splits.json").exists():
        original = read_json(Path(results_dir) / "splits.json")
        ids = {s: [w for w in original["window_ids"][s] if int(w) in keep] for s in SPLITS}
        songs = {s: sorted(kept.loc[kept["split"] == s, "song_id"].unique()) for s in SPLITS}
        counts = {f"{s}_windows": len(ids[s]) for s in SPLITS}
        counts |= {f"{s}_items": 2 * len(ids[s]) for s in SPLITS}
        data = {**original, "counts": counts, "songs": songs, "window_ids": ids}
        data["note"] = f"Phase 2 step 0 {name}. Rules: docs/roadmap/phase2_step0_plan.md"
        write_json(clean / "splits.json", data)
    return clean


# ----------------------------------------------------------------------
# Checks and examples
# ----------------------------------------------------------------------


def short_exact_matches(info: pd.DataFrame) -> pd.DataFrame:
    """Identical version B tokens in windows under 8 notes, across splits or test songs."""
    rows = []
    for tokens, g in info[info["notes"] < MIN_NOTES].groupby("tokens_b", sort=False):
        items = list(g[["window_id", "song_id", "split", "notes"]].itertuples(index=False))
        for i, a in enumerate(items):
            for b in items[i + 1 :]:
                if a.song_id != b.song_id and (a.split != b.split or a.split == "test"):
                    rows.append(
                        (a.window_id, b.window_id, a.song_id, b.song_id, a.split, b.split,
                         a.notes, str(list(tokens)))
                    )  # fmt: skip
    return pd.DataFrame(
        rows,
        columns=["window_a", "window_b", "song_a", "song_b", "split_a", "split_b", "notes", "tokens_b"],
    )


def verify_clean_data(
    results_dir: Path, clean_dir: Path, status: pd.DataFrame, min_step_pitches: int = 0
) -> dict[str, bool]:
    """Checks 2 to 5 of the plan. Matches are recomputed from the saved clean files."""
    results_dir, clean_dir = Path(results_dir), Path(clean_dir)
    splits = read_json(clean_dir / "splits.json")
    original = read_json(results_dir / "splits.json")
    info = load_window_info(clean_dir / "windows.parquet", splits)

    m = find_matches(info, min_step_pitches=min_step_pitches)
    m = m[~m["same_song"]]
    across = m["split_a"] != m["split_b"]
    test_test = (m["split_a"] == "test") & (m["split_b"] == "test")

    ids = set(info["window_id"].astype(int))
    clean_copies = pq.read_table(clean_dir / "plagiarized_windows.parquet")
    copy_ids = [int(w) for w in clean_copies["window_id"].to_pylist()]
    clean_windows_table = pq.read_table(clean_dir / "windows.parquet")

    def as_tuples(table: pa.Table, column: str) -> dict[int, list[tuple[float, float, int]]]:
        return {
            int(w): [(e["onset"], e["duration"], e["pitch"]) for e in els]
            for w, els in zip(table["window_id"].to_pylist(), table[column].to_pylist())
        }

    cnn_rows = pd.read_csv(results_dir / "phase1" / "e1_fp32_rows.csv")
    test = status[(status["split"] == "test") & status["kept"].astype(bool)]
    rows = cnn_rows.iloc[test["original_test_row"].astype(int)]

    test_tokens = info.loc[info["split"] == "test", "tokens_b"]
    return {
        "no matches between splits": not across.any(),
        "no matches between different test songs": not test_test.any(),
        "no identical test windows": not test_tokens.duplicated().any(),
        "one copy per window": len(copy_ids) == len(set(copy_ids)) and set(copy_ids) == ids,
        "copies unchanged": clean_copies.equals(
            _filter_table(results_dir / "plagiarized_windows.parquet", ids)
        ),
        "originals unchanged": clean_windows_table.equals(
            _filter_table(results_dir / "windows.parquet", ids)
        )
        and as_tuples(clean_windows_table, "elements") == as_tuples(clean_copies, "orig_elements"),
        "no window changed split": all(
            set(splits["window_ids"][s]) <= set(original["window_ids"][s]) for s in SPLITS
        ),
        "rows line up with CNN scores": (
            rows["window_id"].astype(int).tolist() == test["window_id"].astype(int).tolist()
            and rows["song_id"].astype(str).tolist() == test["song_id"].astype(str).tolist()
            and test["window_id"].astype(int).tolist() == sorted(int(w) for w in splits["window_ids"]["test"])
        ),
    }


def example_pairs(
    info: pd.DataFrame, matches: pd.DataFrame, links: pd.DataFrame, groups: pd.DataFrame, k: int = 10
) -> list[dict[str, Any]]:
    """Random matching windows from linked songs, each pair from a different group."""
    rng = random.Random(SEED)
    linked = links[links[f"linked_{APPLIED_PERCENT}"].astype(bool)]
    linked_pairs = set(zip(linked["song_a"], linked["song_b"]))
    group_of = dict(zip(groups["song_id"], groups["group_id"]))
    by_group: dict[int, list[Any]] = defaultdict(list)
    for row in matches[~matches["same_song"]].itertuples(index=False):
        if (min(row.song_a, row.song_b), max(row.song_a, row.song_b)) in linked_pairs:
            by_group[int(group_of[row.song_a])].append(row)
    by_id = info.set_index("window_id")
    out = []
    for gid in rng.sample(sorted(by_group), min(k, len(by_group))):
        row = rng.choice(by_group[gid])
        out.append(
            {
                "group_id": gid,
                "sim_version_b": round(row.sim_b, 4),
                "sim_pitch_steps": round(row.sim_steps, 4),
                **{
                    side: {
                        "window_id": int(w),
                        "song_id": by_id.at[w, "song_id"],
                        "split": by_id.at[w, "split"],
                        "tokens_b": str(list(by_id.at[w, "tokens_b"])),
                        "pitch_steps": str(list(by_id.at[w, "steps"])),
                    }
                    for side, w in (("a", row.window_a), ("b", row.window_b))
                },
            }
        )
    return out
