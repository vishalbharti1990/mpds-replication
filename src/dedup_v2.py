"""Phase 2, step 0, version 2: comparisons with version 1 and measurements.

Version 2 changes one rule: a pitch-step match needs at least 3 different pitches
in both windows (`src.dedup.MIN_STEP_PITCHES`). The change was made after seeing
the version 1 results. Version 1 files are only read.

Nothing here filters any data.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.check_baseline_timing import cluster_bootstrap_ci
from src.check_group_and_pool import sample_group_links
from src.dedup import SPLITS, read_json
from src.score_clean_baseline import _pct, _range, _table

LOW_PITCH = 40


def checksum_folder(folder: Path) -> dict[str, str]:
    """SHA-256 of every file under `folder`, used to show version 1 was not touched."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing folder: {folder}")
    out = {}
    for p in sorted(x for x in folder.rglob("*") if x.is_file()):
        with open(p, "rb") as f:
            out[str(p.relative_to(folder))] = hashlib.file_digest(f, "sha256").hexdigest()
    return out


def top_group_samples(
    info: pd.DataFrame, matches: pd.DataFrame, links: pd.DataFrame, groups: pd.DataFrame,
    n_groups: int = 5, n_links: int = 2,
) -> list[dict[str, Any]]:  # fmt: skip
    """Random links from each of the largest groups (group 0 is the largest)."""
    ids = sorted(int(g) for g in groups["group_id"].unique())[:n_groups]
    return [sample_group_links(info, matches, links, groups, group_id=g, n=n_links) for g in ids]


def composition(info: pd.DataFrame, clean_ids: set[int]) -> pd.DataFrame:
    """Windows with 1-2 different pitches, and with a median pitch below 40."""
    median = np.array(
        [np.median([p for p, _ in t if p >= 0] or [np.nan]) for t in info["tokens_b"]]
    )
    flags = {
        "1 or 2 different pitches": info["pitches"].between(1, 2).to_numpy(),
        f"median pitch below {LOW_PITCH}": median < LOW_PITCH,
    }
    in_clean = info["window_id"].isin(clean_ids).to_numpy()
    rows = []
    for dataset, present in (("original", np.ones(len(info), dtype=bool)), ("clean v2", in_clean)):
        for name, flag in flags.items():
            for split in SPLITS:
                part = present & (info["split"] == split).to_numpy()
                hit = part & flag
                rows.append(
                    {
                        "dataset": dataset, "measure": name, "split": split,
                        "windows": int(hit.sum()), "all_windows": int(part.sum()),
                        "percent": 100.0 * hit.sum() / max(1, part.sum()),
                        "songs": int(info.loc[hit, "song_id"].nunique()),
                        "all_songs": int(info.loc[part, "song_id"].nunique()),
                    }  # fmt: skip
                )
    return pd.DataFrame(rows)


def query_breakdown(per_query: pd.DataFrame, info: pd.DataFrame, n_resamples: int = 2000) -> list[dict[str, Any]]:
    """Scores split by the pitch variety of the original window. Candidates stay the full clean pool."""
    pitches = per_query["window_id"].map(info.set_index("window_id")["pitches"]).to_numpy()
    out = []
    for name, mask in (("1 or 2 different pitches", pitches <= 2), ("3 or more", pitches >= 3)):
        q = per_query[mask]
        if not len(q):
            continue
        songs = q["song_id"].astype(str).tolist()
        ed, cnn = q["ed_expected"].to_numpy(), q["cnn_expected"].to_numpy()
        ci = cluster_bootstrap_ci(ed, songs, n_resamples=n_resamples, seed=42, compare_scores=cnn)
        out.append(
            {
                "queries": name, "windows": len(q), "songs": len(set(songs)),
                "edit_distance": float(ed.mean()), "cnn": float(cnn.mean()), "gap": ci["gap_vs_ref"],
            }  # fmt: skip
        )
    return out


def split_counts(v1: Path, v2: Path) -> pd.DataFrame:
    """Songs and windows per split: original, version 1 and version 2."""
    a, b = (pd.read_csv(Path(d) / "cleaning_counts.csv") for d in (v1, v2))

    def pick(t: pd.DataFrame, stage: str, split: str, column: str) -> int:
        return int(t.loc[(t["stage"] == stage) & (t["split"] == split), column].iloc[0])

    rows = []
    for split in SPLITS:
        row: dict[str, Any] = {"split": split}
        for column in ("songs", "windows"):
            row[f"{column}_original"] = pick(a, "before", split, column)
            row[f"{column}_v1"] = pick(a, "rule5", split, column)
            row[f"{column}_v2"] = pick(b, "rule5", split, column)
        rows.append(row)
    return pd.DataFrame(rows)


def side_by_side(v1: Path, v2: Path) -> pd.DataFrame:
    """Version 1 and version 2 scores in percent (gaps in points)."""
    base = [read_json(Path(d) / "clean_baseline.json") for d in (v1, v2)]
    pool = [read_json(Path(d) / "pool_control.json") for d in (v1, v2)]

    def both(name: str, get: Any, source: list[dict[str, Any]]) -> dict[str, Any]:
        return {"what": name, "v1": get(source[0]), "v2": get(source[1])}

    rows = [both("test windows", lambda x: x["windows"], base), both("test songs", lambda x: x["songs"], base)]
    for key, label in (("edit_distance", "edit distance"), ("cnn", "CNN"), ("gap", "gap")):
        rows.append(both(label, lambda x, k=key: round(100 * x[k]["point_estimate"], 2), base))
        rows.append(both(f"{label}, 95% low", lambda x, k=key: round(100 * x[k]["ci95_low"], 2), base))
        rows.append(both(f"{label}, 95% high", lambda x, k=key: round(100 * x[k]["ci95_high"], 2), base))
    for key, label in (("edit_distance", "edit distance"), ("cnn", "CNN")):
        rows.append(both(f"tie rate, {label}", lambda x, k=key: round(100 * x["tie_rate"][k], 2), base))
    for edit in base[0]["by_edit"]:
        for key, label in (("edit_distance", "edit distance"), ("cnn", "CNN")):
            rows.append(both(f"{edit}, {label}", lambda x, e=edit, k=key: round(100 * x["by_edit"][e][k], 2), base))
        rows.append(both(f"{edit}, gap", lambda x, e=edit: round(100 * x["by_edit"][e]["gap"]["point_estimate"], 2), base))
    for key, label in (("edit_distance", "edit distance"), ("cnn", "CNN"), ("gap", "gap")):
        rows.append(both(f"random draws of the same size, {label} (mean)", lambda x, k=key: round(100 * x[k]["mean"], 2), pool))
        rows.append(both(f"random draws, {label} (lowest)", lambda x, k=key: round(100 * x[k]["min"], 2), pool))
        rows.append(both(f"random draws, {label} (highest)", lambda x, k=key: round(100 * x[k]["max"], 2), pool))
    return pd.DataFrame(rows, dtype=object)


def comparison_report(v1: Path, v2: Path) -> str:
    """Report items 7 to 12, built only from saved files."""
    v2 = Path(v2)
    counts, scores = split_counts(v1, v2), side_by_side(v1, v2)
    top = read_json(v2 / "top_group_samples.json")
    comp = pd.read_csv(v2 / "composition.csv")
    parts = read_json(v2 / "query_breakdown.json")

    out = ["## Version 1 and version 2", "",
           "Version 2 changes one rule: pitch-step matches need at least 3 different pitches in both windows. "
           "The rule was changed after seeing the version 1 scores.", ""]  # fmt: skip
    out += ["### Songs and windows per split", "",
            _table(["Split", "Songs: original", "v1", "v2", "Windows: original", "v1", "v2"],
                   [list(r) for r in counts[["split", "songs_original", "songs_v1", "songs_v2",
                                             "windows_original", "windows_v1", "windows_v2"]].itertuples(index=False)]),
            ""]  # fmt: skip
    out += ["### Scores side by side (percent; gaps in points)", "",
            _table(["What", "v1", "v2"], [list(r) for r in scores.itertuples(index=False)]), ""]
    out += ["### Sample links from the 5 largest version 2 groups", ""]
    for g in top:
        out += [f"**Group {g['group_id']}**: {g['songs']} songs, {g['links']} links", ""]
        for i, s in enumerate(g["samples"], 1):
            out += [f"Link {i}: match type `{s['match_type']}`, matched windows {s['matched_windows']}", ""]
            for w in s["windows"]:
                out += [f"- Window {w['window_id']}, song {w['song_id']} ({w['split']}), "
                        f"{w['different_pitches']} different pitches", f"  - `{w['tokens_b']}`"]  # fmt: skip
            out += [""]
    out += ["### Measured, not filtered: pitch variety and low parts", "",
            _table(["Data", "Measure", "Split", "Windows", "of", "%", "Songs", "of"],
                   [[r.dataset, r.measure, r.split, r.windows, r.all_windows, f"{r.percent:.2f}", r.songs, r.all_songs]
                    for r in comp.itertuples()]), ""]  # fmt: skip
    out += ["### Clean version 2 test set by pitch variety of the query", "",
            "Both groups are ranked against the full clean pool.", "",
            _table(["Queries", "Windows", "Songs", "Edit distance", "CNN", "Gap (points)", "95% interval"],
                   [[p["queries"], p["windows"], p["songs"], _pct(p["edit_distance"]), _pct(p["cnn"]),
                     f"{100 * p['gap']['point_estimate']:.2f}", _range(p["gap"], "")] for p in parts]), ""]  # fmt: skip
    out += ["### Known limit", "", "Some windows repeat one or two notes and may not be real melodies.", ""]
    return "\n".join(out)
