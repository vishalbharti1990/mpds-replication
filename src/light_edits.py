"""Phase 2, step 5b: models 2 and 1b on all light-edit queries of the clean test set.

They are shown next to the current CNN (saved Phase 1 scores) and edit distance (version A).
Everything is written to `results/phase2/step5b/light/`. The definitions and the hour limit
are fixed in `docs/decision_log.md`.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src import harder_copies as hc
from src import retrain as rt
from src import retrain_score as rs
from src import score_methods as sc
from src import unseen_edits as ue
from src.baselines import _compute_edit_distance_matrix
from src.check_baseline_timing import tokenize_elements
from src.score_clean_baseline import EDITS
from src.study_mistakes import check_scores, load_clean_test

# Fixed before scoring.
MODELS = ("2", "1b")
CHUNK = 1000  # queries per saved file
LIMIT_HOURS = 9.5
SECONDS_PER_QUERY = 64 / 300  # measured on the A100 in step 5, against 3,929 originals
SETUP_HOURS = 0.05
NAMES = {"2": "model 2", "1b": "model 1b", "current": "current CNN", "ed": "edit distance (version A)"}
GAPS = (("2", "1b"), ("2", "current"), ("2", "ed"), ("1b", "current"), ("1b", "ed"))
RIGHT_SONG = {"current": 96.69, "ed": 99.58}  # reported in steps 1 and 4


def chunks(n: int) -> list[range]:
    return [range(i, min(i + CHUNK, n)) for i in range(0, n, CHUNK)]


def path_of(out_dir: Path, model: str, part: range) -> Path:
    return Path(out_dir) / "light" / model / f"queries_{part.start}_to_{part.stop - 1}.npz"


# ----------------------------------------------------------------------
# A100 hours
# ----------------------------------------------------------------------


def forecast(out_dir: Path, step5_hours: Path, test_run: dict[str, Any], n_test: int, n_queries: int, on_gpu: bool) -> dict[str, Any]:
    """Hours counted so far, plus what step 5b still has to score."""
    used = rs.used_hours(step5_hours, test_run) + sum(rs.read(p)["hours"] for p in (Path(out_dir) / "gpu_hours").glob("session_*.json"))
    new = ue.n_left(out_dir) * n_queries * SECONDS_PER_QUERY / 3600
    light = sum(len(p) for m in MODELS for p in chunks(n_test) if not path_of(out_dir, m, p).exists()) * SECONDS_PER_QUERY / 3600
    other = (rs.OTHER_HOURS + (0.0 if on_gpu else SETUP_HOURS)) if new + light else 0.0
    total = used + new + light + other
    return {"used": used, "new": new, "light": light, "other": other, "total": total, "ok": total <= LIMIT_HOURS}


def forecast_report(f: dict[str, Any]) -> str:
    return "\n".join([
        f"A100 forecast: {f['used']:.2f} hours counted so far",
        f"  + {f['new']:.2f} for the six new conditions, + {f['light']:.2f} for all light edits, + {f['other']:.2f} for setup and checks",
        f"{'PASS' if f['ok'] else 'STOP'}  about {f['total']:.2f} hours in total, limit {LIMIT_HOURS}"
        + ("" if f["ok"] else ". Send this output before using the A100"),
    ])  # fmt: skip


# ----------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------


def score(
    name: str, weights: Path, sha256: str, saved: Path, out_dir: Path, test: pd.DataFrame, config: dict[str, Any],
    profile: Any, device: Any, log: Callable[[str], None] = print,
) -> None:  # fmt: skip
    """Every light copy against every original in fp32, saved in parts. Run again to continue."""
    folder = Path(out_dir) / "light" / name
    folder.mkdir(parents=True, exist_ok=True)
    note = folder / "weights.json"
    if not note.exists():
        if any(folder.glob("*.npz")):
            raise RuntimeError("STOP: scores exist, but not which weights made them")
        rt._write_json(note, {"sha256": sha256})
    if rs.read(note)["sha256"] != sha256:
        raise RuntimeError("STOP: the saved scores were made with other weights")
    left = [p for p in chunks(len(test)) if not path_of(out_dir, name, p).exists()]
    if left:
        copies = [hc.as_window(e) for e in test["plag_elements"]]
        ids = test["window_id"].astype(int).tolist()
        model = sc.load_cnn(config, weights, device)
        f_all = sc.cnn_features(model, sc.originals(test), config, profile, device)
        for p in left:
            t = time.time()
            f = sc.cnn_features(model, copies[p.start : p.stop], config, profile, device)
            scores = sc.cnn_scores(model, f, f_all, profile, device)
            if not np.isfinite(scores).all():
                raise RuntimeError(f"STOP: {name} has scores that are not numbers")
            sc.save_cnn(path_of(out_dir, name, p), scores, ids[p.start : p.stop], test)
            log(f"model {name}: queries {p.start + 1:,} to {p.stop:,} of {len(test):,} scored in {time.time() - t:.0f} s")
        del model, f_all, f
        rs.s5.free_memory()
    else:
        log(f"model {name}: all light edits done earlier")
    difference = repeat_check(name, saved, out_dir, test)
    if not difference <= sc.SCORE_TOLERANCE:
        raise RuntimeError(f"STOP: model {name} does not repeat its step 5 control scores (largest difference {difference:.6f})")
    log(f"PASS  model {name} repeats its step 5 control scores: largest difference {difference:.6f}")


def load(name: str, out_dir: Path, test: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    parts = [sc.load_cnn_scores(path_of(out_dir, name, p), test) for p in chunks(len(test))]
    ids = [i for _, x in parts for i in x]
    if ids != test["window_id"].astype(int).tolist():
        raise ValueError(f"model {name}: the saved queries are not all test windows in order")
    return np.concatenate([s for s, _ in parts]), ids


def repeat_check(name: str, saved: Path, out_dir: Path, test: pd.DataFrame) -> float:
    """Largest difference from the control scores that step 5 saved for its 300 queries."""
    scores, ids = load(name, out_dir, test)
    old, old_ids = sc.load_cnn_scores(sc.cnn_path(saved, "control"), test)
    row = {w: i for i, w in enumerate(ids)}
    return float(np.abs(scores[[row[w] for w in old_ids]] - old).max())


# ----------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------


def baselines(results_dir: Path) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Per-query scores of the current CNN and edit distance, and whether they repeat the reported ones."""
    clean, cnn = load_clean_test(results_dir)
    copies, originals = ([tokenize_elements(list(e), "A_round_001") for e in clean[c]] for c in ("plag_elements", "orig_elements"))
    ed = np.empty((len(clean), len(clean)), dtype=np.float32)
    _compute_edit_distance_matrix(copies, originals, ed)
    checks = {f"{k}, exact window": v for k, v in check_scores(results_dir, ed, cnn).items()}
    ids = clean["window_id"].astype(int).tolist()
    frames = [sc.per_query(m, ids, clean).assign(method=n) for n, m in (("current", cnn), ("ed", ed))]
    for f, label in zip(frames, ("CNN", "Edit distance")):
        got = round(100 * float(f["right_song"].mean()), 2)
        want = RIGHT_SONG[f["method"].iloc[0]]
        checks[f"{label}, right song"] = {"got": got, "expected": want, "passed": abs(got - want) < 0.006}
    return pd.concat(frames, ignore_index=True), checks


def compare(per_query: pd.DataFrame, test: pd.DataFrame, n_resamples: int = sc.N_RESAMPLES) -> pd.DataFrame:
    """Accuracy of each method and the gaps, overall and by edit type, with intervals by song."""
    info = test.assign(window_id=test["window_id"].astype(int)).set_index("window_id")
    rows = []
    for metric in sc.SCORES:
        wide = per_query.pivot(index="window_id", columns="method", values=metric)[list(NAMES)]
        if wide.isna().any().any() or set(wide.index) != set(info.index):
            raise ValueError("A method is missing some queries")
        edit = info.loc[wide.index, "method"].astype(str)
        for name in ("all", *EDITS):
            part = wide if name == "all" else wide[(edit == name).to_numpy()]
            if part.empty:
                continue
            songs = info.loc[part.index, "song_id"].astype(str).tolist()
            values = part.to_numpy(dtype=np.float64)
            boot = sc.song_bootstrap(values, songs, n_resamples)
            col = {m: i for i, m in enumerate(part.columns)}
            series = [(NAMES[m], values[:, i], boot[:, i]) for m, i in col.items()]
            series += [(f"{a} - {b}", values[:, col[a]] - values[:, col[b]], boot[:, col[a]] - boot[:, col[b]]) for a, b in GAPS]
            for what, v, b in series:
                low, high = np.percentile(b, [2.5, 97.5])
                rows.append({"score": metric, "edit": name, "queries": len(part), "what": what,
                             "value": 100 * v.mean(), "low": 100 * low, "high": 100 * high})  # fmt: skip
    return pd.DataFrame(rows)


def report(table: pd.DataFrame) -> str:
    cell = {(r.score, r.edit, r.what): r for r in table.itertuples(index=False)}
    edits = list(dict.fromkeys(table["edit"]))
    out = ["# Phase 2, step 5b: all light-edit queries", "",
           "Expected top-1 in percent, 95% intervals by song. One training run per model: gaps under about 15 points are not "
           "treated as real effects of training, even when the interval leaves out zero."]  # fmt: skip
    for metric in sc.SCORES:
        out += ["", f"## {sc.SCORE_NAMES[metric]}", ""]
        rows = [[e, f"{cell[metric, e, NAMES['2']].queries:,}",
                 *(f"{r.value:.2f} ({r.low:.2f} to {r.high:.2f})" for r in (cell[metric, e, n] for n in NAMES.values()))] for e in edits]  # fmt: skip
        out += sc._markdown(["edit", "queries", *NAMES.values()], rows)
        out += ["", "Gaps in points:", ""]
        rows = [[e, *(f"{r.value:+.2f} ({r.low:+.2f} to {r.high:+.2f})" for r in (cell[metric, e, f"{a} - {b}"] for a, b in GAPS))]
                for e in edits]  # fmt: skip
        out += sc._markdown(["edit", *(f"{NAMES[a]} minus {NAMES[b]}" for a, b in GAPS)], rows)
    return "\n".join(out) + "\n"
