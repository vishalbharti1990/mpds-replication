"""Phase 2, step 5: score a finished model, compare it, clean up, and track A100 hours.

Rules: `docs/roadmap/phase2_step5_plan.md`. A model is scored only after its training has finished
and its saved best weights give the logged validation loss again.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src import hard_pairs as hp
from src import harder_copies as hc
from src import retrain as rt
from src import score_methods as sc
from src import step5_checks as s5
from src.model import MPDSiameseCNN
from src.train import resolve_num_workers

LOSS_TOLERANCE = 0.001
MAIN = ("control", "key_5", "partial_4_moved", "combined")
N_CHECK = 20  # queries of the current CNN scored again, against step 3
SLOW_TIMES, SLOW_ROW = 1.5, 3  # warn after 3 epochs in a row above 1.5 times the normal time
OTHER_HOURS = 0.15  # checks and tables after training, about what 1a and 1b needed
RUNS, TEST_RUNS = "phase2_step5", "phase2_step5_test"


def read(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------
# A100 hours
# ----------------------------------------------------------------------


class Clock:
    """Hours of this session, saved at every tick so a disconnect loses little."""

    def __init__(self, folder: Path, started: float) -> None:
        self.started = started
        self.path = Path(folder) / f"session_{int(started)}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tick()

    def tick(self) -> None:
        rt._write_json(self.path, {"hours": (time.time() - self.started) / 3600})

    def log(self, message: str) -> None:
        print(message, flush=True)
        self.tick()


def used_hours(folder: Path, test_run: dict[str, Any]) -> float:
    """The short test run plus every session since."""
    return test_run["forecast"]["used_hours"] + sum(read(p)["hours"] for p in Path(folder).glob("session_*.json"))


def time_left(
    clock_folder: Path, test_run: dict[str, Any], checkpoints: Path, scored: Callable[[str], int], epochs_done: dict[str, int],
) -> dict[str, Any]:  # fmt: skip
    """Hours used, plus what is left if every unfinished model goes to 100 epochs.

    Speeds come from the test run, or from the slowest finished model compared with it."""
    speed = test_run["speed"]
    base = {"1a": speed["1b"]["epoch_seconds"], "1b": speed["1b"]["epoch_seconds"], "2": speed["2"]["epoch_seconds"]}
    save = speed["1b"]["save_seconds"]
    startup = max(s["startup_seconds"] for s in speed.values()) + 180  # 3 minutes to set up a session
    scoring = scoring_hours(test_run)
    done = {m: read(p) for m in rt.ORDER if (p := Path(checkpoints) / f"{m}_seed42" / "done.json").exists()}
    slower = max([1.0] + [float(np.median([h["seconds"] for h in d["history"]])) / base[m] for m, d in done.items()])
    left = {}
    for m in rt.ORDER:
        hours = scoring * (1 - scored(m) / len(hc.CONDITIONS))
        if m not in done:
            epochs = rt.MAX_EPOCHS - epochs_done.get(m, 0)
            hours += (startup + epochs * base[m] * slower + np.ceil(epochs / rt.SAVE_EVERY) * save) / 3600
        left[m] = float(hours)
    used = used_hours(clock_folder, test_run)
    total = used + sum(left.values())
    return {"used_hours": used, "hours_left": left, "total_hours": total, "limit_hours": rt.LIMIT_HOURS,
            "ok": total <= rt.LIMIT_HOURS}  # fmt: skip


def time_report(t: dict[str, Any]) -> str:
    lines = [f"A100 hours used so far: {t['used_hours']:.2f}"]
    lines += [f"  model {m}: at most {h:.2f} hours left" for m, h in t["hours_left"].items() if h > 0.001]
    lines.append(f"{'PASS' if t['ok'] else 'STOP'}  at most {t['total_hours']:.2f} hours in total, limit {t['limit_hours']}")
    return "\n".join(lines)


def scoring_hours(test_run: dict[str, Any]) -> float:
    return 300 * 16 * 3929 * test_run["scoring"]["seconds_per_pair"] / 3600


class Watch:
    """Follows a training run: warns about slow epochs, and stops it at a save if the hours would not be enough."""

    def __init__(self, clock: Clock, test_run: dict[str, Any], model: str, status: Callable[[], str] | None = None) -> None:
        self.clock, self.test_run = clock, test_run
        self.normal = test_run["speed"]["2" if model == "2" else "1b"]["epoch_seconds"]
        self.status = status or (lambda: gpu_report(False))
        self.slow = 0

    def __call__(self, history: list[dict[str, Any]], saved: bool) -> str | None:
        self.slow = self.slow + 1 if history[-1]["seconds"] > SLOW_TIMES * self.normal else 0
        if self.slow and self.slow % SLOW_ROW == 0:
            self.clock.log(f"WARNING: {self.slow} epochs in a row took more than {SLOW_TIMES * self.normal:.0f} s "
                           f"(normal: {self.normal:.0f} s)\n{self.status()}")  # fmt: skip
        if not saved:
            return None
        self.clock.tick()
        used = used_hours(self.clock.path.parent, self.test_run)
        epochs = rt.MAX_EPOCHS - len(history)
        per_epoch = float(np.mean([h["seconds"] for h in history[-rt.SAVE_EVERY :]]))
        save = float(np.mean([h["save_seconds"] for h in history if h["save_seconds"]] or [0.0]))
        left = (epochs * per_epoch + np.ceil(epochs / rt.SAVE_EVERY) * save) / 3600 + scoring_hours(self.test_run) + OTHER_HOURS
        text = f"at most {used + left:.2f} hours in total, limit {rt.LIMIT_HOURS:g} ({used:.2f} used, {per_epoch:.0f} s per epoch lately)"
        self.clock.log(f"   {text}")
        return text if used + left > rt.LIMIT_HOURS else None


def _smi(kind: str, fields: str) -> list[list[str]]:
    r = subprocess.run(["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=30)  # fmt: skip
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or r.stdout.strip())
    return [[x.strip() for x in line.split(",")] for line in r.stdout.splitlines() if line.strip()]


def _own_gb() -> float:
    """What this notebook holds on the GPU, with about 0.6 GB for the driver's own part."""
    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return 0.0
    return torch.cuda.memory_reserved() / 1024**3 + 0.6


def gpu_report(idle: bool = True, samples: int = 5, wait: float = 1.0) -> str:
    """Memory and use of the GPU. With `idle` (nothing of ours is running), also look for other work on it."""
    try:
        rows = []
        for i in range(samples if idle else 1):
            if i:
                time.sleep(wait)
            rows.append(_smi("gpu", "memory.used,memory.total,utilization.gpu,temperature.gpu,clocks.sm")[0])
        used, total = (float(x) / 1024 for x in rows[-1][:2])
        use = [float(r[2]) for r in rows if r[2].replace(".", "").isdigit()]
        load = f", processor load {os.getloadavg()[0]:.1f} on {os.cpu_count()} cores"
        text = (f"GPU memory {used:.1f} of {total:.1f} GB, use {f'{np.median(use):.0f}%' if use else 'unknown'}, "
                f"{rows[-1][3]} C, clock {rows[-1][4]} MHz{load}")  # fmt: skip
        if not idle:
            return text
        listed = _smi("compute-apps", "pid,used_memory")
    except (OSError, RuntimeError, ValueError, IndexError, subprocess.SubprocessError) as e:
        return f"WARNING: the GPU's state could not be read ({e})"
    signs = []
    own = _own_gb()
    if used - own > 1:
        signs.append(f"{used - own:.1f} GB is in use that this notebook does not hold")
    if use and np.median(use) > 10:
        signs.append(f"it is {np.median(use):.0f}% busy while this notebook does nothing")
    if len(listed) > (own > 0):
        signs.append(f"{len(listed)} programs are listed on it, {int(own > 0)} expected")
    if signs:
        return f"{text}\nWARNING: something else seems to be running on the GPU: " + "; ".join(signs)
    return f"{text}\nPASS  no sign of anything else on the GPU (Colab may hide other programs, so this uses memory and use too)"


def saved_epochs(run_dir: Path) -> int:
    """Epochs in the newest save, from its note."""
    return max([read(p)["epoch"] for p in Path(run_dir).glob("last_*.json")], default=0)


# ----------------------------------------------------------------------
# The saved best weights
# ----------------------------------------------------------------------


def best_weights(run_dir: Path) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """The undamaged best weights of a finished run, their note, and the run's result."""
    path = Path(run_dir) / "done.json"
    if not path.exists():
        raise RuntimeError("STOP: training has not finished")
    done = read(path)
    found = rt.find_slot(Path(run_dir), "best", done["best_epoch"])
    if found is None:
        raise RuntimeError("STOP: the best weights are missing or damaged")
    return *found, done


def check_weights(
    run_dir: Path, val_pairs: hp.PairSet, config: dict[str, Any], profile: Any, device: torch.device,
    build: Callable[[dict[str, Any]], nn.Module] = MPDSiameseCNN, workers: int | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Load the best weights and measure the validation loss again, exactly as in training."""
    path, note, done = best_weights(run_dir)
    if val_pairs.model != done["model"]:
        raise ValueError("The validation pairs were made for another model")
    model = build(config)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    val_pairs.set_epoch(0)
    loader = rt.make_loader(val_pairs, config, val_pairs.seed, False, resolve_num_workers(config) if workers is None else workers)
    loss, _, digest = rt.run_epoch(model.to(device), loader, profile, device)
    logged = done["history"][done["best_epoch"] - 1]
    difference = abs(loss - logged["val_loss"])
    del model
    s5.free_memory()
    return {
        "model": done["model"], "best_epoch": done["best_epoch"], "file": path.name, "sha256": note["sha256"],
        "logged_loss": logged["val_loss"], "loss_again": loss, "same_pairs": digest == logged["val_digest"],
        "passed": bool(difference <= LOSS_TOLERANCE and digest == logged["val_digest"]),
    }  # fmt: skip


# ----------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------


def chosen_copies(copies: pd.DataFrame, queries: list[int]) -> pd.DataFrame:
    part = copies[copies["window_id"].astype(int).isin(queries)]
    if len(part) != len(queries) * len(hc.CONDITIONS) or (part["skipped"] != "").any():
        raise ValueError("Some of the chosen queries do not have all 16 copies")
    return part


def check_current_cnn(
    model: nn.Module, f_all: torch.Tensor, test: pd.DataFrame, copies: pd.DataFrame, step3: Path, config: dict[str, Any],
    profile: Any, device: torch.device, n: int = N_CHECK,
) -> float:  # fmt: skip
    """Score a few control copies with the current CNN. Returns the largest difference from step 3."""
    ids, windows = sc.built(copies, "control")
    new = sc.cnn_scores(model, sc.cnn_features(model, windows[:n], config, profile, device), f_all, profile, device)
    saved, saved_ids = sc.load_cnn_scores(sc.cnn_path(step3, "control"), test)
    return float(np.abs(new - saved[[saved_ids.index(i) for i in ids[:n]]]).max())


def n_scored(out_dir: Path) -> int:
    return sum(sc.cnn_path(out_dir, c).exists() for c in hc.CONDITIONS)


def score_model(
    weights: Path, sha256: str, out_dir: Path, test: pd.DataFrame, copies: pd.DataFrame, config: dict[str, Any],
    profile: Any, device: torch.device, log: Callable[[str], None] = print,
) -> None:  # fmt: skip
    """Score every condition in fp32, one file each. Run again to continue."""
    out_dir = Path(out_dir)
    note = out_dir / "weights.json"
    if not note.exists():
        if n_scored(out_dir):
            raise RuntimeError("STOP: scores exist, but not which weights made them")
        out_dir.mkdir(parents=True, exist_ok=True)
        rt._write_json(note, {"sha256": sha256})
    if read(note)["sha256"] != sha256:
        raise RuntimeError("STOP: the saved scores were made with other weights")
    if n_scored(out_dir) == len(hc.CONDITIONS):
        log("All 16 conditions: done earlier")
        return
    model = sc.load_cnn(config, weights, device)
    f_all = sc.cnn_features(model, sc.originals(test), config, profile, device)
    for condition in hc.CONDITIONS:
        path = sc.cnn_path(out_dir, condition)
        if path.exists():
            log(f"{sc.stem(condition)}: done earlier")
            continue
        t = time.time()
        ids, windows = sc.built(copies, condition)
        scores = sc.cnn_scores(model, sc.cnn_features(model, windows, config, profile, device), f_all, profile, device)
        if not np.isfinite(scores).all():
            raise RuntimeError(f"STOP: {condition} has scores that are not numbers")
        sc.save_cnn(path, scores, ids, test)
        log(f"{sc.stem(condition)}: {len(ids)} queries scored in {time.time() - t:.0f} s")
    del model, f_all
    s5.free_memory()


# ----------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------


def load_all(step3: Path, scores: dict[str, Path], queries: list[int], test: pd.DataFrame) -> pd.DataFrame:
    """Per-query results of the step 3 methods, the current CNN and the new models, on the chosen queries."""
    frames = [sc.load_results(step3, test).replace({"method": {"cnn": "current"}})]
    for name, folder in scores.items():
        for condition in hc.CONDITIONS:
            matrix, ids = sc.load_cnn_scores(sc.cnn_path(folder, condition), test)
            frames.append(sc.per_query(matrix, ids, test).assign(method=name, condition=condition))
    results = pd.concat(frames, ignore_index=True)
    results = results[results["window_id"].isin(queries)]
    counts = results.groupby(["condition", "method"])["window_id"].agg(["size", "nunique"])
    if not (counts == len(queries)).all().all() or len(counts) != 16 * (len(sc.METHODS) + len(scores)):
        raise ValueError("A method is missing some of the chosen queries")
    return results


def compare_with(
    results: pd.DataFrame, model: str, test: pd.DataFrame, n_resamples: int = sc.N_RESAMPLES,
    conditions: tuple[str, ...] = hc.CONDITIONS, main: tuple[str, ...] = MAIN,
) -> pd.DataFrame:  # fmt: skip
    """Accuracy of every method, and the gap `model` minus that method, on the same resampled songs."""
    songs_of = dict(zip(test["window_id"].astype(int), test["song_id"].astype(str)))
    rows = []
    for score in sc.SCORES:
        for condition in conditions:
            wide = results[results["condition"] == condition].pivot(index="window_id", columns="method", values=score)
            values = wide.to_numpy(dtype=np.float64)
            boot = sc.song_bootstrap(values, [songs_of[int(w)] for w in wide.index], n_resamples)
            k = list(wide.columns).index(model)
            for i, method in enumerate(wide.columns):
                low, high = np.percentile(boot[:, i], [2.5, 97.5])
                gap_low, gap_high = np.percentile(boot[:, k] - boot[:, i], [2.5, 97.5])
                rows.append({
                    "score": score, "condition": condition, "main": condition in main, "method": method, "queries": len(wide),
                    "accuracy": 100 * values[:, i].mean(), "low": 100 * low, "high": 100 * high,
                    "gap": 100 * (values[:, k].mean() - values[:, i].mean()), "gap_low": 100 * gap_low, "gap_high": 100 * gap_high,
                })  # fmt: skip
    return pd.DataFrame(rows)


def results_report(table: pd.DataFrame, model: str, against: str = "current") -> str:
    """The model, what it is compared with, and the step 3 methods."""
    names = {"current": "current CNN", **{m: f"model {m}" for m in rt.ORDER}, **{m: sc.LABELS[m] for m in sc.CPU_METHODS}}
    cell = {(r.score, r.condition, r.method): r for r in table.itertuples(index=False)}
    n = int(table["queries"].iloc[0])
    out = [f"# Phase 2, step 5: {names[model]}", "",
           f"{n} queries, expected top-1 in percent, 95% intervals by song. One training run (seed 42), so a gap may "
           "also be run-to-run variation, which the intervals do not cover."]  # fmt: skip
    groups = (("main comparisons", MAIN), ("other conditions (secondary)", [c for c in hc.CONDITIONS if c not in MAIN]))
    for score in sc.SCORES:
        for title, conditions in groups:
            out += ["", f"## {sc.SCORE_NAMES[score]}: {title}", ""]
            rows = []
            for c in conditions:
                a, b = cell[score, c, model], cell[score, c, against]
                clear = "yes" if b.gap_low > 0 or b.gap_high < 0 else "no"
                rows.append([c, *(f"{x.accuracy:.2f} ({x.low:.2f} to {x.high:.2f})" for x in (a, b)),
                             f"{b.gap:+.2f} ({b.gap_low:+.2f} to {b.gap_high:+.2f})", clear])  # fmt: skip
            out += sc._markdown(["condition", names[model], names[against], "gap", "interval leaves out zero"], rows)
    others = [m for m in names if m in set(table["method"]) and m not in (model, against)]
    out += ["", f"## Right song: the other methods on the same {n} queries", ""]
    out += sc._markdown(["condition", names[model], *(names[m] for m in others)],
                        [[c, *(f"{cell['right_song', c, m].accuracy:.2f}" for m in (model, *others))] for c in hc.CONDITIONS])  # fmt: skip
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------
# Deleting checkpoints that are no longer needed
# ----------------------------------------------------------------------


def files_to_delete(checkpoints: Path, model: str, weights_check: dict[str, Any], out_dir: Path) -> list[Path]:
    """The full checkpoints of one finished and scored run, and the test run. Nothing else.

    `checkpoints` is the folder that holds all runs. Best weights of the real run are never listed."""
    root = Path(checkpoints)
    if root.is_symlink() or root.name != "checkpoints" or model not in rt.ORDER:
        raise ValueError("Refusing to delete here")
    run_dir = root / RUNS / f"{model}_seed42"
    _, note, _ = best_weights(run_dir)
    if not weights_check["passed"] or (weights_check["model"], weights_check["sha256"]) != (model, note["sha256"]):
        raise RuntimeError("STOP: the best weights have not been checked")
    if n_scored(out_dir) != len(hc.CONDITIONS) or read(Path(out_dir) / "weights.json")["sha256"] != note["sha256"]:
        raise RuntimeError("STOP: the model has not been scored on all conditions")
    files = [p for s in (0, 1) for p in (run_dir / f"last_{s}.pt", run_dir / f"last_{s}.json") if p.exists()]
    test_run = root / TEST_RUNS
    if test_run.exists():
        found = [p for p in sorted(test_run.rglob("*")) if not p.is_dir() or p.is_symlink()]
        allowed = {f"{k}_{s}.{e}" for k in ("last", "best") for s in (0, 1) for e in ("pt", "json")} | {"speed_1b.csv", "done.json"}
        strange = [p for p in found if p.is_symlink() or p.name not in allowed]
        if strange:
            raise RuntimeError(f"STOP: files that the test run did not make: {[str(p) for p in strange]}")
        files += found
    for p in files:
        parts = p.relative_to(root).parts
        if p.is_symlink() or not (parts[0] == TEST_RUNS or (parts[:2] == (RUNS, f"{model}_seed42") and p.name.startswith("last_"))):
            raise RuntimeError(f"STOP: {p} may not be deleted")
    return files


def delete_files(files: list[Path], checkpoints: Path, model: str) -> None:
    """Delete the listed files, and the test run's empty folders. The best weights must still be there after."""
    for p in files:
        p.unlink()
    test_run = Path(checkpoints) / TEST_RUNS
    if test_run.exists():
        for folder in sorted((p for p in test_run.rglob("*") if p.is_dir()), reverse=True):
            folder.rmdir()
        test_run.rmdir()
    best_weights(Path(checkpoints) / RUNS / f"{model}_seed42")
