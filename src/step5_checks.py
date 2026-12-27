"""Phase 2, step 5: the short test run, before any real training.

Uses training and validation windows only. Test-run checkpoints are never continued into a real run.
"""

from __future__ import annotations

import gc
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch

from src import hard_pairs as hp
from src import retrain as rt
from src import score_methods as sc

N_SMALL = 640
LEARNING_EPOCHS = 20
LEARNING_LIMIT = 0.85  # last training loss / first
RESUME_TOLERANCE = 0.001
N_SCORED = 50


def load_windows(results_dir: Path, config: dict[str, Any], pictures: bool) -> tuple[hp.Windows, hp.Windows]:
    """The clean training and validation windows. The test copies are read only to leave out their hosts."""
    phase2 = Path(results_dir) / "phase2"
    clean = phase2 / "step0_v2" / "clean_v2"
    matches = pd.read_parquet(phase2 / "step0_v2" / "matches.parquet", columns=["window_a", "window_b", "song_a", "song_b"])
    used = hp.step2_hosts(pd.read_parquet(phase2 / "step2" / "copies.parquet", columns=["host_window_id"]))
    train = hp.Windows(hp.load_split(clean, "train"), matches, config, pictures=pictures)
    val = hp.Windows(hp.load_split(clean, "val"), matches, config, not_hosts=used, pictures=pictures)
    if set(train.songs) & set(val.songs):
        raise ValueError("A song is in both training and validation")
    return train, val


def small_anchors(windows: hp.Windows, n: int = N_SMALL) -> np.ndarray:
    return np.sort(np.random.default_rng(hp.SEED).choice(len(windows), size=min(n, len(windows)), replace=False))


def make_pairs(
    model: str, train: hp.Windows, val: hp.Windows, tables: dict[str, pd.DataFrame], small: bool = False
) -> tuple[hp.PairSet, hp.PairSet]:
    """The training and validation pairs of one model. `small` uses a few windows of each."""
    pick = small_anchors if small else lambda _: None
    return (
        hp.PairSet(train, model, tables["train"], hp.SEED, pick(train)),
        hp.PairSet(val, model, tables["val"], hp.VAL_SEED, pick(val)),
    )


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def check_learning(model: str, pairs: tuple[hp.PairSet, hp.PairSet], config: dict[str, Any], folder: Path, **kw: Any) -> dict[str, Any]:
    """Does the training loss fall on a few windows?"""
    epochs = kw.pop("epochs", LEARNING_EPOCHS)
    quiet = {"log": lambda _: None} | kw
    out = rt.train(model, *pairs, config, folder / f"learning_{model}", folder / f"learning_{model}.csv",
                   max_epochs=epochs + 1, patience=epochs + 1, save_every=epochs + 1, stop_after=epochs, **quiet)  # fmt: skip
    free_memory()
    losses = [h["train_loss"] for h in out["history"]]
    return {"model": model, "first": losses[0], "last": losses[-1], "epochs": len(losses),
            "passed": losses[-1] <= LEARNING_LIMIT * losses[0]}  # fmt: skip


def check_resume(pairs: tuple[hp.PairSet, hp.PairSet], config: dict[str, Any], folder: Path, **kw: Any) -> dict[str, Any]:
    """4 epochs in one go against 2, a restart, then 2 more. Then a damaged save."""
    log = kw.pop("log", print)
    fixed = {"max_epochs": 5, "patience": 5, "save_every": 2, "log": lambda _: None} | kw
    before = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    try:
        def run(name: str, epochs: int) -> list[dict[str, Any]]:
            out = rt.train("2", *pairs, config, folder / name, folder / f"{name}.csv", stop_after=epochs, **fixed)
            free_memory()
            return out["history"]

        whole = run("whole", 4)
        run("parts", 2)
        parts = run("parts", 4)
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = before

    same = all(a[k] == b[k] for a, b in zip(whole, parts) for k in ("train_digest", "val_digest"))
    gap = max(abs(a[k] - b[k]) for a, b in zip(whole, parts) for k in ("train_loss", "val_loss"))

    # Cut the newest save in half. The one before it must be used.
    newest, note = rt.find_slot(folder / "parts", "last", log=log)
    os.truncate(newest, newest.stat().st_size // 2)
    fallback = rt.find_slot(folder / "parts", "last", log=log)
    used = fallback[1]["epoch"] if fallback else None
    return {
        "epochs": len(parts), "same_pairs": bool(same), "largest_loss_difference": float(gap),
        "damaged_epoch": note["epoch"], "used_epoch": used,
        "resume_passed": bool(same and len(parts) == len(whole) == 4 and gap <= RESUME_TOLERANCE),
        "damage_passed": (note["epoch"], used) == (4, 2),
    }  # fmt: skip


def time_epoch(model: str, pairs: tuple[hp.PairSet, hp.PairSet], config: dict[str, Any], folder: Path, **kw: Any) -> dict[str, Any]:
    """One full epoch with validation, and the time to save its checkpoint in `folder`."""
    t = time.perf_counter()
    out = rt.train(model, *pairs, config, folder / f"speed_{model}", folder / f"speed_{model}.csv",
                   max_epochs=2, patience=2, save_every=1, stop_after=1, **({"log": lambda _: None} | kw))  # fmt: skip
    total = time.perf_counter() - t
    free_memory()
    h = out["history"][0]
    return {"model": model, "epoch_seconds": h["seconds"], "save_seconds": h["save_seconds"],
            "startup_seconds": total - h["seconds"] - h["save_seconds"], "vram_gb": h["vram_gb"], "drawn": h["drawn"]}  # fmt: skip


def check_scoring(
    weights: Path, val: hp.Windows, config: dict[str, Any], profile: Any, device: Any, n: int = N_SCORED
) -> dict[str, Any]:
    """Load saved weights and score validation copies against all validation originals, twice."""
    order = np.random.default_rng(hp.SEED).permutation(len(val))[:n]
    frame = pd.DataFrame({"window_id": val.ids, "song_id": val.songs})

    def score() -> tuple[np.ndarray, float]:
        model = sc.load_cnn(config, weights, device)
        f_all = sc.cnn_features(model, val.originals, config, profile, device)
        f_copies = sc.cnn_features(model, [val.light[i] for i in order], config, profile, device)
        t = time.perf_counter()
        scores = sc.cnn_scores(model, f_copies, f_all, profile, device)
        seconds = time.perf_counter() - t
        del model, f_all, f_copies
        free_memory()
        return scores, seconds

    first, _ = score()
    second, seconds = score()
    result = sc.per_query(first, [int(val.ids[i]) for i in order], frame)
    return {
        "queries": len(order), "candidates": len(val), "largest_difference": float(np.abs(first - second).max()),
        "seconds_per_pair": seconds / first.size, "right_song": 100 * float(result["right_song"].mean()),
        "passed": bool(first.dtype == np.float32 and np.isfinite(first).all() and np.abs(first - second).max() <= 0.001),
    }  # fmt: skip


def read_train_log(path: Path) -> pd.DataFrame:
    """An original training log, checked for missing epochs."""
    log = pd.read_csv(path)
    if log["epoch"].tolist() != list(range(len(log))):
        raise ValueError(f"{Path(path).name}: epochs are missing or repeated")
    return log


def log_report(name: str, log: pd.DataFrame) -> str:
    r = rt.replay(log["val_loss"].tolist())
    s = log["epoch_time_s"]
    where = f"would stop at epoch {r['stops_at']}" if r["stopped"] else f"would still be running at epoch {r['stops_at']}"
    return "\n".join([
        f"{name}: {r['epochs']} epochs, {s.min():.1f} to {s.max():.1f} s each, median {s.median():.1f} s, "
        f"{s.sum() / 3600:.2f} hours in total ({', '.join(sorted(set(log['gpu_name'])))})",
        f"  lowest validation loss {r['full_best_loss']:.4f} at epoch {r['full_best_epoch']}",
        f"  with the {rt.PATIENCE}-epoch rule it {where}, best {r['best_loss']:.4f} at epoch {r['best_epoch']}",
    ])  # fmt: skip


def drive_report(folder: Path, need_gb: float) -> tuple[str, bool]:
    free = shutil.disk_usage(folder).free / 1e9
    ok = free >= need_gb
    return f"{'PASS' if ok else 'STOP'}  {free:.0f} GB free, {need_gb:.0f} GB needed", ok


def forecast_report(f: dict[str, Any]) -> str:
    lines = [f"Used so far: {f['used_hours']:.2f} hours"]
    lines += [f"Model {m}, {f['epochs']} epochs with scoring: {h:.2f} hours" for m, h in f["hours_per_run"].items()]
    lines.append(f"{'PASS' if f['ok'] else 'STOP'}  total {f['total_hours']:.2f} hours, limit {f['limit_hours']}")
    return "\n".join(lines)
