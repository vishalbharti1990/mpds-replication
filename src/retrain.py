"""Phase 2, step 5: train one model, with early stopping and saves that survive a disconnect.

The network, optimizer, loss and batches are those of `src/train.py`, which stays unchanged.
Rules: `docs/roadmap/phase2_step5_plan.md`. Epochs are counted from 1 here.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src import hard_pairs as hp
from src.bench import RuntimeProfile, resolve_device_profile, seed_everything
from src.data.pairs import BalancedPairBatchSampler
from src.model import MPDSiameseCNN
from src.train import capture_rng_states, resolve_num_workers, restore_rng_states

# Fixed before any retraining.
PATIENCE = 25
MAX_EPOCHS = 100
SAVE_EVERY = 5
LIMIT_HOURS = 9.0  # 7.5 until model 1b was done; raised by the user before model 2
ORDER = ("1a", "1b", "2")


# ----------------------------------------------------------------------
# Stopping
# ----------------------------------------------------------------------


def best_epoch(losses: list[float]) -> int:
    """Epoch (from 1) with the lowest validation loss, the earliest on a tie."""
    return int(np.argmin(losses)) + 1


def should_stop(losses: list[float], patience: int = PATIENCE, max_epochs: int = MAX_EPOCHS) -> bool:
    """No new lowest loss for `patience` epochs in a row, or the last allowed epoch is done."""
    return bool(losses) and (len(losses) >= max_epochs or len(losses) - best_epoch(losses) >= patience)


def replay(losses: list[float], patience: int = PATIENCE, max_epochs: int = MAX_EPOCHS) -> dict[str, Any]:
    """Where a finished run would have stopped under the rule."""
    for n in range(1, len(losses) + 1):
        if should_stop(losses[:n], patience, max_epochs):
            break
    kept, full = best_epoch(losses[:n]), best_epoch(losses)
    return {
        "epochs": len(losses), "stops_at": n, "stopped": should_stop(losses[:n], patience, max_epochs),
        "best_epoch": kept, "best_loss": losses[kept - 1],
        "full_best_epoch": full, "full_best_loss": losses[full - 1],
    }  # fmt: skip


# ----------------------------------------------------------------------
# Saving in two slots
# ----------------------------------------------------------------------


class _HashingFile:
    """Counts and hashes what is written, so a half-written file can be told apart later."""

    def __init__(self, f: Any) -> None:
        self.f, self.sha, self.size = f, hashlib.sha256(), 0

    def write(self, data: Any) -> int:
        self.sha.update(data)
        self.size += len(data)
        return self.f.write(data)

    def flush(self) -> None:
        self.f.flush()


def _meta(folder: Path, name: str, slot: int) -> dict[str, Any] | None:
    path = folder / f"{name}_{slot}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def save_slot(folder: Path, name: str, epoch: int, state: Any, keep: int | None = None, **extra: Any) -> Path:
    """Save to the slot that does not hold epoch `keep`. The note beside it is written last."""
    folder.mkdir(parents=True, exist_ok=True)
    epochs = [(_meta(folder, name, s) or {"epoch": -1})["epoch"] for s in (0, 1)]
    free = [s for s in (0, 1) if keep is None or epochs[s] != keep]
    slot = min(free, key=lambda s: epochs[s])
    path, note = folder / f"{name}_{slot}.pt", folder / f"{name}_{slot}.json"
    note.unlink(missing_ok=True)
    with open(path, "wb") as f:
        hashing = _HashingFile(f)
        torch.save(state, hashing)
        f.flush()
        os.fsync(f.fileno())
    _write_json(note, {"epoch": int(epoch), "size": hashing.size, "sha256": hashing.sha.hexdigest(), **extra})
    return path


def slot_ok(folder: Path, name: str, slot: int) -> bool:
    note, path = _meta(folder, name, slot), folder / f"{name}_{slot}.pt"
    if note is None or not path.exists() or path.stat().st_size != note["size"]:
        return False
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == note["sha256"]


def find_slot(folder: Path, name: str, epoch: int | None = None, log: Callable[[str], None] = print) -> tuple[Path, dict[str, Any]] | None:
    """The newest undamaged save, or the undamaged save of one epoch."""
    notes = [(s, _meta(folder, name, s)) for s in (0, 1)]
    notes = sorted(((s, n) for s, n in notes if n), key=lambda x: -x[1]["epoch"])
    for slot, note in notes:
        if epoch is not None and note["epoch"] != epoch:
            continue
        if slot_ok(folder, name, slot):
            return folder / f"{name}_{slot}.pt", note
        log(f"{name}_{slot}.pt (epoch {note['epoch']}) is damaged and is not used")
    return None


# ----------------------------------------------------------------------
# One epoch
# ----------------------------------------------------------------------


def run_epoch(
    model: nn.Module, loader: DataLoader, profile: RuntimeProfile, device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, dict[str, Any], str]:  # fmt: skip
    """Train for one epoch, or only measure the loss without an optimizer.

    Returns the mean batch loss, what was drawn, and a fingerprint of the pairs and pictures."""
    training = optimizer is not None
    model.train(training)
    criterion = nn.BCEWithLogitsLoss()
    use_autocast = device.type == "cuda" and profile.precision == "bf16"
    total, infos, all_labels = 0.0, [], []
    with torch.set_grad_enabled(training):
        for a, b, labels, info in loader:
            infos.append(info.numpy())
            all_labels.append(labels.numpy())
            a = a.to(device, non_blocking=True).to(torch.float32) / 255.0
            b = b.to(device, non_blocking=True).to(torch.float32) / 255.0
            y = labels.to(device, non_blocking=True).unsqueeze(1)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_autocast):
                loss = criterion(model(a, b), y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += float(loss.detach().item())
    mean = total / len(infos)
    if not np.isfinite(mean):
        raise RuntimeError("STOP: the loss is not a number")
    info, labels = np.concatenate(infos), np.concatenate(all_labels)
    digest = hashlib.sha256(info.tobytes() + labels.tobytes()).hexdigest()
    return mean, hp.tally(info, labels), digest


def make_loader(pairs: hp.PairSet, config: dict[str, Any], seed: int, shuffle: bool, workers: int) -> DataLoader:
    sampler = BalancedPairBatchSampler(pairs.num_windows, int(config["batch_size"]), seed=seed, shuffle=shuffle)
    return DataLoader(pairs, batch_sampler=sampler, num_workers=workers, pin_memory=torch.cuda.is_available())


# ----------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------


def run_settings(
    model: str, seed: int, config: dict[str, Any], train_pairs: hp.PairSet, val_pairs: hp.PairSet, gpu_name: str,
    max_epochs: int, patience: int, save_every: int, precision: str,
) -> dict[str, Any]:  # fmt: skip
    """Everything that must be the same when a run continues."""
    def table(pairs: hp.PairSet) -> str:
        h = hashlib.sha256(pairs.anchors.tobytes())
        for row in sorted(pairs.table):
            h.update(np.array([row, *pairs.table[row]], dtype=np.int64).tobytes())
        return h.hexdigest()

    return {
        "model": model, "seed": seed, "val_seed": val_pairs.seed, "max_epochs": max_epochs, "patience": patience,
        "save_every": save_every, "precision": precision, "gpu": gpu_name, "batch_size": int(config["batch_size"]),
        "lr": float(config["training"]["lr"]), "weight_decay": float(config["training"]["weight_decay"]),
        "network": config["model"], "rendering": config["rendering"], "shares": list(hp.SHARES),
        "train_data": train_pairs.windows.fingerprint(), "val_data": val_pairs.windows.fingerprint(),
        "train_pairs": table(train_pairs), "val_pairs": table(val_pairs),
    }  # fmt: skip


def train(
    model_name: str, train_pairs: hp.PairSet, val_pairs: hp.PairSet, config: dict[str, Any], run_dir: Path, log_csv: Path,
    seed: int = hp.SEED, max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE, save_every: int = SAVE_EVERY,
    stop_after: int | None = None, build: Callable[[dict[str, Any]], nn.Module] = MPDSiameseCNN,
    profile: RuntimeProfile | None = None, device: torch.device | None = None, workers: int | None = None,
    log: Callable[[str], None] = print, watch: Callable[[list[dict[str, Any]], bool], str | None] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Train until the stopping rule. Run it again after a disconnect to continue.

    `stop_after` ends the call after that many epochs in total, like a disconnect would.
    `watch` sees every epoch and whether it was just saved. If it returns a reason, training stops at that
    save and everything is kept. A finished run is never stopped by it."""
    run_dir = Path(run_dir)
    if "e1_seed42" in run_dir.parts or not any(p.startswith("phase2_step5") for p in run_dir.parts):
        raise ValueError(f"Refusing to train into {run_dir}")
    if (run_dir / "done.json").exists():
        log(f"Model {model_name}: finished earlier")
        return json.loads((run_dir / "done.json").read_text(encoding="utf-8"))
    if train_pairs.model != model_name or val_pairs.model != model_name:
        raise ValueError("The pairs were made for another model")
    if set(train_pairs.windows.songs) & set(val_pairs.windows.songs):
        raise ValueError("A song is in both training and validation")

    profile = profile or resolve_device_profile(config)  # also turns TF32 on, as in the original
    device = device or torch.device("cuda:0")
    if device.type == "cuda" and profile.precision != "bf16":
        raise RuntimeError(f"STOP: training must use bf16, not {profile.precision}")
    settings = run_settings(model_name, seed, config, train_pairs, val_pairs, profile.gpu_name,
                            max_epochs, patience, save_every, profile.precision)  # fmt: skip
    workers = resolve_num_workers(config) if workers is None else workers
    train_loader = make_loader(train_pairs, config, seed, True, workers)
    val_loader = make_loader(val_pairs, config, val_pairs.seed, False, workers)
    val_pairs.set_epoch(0)

    seed_everything(seed)  # just before the network is made, so every model starts from the same weights
    model = build(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    history: list[dict[str, Any]] = []
    saved_epoch = saved_best = best_state = None

    found = find_slot(run_dir, "last", log=log)
    if found is None and any(run_dir.glob("last_*.pt")):
        raise RuntimeError("STOP: no undamaged checkpoint is left. Send this output before doing anything else.")
    if found is not None:
        state = torch.load(found[0], map_location="cpu", weights_only=False)
        different = sorted(k for k in settings if state["settings"].get(k) != settings[k])
        if different:
            raise RuntimeError(f"STOP: this run was started with other settings: {different}")
        history, saved_epoch, saved_best = state["history"], state["epoch"], state["best_epoch"]
        if find_slot(run_dir, "best", saved_best, log) is None:
            raise RuntimeError(f"STOP: the best weights of epoch {saved_best} are missing or damaged")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        restore_rng_states(state["rng_states"])
        del state
        gc.collect()
        log(f"Model {model_name}: continuing after epoch {saved_epoch}")

    def losses() -> list[float]:
        return [h["val_loss"] for h in history]

    def save() -> float:
        """The best weights first, then the checkpoint that refers to them."""
        nonlocal saved_epoch, saved_best
        t = time.perf_counter()
        best = best_epoch(losses())
        if best != saved_best:
            save_slot(run_dir, "best", best, best_state, keep=saved_best, val_loss=losses()[best - 1])
        save_slot(run_dir, "last", len(history), {
            "epoch": len(history), "best_epoch": best, "settings": settings, "history": history,
            "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "rng_states": capture_rng_states(),
        }, keep=saved_epoch, best_epoch=best)  # fmt: skip
        saved_epoch, saved_best = len(history), best
        return time.perf_counter() - t

    while not should_stop(losses(), patience, max_epochs):
        if stop_after is not None and len(history) >= stop_after:
            return {"model": model_name, "finished": False, "history": history}
        epoch = len(history)  # drawn from 0, as in the original; shown from 1
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t = time.perf_counter()
        train_pairs.set_epoch(epoch)
        train_loader.batch_sampler.set_epoch(epoch)
        train_loss, drawn, train_digest = run_epoch(model, train_loader, profile, device, optimizer)
        val_loss, _, val_digest = run_epoch(model, val_loader, profile, device)
        history.append({
            "epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss, "seconds": time.perf_counter() - t,
            "vram_gb": torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0,
            "save_seconds": 0.0, "train_digest": train_digest, "val_digest": val_digest, "drawn": drawn,
        })  # fmt: skip
        best = best_epoch(losses())
        if best == len(history):
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if len(history) % save_every == 0 or should_stop(losses(), patience, max_epochs):
            history[-1]["save_seconds"] = save()
        h = history[-1]
        write_log(log_csv, history)
        log(f"Model {model_name} | epoch {len(history)} | train {train_loss:.4f} | val {val_loss:.4f} | "
            f"best {losses()[best - 1]:.4f} at {best} | {h['seconds']:.0f} s"
            + (f" + {h['save_seconds']:.0f} s saving" if h["save_seconds"] else ""))  # fmt: skip
        if watch is not None and not should_stop(losses(), patience, max_epochs):
            saved = saved_epoch == len(history)
            reason = watch(history, saved)
            if reason and saved:
                return {"model": model_name, "finished": False, "history": history, "stopped": reason}

    best = best_epoch(losses())
    path, _ = find_slot(run_dir, "best", best, log) or (None, None)
    if path is None:
        raise RuntimeError(f"STOP: the best weights of epoch {best} are missing or damaged")
    done = {
        "model": model_name, "finished": True, "epochs": len(history), "best_epoch": best, "best_val_loss": losses()[best - 1],
        "best_file": path.name, "hours": sum(h["seconds"] + h["save_seconds"] for h in history) / 3600, "history": history,
    }  # fmt: skip
    _write_json(run_dir / "done.json", done)
    return done


def write_log(path: Path, history: list[dict[str, Any]]) -> None:
    """The log is rewritten after every epoch, through a temporary file."""
    rows = []
    for h in history:
        d = h["drawn"]
        rows.append({k: v for k, v in h.items() if k != "drawn"} | {
            "lookalikes": d["lookalikes"], "non_copies": d["non_copies"], "redraws": d["redraws"],
            **{f"copies_{k}": n for k, n in d["copy_kinds"].items()},
        })  # fmt: skip
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)


# ----------------------------------------------------------------------
# The time budget
# ----------------------------------------------------------------------


def forecast(
    used_hours: float, epoch_seconds: dict[str, float], save_seconds: float, best_seconds: float,
    startup_seconds: float, scoring_minutes: float, epochs: int = MAX_EPOCHS,
) -> dict[str, Any]:  # fmt: skip
    """Hours used, plus the runs in `epoch_seconds` going on for `epochs` epochs.

    Counts new best weights at every save, which is the most that can happen."""
    saves = int(np.ceil(epochs / SAVE_EVERY))
    runs = {
        m: (startup_seconds + epochs * s + saves * (save_seconds + best_seconds)) / 3600 + scoring_minutes / 60
        for m, s in epoch_seconds.items()
    }
    total = used_hours + sum(runs.values())
    return {"epochs": epochs, "used_hours": used_hours, "hours_per_run": runs, "total_hours": total,
            "limit_hours": LIMIT_HOURS, "ok": total <= LIMIT_HOURS}  # fmt: skip
