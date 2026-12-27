"""Phase 2, step 0 (optional): count unused Lakh songs that pass screening.

Only needed if the stop rule triggers. Applies the track-name and overlap filters
(D1, D2) to the files the original screening never reached. It does not extract
windows or look for duplicates, so fewer songs would be usable in the end.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.screen_lmd import screen_midi_file

FILES_EXAMINED = 53216


def screening_order(lmd_dir: Path, seed: int = 42) -> list[Path]:
    """The same file order as `run_screening`."""
    files = [
        Path(root) / name
        for root, _, names in os.walk(lmd_dir)
        for name in names
        if name.lower().endswith((".mid", ".midi"))
    ]
    files = sorted(files)
    random.Random(seed).shuffle(files)
    return files


def _status(path: Path, pattern: str, channel: int, max_ratio: float) -> str:
    return screen_midi_file(path, re.compile(pattern, re.IGNORECASE), channel, max_ratio)[0]


def count_unused(
    config: dict[str, Any],
    manifest_csv: Path,
    out_json: Path,
    files_examined: int = FILES_EXAMINED,
    chunk: int = 5000,
    workers: int | None = None,
) -> dict[str, Any]:
    """Screen the remaining files. Progress is saved after each chunk, so it can resume."""
    if out_json.exists():
        return json.loads(out_json.read_text())
    files = screening_order(Path(config["paths"]["lmd_raw_dir"]), int(config.get("seed", 42)))
    last = Path(pd.read_csv(manifest_csv)["path"].iloc[-1]).name
    if len(files) < files_examined or files[files_examined - 1].name != last:
        raise RuntimeError("STOP: the file order does not match the original screening")

    todo = files[files_examined:]
    progress_path = out_json.with_name(out_json.stem + "_progress.json")
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {"done": 0, "counts": {}}
    counts = Counter(progress["counts"])
    s = config["screening"]
    check = partial(
        _status,
        pattern=str(s["vocal_track_regex"]),
        channel=int(s["exclude_drum_channel"]),
        max_ratio=float(s["max_polyphony_ratio"]),
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for start in range(progress["done"], len(todo), chunk):
            part = todo[start : start + chunk]
            counts.update(pool.map(check, part, chunksize=50))
            done = start + len(part)
            progress_path.write_text(json.dumps({"done": done, "counts": counts}))
            print(f"{done:,}/{len(todo):,} files | passed {counts['accepted']:,} | {time.perf_counter() - t0:.0f}s", flush=True)
    result = {
        "files_total": len(files),
        "files_screened_now": len(todo),
        "songs_passing_screening": counts["accepted"],
        "counts": dict(counts),
        "note": "Screening only. Windows were not extracted and duplicates were not checked.",
    }
    out_json.write_text(json.dumps(result, indent=2))
    return result
