"""Unit tests for M4 (`src/data/plagiarize.py`) acceptance criteria."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.data.plagiarize import (
    _elements_equal,
    gen_remove,
    gen_reverse,
    gen_switch,
    gen_transfer,
    gen_transpose,
    plagiarize_windows_df,
)
from src.model import load_config


@pytest.fixture(scope="module")
def config() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    return load_config(cfg_path)


def _sample_window_elements() -> list[dict[str, Any]]:
    """Build an 8-bar (32.0-quarter) window with varied pitches and durations across bars."""
    elems: list[dict[str, Any]] = []
    for bar_idx in range(8):
        base_onset = bar_idx * 4.0
        # 3 notes per bar with durations [1.0, 1.5, 1.5] summing to 4.0
        durs = [1.0, 1.5, 1.5]
        cur = 0.0
        for j, d in enumerate(durs):
            pitch = -1 if (bar_idx == 3 and j == 1) else (55 + bar_idx * 3 + j * 2)
            elems.append(
                {
                    "onset": round(base_onset + cur, 6),
                    "duration": round(d, 6),
                    "pitch": pitch,
                }
            )
            cur += d
    return elems


def test_individual_generators_differ_and_stay_in_bounds() -> None:
    """Acceptance: output always differs from input; total duration stays within window; pitches in range."""
    orig = _sample_window_elements()

    for fn in (gen_remove, gen_reverse, gen_switch, gen_transfer, gen_transpose):
        for k in (1, 2, 3, 4):
            rng = random.Random(100 + k)
            edited = fn(orig, rng, k)
            assert not _elements_equal(edited, orig), f"{fn.__name__} (k={k}) did not alter input"
            for el in edited:
                onset = float(el["onset"])
                dur = float(el["duration"])
                pitch = int(el["pitch"])
                assert 0.0 <= onset < 32.0
                assert dur > 0.0
                assert onset + dur <= 32.0 + 1e-4
                assert pitch == -1 or (0 <= pitch <= 127)


def test_seeded_reproducibility_and_25_percent_method_distribution(config: dict) -> None:
    """Acceptance: seeded output is reproducible, and each of the 4 methods is used for ~25% of copies."""
    base_elems = _sample_window_elements()
    rows = []
    for wid in range(400):
        # Vary pitches slightly per window
        w_elems = [
            {
                "onset": e["onset"],
                "duration": e["duration"],
                "pitch": (e["pitch"] + (wid % 7)) if e["pitch"] >= 0 else -1,
            }
            for e in base_elems
        ]
        rows.append(
            {
                "window_id": wid,
                "song_id": f"song_{wid // 4:03d}",
                "start_bar": (wid % 4) * 4,
                "elements": w_elems,
            }
        )
    windows_df = pd.DataFrame(rows)

    df1, counts1 = plagiarize_windows_df(windows_df, config=config, seed=42)
    df2, counts2 = plagiarize_windows_df(windows_df, config=config, seed=42)

    # Verify exact reproducibility
    assert counts1 == counts2
    assert df1["method"].tolist() == df2["method"].tolist()
    assert df1["k"].tolist() == df2["k"].tolist()
    for e1, e2 in zip(df1["plag_elements"], df2["plag_elements"]):
        assert _elements_equal(e1, e2)

    # Verify every row differs from its original and each method is ~25% (between 18% and 32% on N=400)
    for _, row in df1.iterrows():
        assert not _elements_equal(row["orig_elements"], row["plag_elements"])

    for m in ["remove", "reverse", "switch", "transfer"]:
        frac = counts1.get(m, 0) / 400.0
        assert 0.18 <= frac <= 0.32, f"Expected ~25% for {m}, got {frac:.2%}"

