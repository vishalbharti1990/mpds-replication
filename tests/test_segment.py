"""Unit tests for M3 (`src/data/segment.py`) acceptance criteria."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.data.segment import scale_song_bars, segment_elements_df
from src.model import load_config


@pytest.fixture(scope="module")
def config() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    return load_config(cfg_path)


def test_3_4_bar_scales_to_4_quarters_and_pickup_dropped() -> None:
    """Acceptance: a 3/4 bar scales to 4.0 quarters, and an incomplete pickup bar is dropped (D3, D4)."""
    rows: list[dict[str, Any]] = [
        # Bar 0: incomplete 1.0-quarter pickup in 4/4 -> should be dropped
        {"song_id": "s1", "bar_idx": 0, "ts_num": 4, "ts_den": 4, "onset_q": 0.0, "R": 1.0, "pitch": 60},
        # Bar 1: full 3/4 bar with three 1.0-quarter notes -> should scale by 4/3 to sum to 4.0 quarters
        {"song_id": "s1", "bar_idx": 1, "ts_num": 3, "ts_den": 4, "onset_q": 0.0, "R": 1.0, "pitch": 62},
        {"song_id": "s1", "bar_idx": 1, "ts_num": 3, "ts_den": 4, "onset_q": 1.0, "R": 1.0, "pitch": 64},
        {"song_id": "s1", "bar_idx": 1, "ts_num": 3, "ts_den": 4, "onset_q": 2.0, "R": 1.0, "pitch": 65},
    ]
    df = pd.DataFrame(rows)
    scaled_bars, pickup_dropped = scale_song_bars(df, target_bar_quarters=4.0, drop_incomplete_pickup=True)

    assert pickup_dropped == 1
    assert len(scaled_bars) == 1
    orig_bar_idx, bar_elems = scaled_bars[0]
    assert orig_bar_idx == 1
    total_dur = sum(el["duration"] for el in bar_elems)
    assert total_dur == pytest.approx(4.0, abs=1e-4)
    assert [el["bar_onset"] for el in bar_elems] == pytest.approx([0.0, 4.0 / 3.0, 8.0 / 3.0], abs=1e-4)


def test_overlapping_windows_agree_on_shared_bars(config: dict) -> None:
    """Acceptance: overlapping 8-bar windows (stride 4) agree on their shared 4 bars."""
    rows: list[dict[str, Any]] = []
    # Build 12 distinct 4/4 bars (bars 0..11) so window 0 covers bars 0..7 and window 1 covers bars 4..11
    for bar_idx in range(12):
        for beat in range(4):
            rows.append(
                {
                    "song_id": "song_overlap",
                    "bar_idx": bar_idx,
                    "ts_num": 4,
                    "ts_den": 4,
                    "onset_q": float(beat),
                    "R": 1.0,
                    "pitch": 50 + bar_idx * 2 + beat,
                }
            )

    df = pd.DataFrame(rows)
    win_df, stats = segment_elements_df(df, config)
    assert len(win_df) == 2
    assert stats.windows_kept == 2

    w0_elems = win_df.iloc[0]["elements"]
    w1_elems = win_df.iloc[1]["elements"]

    # Shared bars are bars 4..7:
    # In window 0 (bars 0..7), bars 4..7 are at onset in [16.0, 32.0)
    # In window 1 (bars 4..11), bars 4..7 are at onset in [0.0, 16.0)
    w0_second_half = [
        (round(e["onset"] - 16.0, 4), round(e["duration"], 4), e["pitch"])
        for e in w0_elems
        if e["onset"] >= 16.0
    ]
    w1_first_half = [
        (round(e["onset"], 4), round(e["duration"], 4), e["pitch"])
        for e in w1_elems
        if e["onset"] < 16.0
    ]
    assert len(w0_second_half) == 16
    assert w0_second_half == w1_first_half


def test_all_rest_and_duplicate_windows_removed(config: dict) -> None:
    """Acceptance: an all-rest window (>80% rests, D5) and a repeated identical window (D6) are removed."""
    rows: list[dict[str, Any]] = []
    # Bars 0..7: valid melody (window 0)
    # Bars 4..11: valid melody (window 1)
    # Bars 8..15: identical to bars 0..7 -> window at bar 8 is duplicate of window 0 (removed by D6)
    # Bars 12..19: all rests (-1) -> window at bar 12 has >80% rests (removed by D5)
    for bar_idx in range(20):
        for beat in range(4):
            if bar_idx >= 12:
                pitch = -1
            else:
                # Make bars 8..15 have the exact same pitches as bars 0..7
                effective_bar = bar_idx % 8
                pitch = 60 + effective_bar + beat
            rows.append(
                {
                    "song_id": "song_filters",
                    "bar_idx": bar_idx,
                    "ts_num": 4,
                    "ts_den": 4,
                    "onset_q": float(beat),
                    "R": 1.0,
                    "pitch": pitch,
                }
            )

    df = pd.DataFrame(rows)
    win_df, stats = segment_elements_df(df, config)

    # Windows start at bars: 0, 4, 8, 12 (4 windows total before filter):
    # - start_bar 0 (bars 0..7): kept
    # - start_bar 4 (bars 4..11): kept
    # - start_bar 8 (bars 8..15): bars 8..11 are melody, bars 12..15 are all rests (16/32 = 50% rests <= 80%), kept
    # - start_bar 12 (bars 12..19): 100% rests -> dropped by D5!
    assert stats.windows_before_filter == 4
    assert stats.dropped_rest_filter == 1

    # Also test D6 directly with a 16-bar song where bars 0..7 and bars 8..15 are identical (windows at 0, 4, 8)
    dup_rows: list[dict[str, Any]] = []
    for bar_idx in range(16):
        for beat in range(4):
            dup_rows.append(
                {
                    "song_id": "song_dup",
                    "bar_idx": bar_idx,
                    "ts_num": 4,
                    "ts_den": 4,
                    "onset_q": float(beat),
                    "R": 1.0,
                    "pitch": 60 + (bar_idx % 4) + beat,
                }
            )
    dup_df = pd.DataFrame(dup_rows)
    dup_win_df, dup_stats = segment_elements_df(dup_df, config)
    # Period is 4 bars, so window at start_bar 0, 4, 8 are all identical -> only 1 kept, 2 dropped by D6!
    assert dup_stats.windows_before_filter == 3
    assert dup_stats.dropped_duplicate_filter == 2
    assert len(dup_win_df) == 1

