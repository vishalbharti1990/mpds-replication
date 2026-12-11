"""M3 — Time-Signature Scaling & 8-Bar Windowing (`src/data/segment.py`).

Processes the bar-level extracted elements table (`extracted_elements.parquet`):
- D3: Eq. 2 bar length in quarter notes = (ts_num / ts_den) * 4.0;
      rescale every bar to `target_bar_quarters` (4.0) via factor `4.0 / bar_length`.
- D4: Scale each bar by its own time signature; drop an incomplete first (pickup) bar
      if `drop_incomplete_pickup` is True.
- Cut 8-bar windows sliding by 4 bars (`window_bars=8`, `stride_bars=4` -> 32 quarters each).
- D5: Drop window if >80% of its elements are rests (`pitch == -1`, count-based).
- D6: Within a song, keep only the first of identical windows.
Outputs `windows.parquet` with columns: `window_id, song_id, start_bar, elements`
where `elements` is a list of dicts `{"onset": float, "duration": float, "pitch": int}`
relative to the window start (`duration = R_scaled`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.model import load_config


@dataclass
class SegmentationStats:
    """Summary counts from M3 segmentation and filtering."""

    songs_processed: int = 0
    pickup_bars_dropped: int = 0
    windows_before_filter: int = 0
    dropped_rest_filter: int = 0
    dropped_duplicate_filter: int = 0
    windows_kept: int = 0


def expected_bar_quarters(ts_num: int, ts_den: int) -> float:
    """Compute nominal bar length in quarter notes: (y / x) * 4 (Eq. 2 / D3)."""
    return (float(ts_num) / float(ts_den)) * 4.0


def is_incomplete_pickup_bar(bar_df: pd.DataFrame, nominal_quarters: float, tol: float = 1e-2) -> bool:
    """Check whether the first bar of a song is an incomplete pickup bar (D4).

    A first bar is considered incomplete if the span covered by its elements
    (`max(onset_q + R)`) is strictly less than `nominal_quarters - tol`.
    """
    if bar_df.empty:
        return True
    bar_end = float((bar_df["onset_q"] + bar_df["R"]).max())
    return bar_end < (nominal_quarters - tol)


def scale_song_bars(
    song_df: pd.DataFrame,
    target_bar_quarters: float = 4.0,
    drop_incomplete_pickup: bool = True,
) -> tuple[list[tuple[int, list[dict[str, Any]]]], int]:
    """Scale each bar of a single song to `target_bar_quarters` (D3, D4).

    Returns:
        scaled_bars: list of `(original_bar_idx, scaled_elements_in_bar)` where each element
                     has `{"bar_onset": float, "duration": float, "pitch": int}` in [0, 4.0].
        pickup_dropped: 1 if the first bar was dropped as an incomplete pickup bar, else 0.
    """
    if song_df.empty:
        return [], 0

    sorted_df = song_df.sort_values(["bar_idx", "onset_q"]).reset_index(drop=True)
    grouped = list(sorted_df.groupby("bar_idx", sort=True))
    pickup_dropped = 0

    if drop_incomplete_pickup and len(grouped) > 0:
        first_bar_idx, first_bar_df = grouped[0]
        ts_num = int(first_bar_df["ts_num"].iloc[0])
        ts_den = int(first_bar_df["ts_den"].iloc[0])
        nom_q = expected_bar_quarters(ts_num, ts_den)
        if is_incomplete_pickup_bar(first_bar_df, nom_q):
            grouped = grouped[1:]
            pickup_dropped = 1

    scaled_bars: list[tuple[int, list[dict[str, Any]]]] = []
    for bar_idx, bar_df in grouped:
        ts_num = int(bar_df["ts_num"].iloc[0])
        ts_den = int(bar_df["ts_den"].iloc[0])
        nom_q = expected_bar_quarters(ts_num, ts_den)
        scale_factor = target_bar_quarters / nom_q if nom_q > 0 else 1.0

        bar_elems: list[dict[str, Any]] = []
        for _, row in bar_df.iterrows():
            scaled_onset = round(float(row["onset_q"]) * scale_factor, 6)
            scaled_dur = round(float(row["R"]) * scale_factor, 6)
            pitch = int(row["pitch"])
            bar_elems.append(
                {
                    "bar_onset": scaled_onset,
                    "duration": scaled_dur,
                    "pitch": pitch,
                }
            )
        scaled_bars.append((int(bar_idx), bar_elems))

    return scaled_bars, pickup_dropped


def _window_signature(elements: list[dict[str, Any]]) -> tuple[tuple[float, float, int], ...]:
    """Canonical hashable signature for duplicate window detection within a song (D6)."""
    return tuple(
        (round(float(e["onset"]), 4), round(float(e["duration"]), 4), int(e["pitch"]))
        for e in elements
    )


def segment_elements_df(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, SegmentationStats]:
    """Apply D3, D4, 8-bar windowing (stride 4), D5 (rest filter), and D6 (duplicate filter)."""
    seg_cfg = config["segmentation"]
    target_bar_q = float(seg_cfg.get("target_bar_quarters", 4.0))
    drop_pickup = bool(seg_cfg.get("drop_incomplete_pickup", True))
    window_bars = int(seg_cfg.get("window_bars", 8))
    stride_bars = int(seg_cfg.get("stride_bars", 4))
    max_rest_ratio = float(seg_cfg.get("max_rest_ratio", 0.80))
    dedup_within_song = bool(seg_cfg.get("deduplicate_within_song", True))

    stats = SegmentationStats()
    window_rows: list[dict[str, Any]] = []
    next_window_id = 0

    if df.empty:
        empty_out = pd.DataFrame(columns=["window_id", "song_id", "start_bar", "elements"])
        return empty_out, stats

    # Preserve song order
    for song_id, song_df in df.groupby("song_id", sort=False):
        stats.songs_processed += 1
        scaled_bars, pickup_dropped = scale_song_bars(
            song_df,
            target_bar_quarters=target_bar_q,
            drop_incomplete_pickup=drop_pickup,
        )
        stats.pickup_bars_dropped += pickup_dropped

        n_bars = len(scaled_bars)
        if n_bars < window_bars:
            continue

        seen_signatures: set[tuple[tuple[float, float, int], ...]] = set()

        for start_pos in range(0, n_bars - window_bars + 1, stride_bars):
            slice_bars = scaled_bars[start_pos : start_pos + window_bars]
            start_bar_orig = slice_bars[0][0]

            window_elems: list[dict[str, Any]] = []
            for local_bar_idx, (_, bar_elems) in enumerate(slice_bars):
                bar_offset_q = local_bar_idx * target_bar_q
                for el in bar_elems:
                    window_elems.append(
                        {
                            "onset": round(bar_offset_q + float(el["bar_onset"]), 6),
                            "duration": round(float(el["duration"]), 6),
                            "pitch": int(el["pitch"]),
                        }
                    )

            stats.windows_before_filter += 1
            if not window_elems:
                stats.dropped_rest_filter += 1
                continue

            # D5: Drop window if >80% of its elements are rests (count-based)
            rest_count = sum(1 for el in window_elems if int(el["pitch"]) == -1)
            rest_ratio = rest_count / float(len(window_elems))
            if rest_ratio > max_rest_ratio:
                stats.dropped_rest_filter += 1
                continue

            # D6: Within a song, keep only the first of identical windows
            if dedup_within_song:
                sig = _window_signature(window_elems)
                if sig in seen_signatures:
                    stats.dropped_duplicate_filter += 1
                    continue
                seen_signatures.add(sig)

            window_rows.append(
                {
                    "window_id": next_window_id,
                    "song_id": str(song_id),
                    "start_bar": int(start_bar_orig),
                    "elements": window_elems,
                }
            )
            next_window_id += 1
            stats.windows_kept += 1

    out_df = pd.DataFrame(window_rows, columns=["window_id", "song_id", "start_bar", "elements"])
    return out_df, stats


def run_segmentation(
    config: dict[str, Any],
    input_parquet: str | Path | None = None,
    output_parquet: str | Path | None = None,
) -> tuple[pd.DataFrame, SegmentationStats]:
    """Load extracted_elements.parquet, run M3 segmentation, and write windows.parquet."""
    res_dir = Path(config["paths"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    in_path = Path(
        input_parquet if input_parquet is not None else (res_dir / "extracted_elements.parquet")
    )
    out_path = Path(output_parquet if output_parquet is not None else (res_dir / "windows.parquet"))

    df = pd.read_parquet(in_path)
    windows_df, stats = segment_elements_df(df, config)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    windows_df.to_parquet(out_path, index=False)

    print(
        f"[M3] Windows before filter: {stats.windows_before_filter} | "
        f"Dropped (>80% rests): {stats.dropped_rest_filter} | "
        f"Dropped (duplicates): {stats.dropped_duplicate_filter} | "
        f"Kept: {stats.windows_kept} -> {out_path}"
    )
    return windows_df, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="M3 — Time-signature scaling and windowing")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (unused in M3)")
    parser.add_argument("--dry_run", action="store_true", help="Run on dry-run extracted parquet")
    parser.add_argument("--input", type=str, default=None, help="Override input parquet path")
    parser.add_argument("--output", type=str, default=None, help="Override output parquet path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_segmentation(cfg, input_parquet=args.input, output_parquet=args.output)


if __name__ == "__main__":
    main()

