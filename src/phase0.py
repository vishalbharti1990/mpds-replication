"""Phase 0 — Exploratory Data Analysis helpers (`src/phase0.py`).

Implements Step 0 (stratified 12-song / 36-window sample selection) and will
house subsequent Phase 0 inspection helpers as each step is reviewed.

Design intent:
- Phase 0 audits the full preprocessing pipeline (MIDI -> extracted elements
  -> 16-bar windows -> 32x128x512 tensors) on a fixed, deterministic 12-song
  sample (3 kept windows per song = 36 windows) rather than cherry-picking.
- The 5 stratified buckets intentionally include edge cases (near-duplicates,
  non-4/4 meters, high-rest passages near the 80% filter, and extreme note
  durations) alongside 4 random test-split songs so that any silent truncation,
  quantization, or split-leakage bug surfaces early.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.model import load_config


def _resolve_results_dir(config: dict[str, Any], results_dir: str | Path | None = None) -> Path:
    """Resolve results directory, falling back to local `results/` outside Colab.

    Resolution order:
    1. Explicit `results_dir` override (used by tests and CLI `--results_dir`).
    2. `config["paths"]["results_dir"]` if that path exists (e.g., Google Drive
       `/content/drive/MyDrive/mpds/results` when running on Colab).
    3. Repository-local `<repo>/results` fallback for offline/local runs.
    """
    if results_dir is not None:
        return Path(results_dir)
    cfg_res = Path(config["paths"]["results_dir"])
    if cfg_res.exists():
        return cfg_res
    local_res = Path(__file__).resolve().parent.parent / "results"
    return local_res


def _find_top_near_duplicate_pair(
    ext_df: pd.DataFrame,
    eligible_songs: set[str],
    ngram_n: int = 5,
) -> tuple[str, str, float] | None:
    """Find the highest-Jaccard cross-song pair on pitch-interval n-grams among eligible songs.

    Why pitch-interval n-grams?
    - Raw MIDI pitches are key-dependent; taking consecutive pitch differences
      (`p[i+1] - p[i]`) makes the fingerprint transposition-invariant, catching
      covers, transposed arrangements, or near-duplicate Lakh MIDI files even
      when shifted to a different key.
    - Rests (`pitch == -1`) are excluded before differencing so phrasing gaps do
      not break or distort melodic interval contours.
    - An inverted index (`ngram -> [song_id, ...]`) avoids an O(N^2) all-pairs
      comparison across thousands of songs. Ultra-common motifs appearing in
      > 200 songs (e.g., repeated-note `0,0,0,0,0` or standard scale runs) are
      skipped because they are uninformative and would blow up pair counting.
    """
    song_ngrams: dict[str, set[tuple[int, ...]]] = {}
    postings: dict[tuple[int, ...], list[str]] = defaultdict(list)

    # Restrict to songs that already meet the >=3 kept-window eligibility bar.
    sub_df = ext_df[ext_df["song_id"].astype(str).isin(eligible_songs)]
    for song_id, sdf in sub_df.groupby("song_id", sort=False):
        sid = str(song_id)
        # Sort by (bar_idx, onset_q) to reconstruct true chronological note order.
        notes = sdf.sort_values(["bar_idx", "onset_q"])
        # Filter out rests (pitch == -1) so intervals are computed between pitched notes only.
        pitches = [int(p) for p in notes["pitch"].tolist() if int(p) >= 0]
        if len(pitches) < ngram_n + 1:
            continue
        intervals = [pitches[i + 1] - pitches[i] for i in range(len(pitches) - 1)]
        grams = {tuple(intervals[i : i + ngram_n]) for i in range(len(intervals) - ngram_n + 1)}
        if not grams:
            continue
        song_ngrams[sid] = grams
        for g in grams:
            postings[g].append(sid)

    if len(song_ngrams) < 2:
        return None

    # Accumulate intersection sizes |A ∩ B| for each cross-song pair sharing at
    # least one informative n-gram. Sorting `unique_s` guarantees canonical (sa < sb)
    # keys so each unordered pair is counted once.
    pair_inter: dict[tuple[str, str], int] = defaultdict(int)
    for songs_with_g in postings.values():
        if len(songs_with_g) < 2 or len(songs_with_g) > 200:
            continue
        unique_s = sorted(set(songs_with_g))
        for i in range(len(unique_s)):
            sa = unique_s[i]
            for j in range(i + 1, len(unique_s)):
                pair_inter[(sa, unique_s[j])] += 1

    # Compute exact Jaccard similarity |A ∩ B| / |A ∪ B| and retain the top pair.
    # Ties keep the first pair encountered in dictionary iteration order.
    best_pair: tuple[str, str, float] | None = None
    best_j = -1.0
    for (sa, sb), inter in pair_inter.items():
        union = len(song_ngrams[sa]) + len(song_ngrams[sb]) - inter
        if union <= 0:
            continue
        jacc = float(inter) / float(union)
        if jacc > best_j:
            best_j = jacc
            best_pair = (sa, sb, round(jacc, 4))

    return best_pair


def select_phase0_sample(
    config: dict[str, Any],
    seed: int | None = None,
    results_dir: str | Path | None = None,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Select the fixed 12-song (3 windows each) stratified Phase 0 sample.

    Categories (12 distinct songs total, selected in priority order with a
    `used_songs` set preventing overlap across buckets):
    - `near_duplicate` (2 songs): top cross-song pitch-interval 5-gram Jaccard pair
    - `meter_3_4_or_2_4` (2 songs): highest share of 3/4 or 2/4 bars
    - `high_rest` (2 songs): kept windows closest to the 80% rest threshold
    - `extreme_duration` (2 songs): 1 shortest-note song + 1 longest-note song
    - `random_test` (4 songs): random songs from the test split

    Outputs:
        Writes `sample_ids.json` (default: `<results_dir>/phase0/sample_ids.json`)
        and returns the parsed payload dict.
    """
    actual_seed = int(seed if seed is not None else config.get("seed", 42))
    rng = random.Random(actual_seed)

    res_dir = _resolve_results_dir(config, results_dir=results_dir)
    # Load M1-M4 artifacts produced during preprocessing/splitting.
    manifest_df = pd.read_csv(res_dir / "manifest.csv")
    ext_df = pd.read_parquet(res_dir / "extracted_elements.parquet")
    win_df = pd.read_parquet(res_dir / "windows.parquet")
    splits = json.loads((res_dir / "splits.json").read_text(encoding="utf-8"))

    # Map window_id -> split name ("train" / "val" / "test") so we can verify
    # song-level split integrity and restrict bucket 5 to test-split songs.
    wid_to_split: dict[int, str] = {}
    for split_name in ("train", "val", "test"):
        for wid in splits["window_ids"][split_name]:
            wid_to_split[int(wid)] = split_name

    win_df = win_df.copy()
    win_df["song_id"] = win_df["song_id"].astype(str)
    win_df["split"] = win_df["window_id"].astype(int).map(wid_to_split).fillna("unknown")

    # Group kept windows per song and precompute per-window diagnostics used by
    # the edge-case buckets (rest_ratio, min/max positive note duration).
    song_windows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for _, row in win_df.sort_values(["song_id", "window_id"]).iterrows():
        elems = list(row["elements"])
        rest_ratio = (
            sum(1 for e in elems if int(e["pitch"]) == -1) / float(len(elems))
            if elems
            else 0.0
        )
        # Only positive durations are considered so zero-length grace/artifact
        # events (if any) do not mask real shortest/longest note durations.
        durs = [float(e["duration"]) for e in elems if float(e["duration"]) > 0]
        song_windows[str(row["song_id"])].append(
            {
                "window_id": int(row["window_id"]),
                "start_bar": int(row["start_bar"]),
                "split": str(row["split"]),
                "rest_ratio": rest_ratio,
                "min_dur": min(durs) if durs else 1.0,
                "max_dur": max(durs) if durs else 1.0,
            }
        )

    # Every sampled song must contribute 3 distinct kept windows (36 total).
    eligible_songs = {sid for sid, wlist in song_windows.items() if len(wlist) >= 3}
    if len(eligible_songs) < 12:
        raise ValueError(
            f"Need at least 12 songs with >=3 kept windows, found {len(eligible_songs)}"
        )

    # Index manifest metadata by MD5 (`song_id`) for human-readable reporting.
    manifest_by_md5: dict[str, dict[str, Any]] = {}
    if "md5" in manifest_df.columns:
        for _, mrow in manifest_df.iterrows():
            manifest_by_md5[str(mrow["md5"])] = {
                "path": str(mrow["path"]),
                "track_index": int(mrow.get("track_index", 0)),
                "track_name": str(mrow.get("track_name", "")),
            }

    chosen: list[dict[str, Any]] = []
    used_songs: set[str] = set()

    def _pick_windows(sid: str, mode: str = "even") -> list[int]:
        """Choose 3 window IDs for `sid` according to the bucket's inspection mode.

        Modes:
        - `highest_rest`: 3 windows with largest rest_ratio (tie-break: lower window_id).
        - `shortest_dur`: 3 windows with smallest min_dur (tie-break: lower window_id).
        - `longest_dur`: 3 windows with largest max_dur (tie-break: lower window_id).
        - `even` (default): start, middle, and end windows across the song timeline.
        """
        wlist = song_windows[sid]
        if mode == "highest_rest":
            ordered = sorted(wlist, key=lambda w: (-w["rest_ratio"], w["window_id"]))
            return [w["window_id"] for w in ordered[:3]]
        if mode == "shortest_dur":
            ordered = sorted(wlist, key=lambda w: (w["min_dur"], w["window_id"]))
            return [w["window_id"] for w in ordered[:3]]
        if mode == "longest_dur":
            ordered = sorted(wlist, key=lambda w: (-w["max_dur"], w["window_id"]))
            return [w["window_id"] for w in ordered[:3]]
        # Evenly spaced across song timeline (first, middle, last kept window).
        # Because `len(wlist) >= 3`, `{0, len//2, len-1}` yields 3 distinct indices
        # in almost all cases; the `while` loop is a defensive guard if `len == 2`.
        idxs = sorted({0, len(wlist) // 2, len(wlist) - 1})
        while len(idxs) < 3:
            for k in range(len(wlist)):
                if k not in idxs:
                    idxs.append(k)
                    if len(idxs) == 3:
                        break
        return [wlist[i]["window_id"] for i in sorted(idxs)[:3]]

    def _add_song(sid: str, category: str, note: str, win_mode: str = "even") -> None:
        """Record a selected song and mark it used so later buckets stay disjoint."""
        used_songs.add(sid)
        wids = _pick_windows(sid, mode=win_mode)
        meta = manifest_by_md5.get(sid, {})
        chosen.append(
            {
                "song_id": sid,
                "category": category,
                # All windows of a song belong to the same split in M4 song-level splitting;
                # Step 0/EDA will explicitly verify this invariant.
                "split": song_windows[sid][0]["split"],
                "num_kept_windows": len(song_windows[sid]),
                "window_ids": wids,
                "track_name": meta.get("track_name", ""),
                "track_index": meta.get("track_index", 0),
                "midi_path": meta.get("path", ""),
                "selection_note": note,
            }
        )

    # ------------------------------------------------------------------
    # Bucket 1: Two suspected near-duplicate songs
    # Tests whether Lakh MIDI duplicates / transposed covers landed across
    # splits or inflated nearest-neighbor retrieval.
    # ------------------------------------------------------------------
    dup_pair = _find_top_near_duplicate_pair(ext_df, eligible_songs)
    if dup_pair is not None:
        sa, sb, jacc = dup_pair
        _add_song(sa, "near_duplicate", f"Interval 5-gram Jaccard={jacc:.4f} with {sb}")
        _add_song(sb, "near_duplicate", f"Interval 5-gram Jaccard={jacc:.4f} with {sa}")
    else:
        # Synthetic/tiny datasets may have no overlapping 5-grams; fall back
        # deterministically so total sample size stays 12.
        fallback = sorted(eligible_songs)[:2]
        for sid in fallback:
            _add_song(sid, "near_duplicate", "Fallback (no near-dup pair above threshold)")

    # ------------------------------------------------------------------
    # Bucket 2: Two songs in 3/4 or 2/4
    # Inspects how non-4/4 time signatures behave under 16-bar windowing
    # and fixed 32-step-per-bar quantization.
    # ------------------------------------------------------------------
    bars_df = ext_df[["song_id", "bar_idx", "ts_num", "ts_den"]].drop_duplicates()
    bars_df["song_id"] = bars_df["song_id"].astype(str)
    bars_df["is_34_24"] = ((bars_df["ts_num"].isin([2, 3])) & (bars_df["ts_den"] == 4)).astype(int)
    meter_stats = (
        bars_df[bars_df["song_id"].isin(eligible_songs - used_songs)]
        .groupby("song_id")["is_34_24"]
        .agg(["mean", "sum", "count"])
        # Primary sort: fraction of bars in 2/4 or 3/4; secondary: total count of such bars.
        .sort_values(["mean", "sum"], ascending=[False, False])
    )
    for sid, mrow in meter_stats.head(2).iterrows():
        _add_song(
            str(sid),
            "meter_3_4_or_2_4",
            f"{100.0 * float(mrow['mean']):.1f}% bars in 2/4 or 3/4 ({int(mrow['sum'])}/{int(mrow['count'])})",
        )

    # ------------------------------------------------------------------
    # Bucket 3: Two songs with many rests near the 80% filter
    # Verifies rest-filtering boundary behavior and checks sparse window tensors.
    # Tie-breaker: lexicographically smallest song_id.
    # ------------------------------------------------------------------
    rest_ranked = sorted(
        (
            (max(w["rest_ratio"] for w in song_windows[sid]), sid)
            for sid in (eligible_songs - used_songs)
        ),
        key=lambda x: (-x[0], x[1]),
    )
    for max_r, sid in rest_ranked[:2]:
        _add_song(
            sid,
            "high_rest",
            f"Max window rest_ratio={max_r:.3f} (filter limit 0.80)",
            win_mode="highest_rest",
        )

    # ------------------------------------------------------------------
    # Bucket 4: Two songs with very short / very long notes (1 shortest, 1 longest)
    # Checks duration quantization, tie handling, and 32-step/bar clamping.
    # ------------------------------------------------------------------
    short_ranked = sorted(
        (
            (min(w["min_dur"] for w in song_windows[sid]), sid)
            for sid in (eligible_songs - used_songs)
        ),
        key=lambda x: (x[0], x[1]),
    )
    min_d, short_sid = short_ranked[0]
    _add_song(
        short_sid,
        "extreme_duration",
        f"Shortest note duration={min_d:.4f} quarters",
        win_mode="shortest_dur",
    )

    long_ranked = sorted(
        (
            (max(w["max_dur"] for w in song_windows[sid]), sid)
            for sid in (eligible_songs - used_songs)
        ),
        key=lambda x: (-x[0], x[1]),
    )
    max_d, long_sid = long_ranked[0]
    _add_song(
        long_sid,
        "extreme_duration",
        f"Longest note duration={max_d:.4f} quarters",
        win_mode="longest_dur",
    )

    # ------------------------------------------------------------------
    # Bucket 5: Four random songs from the test split
    # Provides an unbiased baseline of held-out test songs alongside the 8
    # targeted edge-case songs above.
    # ------------------------------------------------------------------
    test_candidates = sorted(
        sid
        for sid in (eligible_songs - used_songs)
        if any(w["split"] == "test" for w in song_windows[sid])
    )
    if len(test_candidates) < 4:
        # Defensive fallback for small synthetic fixtures with <4 remaining test songs.
        test_candidates = sorted(eligible_songs - used_songs)
    picked_random = rng.sample(test_candidates, 4)
    for sid in picked_random:
        _add_song(sid, "random_test", f"Random test-split song (seed={actual_seed})")

    out_path = Path(
        output_json if output_json is not None else (res_dir / "phase0" / "sample_ids.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": actual_seed,
        "num_songs": len(chosen),
        "windows_per_song": 3,
        "total_windows": sum(len(s["window_ids"]) for s in chosen),
        "songs": chosen,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    """CLI entrypoint for running Step 0 stratified sample selection."""
    parser = argparse.ArgumentParser(description="Phase 0 — Stratified Sample Selection")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    parser.add_argument("--results_dir", type=str, default=None, help="Override results directory")
    parser.add_argument("--output", type=str, default=None, help="Override sample_ids.json path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    payload = select_phase0_sample(
        config=cfg,
        seed=args.seed,
        results_dir=args.results_dir,
        output_json=args.output,
    )
    print(f"[Phase 0] Selected {payload['num_songs']} songs ({payload['total_windows']} windows)")
    for s in payload["songs"]:
        print(
            f"  [{s['category']:16s}] {s['song_id']} | split={s['split']:5s} | "
            f"windows={s['window_ids']} | track={s['track_name']!r} | {s['selection_note']}"
        )


if __name__ == "__main__":
    main()
