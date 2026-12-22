"""Phase 0 — Exploratory Data Analysis helpers (`src/phase0.py`).

Implements Step 0 (stratified 12-song / 36-window sample selection) and Step 1
(raw MIDI inspection, all-tracks piano roll, time-signature/tempo map, and
FluidSynth audio preview). Subsequent Phase 0 inspection helpers will be added
as each step is reviewed.

Design intent:
- Phase 0 audits the full preprocessing pipeline (MIDI -> extracted elements
  -> 8-bar windows [32.0 quarters] -> 128x320 piano-roll images at 0.1-beat grid)
  on a fixed, deterministic 12-song sample (3 kept windows per song = 36 windows)
  rather than cherry-picking.
- The 5 stratified buckets intentionally include edge cases (near-duplicates,
  non-4/4 meters, high-rest passages near the 80% filter, and extreme note
  durations) alongside 4 random test-split songs so that any silent truncation,
  quantization, or split-leakage bug surfaces early.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import tarfile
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
    # Inspects how non-4/4 time signatures behave under 8-bar windowing
    # (rescaled to 4.0 quarters/bar) and 0.1-beat piano-roll quantization.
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
    # Checks duration quantization, tie handling, and 0.1-beat grid clamping.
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


# ======================================================================
# Step 1: Load and inspect raw MIDI files
# ======================================================================

_DEFAULT_SOUNDFONT_CANDIDATES = (
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "/usr/share/sounds/sf2/default-GM.sf2",
    "/usr/share/soundfonts/FluidR3_GM.sf2",
    "/usr/share/soundfonts/default.sf2",
)


def _midi_note_to_name(pitch: int) -> str:
    """Convert a MIDI pitch (0..127) to scientific pitch notation (e.g., 60 -> C4)."""
    names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    p = int(pitch)
    return f"{names[p % 12]}{(p // 12) - 1}"


def _program_to_name(program: int | None, is_drum: bool) -> str:
    """Map a General MIDI program number to a readable instrument label."""
    if is_drum:
        return "Drums (Ch 10)"
    if program is None:
        return "Default (Acoustic Grand Piano)"
    try:
        import pretty_midi

        return str(pretty_midi.program_to_instrument_name(int(program)))
    except Exception:
        return f"Program {int(program)}"


def resolve_midi_path(
    midi_path: str | Path,
    song_id: str,
    config: dict[str, Any] | None = None,
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Locate a sampled MIDI file across original path, cache, and configured raw dir."""
    raw = Path(midi_path)
    candidates: list[Path] = [raw]
    if cache_dir is not None:
        candidates.append(Path(cache_dir) / f"{song_id}.mid")
    if config is not None:
        res_dir = _resolve_results_dir(config)
        candidates.append(res_dir / "phase0" / "raw_midis" / f"{song_id}.mid")
        lmd_dir = Path(config["paths"]["lmd_raw_dir"])
        if raw.parts and "lmd_full" in raw.parts:
            idx = raw.parts.index("lmd_full")
            candidates.append(lmd_dir.joinpath(*raw.parts[idx + 1 :]))
        elif raw.name:
            candidates.append(lmd_dir / raw.name)

    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def ensure_sample_midis(
    payload: dict[str, Any],
    config: dict[str, Any],
    results_dir: str | Path | None = None,
    drive_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Ensure all 12 sampled MIDI files are available locally and cached on Drive.

    Order of preference for each song:
    1. Existing path on disk (original `/content/lmd_full/...` or cached `.mid`).
    2. Selective extraction from `<drive_root>/lmd_full.tar.gz` (or `/content/lmd_full.tar.gz`),
       downloading the archive temporarily only if neither directory nor tarball exists.
    Copies newly located MIDI files into `<results_dir>/phase0/raw_midis/<song_id>.mid`
    so future CPU sessions never have to re-download or re-extract LMD-full.
    """
    res_dir = _resolve_results_dir(config, results_dir=results_dir)
    out_cache = Path(cache_dir) if cache_dir is not None else (res_dir / "phase0" / "raw_midis")
    out_cache.mkdir(parents=True, exist_ok=True)

    resolved: dict[str, Path] = {}
    missing_songs: list[dict[str, Any]] = []
    for song in payload["songs"]:
        sid = str(song["song_id"])
        found = resolve_midi_path(song["midi_path"], sid, config=config, cache_dir=out_cache)
        if found is not None:
            cached = out_cache / f"{sid}.mid"
            if found.resolve() != cached.resolve() and not cached.exists():
                shutil.copy2(found, cached)
            resolved[sid] = cached if cached.exists() else found
        else:
            missing_songs.append(song)

    if not missing_songs:
        print(f"[Phase 0 Step 1] All {len(resolved)} sampled MIDIs ready in {out_cache}")
        return resolved

    # Look for an existing tarball before downloading
    lmd_dir = Path(config["paths"]["lmd_raw_dir"])
    d_root = Path(drive_root) if drive_root is not None else Path(config["paths"]["drive_root"])
    tgz_candidates = [
        d_root / "lmd_full.tar.gz",
        lmd_dir.parent / "lmd_full.tar.gz",
    ]
    tgz_path = next((p for p in tgz_candidates if p.exists()), None)
    downloaded_tmp = False

    if tgz_path is None:
        lmd_url = "http://hog.ee.columbia.edu/craffel/lmd/lmd_full.tar.gz"
        tgz_path = lmd_dir.parent / "lmd_full.tar.gz"
        tgz_path.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"[Phase 0 Step 1] {len(missing_songs)} MIDIs missing; downloading "
            f"LMD-full tarball to {tgz_path} (will cache only the 12 sampled MIDIs)..."
        )
        subprocess.run(["curl", "-L", "-o", str(tgz_path), lmd_url], check=True)
        downloaded_tmp = True

    # Build normalized lookup from relative archive suffix -> list of songs
    wanted_suffixes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for song in missing_songs:
        raw_parts = Path(song["midi_path"]).parts
        if "lmd_full" in raw_parts:
            rel = "/".join(raw_parts[raw_parts.index("lmd_full") :])
        else:
            rel = Path(song["midi_path"]).name
        wanted_suffixes[rel].append(song)

    print(f"[Phase 0 Step 1] Extracting {len(missing_songs)} sampled MIDIs from {tgz_path}...")
    with tarfile.open(tgz_path, "r:gz") as tf:
        remaining = set(wanted_suffixes.keys())
        for member in tf:
            if not remaining:
                break
            norm_name = member.name.lstrip("./")
            matched_key = None
            if norm_name in remaining:
                matched_key = norm_name
            else:
                base = os.path.basename(norm_name)
                if base in remaining:
                    matched_key = base
            if matched_key is None or not member.isfile():
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            data = fobj.read()
            for song in wanted_suffixes[matched_key]:
                sid = str(song["song_id"])
                dest = out_cache / f"{sid}.mid"
                dest.write_bytes(data)
                resolved[sid] = dest
            remaining.remove(matched_key)

    if downloaded_tmp and tgz_path.exists():
        tgz_path.unlink()
        print(f"[Phase 0 Step 1] Removed temporary archive {tgz_path}")

    still_missing = [s["song_id"] for s in missing_songs if s["song_id"] not in resolved]
    if still_missing:
        raise FileNotFoundError(
            f"Could not locate {len(still_missing)} sampled MIDI files: {still_missing}"
        )
    print(f"[Phase 0 Step 1] Cached {len(resolved)} sampled MIDIs -> {out_cache}")
    return resolved


def _build_tempo_map(mid: Any) -> list[tuple[int, int, float]]:
    """Build sorted global piecewise tempo map `(tick, tempo_us_per_beat, time_sec)`."""
    events: dict[int, int] = {0: 500000}  # default 120 BPM
    for track in mid.tracks:
        tick = 0
        for msg in track:
            tick += int(msg.time)
            if msg.is_meta and msg.type == "set_tempo":
                events[tick] = int(msg.tempo)

    tpb = max(int(mid.ticks_per_beat), 1)
    tempo_map: list[tuple[int, int, float]] = []
    cur_sec = 0.0
    prev_tick = 0
    prev_tempo = 500000
    for tick in sorted(events.keys()):
        if tick > prev_tick:
            cur_sec += ((tick - prev_tick) / float(tpb)) * (prev_tempo / 1_000_000.0)
        prev_tick = tick
        prev_tempo = events[tick]
        tempo_map.append((tick, prev_tempo, cur_sec))
    return tempo_map


def _tick_to_sec(tick: int, tempo_map: list[tuple[int, int, float]], tpb: int) -> float:
    """Convert an absolute MIDI tick to seconds using the piecewise tempo map."""
    lo, hi = 0, len(tempo_map) - 1
    best = 0
    while lo <= hi:
        mid_i = (lo + hi) // 2
        if tempo_map[mid_i][0] <= tick:
            best = mid_i
            lo = mid_i + 1
        else:
            hi = mid_i - 1
    base_tick, tempo_us, base_sec = tempo_map[best]
    return base_sec + ((tick - base_tick) / float(max(tpb, 1))) * (tempo_us / 1_000_000.0)


def _build_ts_changes(mid: Any) -> list[tuple[int, int, int]]:
    """Collect deduplicated global time-signature changes `(tick, numerator, denominator)`."""
    events: dict[int, tuple[int, int]] = {}
    for track in mid.tracks:
        tick = 0
        for msg in track:
            tick += int(msg.time)
            if msg.is_meta and msg.type == "time_signature":
                events[tick] = (int(msg.numerator), int(msg.denominator))
    if 0 not in events:
        events[0] = (4, 4)
    return [(t, events[t][0], events[t][1]) for t in sorted(events.keys())]


def _tick_to_bar_float(
    tick: int,
    ts_changes: list[tuple[int, int, int]],
    tpb: int,
) -> float:
    """Estimate 0-indexed musical bar position for `tick` across time-signature changes."""
    bar_pos = 0.0
    for i, (t0, num, den) in enumerate(ts_changes):
        bar_ticks = max(float(tpb) * (float(num) / float(den)) * 4.0, 1.0)
        if tick < t0:
            break
        t_end = ts_changes[i + 1][0] if (i + 1) < len(ts_changes) else tick
        if tick <= t_end:
            return bar_pos + (tick - t0) / bar_ticks
        bar_pos += (t_end - t0) / bar_ticks
    return bar_pos


def inspect_raw_midi_tracks(
    midi_path: str | Path,
    chosen_track_index: int | None = None,
    chosen_track_name: str = "",
    drum_channel: int = 9,
) -> dict[str, Any]:
    """Inspect a raw MIDI file using `mido` (matching M1 screening indices).

    Returns a dictionary containing:
    - `tracks_df`: one row per track (name, channels, GM instrument, note count, pitch range)
    - `meta_df`: all time-signature and tempo (BPM) changes with estimated bar numbers
    - `notes_by_track`: raw note events per `mido` track index with wall-clock timings
    - `chosen_track_index` / `chosen_track_name`: matched melody track
    - `midi_type`, `ticks_per_beat`, `duration_sec`, `tempo_map`
    """
    import mido

    path = Path(midi_path)
    mid = mido.MidiFile(str(path), clip=True)
    tpb = max(int(mid.ticks_per_beat), 1)
    tempo_map = _build_tempo_map(mid)
    ts_changes = _build_ts_changes(mid)

    # Collect tempo and time-signature meta table
    meta_rows: list[dict[str, Any]] = []
    seen_meta: set[tuple[int, str, str]] = set()
    for track in mid.tracks:
        tick = 0
        for msg in track:
            tick += int(msg.time)
            if not msg.is_meta:
                continue
            if msg.type == "time_signature":
                val = f"{int(msg.numerator)}/{int(msg.denominator)}"
                key = (tick, "time_signature", val)
                if key not in seen_meta:
                    seen_meta.add(key)
                    bar_f = _tick_to_bar_float(tick, ts_changes, tpb)
                    meta_rows.append(
                        {
                            "bar_idx": int(bar_f + 1e-6),
                            "bar_num": int(bar_f + 1e-6) + 1,
                            "tick": tick,
                            "time_sec": round(_tick_to_sec(tick, tempo_map, tpb), 3),
                            "event_type": "time_signature",
                            "value": val,
                        }
                    )
            elif msg.type == "set_tempo":
                bpm = 60_000_000.0 / float(max(int(msg.tempo), 1))
                val = f"{bpm:.2f} BPM"
                key = (tick, "tempo", val)
                if key not in seen_meta:
                    seen_meta.add(key)
                    bar_f = _tick_to_bar_float(tick, ts_changes, tpb)
                    meta_rows.append(
                        {
                            "bar_idx": int(bar_f + 1e-6),
                            "bar_num": int(bar_f + 1e-6) + 1,
                            "tick": tick,
                            "time_sec": round(_tick_to_sec(tick, tempo_map, tpb), 3),
                            "event_type": "tempo",
                            "value": val,
                        }
                    )

    meta_df = (
        pd.DataFrame(
            meta_rows,
            columns=["bar_idx", "bar_num", "tick", "time_sec", "event_type", "value"],
        )
        .sort_values(["tick", "event_type"])
        .reset_index(drop=True)
    )
    if meta_df.empty:
        meta_df = pd.DataFrame(
            [
                {
                    "bar_idx": 0,
                    "bar_num": 1,
                    "tick": 0,
                    "time_sec": 0.0,
                    "event_type": "time_signature",
                    "value": "4/4 (default)",
                },
                {
                    "bar_idx": 0,
                    "bar_num": 1,
                    "tick": 0,
                    "time_sec": 0.0,
                    "event_type": "tempo",
                    "value": "120.00 BPM (default)",
                },
            ]
        )

    # Parse every track's notes, channels, and program changes
    track_rows: list[dict[str, Any]] = []
    notes_by_track: dict[int, list[dict[str, Any]]] = {}
    max_sec = 0.0

    for tidx, track in enumerate(mid.tracks):
        tname = ""
        abs_tick = 0
        channels: set[int] = set()
        programs_by_ch: dict[int, int] = {}
        active: dict[tuple[int, int], list[tuple[int, int]]] = {}
        t_notes: list[dict[str, Any]] = []

        for msg in track:
            abs_tick += int(msg.time)
            if msg.is_meta:
                if msg.type == "track_name" and not tname:
                    tname = str(msg.name).strip()
                continue
            if not hasattr(msg, "channel"):
                continue
            ch = int(msg.channel)
            if msg.type == "program_change":
                channels.add(ch)
                programs_by_ch.setdefault(ch, int(msg.program))
            elif msg.type == "note_on" and int(msg.velocity) > 0:
                channels.add(ch)
                active.setdefault((ch, int(msg.note)), []).append((abs_tick, int(msg.velocity)))
            elif msg.type == "note_off" or (msg.type == "note_on" and int(msg.velocity) == 0):
                key = (ch, int(msg.note))
                starts = active.get(key)
                if starts:
                    start_tick, vel = starts.pop(0)
                    if abs_tick > start_tick:
                        on_sec = _tick_to_sec(start_tick, tempo_map, tpb)
                        off_sec = _tick_to_sec(abs_tick, tempo_map, tpb)
                        if off_sec > max_sec:
                            max_sec = off_sec
                        t_notes.append(
                            {
                                "onset_tick": start_tick,
                                "offset_tick": abs_tick,
                                "onset_sec": on_sec,
                                "offset_sec": off_sec,
                                "pitch": int(msg.note),
                                "velocity": vel,
                                "channel": ch,
                                "is_drum": (ch == drum_channel),
                            }
                        )

        notes_by_track[tidx] = t_notes
        pitches = [n["pitch"] for n in t_notes]
        is_drum = bool(channels) and all(c == drum_channel for c in channels)
        if is_drum:
            inst_label = "Drums (Ch 10)"
        elif programs_by_ch:
            inst_names = sorted(
                {
                    _program_to_name(prog, ch == drum_channel)
                    for ch, prog in programs_by_ch.items()
                }
            )
            inst_label = ", ".join(inst_names)
        elif t_notes:
            inst_label = _program_to_name(None, False)
        else:
            inst_label = "—"

        p_min = int(min(pitches)) if pitches else None
        p_max = int(max(pitches)) if pitches else None
        p_range = (
            f"{p_min}–{p_max} ({_midi_note_to_name(p_min)}–{_midi_note_to_name(p_max)})"
            if (p_min is not None and p_max is not None)
            else "—"
        )
        # Display 1-indexed musical MIDI channel numbers alongside 0-indexed internally
        ch_display = ",".join(str(c + 1) for c in sorted(channels)) if channels else "—"
        track_rows.append(
            {
                "track_index": tidx,
                "track_name": tname,
                "midi_channels_1idx": ch_display,
                "is_drum": is_drum,
                "instrument": inst_label,
                "note_count": len(t_notes),
                "pitch_min": p_min,
                "pitch_max": p_max,
                "pitch_range": p_range,
                "first_program": next(iter(programs_by_ch.values()), 0),
                "is_chosen": False,
            }
        )

    # Confirm the chosen melody track (prefer exact manifest track_index, fallback to name)
    resolved_idx: int | None = None
    if chosen_track_index is not None and 0 <= int(chosen_track_index) < len(track_rows):
        resolved_idx = int(chosen_track_index)
    elif chosen_track_name:
        target = chosen_track_name.strip().lower()
        for row in track_rows:
            if row["track_name"].strip().lower() == target and row["note_count"] > 0:
                resolved_idx = int(row["track_index"])
                break

    if resolved_idx is not None:
        track_rows[resolved_idx]["is_chosen"] = True

    tracks_df = pd.DataFrame(track_rows)
    return {
        "midi_path": str(path),
        "midi_type": int(mid.type),
        "ticks_per_beat": tpb,
        "duration_sec": round(max_sec, 2),
        "chosen_track_index": resolved_idx,
        "chosen_track_name": (
            track_rows[resolved_idx]["track_name"] if resolved_idx is not None else chosen_track_name
        ),
        "tracks_df": tracks_df,
        "meta_df": meta_df,
        "notes_by_track": notes_by_track,
        "tempo_map": tempo_map,
    }


def plot_all_tracks_piano_roll(
    midi_info: dict[str, Any],
    title: str | None = None,
    include_drums: bool = False,
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (13.0, 4.8),
) -> Any:
    """Plot a full-song piano roll showing every track, highlighting the chosen melody track."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    tracks_df: pd.DataFrame = midi_info["tracks_df"]
    notes_by_track: dict[int, list[dict[str, Any]]] = midi_info["notes_by_track"]
    chosen_idx = midi_info["chosen_track_index"]

    fig, ax = plt.subplots(figsize=figsize)
    cmap = plt.get_cmap("tab20")
    legend_handles: list[Line2D] = []
    other_color_i = 0

    all_pitches: list[int] = []
    max_t = 0.0

    # Draw non-chosen tracks first so the chosen melody always renders clearly on top
    for _, row in tracks_df.iterrows():
        tidx = int(row["track_index"])
        if tidx == chosen_idx or int(row["note_count"]) == 0:
            continue
        if bool(row["is_drum"]) and not include_drums:
            continue
        notes = notes_by_track[tidx]
        segs = [
            [(n["onset_sec"], n["pitch"]), (n["offset_sec"], n["pitch"])]
            for n in notes
            if not (bool(n["is_drum"]) and not include_drums)
        ]
        if not segs:
            continue
        color = cmap(other_color_i % 20)
        other_color_i += 1
        lc = LineCollection(segs, colors=[color], linewidths=2.0, alpha=0.45, zorder=2)
        ax.add_collection(lc)
        all_pitches.extend(n["pitch"] for n in notes)
        max_t = max(max_t, max(n["offset_sec"] for n in notes))
        if len(legend_handles) < 10:
            label = f"T{tidx}: {row['track_name'] or row['instrument']} ({row['note_count']})"
            legend_handles.append(Line2D([0], [0], color=color, lw=2.5, alpha=0.7, label=label))

    # Draw the chosen melody track prominently in bold crimson/blue high-contrast stroke
    if chosen_idx is not None and notes_by_track.get(chosen_idx):
        c_notes = notes_by_track[chosen_idx]
        c_segs = [[(n["onset_sec"], n["pitch"]), (n["offset_sec"], n["pitch"])] for n in c_notes]
        # Thin dark halo improves visibility against busy accompaniment tracks
        ax.add_collection(
            LineCollection(c_segs, colors=["#0f172a"], linewidths=4.6, alpha=0.85, zorder=4)
        )
        ax.add_collection(
            LineCollection(c_segs, colors=["#ef4444"], linewidths=2.8, alpha=1.0, zorder=5)
        )
        all_pitches.extend(n["pitch"] for n in c_notes)
        max_t = max(max_t, max(n["offset_sec"] for n in c_notes))
        c_row = tracks_df[tracks_df["track_index"] == chosen_idx].iloc[0]
        legend_handles.insert(
            0,
            Line2D(
                [0],
                [0],
                color="#ef4444",
                lw=3.2,
                label=f"★ CHOSEN T{chosen_idx}: {c_row['track_name']!r} ({c_row['note_count']} notes)",
            ),
        )

    if all_pitches:
        p_lo, p_hi = max(0, min(all_pitches) - 3), min(127, max(all_pitches) + 3)
        ax.set_ylim(p_lo, p_hi)
        # Mark C octaves nicely along the pitch axis
        c_ticks = [p for p in range((p_lo // 12) * 12, p_hi + 1, 12) if p_lo <= p <= p_hi]
        if c_ticks:
            ax.set_yticks(c_ticks)
            ax.set_yticklabels([f"{p} ({_midi_note_to_name(p)})" for p in c_ticks])
    ax.set_xlim(0, max(max_t * 1.01, 1.0))
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("MIDI pitch")
    ax.grid(True, linestyle="--", alpha=0.28, zorder=0)
    ax.set_title(title or f"Raw MIDI Piano Roll — {Path(midi_info['midi_path']).name}")
    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            fontsize=8,
            frameon=True,
        )
    fig.tight_layout()
    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=130, bbox_inches="tight")
    return fig


def find_soundfont_path(sf2_path: str | Path | None = None) -> str | None:
    """Find an installed General MIDI SoundFont (.sf2) for FluidSynth rendering."""
    if sf2_path is not None and Path(sf2_path).exists():
        return str(sf2_path)
    for cand in _DEFAULT_SOUNDFONT_CANDIDATES:
        if Path(cand).exists():
            return cand
    return None


def render_track_audio(
    midi_info: dict[str, Any],
    track_index: int | None = None,
    sr: int = 16000,
    max_seconds: float = 30.0,
    sf2_path: str | Path | None = None,
    skip_leading_silence: bool = True,
) -> tuple[np.ndarray, int, float, float]:
    """Synthesize the chosen track alone to mono float32 audio via FluidSynth.

    Returns `(audio_waveform, sample_rate, clip_start_sec, clip_end_sec)`.
    """
    import pretty_midi

    tidx = midi_info["chosen_track_index"] if track_index is None else int(track_index)
    if tidx is None or not midi_info["notes_by_track"].get(tidx):
        return np.zeros(sr, dtype=np.float32), sr, 0.0, 0.0

    notes = [n for n in midi_info["notes_by_track"][tidx] if not n["is_drum"]]
    if not notes:
        return np.zeros(sr, dtype=np.float32), sr, 0.0, 0.0

    notes = sorted(notes, key=lambda n: n["onset_sec"])
    clip_start = notes[0]["onset_sec"] if skip_leading_silence else 0.0
    clip_end = min(notes[-1]["offset_sec"], clip_start + float(max_seconds))

    t_rows = midi_info["tracks_df"]
    prog = int(t_rows[t_rows["track_index"] == tidx].iloc[0].get("first_program", 0))

    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=prog, is_drum=False, name="melody")
    for n in notes:
        if n["onset_sec"] >= clip_end:
            break
        start = max(0.0, float(n["onset_sec"]) - clip_start)
        end = min(float(clip_end) - clip_start, float(n["offset_sec"]) - clip_start)
        if end > start:
            inst.notes.append(
                pretty_midi.Note(
                    velocity=max(1, min(127, int(n["velocity"]))),
                    pitch=max(0, min(127, int(n["pitch"]))),
                    start=start,
                    end=end,
                )
            )
    pm.instruments.append(inst)

    sf2 = find_soundfont_path(sf2_path)
    if sf2 is None:
        raise FileNotFoundError(
            "No SoundFont (.sf2) found. On Colab run: "
            "`apt-get install -y fluidsynth fluid-soundfont-gm && pip install -q pyfluidsynth`."
        )
    audio = pm.fluidsynth(fs=sr, sf2_path=sf2)
    audio = np.asarray(audio, dtype=np.float32)
    # Trim strictly to clip length so long release tails don't bloat HTML exports
    max_samples = int(max(clip_end - clip_start, 0.5) * sr) + int(0.5 * sr)
    if len(audio) > max_samples:
        audio = audio[:max_samples]
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1e-6:
        audio = (0.9 * audio / peak).astype(np.float32)
    return audio, sr, round(clip_start, 2), round(clip_end, 2)


def summarize_step1_samples(
    payload: dict[str, Any],
    midi_infos: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Build a compact one-row-per-song summary DataFrame for Step 1 review."""
    rows: list[dict[str, Any]] = []
    for song in payload["songs"]:
        sid = str(song["song_id"])
        info = midi_infos[sid]
        tdf = info["tracks_df"]
        mdf = info["meta_df"]
        c_idx = info["chosen_track_index"]
        if c_idx is not None:
            crow = tdf[tdf["track_index"] == c_idx].iloc[0]
            c_notes = int(crow["note_count"])
            c_inst = str(crow["instrument"])
            c_range = str(crow["pitch_range"])
            c_ch = str(crow["midi_channels_1idx"])
        else:
            c_notes, c_inst, c_range, c_ch = 0, "—", "—", "—"

        rows.append(
            {
                "category": song["category"],
                "song_id": sid[:10] + "…",
                "split": song["split"],
                "num_tracks": len(tdf),
                "chosen_tidx": c_idx,
                "track_name": info["chosen_track_name"],
                "ch_1idx": c_ch,
                "instrument": c_inst,
                "chosen_notes": c_notes,
                "pitch_range": c_range,
                "ts_events": int((mdf["event_type"] == "time_signature").sum()),
                "tempo_events": int((mdf["event_type"] == "tempo").sum()),
                "duration_s": info["duration_sec"],
            }
        )
    return pd.DataFrame(rows)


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
