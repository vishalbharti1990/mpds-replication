"""Phase 0 — Exploratory Data Analysis helpers (`src/phase0.py`).

Implements Step 0 (stratified 12-song / 36-window sample selection), Step 1
(raw MIDI inspection, all-tracks piano roll, time-signature/tempo map, and
FluidSynth audio preview), Step 2 (music21 extraction table, raw-vs-extracted
overlay, round-trip MIDI rebuild, and back-to-back piano audio check), Step 3
(time-signature scaling before/after, 8-bar window map, rest/duplicate filter
log, 4-bar overlap view, and kept-vs-duplicate audio check), Step 4 (aligned
multi-representation feature views across CNN, 0.01q, 0.1q C1 grid, pitch-only,
interval sequence, and 3-gram baselines), Step 5 (original vs. synthetic
plagiarized copies: diff piano roll, aligned diff table, 4×4 severity strip,
E7 transpose pair, and back-to-back piano audio), and Step 6 (full-dataset
statistics, 8 charts, C1 rounding prevalence, V5.7 edit-size box plots, and
nearest wrong candidate edit distance).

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


# ======================================================================
# Step 2: Melody extraction inspection & MIDI round-trip check
# ======================================================================


def reconstruct_extracted_notes(
    song_ext_df: pd.DataFrame,
    tempo_map: list[tuple[int, int, float]] | None = None,
    tpb: int = 480,
) -> pd.DataFrame:
    """Reconstruct absolute quarter-note and wall-clock positions for M2 extracted elements.

    `extracted_elements.parquet` skips empty measures (`bar_idx` jumps across rests-only
    bars). We walk every integer bar index `0..max_bar`, carrying forward the active
    `(ts_num, ts_den)` so `abs_onset_q` aligns accurately with the raw MIDI timeline.
    """
    cols = [
        "song_id",
        "bar_idx",
        "bar_num",
        "ts_num",
        "ts_den",
        "onset_q",
        "R",
        "pitch",
        "pitch_name",
        "abs_onset_q",
        "abs_offset_q",
        "abs_onset_sec",
        "abs_offset_sec",
    ]
    if song_ext_df.empty:
        return pd.DataFrame(columns=cols)

    df = song_ext_df.sort_values(["bar_idx", "onset_q"]).copy().reset_index(drop=True)
    max_bar = int(df["bar_idx"].max())

    # Build bar_idx -> (ts_num, ts_den) carrying forward across empty bars
    bar_ts_raw = (
        df.groupby("bar_idx")[["ts_num", "ts_den"]]
        .first()
        .to_dict(orient="index")
    )
    bar_start_q: dict[int, float] = {}
    cur_num, cur_den = 4, 4
    acc_q = 0.0
    for b in range(max_bar + 1):
        if b in bar_ts_raw:
            cur_num = int(bar_ts_raw[b]["ts_num"])
            cur_den = int(bar_ts_raw[b]["ts_den"])
        bar_start_q[b] = acc_q
        acc_q += (float(cur_num) / float(cur_den)) * 4.0

    df["bar_num"] = df["bar_idx"].astype(int) + 1
    df["pitch_name"] = [
        "REST" if int(p) < 0 else _midi_note_to_name(int(p))
        for p in df["pitch"].tolist()
    ]
    df["abs_onset_q"] = [
        round(bar_start_q[int(b)] + float(o), 6)
        for b, o in zip(df["bar_idx"].tolist(), df["onset_q"].tolist())
    ]
    df["abs_offset_q"] = [
        round(float(ao) + float(r), 6)
        for ao, r in zip(df["abs_onset_q"].tolist(), df["R"].tolist())
    ]

    if tempo_map is not None:
        df["abs_onset_sec"] = [
            round(_tick_to_sec(int(round(ao * tpb)), tempo_map, tpb), 4)
            for ao in df["abs_onset_q"].tolist()
        ]
        df["abs_offset_sec"] = [
            round(_tick_to_sec(int(round(ae * tpb)), tempo_map, tpb), 4)
            for ae in df["abs_offset_q"].tolist()
        ]
    else:
        df["abs_onset_sec"] = np.nan
        df["abs_offset_sec"] = np.nan

    return df[cols]


def build_midi_from_extracted(
    ext_notes_df: pd.DataFrame,
    out_path: str | Path,
    tempo_map: list[tuple[int, int, float]] | None = None,
    tpb: int = 480,
    program: int = 0,
    velocity: int = 90,
) -> Path:
    """Rebuild a single-track MIDI file from extracted pitched elements (round-trip check).

    Uses `abs_onset_q` and `R` (inter-onset interval / last-element duration) and
    reapplies the original song's tempo map so rebuilt audio aligns with the raw track.
    """
    import mido

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tpb_i = max(int(tpb), 1)
    mid = mido.MidiFile(type=1, ticks_per_beat=tpb_i)

    # Track 0: tempo map
    t_meta = mido.MidiTrack()
    t_meta.append(mido.MetaMessage("track_name", name="TempoMap", time=0))
    if tempo_map:
        prev_tick = 0
        for tick, tempo_us, _ in sorted(tempo_map, key=lambda x: x[0]):
            t_i = max(prev_tick, int(tick))
            t_meta.append(mido.MetaMessage("set_tempo", tempo=int(tempo_us), time=t_i - prev_tick))
            prev_tick = t_i
    else:
        t_meta.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    mid.tracks.append(t_meta)

    # Track 1: rebuilt melody (neutral piano by default)
    t_mel = mido.MidiTrack()
    t_mel.append(mido.MetaMessage("track_name", name="RebuiltFromM2", time=0))
    t_mel.append(mido.Message("program_change", channel=0, program=int(program), time=0))

    pitched = ext_notes_df[ext_notes_df["pitch"].astype(int) >= 0].sort_values("abs_onset_q")
    events: list[tuple[int, int, str, int]] = []  # (tick, order: off=0/on=1, type, pitch)
    for _, row in pitched.iterrows():
        on_q = max(0.0, float(row["abs_onset_q"]))
        dur_q = max(1e-4, float(row["R"]))
        on_tick = int(round(on_q * tpb_i))
        off_tick = max(on_tick + 1, int(round((on_q + dur_q) * tpb_i)))
        p = max(0, min(127, int(row["pitch"])))
        events.append((on_tick, 1, "note_on", p))
        events.append((off_tick, 0, "note_off", p))

    events.sort(key=lambda e: (e[0], e[1], e[3]))
    prev_tick = 0
    for tick, _, etype, p in events:
        delta = max(0, tick - prev_tick)
        if etype == "note_on":
            t_mel.append(mido.Message("note_on", channel=0, note=p, velocity=int(velocity), time=delta))
        else:
            t_mel.append(mido.Message("note_off", channel=0, note=p, velocity=0, time=delta))
        prev_tick = tick
    mid.tracks.append(t_mel)
    mid.save(str(dest))
    return dest


def _compute_raw_polyphony_ratio(raw_notes: list[dict[str, Any]]) -> float:
    """Compute fraction of raw track notes overlapping another note in ticks (D2)."""
    n = len(raw_notes)
    if n <= 1:
        return 0.0
    ordered = sorted(raw_notes, key=lambda x: (x["onset_tick"], x["offset_tick"]))
    flags = [False] * n
    max_end = -1
    max_idx = -1
    for i, cur in enumerate(ordered):
        if int(cur["onset_tick"]) < max_end:
            flags[i] = True
            flags[max_idx] = True
        if int(cur["offset_tick"]) > max_end:
            max_end = int(cur["offset_tick"])
            max_idx = i
    return sum(flags) / float(n)


def compute_roundtrip_report(
    midi_info: dict[str, Any],
    song_ext_df: pd.DataFrame,
    tol_q: float = 0.05,
    rebuilt_midi_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compare raw chosen MIDI track notes against M2 extracted elements (quarter-note domain).

    Notes are matched greedily by exact pitch and nearest absolute onset within `tol_q`
    quarters (default `0.05` q, half of one `0.1`-beat piano-roll pixel).
    """
    tpb = max(int(midi_info["ticks_per_beat"]), 1)
    tempo_map = midi_info.get("tempo_map")
    c_idx = midi_info["chosen_track_index"]
    raw_notes = [
        n for n in (midi_info["notes_by_track"].get(c_idx, []) if c_idx is not None else [])
        if not n["is_drum"]
    ]
    poly_ratio = _compute_raw_polyphony_ratio(raw_notes)

    raw_rows = [
        {
            "pitch": int(n["pitch"]),
            "pitch_name": _midi_note_to_name(int(n["pitch"])),
            "abs_onset_q": round(float(n["onset_tick"]) / float(tpb), 6),
            "dur_q": round(float(n["offset_tick"] - n["onset_tick"]) / float(tpb), 6),
            "abs_offset_q": round(float(n["offset_tick"]) / float(tpb), 6),
            "onset_sec": round(float(n["onset_sec"]), 4),
            "offset_sec": round(float(n["offset_sec"]), 4),
            "velocity": int(n["velocity"]),
        }
        for n in sorted(raw_notes, key=lambda x: (x["onset_tick"], x["pitch"]))
    ]
    raw_df = pd.DataFrame(
        raw_rows,
        columns=[
            "pitch", "pitch_name", "abs_onset_q", "dur_q",
            "abs_offset_q", "onset_sec", "offset_sec", "velocity",
        ],
    )

    ext_df = reconstruct_extracted_notes(song_ext_df, tempo_map=tempo_map, tpb=tpb)
    ext_pitched = ext_df[ext_df["pitch"].astype(int) >= 0].reset_index(drop=True)
    ext_rests = ext_df[ext_df["pitch"].astype(int) == -1]

    # Exact-pitch greedy nearest-onset matching within tolerance `tol_q`
    raw_by_pitch: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for r_i, row in raw_df.iterrows():
        raw_by_pitch[int(row["pitch"])].append((int(r_i), float(row["abs_onset_q"]), float(row["dur_q"])))
    ext_by_pitch: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for e_i, row in ext_pitched.iterrows():
        ext_by_pitch[int(row["pitch"])].append((int(e_i), float(row["abs_onset_q"]), float(row["R"])))

    matched_raw: set[int] = set()
    matched_ext: set[int] = set()
    onset_shifts: list[float] = []
    dur_diffs: list[float] = []

    for pitch in sorted(set(raw_by_pitch.keys()) & set(ext_by_pitch.keys())):
        candidates: list[tuple[float, int, int, float]] = []
        for r_i, r_on, r_dur in raw_by_pitch[pitch]:
            for e_i, e_on, e_r in ext_by_pitch[pitch]:
                diff = abs(e_on - r_on)
                if diff <= tol_q:
                    candidates.append((diff, r_i, e_i, abs(e_r - r_dur)))
        candidates.sort(key=lambda x: x[0])
        for diff, r_i, e_i, d_diff in candidates:
            if r_i not in matched_raw and e_i not in matched_ext:
                matched_raw.add(r_i)
                matched_ext.add(e_i)
                onset_shifts.append(diff)
                dur_diffs.append(d_diff)

    missing_indices = [i for i in range(len(raw_df)) if i not in matched_raw]
    extra_indices = [i for i in range(len(ext_pitched)) if i not in matched_ext]

    # Global onset offset check: detect if music21 inserted/dropped a pickup bar or shifted all notes
    raw_first_q = float(raw_df["abs_onset_q"].min()) if not raw_df.empty else 0.0
    ext_first_q = float(ext_pitched["abs_onset_q"].min()) if not ext_pitched.empty else 0.0
    first_note_shift_q = round(ext_first_q - raw_first_q, 6)

    if rebuilt_midi_path is not None:
        build_midi_from_extracted(
            ext_df,
            out_path=rebuilt_midi_path,
            tempo_map=tempo_map,
            tpb=tpb,
            program=0,
        )

    return {
        "song_id": str(song_ext_df["song_id"].iloc[0]) if not song_ext_df.empty else "",
        "tol_q": float(tol_q),
        "raw_notes": len(raw_df),
        "extracted_notes": len(ext_pitched),
        "extracted_rests": len(ext_rests),
        "raw_polyphony_pct": round(100.0 * poly_ratio, 2),
        "matched": len(matched_raw),
        "missing": len(missing_indices),
        "extra": len(extra_indices),
        "match_rate_pct": round(100.0 * len(matched_raw) / max(len(raw_df), 1), 2),
        "first_note_shift_q": first_note_shift_q,
        "max_onset_shift_q": round(float(max(onset_shifts)), 6) if onset_shifts else 0.0,
        "median_onset_shift_q": round(float(np.median(onset_shifts)), 6) if onset_shifts else 0.0,
        "max_R_vs_dur_diff_q": round(float(max(dur_diffs)), 6) if dur_diffs else 0.0,
        "min_ext_R": round(float(ext_df["R"].min()), 6) if not ext_df.empty else 0.0,
        "max_ext_R": round(float(ext_df["R"].max()), 6) if not ext_df.empty else 0.0,
        "raw_df": raw_df,
        "ext_df": ext_df,
        "ext_pitched_df": ext_pitched,
        "missing_df": raw_df.iloc[missing_indices].copy() if missing_indices else raw_df.iloc[0:0].copy(),
        "extra_df": ext_pitched.iloc[extra_indices].copy() if extra_indices else ext_pitched.iloc[0:0].copy(),
        "matched_raw_idx": matched_raw,
        "matched_ext_idx": matched_ext,
        "rebuilt_midi_path": str(rebuilt_midi_path) if rebuilt_midi_path is not None else None,
        "tempo_map": tempo_map,
        "ticks_per_beat": tpb,
    }


def plot_roundtrip_overlay(
    report: dict[str, Any],
    title: str | None = None,
    save_path: str | Path | None = None,
    zoom_quarters: float | None = None,
    figsize: tuple[float, float] = (13.0, 4.4),
) -> Any:
    """Overlay original raw track notes vs. M2 extracted elements on one quarter-note timeline."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    raw_df: pd.DataFrame = report["raw_df"]
    ext_p: pd.DataFrame = report["ext_pitched_df"]
    matched_raw: set[int] = report["matched_raw_idx"]
    matched_ext: set[int] = report["matched_ext_idx"]

    fig, ax = plt.subplots(figsize=figsize)
    all_pitches: list[int] = []
    max_q = 1.0

    x_lo, x_hi = None, None
    if zoom_quarters is not None and not raw_df.empty:
        x_lo = max(0.0, float(raw_df["abs_onset_q"].min()) - 1.0)
        x_hi = x_lo + float(zoom_quarters)

    # Original raw notes (blue; missing notes highlighted darker/thicker)
    if not raw_df.empty:
        raw_matched_segs = []
        raw_missing_segs = []
        for idx, row in raw_df.iterrows():
            seg = [(float(row["abs_onset_q"]), int(row["pitch"])), (float(row["abs_offset_q"]), int(row["pitch"]))]
            if x_hi is not None and (seg[1][0] < x_lo or seg[0][0] > x_hi):
                continue
            if int(idx) in matched_raw:
                raw_matched_segs.append(seg)
            else:
                raw_missing_segs.append(seg)
            all_pitches.append(int(row["pitch"]))
            max_q = max(max_q, seg[1][0])
        if raw_matched_segs:
            ax.add_collection(LineCollection(raw_matched_segs, colors=["#2563eb"], linewidths=5.0, alpha=0.45, zorder=2))
        if raw_missing_segs:
            ax.add_collection(LineCollection(raw_missing_segs, colors=["#dc2626"], linewidths=5.5, alpha=0.90, zorder=4))

    # Extracted notes (amber/orange thin line centered inside raw bars; extras in magenta)
    if not ext_p.empty:
        ext_matched_segs = []
        ext_extra_segs = []
        for idx, row in ext_p.iterrows():
            seg = [(float(row["abs_onset_q"]), int(row["pitch"])), (float(row["abs_offset_q"]), int(row["pitch"]))]
            if x_hi is not None and (seg[1][0] < x_lo or seg[0][0] > x_hi):
                continue
            if int(idx) in matched_ext:
                ext_matched_segs.append(seg)
            else:
                ext_extra_segs.append(seg)
            all_pitches.append(int(row["pitch"]))
            max_q = max(max_q, seg[1][0])
        if ext_matched_segs:
            ax.add_collection(LineCollection(ext_matched_segs, colors=["#f59e0b"], linewidths=2.2, alpha=0.95, zorder=3))
        if ext_extra_segs:
            ax.add_collection(LineCollection(ext_extra_segs, colors=["#9333ea"], linewidths=2.6, alpha=0.95, zorder=5))

    if all_pitches:
        p_lo, p_hi = max(0, min(all_pitches) - 3), min(127, max(all_pitches) + 3)
        ax.set_ylim(p_lo, p_hi)
        ticks = [p for p in range((p_lo // 12) * 12, p_hi + 1, 12) if p_lo <= p <= p_hi]
        if ticks:
            ax.set_yticks(ticks)
            ax.set_yticklabels([f"{p} ({_midi_note_to_name(p)})" for p in ticks])

    if x_lo is not None and x_hi is not None:
        ax.set_xlim(x_lo, x_hi)
    else:
        ax.set_xlim(0.0, max_q * 1.01)

    ax.set_xlabel("Position in song (quarter notes)")
    ax.set_ylabel("MIDI pitch")
    ax.grid(True, linestyle="--", alpha=0.28, zorder=0)
    ax.set_title(
        title
        or (
            f"Raw vs Extracted Overlay — matched {report['matched']}/{report['raw_notes']} "
            f"({report['match_rate_pct']:.1f}%), missing={report['missing']}, extra={report['extra']}, "
            f"max_shift={report['max_onset_shift_q']:.4f}q"
        )
    )
    handles = [
        Line2D([0], [0], color="#2563eb", lw=5.0, alpha=0.5, label=f"Original matched ({report['matched']})"),
        Line2D([0], [0], color="#f59e0b", lw=2.2, label="Extracted (R span)"),
        Line2D([0], [0], color="#dc2626", lw=4.5, label=f"Missing from extracted ({report['missing']})"),
        Line2D([0], [0], color="#9333ea", lw=2.6, label=f"Extra in extracted ({report['extra']})"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=True)
    fig.tight_layout()
    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=130, bbox_inches="tight")
    return fig


def _synth_notes_piano(
    notes_iter: list[tuple[float, float, int]],
    clip_start_sec: float,
    clip_end_sec: float,
    sr: int,
    sf2_path: str,
) -> np.ndarray:
    """Render `(onset_sec, offset_sec, pitch)` notes on a neutral Acoustic Grand Piano (prog 0)."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0, is_drum=False, name="piano")
    for on_s, off_s, pitch in notes_iter:
        if on_s >= clip_end_sec or off_s <= clip_start_sec:
            continue
        start = max(0.0, float(on_s) - clip_start_sec)
        end = min(float(clip_end_sec) - clip_start_sec, float(off_s) - clip_start_sec)
        if end > start:
            inst.notes.append(
                pretty_midi.Note(
                    velocity=92,
                    pitch=max(0, min(127, int(pitch))),
                    start=start,
                    end=end,
                )
            )
    if not inst.notes:
        return np.zeros(int(max(clip_end_sec - clip_start_sec, 0.5) * sr), dtype=np.float32)
    pm.instruments.append(inst)
    wav = np.asarray(pm.fluidsynth(fs=sr, sf2_path=sf2_path), dtype=np.float32)
    max_len = int(max(clip_end_sec - clip_start_sec, 0.5) * sr) + int(0.4 * sr)
    if len(wav) > max_len:
        wav = wav[:max_len]
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1e-6:
        wav = (0.9 * wav / peak).astype(np.float32)
    return wav


def render_roundtrip_audio_pair(
    report: dict[str, Any],
    sr: int = 16000,
    segment_seconds: float = 12.0,
    gap_seconds: float = 0.6,
    sf2_path: str | Path | None = None,
) -> tuple[np.ndarray, int, float, float]:
    """Render Original (piano) -> silence gap -> Extracted rebuilt (piano) back to back."""
    sf2 = find_soundfont_path(sf2_path)
    if sf2 is None:
        raise FileNotFoundError(
            "No SoundFont (.sf2) found. On Colab run: "
            "`apt-get install -y fluidsynth fluid-soundfont-gm && pip install -q pyfluidsynth`."
        )

    raw_df: pd.DataFrame = report["raw_df"]
    ext_p: pd.DataFrame = report["ext_pitched_df"]
    if raw_df.empty:
        return np.zeros(sr, dtype=np.float32), sr, 0.0, 0.0

    clip_start = float(raw_df["onset_sec"].min())
    clip_end = min(float(raw_df["offset_sec"].max()), clip_start + float(segment_seconds))

    raw_tuples = [
        (float(r["onset_sec"]), float(r["offset_sec"]), int(r["pitch"]))
        for _, r in raw_df.iterrows()
    ]
    ext_tuples = [
        (float(r["abs_onset_sec"]), float(r["abs_offset_sec"]), int(r["pitch"]))
        for _, r in ext_p.iterrows()
        if pd.notna(r["abs_onset_sec"]) and pd.notna(r["abs_offset_sec"])
    ]

    wav_raw = _synth_notes_piano(raw_tuples, clip_start, clip_end, sr, sf2)
    wav_ext = _synth_notes_piano(ext_tuples, clip_start, clip_end, sr, sf2)
    gap = np.zeros(int(float(gap_seconds) * sr), dtype=np.float32)
    combined = np.concatenate([wav_raw, gap, wav_ext])
    return combined, sr, round(clip_start, 2), round(clip_end, 2)


def summarize_step2_reports(
    payload: dict[str, Any],
    reports: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Build a compact 12-row summary DataFrame of Step 2 round-trip extraction checks."""
    rows: list[dict[str, Any]] = []
    for song in payload["songs"]:
        sid = str(song["song_id"])
        rep = reports[sid]
        rows.append(
            {
                "category": song["category"],
                "song_id": sid[:10] + "…",
                "raw_notes": rep["raw_notes"],
                "ext_notes": rep["extracted_notes"],
                "ext_rests": rep["extracted_rests"],
                "poly_%": rep["raw_polyphony_pct"],
                "matched": rep["matched"],
                "missing": rep["missing"],
                "extra": rep["extra"],
                "match_%": rep["match_rate_pct"],
                "1st_shift_q": rep["first_note_shift_q"],
                "max_shift_q": rep["max_onset_shift_q"],
                "min_R": rep["min_ext_R"],
                "max_R": rep["max_ext_R"],
            }
        )
    return pd.DataFrame(rows)


# ======================================================================
# Step 3: Time-signature scaling, 8-bar windowing, and filter audit
# ======================================================================


def replay_song_segmentation(
    song_ext_df: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Replay M3 (`src/data/segment.py`) on one song and capture per-window filter decisions.

    Imports `expected_bar_quarters`, `scale_song_bars`, and `_window_signature` directly
    from `src.data.segment` so every rule (D3–D6) matches production identically.
    """
    from src.data.segment import (
        _window_signature,
        expected_bar_quarters,
        scale_song_bars,
    )

    seg_cfg = config["segmentation"]
    target_bar_q = float(seg_cfg.get("target_bar_quarters", 4.0))
    drop_pickup = bool(seg_cfg.get("drop_incomplete_pickup", True))
    window_bars = int(seg_cfg.get("window_bars", 8))
    stride_bars = int(seg_cfg.get("stride_bars", 4))
    max_rest_ratio = float(seg_cfg.get("max_rest_ratio", 0.80))
    dedup_within_song = bool(seg_cfg.get("deduplicate_within_song", True))

    # Build per-bar audit table (exposes meter scaling factors and barline overflows)
    bar_rows: list[dict[str, Any]] = []
    if not song_ext_df.empty:
        sorted_df = song_ext_df.sort_values(["bar_idx", "onset_q"])
        for bidx, bdf in sorted_df.groupby("bar_idx", sort=True):
            ts_num = int(bdf["ts_num"].iloc[0])
            ts_den = int(bdf["ts_den"].iloc[0])
            nom_q = expected_bar_quarters(ts_num, ts_den)
            scale = target_bar_q / nom_q if nom_q > 0 else 1.0
            max_end = float((bdf["onset_q"] + bdf["R"]).max())
            max_r = float(bdf["R"].max())
            bar_rows.append(
                {
                    "bar_idx": int(bidx),
                    "bar_num": int(bidx) + 1,
                    "ts": f"{ts_num}/{ts_den}",
                    "ts_num": ts_num,
                    "ts_den": ts_den,
                    "nom_q": round(nom_q, 4),
                    "scale_factor": round(scale, 4),
                    "max_end_q": round(max_end, 4),
                    "overflows_bar": bool(max_end > nom_q + 1e-2),
                    "n_elements": len(bdf),
                    "n_notes": int((bdf["pitch"].astype(int) >= 0).sum()),
                    "max_R": round(max_r, 4),
                    "max_scaled_R": round(max_r * scale, 4),
                }
            )
    bar_audit_df = pd.DataFrame(bar_rows)

    scaled_bars, pickup_dropped = scale_song_bars(
        song_ext_df,
        target_bar_quarters=target_bar_q,
        drop_incomplete_pickup=drop_pickup,
    )
    dropped_pickup_bar_idx = int(bar_rows[0]["bar_idx"]) if (pickup_dropped and bar_rows) else None

    n_bars = len(scaled_bars)
    seen_sigs: dict[tuple[tuple[float, float, int], ...], int] = {}
    win_records: list[dict[str, Any]] = []
    win_elements_by_pos: dict[int, list[dict[str, Any]]] = {}

    if n_bars >= window_bars:
        last_start = 0
        for pos_idx, start_pos in enumerate(range(0, n_bars - window_bars + 1, stride_bars)):
            last_start = start_pos
            slice_bars = scaled_bars[start_pos : start_pos + window_bars]
            start_bar_orig = int(slice_bars[0][0])
            end_bar_orig = int(slice_bars[-1][0])

            elems: list[dict[str, Any]] = []
            for local_b, (_, bar_elems) in enumerate(slice_bars):
                offset_q = local_b * target_bar_q
                for el in bar_elems:
                    elems.append(
                        {
                            "onset": round(offset_q + float(el["bar_onset"]), 6),
                            "duration": round(float(el["duration"]), 6),
                            "pitch": int(el["pitch"]),
                        }
                    )
            win_elements_by_pos[pos_idx] = elems

            n_elems = len(elems)
            n_notes = sum(1 for e in elems if int(e["pitch"]) >= 0)
            n_rests = n_elems - n_notes
            rest_ratio = (n_rests / float(n_elems)) if n_elems else 1.0
            max_dur = max((float(e["duration"]) for e in elems), default=0.0)
            min_dur = min((float(e["duration"]) for e in elems if float(e["duration"]) > 0), default=0.0)

            dup_of_pos: int | None = None
            if not elems or rest_ratio > max_rest_ratio:
                status = "dropped_rest"
            elif dedup_within_song:
                sig = _window_signature(elems)
                if sig in seen_sigs:
                    status = "dropped_duplicate"
                    dup_of_pos = seen_sigs[sig]
                else:
                    seen_sigs[sig] = pos_idx
                    status = "kept"
            else:
                status = "kept"

            win_records.append(
                {
                    "pos_idx": pos_idx,
                    "start_pos": start_pos,
                    "end_pos": start_pos + window_bars,
                    "start_bar_orig": start_bar_orig,
                    "end_bar_orig": end_bar_orig,
                    "n_elements": n_elems,
                    "n_notes": n_notes,
                    "rest_ratio": round(rest_ratio, 4),
                    "min_dur": round(min_dur, 4),
                    "max_dur": round(max_dur, 4),
                    "status": status,
                    "dup_of_pos": dup_of_pos,
                }
            )
        tail_unused = n_bars - (last_start + window_bars)
    else:
        tail_unused = n_bars

    filter_log_df = pd.DataFrame(win_records)
    return {
        "song_id": str(song_ext_df["song_id"].iloc[0]) if not song_ext_df.empty else "",
        "target_bar_q": target_bar_q,
        "window_bars": window_bars,
        "stride_bars": stride_bars,
        "max_rest_ratio": max_rest_ratio,
        "pickup_dropped": bool(pickup_dropped),
        "dropped_pickup_bar_idx": dropped_pickup_bar_idx,
        "n_scaled_bars": n_bars,
        "tail_unused_bars": int(tail_unused),
        "scaled_bars": scaled_bars,
        "bar_audit_df": bar_audit_df,
        "filter_log_df": filter_log_df,
        "win_elements_by_pos": win_elements_by_pos,
    }


def plot_meter_scaling_before_after(
    song_ext_df: pd.DataFrame,
    start_pos: int = 0,
    num_bars: int = 4,
    target_bar_q: float = 4.0,
    title: str | None = None,
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (12.5, 5.2),
) -> Any:
    """Stacked before/after piano roll showing how `num_bars` rescale to `target_bar_q`."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle

    from src.data.segment import expected_bar_quarters

    grouped = list(song_ext_df.sort_values(["bar_idx", "onset_q"]).groupby("bar_idx", sort=True))
    chosen = grouped[start_pos : start_pos + num_bars]
    if not chosen:
        raise ValueError("No bars available in the requested range.")

    fig, (ax_raw, ax_sc) = plt.subplots(2, 1, figsize=figsize, sharex=True)
    raw_segs, sc_segs = [], []
    raw_bounds, sc_bounds = [0.0], [0.0]
    raw_labels, sc_labels = [], []
    pitches: list[int] = []

    raw_acc, sc_acc = 0.0, 0.0
    for bidx, bdf in chosen:
        ts_num = int(bdf["ts_num"].iloc[0])
        ts_den = int(bdf["ts_den"].iloc[0])
        nom_q = expected_bar_quarters(ts_num, ts_den)
        scale = target_bar_q / nom_q if nom_q > 0 else 1.0
        raw_labels.append((raw_acc + nom_q * 0.5, f"Bar {int(bidx)+1}\n({ts_num}/{ts_den}={nom_q:g}q)"))
        sc_labels.append((sc_acc + target_bar_q * 0.5, f"Bar {int(bidx)+1}\n(×{scale:.2f}→{target_bar_q:g}q)"))

        for _, row in bdf.iterrows():
            on_r = raw_acc + float(row["onset_q"])
            dur_r = float(row["R"])
            on_s = sc_acc + float(row["onset_q"]) * scale
            dur_s = float(row["R"]) * scale
            p = int(row["pitch"])
            if p < 0:
                ax_raw.add_patch(Rectangle((on_r, 0), dur_r, 128, color="#94a3b8", alpha=0.14, lw=0))
                ax_sc.add_patch(Rectangle((on_s, 0), dur_s, 128, color="#94a3b8", alpha=0.14, lw=0))
            else:
                raw_segs.append([(on_r, p), (on_r + dur_r, p)])
                sc_segs.append([(on_s, p), (on_s + dur_s, p)])
                pitches.append(p)
        raw_acc += nom_q
        sc_acc += target_bar_q
        raw_bounds.append(raw_acc)
        sc_bounds.append(sc_acc)

    max_x = max(raw_acc, sc_acc) * 1.02
    if raw_segs:
        ax_raw.add_collection(LineCollection(raw_segs, colors=["#2563eb"], linewidths=4.5, alpha=0.9, zorder=3))
    if sc_segs:
        ax_sc.add_collection(LineCollection(sc_segs, colors=["#059669"], linewidths=4.5, alpha=0.9, zorder=3))

    p_lo = max(0, min(pitches) - 3) if pitches else 48
    p_hi = min(127, max(pitches) + 3) if pitches else 72
    for ax, bounds, labels, heading in (
        (ax_raw, raw_bounds, raw_labels, f"BEFORE scaling (total {raw_acc:g} quarter notes)"),
        (ax_sc, sc_bounds, sc_labels, f"AFTER scaling to 4/4 (total {sc_acc:g} quarter notes)"),
    ):
        for bx in bounds:
            ax.axvline(bx, color="#475569", linestyle="--", lw=1.0, alpha=0.75, zorder=2)
        for lx, ltxt in labels:
            ax.text(lx, p_hi - 0.3, ltxt, ha="center", va="top", fontsize=8.2, color="#334155")
        ax.set_ylim(p_lo, p_hi + 1.8)
        ax.set_xlim(0.0, max_x)
        ax.set_ylabel("MIDI pitch")
        ax.set_title(heading, fontsize=10.5, loc="left")
        ax.grid(True, axis="y", linestyle=":", alpha=0.35)

    ax_sc.set_xlabel("Position (quarter notes; shared axis shows stretch)")
    fig.suptitle(title or "Time-Signature Scaling: Before vs. After", fontsize=12.5, y=1.01)
    fig.tight_layout()
    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=130, bbox_inches="tight")
    return fig


def plot_window_map(
    replay_result: dict[str, Any],
    title: str | None = None,
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (13.0, 5.2),
) -> Any:
    """Visualize every candidate 8-bar sliding window (stride 4) across a song's timeline."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    flog: pd.DataFrame = replay_result["filter_log_df"]
    n_bars = int(replay_result["n_scaled_bars"])
    tail_unused = int(replay_result["tail_unused_bars"])
    colors = {
        "kept": "#10b981",
        "dropped_rest": "#f59e0b",
        "dropped_duplicate": "#a855f7",
    }
    labels_map = {
        "kept": "Kept",
        "dropped_rest": "Dropped (rest > 80%)",
        "dropped_duplicate": "Dropped (duplicate)",
    }

    fig, ax = plt.subplots(figsize=figsize)
    if tail_unused > 0:
        ax.axvspan(n_bars - tail_unused, n_bars, color="#94a3b8", alpha=0.18, zorder=0)

    n_wins = len(flog)
    # Alternate y-lane (2 lanes) so overlapping stride-4 windows are crystal clear!
    for _, row in flog.iterrows():
        s, e = int(row["start_pos"]), int(row["end_pos"])
        lane = int(row["pos_idx"]) % 2
        y = int(row["pos_idx"]) if n_wins <= 24 else (lane * 1.15 + 0.5)
        st = str(row["status"])
        h = 0.72 if n_wins <= 24 else 0.78
        ax.barh(y, e - s, left=s, height=h, color=colors[st], edgecolor="#0f172a", linewidth=0.6, alpha=0.86, zorder=3)
        if n_wins <= 30:
            tag = f"#{int(row['pos_idx'])}"
            if st == "dropped_duplicate" and pd.notna(row["dup_of_pos"]):
                tag += f" (dup #{int(row['dup_of_pos'])})"
            elif st == "dropped_rest":
                tag += f" ({int(round(100*row['rest_ratio']))}%R)"
            ax.text(s + (e - s) / 2.0, y, tag, ha="center", va="center", fontsize=7.5, color="#0f172a", fontweight="bold")

    ax.set_xlim(0, max(n_bars, 1))
    ax.set_xlabel("Scaled bar position (after optional pickup drop; empty bars skipped)")
    if n_wins <= 24:
        ax.set_ylabel("Window index")
        ax.set_ylim(-0.8, max(n_wins - 0.2, 1.0))
    else:
        ax.set_yticks([0.5, 1.65])
        ax.set_yticklabels(["Even windows", "Odd windows"])
        ax.set_ylim(-0.2, 2.4)
    ax.grid(True, axis="x", linestyle="--", alpha=0.3, zorder=0)

    counts = flog["status"].value_counts().to_dict() if not flog.empty else {}
    legend_handles = [
        Patch(facecolor=colors[k], edgecolor="#0f172a", label=f"{labels_map[k]} ({counts.get(k, 0)})")
        for k in ("kept", "dropped_rest", "dropped_duplicate")
    ]
    if tail_unused > 0:
        legend_handles.append(
            Patch(facecolor="#94a3b8", alpha=0.35, label=f"Unused tail ({tail_unused} bars)")
        )
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5, frameon=True)
    ax.set_title(
        title
        or (
            f"Window Map — {n_bars} scaled bars, {n_wins} candidates "
            f"(pickup_dropped={replay_result['pickup_dropped']})"
        )
    )
    fig.tight_layout()
    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=130, bbox_inches="tight")
    return fig


def plot_window_overlap(
    elems_a: list[dict[str, Any]],
    elems_b: list[dict[str, Any]],
    label_a: str = "Window k",
    label_b: str = "Window k+1",
    window_bars: int = 8,
    stride_bars: int = 4,
    target_bar_q: float = 4.0,
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (12.5, 4.8),
) -> Any:
    """Plot two neighbouring 8-bar windows on a shared bar timeline, shading the 4-bar overlap."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    win_q = window_bars * target_bar_q
    stride_q = stride_bars * target_bar_q
    total_q = win_q + stride_q

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=figsize, sharex=True)
    pitches: list[int] = []
    segs_a, segs_b = [], []
    for el in elems_a:
        p = int(el["pitch"])
        if p >= 0:
            segs_a.append([(float(el["onset"]), p), (float(el["onset"]) + float(el["duration"]), p)])
            pitches.append(p)
    for el in elems_b:
        p = int(el["pitch"])
        if p >= 0:
            on = stride_q + float(el["onset"])
            segs_b.append([(on, p), (on + float(el["duration"]), p)])
            pitches.append(p)

    p_lo = max(0, min(pitches) - 3) if pitches else 48
    p_hi = min(127, max(pitches) + 3) if pitches else 72

    for ax, segs, col, lbl, span in (
        (ax_a, segs_a, "#2563eb", label_a, (0.0, win_q)),
        (ax_b, segs_b, "#059669", label_b, (stride_q, total_q)),
    ):
        ax.axvspan(stride_q, win_q, color="#0ea5e9", alpha=0.16, zorder=0, label="Shared 4-bar overlap")
        ax.axvspan(span[0], span[1], facecolor="none", edgecolor=col, lw=1.2, linestyle="--", alpha=0.5, zorder=1)
        if segs:
            ax.add_collection(LineCollection(segs, colors=[col], linewidths=4.0, alpha=0.92, zorder=3))
        for b in range(window_bars + stride_bars + 1):
            ax.axvline(b * target_bar_q, color="#64748b", linestyle=":", lw=0.8, alpha=0.5)
        ax.set_ylim(p_lo, p_hi)
        ax.set_ylabel("MIDI pitch")
        ax.set_title(lbl, fontsize=10.5, loc="left")

    ax_b.set_xlim(0, total_q)
    ax_b.set_xticks([b * target_bar_q for b in range(window_bars + stride_bars + 1)])
    ax_b.set_xticklabels([f"Bar {b}" for b in range(window_bars + stride_bars + 1)])
    ax_b.set_xlabel("Shared timeline (shaded blue = identical 4-bar overlap that causes item-level split leakage)")
    fig.suptitle("Neighbouring Window Overlap View (8-bar window, 4-bar stride)", fontsize=12.5, y=1.01)
    fig.tight_layout()
    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=130, bbox_inches="tight")
    return fig


def render_window_audio(
    elements: list[dict[str, Any]],
    bpm: float = 120.0,
    sr: int = 16000,
    sf2_path: str | Path | None = None,
) -> tuple[np.ndarray, int]:
    """Synthesize a single scaled 8-bar window to mono float32 audio on a neutral piano."""
    sf2 = find_soundfont_path(sf2_path)
    if sf2 is None:
        raise FileNotFoundError(
            "No SoundFont (.sf2) found. On Colab run: "
            "`apt-get install -y fluidsynth fluid-soundfont-gm && pip install -q pyfluidsynth`."
        )
    sec_per_q = 60.0 / float(max(bpm, 1.0))
    notes = [
        (float(e["onset"]) * sec_per_q, (float(e["onset"]) + float(e["duration"])) * sec_per_q, int(e["pitch"]))
        for e in elements
        if int(e["pitch"]) >= 0 and float(e["duration"]) > 0
    ]
    if not notes:
        return np.zeros(sr, dtype=np.float32), sr
    end_sec = max(n[1] for n in notes)
    return _synth_notes_piano(notes, 0.0, end_sec, sr, sf2), sr


# ======================================================================
# Step 4: Aligned feature views across every method
# ======================================================================


def build_window_feature_views(
    elements: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Compute every representation used by CNN and symbolic baselines for one window.

    Reuses `render_from_config` / `quantize_time_col` (`src/data/render.py`) and
    `elements_to_tokens` / `extract_ngrams` (`src/baselines.py`) directly so every
    view matches production code verbatim.
    """
    from src.baselines import elements_to_tokens, extract_ngrams
    from src.data.render import quantize_time_col, render_from_config

    rcfg = config["rendering"]
    width = int(rcfg.get("width", 320))
    time_scale = float(rcfg.get("time_scale", 10.0))
    window_q = width / time_scale  # 32.0 quarters
    ngram_n = int(config.get("baselines", {}).get("ngram_n", 3))

    raw_rows = [
        {
            "idx": i,
            "onset": round(float(el["onset"]), 4),
            "duration": round(float(el["duration"]), 4),
            "end": round(float(el["onset"]) + float(el["duration"]), 4),
            "pitch": int(el["pitch"]),
            "pitch_name": "REST" if int(el["pitch"]) < 0 else _midi_note_to_name(int(el["pitch"])),
        }
        for i, el in enumerate(elements)
    ]
    raw_df = pd.DataFrame(raw_rows)

    image = render_from_config(elements, config)
    lit_pixels = int((image > 0).sum())

    # Current M10 baseline tokens: (pitch, round(duration, 2))
    tokens_001 = elements_to_tokens(elements)

    # C1 parity tokens quantized onto the exact 0.1-beat M5 piano-roll grid
    tokens_01: list[tuple[int, float]] = []
    grid_widths: list[int] = []
    for el in elements:
        c0 = quantize_time_col(float(el["onset"]), time_scale=time_scale, width=width)
        c1 = quantize_time_col(float(el["onset"]) + float(el["duration"]), time_scale=time_scale, width=width)
        dur_01 = round(max(0, c1 - c0) / time_scale, 1)
        tokens_01.append((int(el["pitch"]), dur_01))
        grid_widths.append(max(0, c1 - c0))

    c1_changed_idx = [
        i for i in range(len(tokens_001)) if tokens_001[i] != tokens_01[i]
    ]

    # Pitch-only ablation tokens & transposition-invariant interval sequence
    tokens_pitch_only = [int(el["pitch"]) for el in elements]
    pitched_only = [p for p in tokens_pitch_only if p >= 0]
    intervals = [pitched_only[i + 1] - pitched_only[i] for i in range(len(pitched_only) - 1)]

    ngrams_001 = extract_ngrams(tokens_001, n=ngram_n)
    ngrams_01 = extract_ngrams(tokens_01, n=ngram_n)

    overflow_32q = sum(
        1 for el in elements if float(el["onset"]) + float(el["duration"]) > window_q + 1e-4
    )

    return {
        "raw_df": raw_df,
        "image": image,
        "lit_pixels": lit_pixels,
        "window_q": window_q,
        "width": width,
        "time_scale": time_scale,
        "ngram_n": ngram_n,
        "tokens_001": tokens_001,
        "tokens_01": tokens_01,
        "grid_widths_px": grid_widths,
        "c1_changed_idx": c1_changed_idx,
        "c1_changed_count": len(c1_changed_idx),
        "c1_changed_pct": round(100.0 * len(c1_changed_idx) / max(len(tokens_001), 1), 1),
        "tokens_pitch_only": tokens_pitch_only,
        "intervals": intervals,
        "ngrams_001": ngrams_001,
        "ngrams_01": ngrams_01,
        "unique_ngrams_001": len(ngrams_001),
        "unique_ngrams_01": len(ngrams_01),
        "overflow_32q": overflow_32q,
    }


def _wrap_tokens(tokens: list[str], per_line: int = 8, max_items: int = 24) -> str:
    """Format a compact multi-line token preview string for matplotlib text panels."""
    shown = tokens[:max_items]
    lines = [
        "  ".join(shown[i : i + per_line])
        for i in range(0, len(shown), per_line)
    ]
    if len(tokens) > max_items:
        lines.append(f"… (+{len(tokens) - max_items} more)")
    return "\n".join(lines) if lines else "(empty)"


def plot_window_feature_views(
    views: dict[str, Any],
    title: str | None = None,
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (13.8, 13.8),
) -> Any:
    """Plot all 7 aligned representations of a single 8-bar window in one figure."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle

    raw_df: pd.DataFrame = views["raw_df"]
    img: np.ndarray = views["image"]
    win_q = float(views["window_q"])
    changed_set = set(views["c1_changed_idx"])

    pitched = raw_df[raw_df["pitch"] >= 0]
    p_lo = max(0, int(pitched["pitch"].min()) - 4) if not pitched.empty else 48
    p_hi = min(127, int(pitched["pitch"].max()) + 4) if not pitched.empty else 72

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(
        5, 1,
        height_ratios=[1.35, 1.35, 1.0, 1.85, 2.05],
        hspace=0.42,
        left=0.06, right=0.98, top=0.94, bottom=0.03,
    )

    # Row 1: Original reference notes (with rests shaded)
    ax0 = fig.add_subplot(gs[0])
    segs = []
    for _, r in raw_df.iterrows():
        if int(r["pitch"]) < 0:
            ax0.add_patch(Rectangle((float(r["onset"]), 0), float(r["duration"]), 128, color="#94a3b8", alpha=0.16, lw=0))
        else:
            segs.append([(float(r["onset"]), int(r["pitch"])), (float(r["end"]), int(r["pitch"]))])
    if segs:
        ax0.add_collection(LineCollection(segs, colors=["#2563eb"], linewidths=4.2, alpha=0.92, zorder=3))
    for b in range(9):
        ax0.axvline(b * 4.0, color="#64748b", linestyle=":", lw=0.8, alpha=0.6)
    ax0.set_xlim(0, win_q)
    ax0.set_ylim(p_lo, p_hi)
    ax0.set_ylabel("MIDI pitch")
    ax0.tick_params(axis="x", labelbottom=False)
    ax0.set_title(
        f"1. Original Reference Notes ({len(raw_df)} elements, {len(pitched)} notes, {len(raw_df)-len(pitched)} rests; overflow>32q={views['overflow_32q']})",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=6,
    )

    # Row 2: Exact 128x320 CNN piano-roll image (zoomed pitch band shown + full note count)
    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    # Invert rows so pitch 0 is at the bottom (row = 127 - pitch)
    img_pitch_up = img[::-1, :]
    ax1.imshow(
        img_pitch_up,
        origin="lower",
        aspect="auto",
        cmap="gray_r",
        interpolation="nearest",
        extent=[0.0, win_q, 0, 128],
    )
    ax1.set_ylim(p_lo, p_hi)
    for b in range(9):
        ax1.axvline(b * 4.0, color="#ef4444", linestyle=":", lw=0.7, alpha=0.45)
    ax1.set_ylabel("MIDI pitch")
    ax1.tick_params(axis="x", labelbottom=False)
    ax1.set_title(
        f"2. MPD-S CNN Input Image — 128×320 binary (0.1-beat cols, {views['lit_pixels']} lit pixels; zoomed y={p_lo}..{p_hi})",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=6,
    )

    # Row 3: C1 Timing Difference (0.01q stored vs 0.1q image grid) along beat axis
    ax2 = fig.add_subplot(gs[2], sharex=ax0)
    xs = [float(r["onset"]) for _, r in raw_df.iterrows()]
    diffs = [
        float(views["tokens_01"][i][1]) - float(views["tokens_001"][i][1])
        for i in range(len(raw_df))
    ]
    bar_cols = ["#f59e0b" if i in changed_set else "#10b981" for i in range(len(raw_df))]
    ax2.axhline(0.0, color="#475569", lw=0.9)
    ax2.vlines(xs, [0.0] * len(xs), diffs, colors=bar_cols, linewidth=2.4, alpha=0.9)
    ax2.scatter(xs, diffs, c=bar_cols, s=22, zorder=4)
    ax2.set_ylabel("Δ dur (q)")
    ax2.set_xlabel("Position in window (quarter notes; 8 bars = 32q, 1 pixel = 0.1q)", labelpad=5)
    ax2.set_title(
        f"3. C1 Duration Shift: (0.1q grid − 0.01q baseline) — {views['c1_changed_count']}/{len(raw_df)} tokens change ({views['c1_changed_pct']:.1f}%)",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=6,
    )
    ax2.set_xticks([b * 4.0 for b in range(9)])
    ax2.set_xticklabels([f"Bar {b} ({b*4}q)" for b in range(9)], fontsize=8.5)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.35)

    # Row 4: Symbolic Tokens (0.01q vs 0.1q vs pitch-only vs intervals)
    ax3 = fig.add_subplot(gs[3])
    ax3.set_axis_off()
    tok001_str = [f"({'R' if p < 0 else p},{d:.2f})" for p, d in views["tokens_001"]]
    tok01_str = [
        f"*({'R' if p < 0 else p},{d:.1f})*" if i in changed_set else f"({'R' if p < 0 else p},{d:.1f})"
        for i, (p, d) in enumerate(views["tokens_01"])
    ]
    pitch_str = ["R" if p < 0 else str(p) for p in views["tokens_pitch_only"]]
    int_str = [f"{d:+d}" for d in views["intervals"]]

    block_txt = (
        f"4a. Current M10 Tokens (0.01q precision) [{len(tok001_str)}]:\n"
        f"    {_wrap_tokens(tok001_str, per_line=9, max_items=18)}\n\n"
        f"4b. C1 Grid Tokens (0.1q precision; *...* = changed) [{len(tok01_str)}]:\n"
        f"    {_wrap_tokens(tok01_str, per_line=9, max_items=18)}\n\n"
        f"4c. Pitch-Only Tokens:  {' '.join(pitch_str[:24])}{' …' if len(pitch_str) > 24 else ''}\n"
        f"4d. Interval Sequence:  {' '.join(int_str[:24])}{' …' if len(int_str) > 24 else ''}"
    )
    ax3.text(
        0.0, 0.94, block_txt,
        va="top", ha="left", family="monospace", fontsize=8.7, linespacing=1.42,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1"),
        transform=ax3.transAxes,
    )

    # Row 5: Top 3-grams with counts (0.01q vs 0.1q side-by-side columns!)
    ax4 = fig.add_subplot(gs[4])
    ax4.set_axis_off()
    top_001 = views["ngrams_001"].most_common(6)
    top_01 = views["ngrams_01"].most_common(6)

    def _fmt_gram(g: tuple[tuple[int, float], ...], cnt: int, dp: int) -> str:
        inner = ",".join(f"({'R' if p < 0 else p},{d:.{dp}f})" for p, d in g)
        return f"[{cnt}×] ({inner})"

    left_col = "Current (0.01q precision):\n" + ("\n".join(_fmt_gram(g, c, 2) for g, c in top_001) or "(none)")
    right_col = "C1 Grid (0.1q piano-roll grid):\n" + ("\n".join(_fmt_gram(g, c, 1) for g, c in top_01) or "(none)")

    ax4.text(
        0.0, 0.96,
        f"5. Top 3-Grams (unique 0.01q = {views['unique_ngrams_001']} | unique 0.1q = {views['unique_ngrams_01']}) — changing 1 token alters up to 3 overlapping 3-grams",
        va="top", ha="left", fontsize=10.0, fontweight="bold", transform=ax4.transAxes,
    )
    ax4.text(
        0.0, 0.81, left_col,
        va="top", ha="left", family="monospace", fontsize=8.4, linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f1f5f9", edgecolor="#cbd5e1"),
        transform=ax4.transAxes,
    )
    ax4.text(
        0.51, 0.81, right_col,
        va="top", ha="left", family="monospace", fontsize=8.4, linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#fef3c7", edgecolor="#f59e0b"),
        transform=ax4.transAxes,
    )

    fig.suptitle(title or "Phase 0 Step 4 — Aligned Feature Views", fontsize=13.0, fontweight="bold", y=0.982)
    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=130, bbox_inches="tight")
    return fig


def summarize_step4_features(
    payload: dict[str, Any],
    win_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Summarize Step 4 representation differences across all 36 sampled windows."""
    win_lookup = {int(r["window_id"]): list(r["elements"]) for _, r in win_df.iterrows()}
    rows: list[dict[str, Any]] = []
    for song in payload["songs"]:
        sid = str(song["song_id"])
        for wid in song["window_ids"]:
            if int(wid) not in win_lookup:
                continue
            elems = win_lookup[int(wid)]
            v = build_window_feature_views(elems, config)
            n_el = len(elems)
            n_notes = sum(1 for e in elems if int(e["pitch"]) >= 0)
            rows.append(
                {
                    "category": song["category"],
                    "song_id": sid[:10] + "…",
                    "window_id": int(wid),
                    "elements": n_el,
                    "notes": n_notes,
                    "rest_%": round(100.0 * (n_el - n_notes) / max(n_el, 1), 1),
                    "lit_px": v["lit_pixels"],
                    "c1_chg": v["c1_changed_count"],
                    "c1_chg_%": v["c1_changed_pct"],
                    "overflow_32q": v["overflow_32q"],
                    "u3g_001": v["unique_ngrams_001"],
                    "u3g_01": v["unique_ngrams_01"],
                }
            )
    return pd.DataFrame(rows)


# ======================================================================
# Step 5: Original vs. synthetic plagiarized copies & severity strip
# ======================================================================


def _levenshtein_distance(seq_a: list[Any], seq_b: list[Any]) -> int:
    """Exact token-level Levenshtein edit distance."""
    la, lb = len(seq_a), len(seq_b)
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev = dp[0]
        dp[0] = i
        a_i = seq_a[i - 1]
        for j in range(1, lb + 1):
            cur = dp[j]
            cost = 0 if a_i == seq_b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[lb]


def _diff_pitched_elements(
    orig_elems: list[dict[str, Any]],
    plag_elems: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition pitched elements into `(unchanged, removed_only_in_orig, added_only_in_plag)`.

    Uses exact `(round(onset, 3), round(duration, 3), pitch)` multiset matching so
    shifted, swapped, reversed, or transposed notes highlight cleanly in red/blue.
    """
    from collections import Counter

    def _key(el: dict[str, Any]) -> tuple[float, float, int]:
        return (round(float(el["onset"]), 3), round(float(el["duration"]), 3), int(el["pitch"]))

    orig_p = [e for e in orig_elems if int(e["pitch"]) >= 0]
    plag_p = [e for e in plag_elems if int(e["pitch"]) >= 0]
    c_orig = Counter(_key(e) for e in orig_p)
    c_plag = Counter(_key(e) for e in plag_p)
    common = c_orig & c_plag

    rem_common = Counter(common)
    unchanged, removed = [], []
    for e in orig_p:
        k = _key(e)
        if rem_common[k] > 0:
            unchanged.append(e)
            rem_common[k] -= 1
        else:
            removed.append(e)

    add_common = Counter(common)
    added = []
    for e in plag_p:
        k = _key(e)
        if add_common[k] > 0:
            add_common[k] -= 1
        else:
            added.append(e)

    return unchanged, removed, added


def generate_step5_suite(
    elements: list[dict[str, Any]],
    seed: int = 42,
    k_bands: list[tuple[str, int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Generate 4 generators × 4 severity levels (16 pairs) + 1 E7 transpose pair.

    Reuses `apply_plagiarism_method` from `src/data/plagiarize.py` verbatim.
    """
    from src.baselines import elements_to_tokens
    from src.data.plagiarize import apply_plagiarism_method

    bands = k_bands or [
        ("k1", 1, 1),
        ("k2_4", 2, 4),
        ("k5_8", 5, 8),
        ("k9_12", 9, 12),
    ]
    methods = ("remove", "reverse", "switch", "transfer")
    orig_toks = elements_to_tokens(elements)
    orig_pitches = [int(e["pitch"]) for e in elements]

    results: list[dict[str, Any]] = []
    for m_idx, method in enumerate(methods):
        for b_idx, (band_label, k_lo, k_hi) in enumerate(bands):
            rng = random.Random(int(seed) + m_idx * 101 + b_idx * 17)
            k_val = rng.randint(k_lo, k_hi)
            plag_elems, used_method = apply_plagiarism_method(
                elements, method=method, rng=rng, k=k_val, max_window_quarters=32.0
            )
            unch, rem, add = _diff_pitched_elements(elements, plag_elems)
            plag_toks = elements_to_tokens(plag_elems)
            plag_pitches = [int(e["pitch"]) for e in plag_elems]
            ed_001 = _levenshtein_distance(orig_toks, plag_toks)
            ed_p = _levenshtein_distance(orig_pitches, plag_pitches)
            max_len = max(len(orig_toks), len(plag_toks), 1)
            results.append(
                {
                    "method": method,
                    "used_method": used_method,
                    "band": band_label,
                    "k": int(k_val),
                    "orig_elements": elements,
                    "plag_elements": plag_elems,
                    "n_orig_notes": len(unch) + len(rem),
                    "n_unchanged": len(unch),
                    "n_removed_orig": len(rem),
                    "n_added_plag": len(add),
                    "edit_dist_001": int(ed_001),
                    "edit_sim_001": round(1.0 - float(ed_001) / float(max_len), 4),
                    "edit_dist_pitch": int(ed_p),
                }
            )

    # E7 zero-shot transpose pair
    rng_tr = random.Random(int(seed) + 999)
    plag_tr, used_tr = apply_plagiarism_method(
        elements, method="transpose", rng=rng_tr, k=1, max_window_quarters=32.0
    )
    unch, rem, add = _diff_pitched_elements(elements, plag_tr)
    plag_toks = elements_to_tokens(plag_tr)
    plag_pitches = [int(e["pitch"]) for e in plag_tr]
    ed_001 = _levenshtein_distance(orig_toks, plag_toks)
    ed_p = _levenshtein_distance(orig_pitches, plag_pitches)
    max_len = max(len(orig_toks), len(plag_toks), 1)
    # Infer semitone delta from first pitched note
    first_orig_p = next((int(e["pitch"]) for e in elements if int(e["pitch"]) >= 0), None)
    first_plag_p = next((int(e["pitch"]) for e in plag_tr if int(e["pitch"]) >= 0), None)
    shift_st = (first_plag_p - first_orig_p) if (first_orig_p is not None and first_plag_p is not None) else 0
    results.append(
        {
            "method": "transpose",
            "used_method": used_tr,
            "band": f"E7 ({shift_st:+d} st)",
            "k": abs(shift_st),
            "orig_elements": elements,
            "plag_elements": plag_tr,
            "n_orig_notes": len(unch) + len(rem),
            "n_unchanged": len(unch),
            "n_removed_orig": len(rem),
            "n_added_plag": len(add),
            "edit_dist_001": int(ed_001),
            "edit_sim_001": round(1.0 - float(ed_001) / float(max_len), 4),
            "edit_dist_pitch": int(ed_p),
        }
    )
    return results


def plot_diff_piano_roll(
    orig_elems: list[dict[str, Any]],
    plag_elems: list[dict[str, Any]],
    title: str | None = None,
    save_path: str | Path | None = None,
    ax: Any | None = None,
    compact: bool = False,
    figsize: tuple[float, float] = (12.5, 3.8),
) -> Any:
    """Overlay original vs. copy: unchanged = grey, removed (orig) = red, added/moved (copy) = blue."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    unch, rem, add = _diff_pitched_elements(orig_elems, plag_elems)
    created_fig = None
    if ax is None:
        created_fig, ax = plt.subplots(figsize=figsize)

    def _segs(elist: list[dict[str, Any]]) -> list[list[tuple[float, int]]]:
        return [
            [(float(e["onset"]), int(e["pitch"])), (float(e["onset"]) + float(e["duration"]), int(e["pitch"]))]
            for e in elist
        ]

    all_p = [int(e["pitch"]) for e in (unch + rem + add)]
    p_lo = max(0, min(all_p) - 3) if all_p else 48
    p_hi = min(127, max(all_p) + 3) if all_p else 72

    if unch:
        ax.add_collection(LineCollection(_segs(unch), colors=["#94a3b8"], linewidths=3.6 if not compact else 2.6, alpha=0.72, zorder=2))
    if rem:
        ax.add_collection(LineCollection(_segs(rem), colors=["#dc2626"], linewidths=4.2 if not compact else 3.0, alpha=0.90, zorder=3))
    if add:
        ax.add_collection(LineCollection(_segs(add), colors=["#2563eb"], linewidths=3.0 if not compact else 2.2, alpha=0.92, zorder=4))

    for b in range(9):
        ax.axvline(b * 4.0, color="#64748b", linestyle=":", lw=0.7, alpha=0.45, zorder=1)
    ax.set_xlim(0.0, 32.0)
    ax.set_ylim(p_lo, p_hi)
    if title:
        ax.set_title(title, fontsize=9.0 if compact else 11.0, fontweight="bold" if not compact else "normal", pad=4)
    if not compact:
        ax.set_xlabel("Position in 8-bar window (quarter notes)")
        ax.set_ylabel("MIDI pitch")
        handles = [
            Line2D([0], [0], color="#94a3b8", lw=3.6, label=f"Unchanged ({len(unch)})"),
            Line2D([0], [0], color="#dc2626", lw=4.2, label=f"Removed / moved-from ({len(rem)})"),
            Line2D([0], [0], color="#2563eb", lw=3.0, label=f"Added / moved-to ({len(add)})"),
        ]
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5, frameon=True)
        created_fig.tight_layout()
        if save_path is not None:
            out_p = Path(save_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            created_fig.savefig(out_p, dpi=130, bbox_inches="tight")
        return created_fig
    return ax


def plot_severity_strip(
    suite_rows: list[dict[str, Any]],
    title: str | None = None,
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (15.0, 9.2),
) -> Any:
    """Plot a 4×4 grid of diff piano rolls (`remove/reverse/switch/transfer` × `k1/k2_4/k5_8/k9_12`)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    methods = ("remove", "reverse", "switch", "transfer")
    bands = ("k1", "k2_4", "k5_8", "k9_12")
    lookup = {(r["method"], r["band"]): r for r in suite_rows}

    fig, axes = plt.subplots(4, 4, figsize=figsize, sharex=True, sharey=True)
    for r_i, method in enumerate(methods):
        for c_i, band in enumerate(bands):
            ax = axes[r_i, c_i]
            item = lookup.get((method, band))
            if item is None:
                ax.set_axis_off()
                continue
            sub_title = (
                f"{band} (k={item['k']}) | ed={item['edit_dist_001']} "
                f"(Δ:{item['n_removed_orig']}−/{item['n_added_plag']}+)"
            )
            plot_diff_piano_roll(
                item["orig_elements"],
                item["plag_elements"],
                title=sub_title,
                ax=ax,
                compact=True,
            )
            if c_i == 0:
                ax.set_ylabel(f"{method.upper()}\npitch", fontsize=9.5, fontweight="bold")
            if r_i == 3:
                ax.set_xticks([0, 8, 16, 24, 32])
                ax.set_xlabel("quarters", fontsize=8.5)

    handles = [
        Line2D([0], [0], color="#94a3b8", lw=3.2, label="Unchanged"),
        Line2D([0], [0], color="#dc2626", lw=3.6, label="Removed / moved-from (original)"),
        Line2D([0], [0], color="#2563eb", lw=2.8, label="Added / moved-to (plagiarized copy)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.965), frameon=True, fontsize=9.5)
    fig.suptitle(title or "Phase 0 Step 5 — 4×4 Severity Strip (unchanged=grey, removed=red, added/moved=blue)", fontsize=13.0, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.935])
    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=130, bbox_inches="tight")
    return fig


def build_aligned_diff_table(
    orig_elems: list[dict[str, Any]],
    plag_elems: list[dict[str, Any]],
) -> pd.DataFrame:
    """Align original and copy `(pitch, round(dur, 2))` token sequences and mark changed rows."""
    import difflib
    from src.baselines import elements_to_tokens

    t_orig = elements_to_tokens(orig_elems)
    t_plag = elements_to_tokens(plag_elems)
    sm = difflib.SequenceMatcher(a=t_orig, b=t_plag, autojunk=False)
    rows: list[dict[str, Any]] = []

    def _fmt(tok: tuple[int, float]) -> str:
        p, d = tok
        return f"REST ({d:.2f}q)" if p < 0 else f"{_midi_note_to_name(p)} [{p}] ({d:.2f}q)"

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                rows.append({"op": "=", "orig_idx": i1 + k, "original": _fmt(t_orig[i1 + k]), "copy_idx": j1 + k, "copy": _fmt(t_plag[j1 + k])})
        elif tag == "replace":
            span = max(i2 - i1, j2 - j1)
            for k in range(span):
                o_i = (i1 + k) if (i1 + k) < i2 else None
                c_i = (j1 + k) if (j1 + k) < j2 else None
                rows.append({
                    "op": "~",
                    "orig_idx": o_i,
                    "original": _fmt(t_orig[o_i]) if o_i is not None else "—",
                    "copy_idx": c_i,
                    "copy": _fmt(t_plag[c_i]) if c_i is not None else "—",
                })
        elif tag == "delete":
            for k in range(i1, i2):
                rows.append({"op": "−", "orig_idx": k, "original": _fmt(t_orig[k]), "copy_idx": None, "copy": "—"})
        elif tag == "insert":
            for k in range(j1, j2):
                rows.append({"op": "+", "orig_idx": None, "original": "—", "copy_idx": k, "copy": _fmt(t_plag[k])})
    return pd.DataFrame(rows)


def render_plag_audio_pair(
    orig_elems: list[dict[str, Any]],
    plag_elems: list[dict[str, Any]],
    bpm: float = 120.0,
    gap_seconds: float = 0.6,
    sr: int = 16000,
    sf2_path: str | Path | None = None,
) -> tuple[np.ndarray, int]:
    """Render Original -> silence gap -> Plagiarized copy back to back on neutral piano."""
    w_orig, sr_o = render_window_audio(orig_elems, bpm=bpm, sr=sr, sf2_path=sf2_path)
    w_plag, _ = render_window_audio(plag_elems, bpm=bpm, sr=sr, sf2_path=sf2_path)
    gap = np.zeros(int(float(gap_seconds) * sr_o), dtype=np.float32)
    return np.concatenate([w_orig, gap, w_plag]), sr_o


# ======================================================================
# Step 6: Full-dataset statistics & 8 diagnostic charts
# ======================================================================


def compute_step6_stats(
    ext_df: pd.DataFrame,
    win_df: pd.DataFrame,
    splits: dict[str, Any],
    config: dict[str, Any],
    sample_edit_n: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute all 8 Step 6 dataset-level statistics across the full MPD-S corpus.

    Uses multi-core RapidFuzz C++ `cdist` when installed so the all-pairs test-set
    nearest-wrong-candidate edit distance (`~5,112 x 5,112`) finishes in seconds.
    """
    from collections import Counter

    from src.baselines import elements_to_tokens
    from src.data.plagiarize import apply_plagiarism_method
    from src.data.render import quantize_time_col

    rcfg = config["rendering"]
    width = int(rcfg.get("width", 320))
    time_scale = float(rcfg.get("time_scale", 10.0))

    # 1–4. Full-corpus window-level distributions
    notes_per_win: list[int] = []
    elems_per_win: list[int] = []
    rest_ratios: list[float] = []
    pitches: list[int] = []
    durations_r: list[float] = []
    c1_total = 0
    c1_changed = 0

    for elems in win_df["elements"].tolist():
        n_el = len(elems)
        n_n = 0
        for el in elems:
            p = int(el["pitch"])
            on = float(el["onset"])
            d = float(el["duration"])
            if p >= 0:
                n_n += 1
                pitches.append(p)
            if d > 0:
                durations_r.append(d)
            c0 = quantize_time_col(on, time_scale=time_scale, width=width)
            c1 = quantize_time_col(on + d, time_scale=time_scale, width=width)
            dur_01 = round(max(0, c1 - c0) / time_scale, 1)
            c1_total += 1
            if round(d, 2) != dur_01:
                c1_changed += 1
        elems_per_win.append(n_el)
        notes_per_win.append(n_n)
        rest_ratios.append((n_el - n_n) / float(n_el) if n_el else 1.0)

    # 5. Bar counts by time signature from extracted_elements.parquet
    bars = ext_df[["song_id", "bar_idx", "ts_num", "ts_den"]].drop_duplicates()
    ts_counts_raw: Counter[str] = Counter()
    for tnum, tden in zip(bars["ts_num"].tolist(), bars["ts_den"].tolist()):
        ts_counts_raw[f"{int(tnum)}/{int(tden)}"] += 1
    ts_counts = dict(ts_counts_raw.most_common())

    # 6. Windows per song
    wins_per_song = win_df.groupby(win_df["song_id"].astype(str)).size().tolist()

    # 7. Edit size per generator & k band (shares numbers with Phase 1 V5.7)
    test_wids = {int(w) for w in splits["window_ids"]["test"]}
    test_df = win_df[win_df["window_id"].astype(int).isin(test_wids)].reset_index(drop=True)
    rng = random.Random(int(seed))
    n_sample = min(int(sample_edit_n), len(test_df))
    sample_indices = rng.sample(range(len(test_df)), n_sample) if n_sample > 0 else []

    k_bands = [("k1", 1, 1), ("k2_4", 2, 4), ("k5_8", 5, 8), ("k9_12", 9, 12)]
    methods = ("remove", "reverse", "switch", "transfer")
    edit_rows: list[dict[str, Any]] = []
    for idx_pos, r_idx in enumerate(sample_indices):
        orig_elems = list(test_df.iloc[r_idx]["elements"])
        orig_toks = elements_to_tokens(orig_elems)
        for m_i, method in enumerate(methods):
            for b_i, (band_lbl, k_lo, k_hi) in enumerate(k_bands):
                sub_rng = random.Random(int(seed) + idx_pos * 131 + m_i * 31 + b_i * 7)
                k_val = sub_rng.randint(k_lo, k_hi)
                plag_elems, _ = apply_plagiarism_method(
                    orig_elems, method=method, rng=sub_rng, k=k_val, max_window_quarters=32.0
                )
                plag_toks = elements_to_tokens(plag_elems)
                ed = _levenshtein_distance(orig_toks, plag_toks)
                max_len = max(len(orig_toks), len(plag_toks), 1)
                edit_rows.append(
                    {
                        "method": method,
                        "band": band_lbl,
                        "k": int(k_val),
                        "edit_dist": int(ed),
                        "edit_sim": round(1.0 - float(ed) / float(max_len), 4),
                    }
                )
    edit_box_df = pd.DataFrame(edit_rows)

    # 8. Nearest wrong candidate distance across ALL test originals (0.01q tokens)
    tok_test = [elements_to_tokens(list(e)) for e in test_df["elements"].tolist()]
    song_test = test_df["song_id"].astype(str).tolist()
    n_test = len(tok_test)
    nn_any = np.zeros(n_test, dtype=np.int32)
    nn_diff_song = np.zeros(n_test, dtype=np.int32)

    if n_test >= 2:
        try:
            from rapidfuzz import process as _RFProcess
            from rapidfuzz.distance import Levenshtein as _RFLevenshtein

            tok2id: dict[tuple[int, float], int] = {}
            for seq in tok_test:
                for tok in seq:
                    if tok not in tok2id:
                        tok2id[tok] = len(tok2id)
            if len(tok2id) + 33 < 0xD800:
                str_test = ["".join(chr(33 + tok2id[t]) for t in seq) for seq in tok_test]
                dmat = np.asarray(
                    _RFProcess.cdist(
                        str_test,
                        str_test,
                        scorer=_RFLevenshtein.distance,
                        workers=-1,
                        dtype=np.int32,
                    ),
                    dtype=np.int32,
                )
            else:
                raise RuntimeError("Token vocabulary exceeds Unicode BMP range")
        except Exception as exc:
            if n_test >= 200:
                raise RuntimeError(
                    f"RapidFuzz C++ cdist unavailable for n_test={n_test} ({exc}). "
                    "Install it with `pip install -q rapidfuzz` to avoid a slow O(N^2) Python fallback."
                ) from exc
            # Pure-Python fallback (small datasets / unit tests only)
            dmat = np.zeros((n_test, n_test), dtype=np.int32)
            for i in range(n_test):
                for j in range(i + 1, n_test):
                    d = _levenshtein_distance(tok_test[i], tok_test[j])
                    dmat[i, j] = d
                    dmat[j, i] = d

        # Mask self-matches
        np.fill_diagonal(dmat, 1_000_000)
        nn_any = dmat.min(axis=1)

        # Mask all same-song windows to measure unrelated cross-song crowding
        song_arr = np.asarray(song_test)
        for i in range(n_test):
            diff_mask = song_arr != song_arr[i]
            if diff_mask.any():
                nn_diff_song[i] = int(dmat[i, diff_mask].min())
            else:
                nn_diff_song[i] = -1

    summary = {
        "num_songs_extracted": int(ext_df["song_id"].astype(str).nunique()),
        "num_songs_with_windows": int(len(wins_per_song)),
        "num_kept_windows": int(len(win_df)),
        "num_test_windows": int(n_test),
        "notes_per_window_mean": round(float(np.mean(notes_per_win)), 2) if notes_per_win else 0.0,
        "notes_per_window_median": round(float(np.median(notes_per_win)), 2) if notes_per_win else 0.0,
        "notes_per_window_p10_p90": [
            round(float(np.percentile(notes_per_win, 10)), 1),
            round(float(np.percentile(notes_per_win, 90)), 1),
        ] if notes_per_win else [0.0, 0.0],
        "elements_per_window_mean": round(float(np.mean(elems_per_win)), 2) if elems_per_win else 0.0,
        "elements_per_window_median": round(float(np.median(elems_per_win)), 2) if elems_per_win else 0.0,
        "rest_ratio_mean": round(float(np.mean(rest_ratios)), 4) if rest_ratios else 0.0,
        "rest_ratio_median": round(float(np.median(rest_ratios)), 4) if rest_ratios else 0.0,
        "global_c1_tokens_total": int(c1_total),
        "global_c1_tokens_changed": int(c1_changed),
        "global_c1_changed_pct": round(100.0 * c1_changed / max(c1_total, 1), 2),
        "pitch_min": int(min(pitches)) if pitches else 0,
        "pitch_max": int(max(pitches)) if pitches else 0,
        "top_5_pitches": [
            {"pitch": int(p), "name": _midi_note_to_name(int(p)), "count": int(c)}
            for p, c in Counter(pitches).most_common(5)
        ],
        "wins_per_song_mean": round(float(np.mean(wins_per_song)), 2) if wins_per_song else 0.0,
        "wins_per_song_median": round(float(np.median(wins_per_song)), 1) if wins_per_song else 0.0,
        "wins_per_song_max": int(max(wins_per_song)) if wins_per_song else 0,
        "top_time_signatures": dict(list(ts_counts.items())[:10]),
        "nn_any_median": round(float(np.median(nn_any)), 1) if n_test >= 2 else 0.0,
        "nn_any_zero_count": int((nn_any == 0).sum()) if n_test >= 2 else 0,
        "nn_any_le3_pct": round(100.0 * float((nn_any <= 3).mean()), 2) if n_test >= 2 else 0.0,
        "nn_diff_song_median": (
            round(float(np.median(nn_diff_song[nn_diff_song >= 0])), 1)
            if (n_test >= 2 and (nn_diff_song >= 0).any())
            else 0.0
        ),
        "nn_diff_song_zero_count": int((nn_diff_song == 0).sum()) if n_test >= 2 else 0,
        "nn_diff_song_le3_pct": (
            round(100.0 * float((nn_diff_song[nn_diff_song >= 0] <= 3).mean()), 2)
            if (n_test >= 2 and (nn_diff_song >= 0).any())
            else 0.0
        ),
        "edit_box_sample_n": int(n_sample),
    }

    return {
        "summary": summary,
        "notes_per_win": np.asarray(notes_per_win, dtype=np.int32),
        "elems_per_win": np.asarray(elems_per_win, dtype=np.int32),
        "pitches": np.asarray(pitches, dtype=np.int16),
        "durations_r": np.asarray(durations_r, dtype=np.float32),
        "rest_ratios": np.asarray(rest_ratios, dtype=np.float32),
        "ts_counts": ts_counts,
        "wins_per_song": np.asarray(wins_per_song, dtype=np.int32),
        "edit_box_df": edit_box_df,
        "nn_any_dist": nn_any,
        "nn_diff_song_dist": nn_diff_song[nn_diff_song >= 0] if n_test >= 2 else np.zeros(0, dtype=np.int32),
    }


def plot_step6_charts(
    stats_data: dict[str, Any],
    out_dir: str | Path,
) -> list[tuple[str, Path]]:
    """Generate and save all 8 Step 6 PNG charts to `out_dir`; return `(title, path)` list."""
    import matplotlib.pyplot as plt

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    s = stats_data["summary"]
    saved: list[tuple[str, Path]] = []

    def _save(fig: Any, fname: str, title: str) -> None:
        p = dest / fname
        fig.tight_layout()
        fig.savefig(p, dpi=130, bbox_inches="tight")
        plt.show()
        plt.close(fig)
        saved.append((title, p))

    # 1. Notes (and elements) per window
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.hist(stats_data["notes_per_win"], bins=45, color="#2563eb", alpha=0.65, label=f"Pitched notes (mean={s['notes_per_window_mean']}, med={s['notes_per_window_median']})")
    ax.hist(stats_data["elems_per_win"], bins=45, color="#94a3b8", alpha=0.40, label=f"All elements incl. rests (mean={s['elements_per_window_mean']}, med={s['elements_per_window_median']})")
    ax.axvline(40, color="#dc2626", linestyle="--", lw=1.6, label="Paper rule-of-thumb (~40 notes)")
    ax.axvline(s["notes_per_window_median"], color="#1d4ed8", linestyle=":", lw=1.6)
    ax.set_xlabel("Count per 8-bar window")
    ax.set_ylabel("Number of windows")
    ax.set_title("1. Notes & Elements per Kept Window (Full Dataset)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.28)
    _save(fig, "01_notes_per_window.png", "Notes per Window")

    # 2. Pitch distribution
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    p_arr = stats_data["pitches"]
    if p_arr.size:
        bins = np.arange(max(0, int(p_arr.min()) - 1), min(128, int(p_arr.max()) + 2)) - 0.5
        ax.hist(p_arr, bins=bins, color="#059669", alpha=0.82)
        c_ticks = [p for p in range(0, 128, 12) if int(p_arr.min()) - 2 <= p <= int(p_arr.max()) + 2]
        ax.set_xticks(c_ticks)
        ax.set_xticklabels([f"{p} ({_midi_note_to_name(p)})" for p in c_ticks])
    ax.set_xlabel("MIDI pitch")
    ax.set_ylabel("Note count")
    ax.set_title(f"2. Pitch Distribution Across All Kept Windows (range {s['pitch_min']}–{s['pitch_max']})")
    ax.grid(True, axis="y", alpha=0.28)
    _save(fig, "02_pitch_distribution.png", "Pitch Distribution")

    # 3. Log-scale duration R with 0.1-beat grid marked
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    d_arr = stats_data["durations_r"]
    d_pos = d_arr[(d_arr > 0) & np.isfinite(d_arr)]
    if d_pos.size:
        log_bins = np.logspace(np.log10(max(d_pos.min(), 1e-4)), np.log10(max(d_pos.max(), 8.0)), 60)
        ax.hist(d_pos, bins=log_bins, color="#7c3aed", alpha=0.78)
        ax.set_xscale("log")
        y_top = ax.get_ylim()[1]
        for g in (0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 4.0):
            ax.axvline(g, color="#f59e0b", linestyle="--", lw=1.1, alpha=0.8)
            ax.text(g, y_top * 0.94, f"{g:g}q", rotation=90, va="top", ha="right", fontsize=7.5, color="#b45309")
    ax.set_xlabel("Scaled duration R (quarter notes, log scale; orange = 0.1-beat grid landmarks)")
    ax.set_ylabel("Element count")
    ax.set_title(f"3. Duration (R) Distribution — {s['global_c1_changed_pct']:.1f}% of all elements change under 0.01q → 0.1q C1 grid")
    ax.grid(True, axis="y", alpha=0.28)
    _save(fig, "03_durations_log_scale.png", "Durations (Log Scale)")

    # 4. Rest fraction per window
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.hist(stats_data["rest_ratios"], bins=40, range=(0.0, 1.0), color="#f59e0b", alpha=0.82, edgecolor="#78350f", lw=0.4)
    ax.axvline(0.80, color="#dc2626", linestyle="--", lw=1.8, label="D5 filter limit (0.80)")
    ax.set_xlabel("Rest fraction (count-based)")
    ax.set_ylabel("Number of windows")
    ax.set_title(f"4. Rest Fraction per Kept Window (mean={s['rest_ratio_mean']:.3f}, median={s['rest_ratio_median']:.3f})")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.28)
    _save(fig, "04_rest_fraction.png", "Rest Fraction")

    # 5. Time signatures (top 10)
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    top_ts = list(stats_data["ts_counts"].items())[:10]
    if top_ts:
        labels, counts = zip(*top_ts)
        bars = ax.bar(labels, counts, color="#0284c7", alpha=0.86)
        ax.set_yscale("log")
        for b, c in zip(bars, counts):
            ax.text(b.get_x() + b.get_width() / 2.0, c, f"{c:,}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Time signature (num/den)")
    ax.set_ylabel("Bar count (log scale)")
    ax.set_title("5. Bar Counts by Time Signature (Top 10, Full Extracted Dataset)")
    ax.grid(True, axis="y", alpha=0.28)
    _save(fig, "05_time_signatures.png", "Time Signatures")

    # 6. Windows per song
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.hist(stats_data["wins_per_song"], bins=50, color="#0d9488", alpha=0.82)
    ax.axvline(s["wins_per_song_median"], color="#0f172a", linestyle="--", lw=1.4, label=f"median={s['wins_per_song_median']}")
    ax.axvline(s["wins_per_song_mean"], color="#dc2626", linestyle=":", lw=1.6, label=f"mean={s['wins_per_song_mean']}")
    ax.set_xlabel("Kept 8-bar windows per song")
    ax.set_ylabel("Number of songs")
    ax.set_title(f"6. Kept Windows per Song (n={s['num_songs_with_windows']:,} songs, max={s['wins_per_song_max']})")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.28)
    _save(fig, "06_windows_per_song.png", "Windows per Song")

    # 7. Box plots of actual edit distance per generator and k band (V5.7)
    edf = stats_data["edit_box_df"]
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.2), sharey=True)
    bands = ["k1", "k2_4", "k5_8", "k9_12"]
    for ax, method in zip(axes, ("remove", "reverse", "switch", "transfer")):
        data = [edf[(edf["method"] == method) & (edf["band"] == b)]["edit_dist"].tolist() for b in bands]
        ax.boxplot(
            data, tick_labels=bands, showfliers=False, patch_artist=True,
            boxprops=dict(facecolor="#93c5fd", edgecolor="#1e3a8a"),
        )
        ax.set_title(method.upper(), fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        if method == "remove":
            ax.set_ylabel("Actual Levenshtein edit distance (tokens)")
    fig.suptitle(f"7. Actual Edit Distance per Generator & Severity Band (V5.7, n={s['edit_box_sample_n']} test windows)", fontweight="bold", y=1.02)
    _save(fig, "07_edit_distance_boxplots.png", "Edit Distance Boxplots")

    # 8. Nearest wrong candidate edit distance (same-pool vs different-song!)
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    max_x = int(min(60, max(stats_data["nn_any_dist"].max(initial=10), stats_data["nn_diff_song_dist"].max(initial=10))))
    bins_nn = np.arange(0, max_x + 2) - 0.5
    ax.hist(
        np.clip(stats_data["nn_any_dist"], 0, max_x),
        bins=bins_nn, color="#ef4444", alpha=0.52,
        label=f"Any other test window (med={s['nn_any_median']}, ed=0: {s['nn_any_zero_count']}, ≤3: {s['nn_any_le3_pct']}%)",
    )
    if stats_data["nn_diff_song_dist"].size:
        ax.hist(
            np.clip(stats_data["nn_diff_song_dist"], 0, max_x),
            bins=bins_nn, color="#2563eb", alpha=0.52,
            label=f"Different song only (med={s['nn_diff_song_median']}, ed=0: {s['nn_diff_song_zero_count']}, ≤3: {s['nn_diff_song_le3_pct']}%)",
        )
    ax.set_xlabel(f"Min Levenshtein edit distance to nearest wrong candidate (clipped at {max_x})")
    ax.set_ylabel("Number of test query windows")
    ax.set_title(f"8. Nearest Wrong Candidate Distance (n={s['num_test_windows']:,} test originals)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.28)
    _save(fig, "08_nearest_wrong_candidate_distance.png", "Nearest Wrong Candidate Distance")

    return saved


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
