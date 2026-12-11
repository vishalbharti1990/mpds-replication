"""M2 — Feature Extraction (`src/data/extract.py`).

Parses each manifest MIDI file with music21, selects the matching vocal part,
segments into measures (bars), and extracts note/rest elements:
- pitch: MIDI pitch (0..127) for Note, top pitch for Chord, or -1 for Rest.
- onset_q: element offset within the bar in quarter lengths.
- R: inter-onset interval R_i = O_{i+1} - O_i in quarter lengths (Eq. 1);
     the last element of a bar uses its own duration in quarter lengths.
Outputs a parquet table with columns:
`song_id, bar_idx, ts_num, ts_den, onset_q, R, pitch`
and logs bar counts per time signature.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import multiprocessing
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import music21
import pandas as pd

from src.model import load_config


def _select_matching_part(
    score: music21.stream.Score,
    track_name: str,
    track_index: int,
) -> music21.stream.Part:
    """Select the music21 Part matching `track_name` or fallback to `track_index`."""
    parts = list(score.parts)
    if not parts:
        raise ValueError("MIDI score contains no parts")

    target_clean = str(track_name).strip().lower()
    if target_clean:
        for part in parts:
            pname = str(part.partName if part.partName is not None else part.id).strip().lower()
            if pname == target_clean:
                return part
        for part in parts:
            pname = str(part.partName if part.partName is not None else part.id).strip().lower()
            if target_clean in pname or (pname and pname in target_clean):
                return part

    if 0 <= track_index < len(parts):
        return parts[track_index]
    return parts[0]


def _element_pitch_and_duration(el: music21.note.GeneralNote) -> tuple[int, float] | None:
    """Return (pitch, quarter_length_duration) for a Note, Chord, or Rest."""
    dur = float(el.duration.quarterLength)
    if dur <= 0.0:
        return None

    if isinstance(el, music21.note.Note):
        return int(el.pitch.midi), dur
    if isinstance(el, music21.chord.Chord):
        if not el.pitches:
            return None
        top_pitch = max(int(p.midi) for p in el.pitches)
        return top_pitch, dur
    if isinstance(el, music21.note.Rest):
        return -1, dur
    return None


def extract_song_elements(
    midi_path: str | Path,
    song_id: str,
    track_name: str = "",
    track_index: int = 0,
) -> list[dict[str, Any]]:
    """Parse a single MIDI file with music21 and return element rows for all bars."""
    score = music21.converter.parse(str(midi_path), quantizePost=False)
    part = _select_matching_part(score, track_name=track_name, track_index=track_index)

    measures = list(part.getElementsByClass(music21.stream.Measure))
    if not measures:
        part_with_measures = part.makeMeasures(inPlace=False)
        measures = list(part_with_measures.getElementsByClass(music21.stream.Measure))

    rows: list[dict[str, Any]] = []
    cur_ts_num = 4
    cur_ts_den = 4

    for bar_idx, measure in enumerate(measures):
        # Update active time signature if this measure defines one
        ts = measure.timeSignature
        if ts is None:
            ts_list = list(measure.recurse().getElementsByClass(music21.meter.TimeSignature))
            if ts_list:
                ts = ts_list[0]
        if ts is not None and ts.numerator and ts.denominator:
            cur_ts_num = int(ts.numerator)
            cur_ts_den = int(ts.denominator)

        # Extract Notes, Chords, and Rests flattened within this measure
        flat_m = measure.flatten()
        raw_elements: list[tuple[float, int, float]] = []  # (onset_q, pitch, dur_q)
        for el in flat_m.notesAndRests:
            parsed = _element_pitch_and_duration(el)
            if parsed is None:
                continue
            pitch, dur = parsed
            onset_q = float(el.offset)
            raw_elements.append((onset_q, pitch, dur))

        if not raw_elements:
            continue

        # Sort by onset_q; if two elements share the exact same onset_q, prefer non-rest then higher pitch
        raw_elements.sort(key=lambda item: (round(item[0], 6), item[1] == -1, -item[1]))
        dedup_elements: list[tuple[float, int, float]] = []
        for onset_q, pitch, dur in raw_elements:
            if dedup_elements and abs(onset_q - dedup_elements[-1][0]) < 1e-6:
                continue
            dedup_elements.append((onset_q, pitch, dur))

        n_el = len(dedup_elements)
        for i, (onset_q, pitch, dur) in enumerate(dedup_elements):
            if i < n_el - 1:
                r_val = float(dedup_elements[i + 1][0] - onset_q)
            else:
                r_val = float(dur)

            rows.append(
                {
                    "song_id": str(song_id),
                    "bar_idx": int(bar_idx),
                    "ts_num": int(cur_ts_num),
                    "ts_den": int(cur_ts_den),
                    "onset_q": round(onset_q, 6),
                    "R": round(r_val, 6),
                    "pitch": int(pitch),
                }
            )

    return rows


def summarize_time_signatures(df: pd.DataFrame) -> dict[str, int]:
    """Count unique (song_id, bar_idx) bars per time signature string 'ts_num/ts_den'."""
    if df.empty:
        return {}
    bars = df[["song_id", "bar_idx", "ts_num", "ts_den"]].drop_duplicates()
    counts: Counter[str] = Counter()
    for _, row in bars.iterrows():
        counts[f"{int(row['ts_num'])}/{int(row['ts_den'])}"] += 1
    return dict(counts.most_common())


def _resolve_extraction_workers(config: dict[str, Any]) -> int:
    """Resolve worker process count for M2 extraction from `config['num_workers']`."""
    val = config.get("num_workers", "auto")
    if str(val).lower() == "auto":
        return max(1, os.cpu_count() or 1)
    return max(1, int(val))


def _extract_song_worker(
    task: tuple[int, str, str, str, int],
) -> tuple[int, list[dict[str, Any]], str | None]:
    """Worker entrypoint for process-pool MIDI extraction (must stay top-level for spawn)."""
    pos, midi_str, song_id, t_name, t_idx = task
    try:
        rows = extract_song_elements(
            midi_path=midi_str,
            song_id=song_id,
            track_name=t_name,
            track_index=t_idx,
        )
        return pos, rows, None
    except Exception as exc:
        return pos, [], f"Skipping {midi_str} due to music21 parse error: {exc}"


def run_extraction(
    config: dict[str, Any],
    manifest_csv: str | Path | None = None,
    output_parquet: str | Path | None = None,
    dry_run: bool = False,
    num_workers: int | None = None,
    log_every: int | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Run M2 feature extraction on manifest.csv (with progress logs & multiprocessing) and save parquet."""
    res_dir = Path(config["paths"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(manifest_csv if manifest_csv is not None else (res_dir / "manifest.csv"))
    out_path = Path(
        output_parquet if output_parquet is not None else (res_dir / "extracted_elements.parquet")
    )

    manifest_df = pd.read_csv(manifest_path)
    if dry_run:
        max_songs = int(config.get("dry_run_songs", 50))
        manifest_df = manifest_df.head(max_songs)

    tasks: list[tuple[int, str, str, str, int]] = []
    for pos, (_, mrow) in enumerate(manifest_df.iterrows()):
        midi_str = str(mrow["path"])
        song_id = str(mrow["md5"]) if "md5" in mrow and pd.notna(mrow["md5"]) else f"song_{pos:04d}"
        t_name = str(mrow.get("track_name", ""))
        t_idx = int(mrow.get("track_index", 0))
        tasks.append((pos, midi_str, song_id, t_name, t_idx))

    total_songs = len(tasks)
    if num_workers is None:
        workers = 1 if total_songs <= 3 else _resolve_extraction_workers(config)
    else:
        workers = max(1, int(num_workers))

    step_log = (
        max(1, int(log_every))
        if log_every is not None
        else (100 if total_songs >= 200 else max(1, total_songs // 5))
    )

    all_rows: list[dict[str, Any]] = []
    if total_songs > 0:
        print(
            f"[M2] Extracting elements from {total_songs} songs using {workers} worker(s)...",
            flush=True,
        )
        t0 = time.perf_counter()
        results_by_pos: list[list[dict[str, Any]]] = [[] for _ in range(total_songs)]
        completed = 0
        total_elements = 0
        skipped = 0

        def _record_result(pos: int, song_rows: list[dict[str, Any]], warn_msg: str | None) -> None:
            nonlocal completed, total_elements, skipped
            results_by_pos[pos] = song_rows
            completed += 1
            total_elements += len(song_rows)
            if warn_msg is not None:
                skipped += 1
                print(f"[M2 WARN] {warn_msg}", flush=True)
            if (completed % step_log == 0) or (completed == total_songs):
                elapsed = time.perf_counter() - t0
                rate = completed / max(elapsed, 1e-6)
                eta = (total_songs - completed) / max(rate, 1e-6)
                pct = 100.0 * completed / total_songs
                print(
                    f"[M2] {completed}/{total_songs} ({pct:.1f}%) | "
                    f"elements={total_elements:,} | skipped={skipped} | "
                    f"elapsed={elapsed:.1f}s | eta={eta:.1f}s",
                    flush=True,
                )

        if workers <= 1:
            for t in tasks:
                pos, song_rows, warn_msg = _extract_song_worker(t)
                _record_result(pos, song_rows, warn_msg)
        else:
            pkg_root = str(Path(__file__).resolve().parents[2])
            cur_pp = os.environ.get("PYTHONPATH", "")
            pp_parts = [p for p in cur_pp.split(os.pathsep) if p]
            if pkg_root not in pp_parts:
                os.environ["PYTHONPATH"] = (
                    pkg_root if not cur_pp else f"{pkg_root}{os.pathsep}{cur_pp}"
                )
            mp_ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=workers, mp_context=mp_ctx
            ) as executor:
                futures = [executor.submit(_extract_song_worker, t) for t in tasks]
                for fut in concurrent.futures.as_completed(futures):
                    pos, song_rows, warn_msg = fut.result()
                    _record_result(pos, song_rows, warn_msg)

        for song_rows in results_by_pos:
            all_rows.extend(song_rows)

    df = pd.DataFrame(
        all_rows,
        columns=["song_id", "bar_idx", "ts_num", "ts_den", "onset_q", "R", "pitch"],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    ts_counts = summarize_time_signatures(df)
    total_bars = sum(ts_counts.values())
    print(f"[M2] Extracted {len(df)} elements across {total_bars} bars -> {out_path}", flush=True)
    print(f"[M2] Bar counts by time signature: {ts_counts}", flush=True)
    return df, ts_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="M2 — Feature Extraction with music21")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (unused in M2)")
    parser.add_argument("--dry_run", action="store_true", help="Process at most dry_run_songs")
    parser.add_argument("--manifest", type=str, default=None, help="Override manifest.csv path")
    parser.add_argument("--output", type=str, default=None, help="Override output parquet path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_extraction(cfg, manifest_csv=args.manifest, output_parquet=args.output, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

