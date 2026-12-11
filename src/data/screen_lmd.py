"""M1 — Screen Lakh MIDI Dataset (MPD-S Replication).

Screens a directory of MIDI files using mido, applying:
- D1: Track name matches `vocal|voice|vox|sing|melody` (case-insensitive),
      excluding MIDI channel 10 (0-indexed channel 9).
- D2: Reject song if >5% of the selected vocal track's notes overlap another note
      or are chords.
Shuffles candidate files with the configured seed, stops when target_songs (3,299)
or dry_run_songs (50) pass, and writes `results/manifest.csv` with columns:
`path,md5,track_index,track_name`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mido

from src.model import load_config


@dataclass
class NoteInterval:
    """A single MIDI note interval [onset_tick, offset_tick) on a pitch and channel."""

    onset_tick: int
    offset_tick: int
    pitch: int
    channel: int


@dataclass
class ScreeningStats:
    """Summary counts from M1 screening."""

    files_examined: int = 0
    unreadable_files: int = 0
    no_vocal_track: int = 0
    rejected_polyphonic: int = 0
    accepted_songs: int = 0


def compute_md5(file_path: Path) -> str:
    """Compute hex MD5 checksum of a file."""
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_track_notes(
    track: mido.MidiTrack, exclude_channel: int = 9
) -> tuple[str, list[NoteInterval]]:
    """Extract track name and non-drum NoteIntervals from a mido MidiTrack."""
    track_name = ""
    abs_tick = 0
    # Map (channel, pitch) -> list of active start ticks (FIFO)
    active: dict[tuple[int, int], list[int]] = {}
    notes: list[NoteInterval] = []

    for msg in track:
        abs_tick += int(msg.time)
        if msg.is_meta:
            if msg.type == "track_name" and not track_name:
                track_name = str(msg.name).strip()
            continue

        if not hasattr(msg, "channel"):
            continue
        ch = int(msg.channel)
        if ch == exclude_channel:
            continue

        if msg.type == "note_on" and int(msg.velocity) > 0:
            key = (ch, int(msg.note))
            active.setdefault(key, []).append(abs_tick)
        elif msg.type == "note_off" or (msg.type == "note_on" and int(msg.velocity) == 0):
            key = (ch, int(msg.note))
            starts = active.get(key)
            if starts:
                start_tick = starts.pop(0)
                if abs_tick > start_tick:
                    notes.append(
                        NoteInterval(
                            onset_tick=start_tick,
                            offset_tick=abs_tick,
                            pitch=int(msg.note),
                            channel=ch,
                        )
                    )

    return track_name, notes


def compute_polyphony_ratio(notes: list[NoteInterval]) -> float:
    """Compute fraction of notes in `notes` that overlap at least one other note (D2).

    Two notes A and B overlap if max(A.onset_tick, B.onset_tick) < min(A.offset_tick, B.offset_tick),
    which includes simultaneous chord notes (equal onset_tick) and sustained overlapping notes.
    """
    n = len(notes)
    if n <= 1:
        return 0.0

    # Sort by onset_tick ascending, then offset_tick ascending
    sorted_notes = sorted(notes, key=lambda x: (x.onset_tick, x.offset_tick))
    overlapping_flags = [False] * n

    max_end_so_far = -1
    max_end_idx = -1

    for i, cur in enumerate(sorted_notes):
        if cur.onset_tick < max_end_so_far:
            overlapping_flags[i] = True
            overlapping_flags[max_end_idx] = True
        if cur.offset_tick > max_end_so_far:
            max_end_so_far = cur.offset_tick
            max_end_idx = i

    return sum(overlapping_flags) / float(n)


def screen_midi_file(
    midi_path: Path,
    vocal_regex: re.Pattern[str],
    exclude_channel: int,
    max_polyphony_ratio: float,
) -> tuple[str, tuple[int, str] | None]:
    """Screen a single MIDI file according to D1 and D2.

    Returns:
        status: One of ("accepted", "unreadable", "no_vocal", "polyphonic")
        match: (track_index, track_name) if accepted, else None
    """
    try:
        mid = mido.MidiFile(str(midi_path), clip=True)
    except Exception:
        return "unreadable", None

    found_vocal_candidate = False
    for track_idx, track in enumerate(mid.tracks):
        track_name, notes = extract_track_notes(track, exclude_channel=exclude_channel)
        if not track_name or not vocal_regex.search(track_name):
            continue
        if len(notes) == 0:
            continue

        found_vocal_candidate = True
        poly_ratio = compute_polyphony_ratio(notes)
        if poly_ratio <= max_polyphony_ratio:
            return "accepted", (track_idx, track_name)

    if found_vocal_candidate:
        return "polyphonic", None
    return "no_vocal", None


def run_screening(
    config: dict[str, Any],
    lmd_dir: str | Path | None = None,
    output_csv: str | Path | None = None,
    seed: int | None = None,
    dry_run: bool = False,
) -> tuple[list[dict[str, Any]], ScreeningStats]:
    """Screen MIDI files in `lmd_dir` and write `manifest.csv`."""
    actual_seed = int(seed if seed is not None else config.get("seed", 42))
    raw_dir = Path(lmd_dir if lmd_dir is not None else config["paths"]["lmd_raw_dir"])
    res_dir = Path(config["paths"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(output_csv if output_csv is not None else (res_dir / "manifest.csv"))

    screen_cfg = config["screening"]
    target_songs = (
        int(config.get("dry_run_songs", 50))
        if dry_run
        else int(screen_cfg["target_songs"])
    )
    vocal_pattern = re.compile(str(screen_cfg["vocal_track_regex"]), re.IGNORECASE)
    exclude_channel = int(screen_cfg["exclude_drum_channel"])
    max_polyphony = float(screen_cfg["max_polyphony_ratio"])

    print(f"[M1] Discovering MIDI files in {raw_dir}...", flush=True)
    t0 = time.perf_counter()
    discovered: list[Path] = []
    for root, _, files in os.walk(raw_dir):
        for fname in files:
            if fname.lower().endswith((".mid", ".midi")):
                discovered.append(Path(root) / fname)
    all_files = sorted(discovered)
    rng = random.Random(actual_seed)
    rng.shuffle(all_files)
    print(
        f"[M1] Found {len(all_files):,} MIDI files in {time.perf_counter() - t0:.1f}s; "
        f"screening until {target_songs} pass...",
        flush=True,
    )

    stats = ScreeningStats()
    manifest_rows: list[dict[str, Any]] = []
    t_screen = time.perf_counter()
    log_every = 1000 if len(all_files) >= 1000 else max(1, len(all_files) // 5)

    for midi_path in all_files:
        stats.files_examined += 1
        status, match = screen_midi_file(
            midi_path=midi_path,
            vocal_regex=vocal_pattern,
            exclude_channel=exclude_channel,
            max_polyphony_ratio=max_polyphony,
        )
        if status == "unreadable":
            stats.unreadable_files += 1
        elif status == "no_vocal":
            stats.no_vocal_track += 1
        elif status == "polyphonic":
            stats.rejected_polyphonic += 1
        elif status == "accepted" and match is not None:
            track_idx, track_name = match
            manifest_rows.append(
                {
                    "path": str(midi_path),
                    "md5": compute_md5(midi_path),
                    "track_index": track_idx,
                    "track_name": track_name,
                }
            )
            stats.accepted_songs += 1

        if (stats.files_examined % log_every == 0) or (stats.accepted_songs >= target_songs):
            elapsed = time.perf_counter() - t_screen
            print(
                f"[M1] examined={stats.files_examined:,}/{len(all_files):,} | "
                f"accepted={stats.accepted_songs}/{target_songs} | "
                f"no_vocal={stats.no_vocal_track:,} | poly={stats.rejected_polyphonic:,} | "
                f"unreadable={stats.unreadable_files} | elapsed={elapsed:.1f}s",
                flush=True,
            )

        if stats.accepted_songs >= target_songs:
            break

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "md5", "track_index", "track_name"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    return manifest_rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="M1 — Screen Lakh MIDI Dataset")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    parser.add_argument("--dry_run", action="store_true", help="Stop at dry_run_songs (50)")
    parser.add_argument("--lmd_dir", type=str, default=None, help="Override LMD directory")
    parser.add_argument("--output", type=str, default=None, help="Override manifest.csv path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rows, stats = run_screening(
        cfg,
        lmd_dir=args.lmd_dir,
        output_csv=args.output,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    print(f"Accepted {len(rows)} songs. Stats: {stats}")


if __name__ == "__main__":
    main()

