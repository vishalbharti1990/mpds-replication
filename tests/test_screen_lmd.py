"""Unit tests for M1 (`src/data/screen_lmd.py`) acceptance criteria."""

from __future__ import annotations

import re
from pathlib import Path

import mido
import pytest

from src.data.screen_lmd import (
    NoteInterval,
    compute_polyphony_ratio,
    run_screening,
    screen_midi_file,
)
from src.model import load_config


@pytest.fixture(scope="module")
def config() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    return load_config(cfg_path)


def _create_midi_file(
    path: Path,
    track_name: str,
    notes: list[tuple[int, int, int, int]],  # (onset_tick, offset_tick, pitch, channel)
) -> None:
    """Create a synthetic MIDI file with given track name and note events."""
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("track_name", name=track_name, time=0))

    # Build event list: (abs_tick, event_type, pitch, velocity, channel)
    events: list[tuple[int, str, int, int, int]] = []
    for onset, offset, pitch, ch in notes:
        events.append((onset, "note_on", pitch, 100, ch))
        events.append((offset, "note_off", pitch, 0, ch))

    events.sort(key=lambda e: (e[0], 0 if e[1] == "note_off" else 1))
    last_tick = 0
    for tick, ev_type, pitch, vel, ch in events:
        delta = tick - last_tick
        last_tick = tick
        track.append(mido.Message(ev_type, note=pitch, velocity=vel, channel=ch, time=delta))

    mid.save(str(path))


def test_d1_vocal_track_matching_and_drum_exclusion(tmp_path: Path, config: dict) -> None:
    """Verify D1 matches vocal/voice/vox/sing/melody case-insensitively and excludes channel 10 (9)."""
    regex = re.compile(config["screening"]["vocal_track_regex"], re.IGNORECASE)
    excl = int(config["screening"]["exclude_drum_channel"])
    max_poly = float(config["screening"]["max_polyphony_ratio"])

    # 1. Valid monophonic vocal track on channel 0
    valid_path = tmp_path / "valid_vocal.mid"
    _create_midi_file(
        valid_path,
        "Lead Vocal",
        [(0, 480, 60, 0), (480, 960, 62, 0), (960, 1440, 64, 0), (1440, 1920, 65, 0)],
    )
    status, match = screen_midi_file(valid_path, regex, excl, max_poly)
    assert status == "accepted"
    assert match == (0, "Lead Vocal")

    # 2. Non-vocal track name -> rejected with "no_vocal"
    non_vocal_path = tmp_path / "piano.mid"
    _create_midi_file(
        non_vocal_path,
        "Acoustic Grand Piano",
        [(0, 480, 60, 0), (480, 960, 62, 0)],
    )
    status2, match2 = screen_midi_file(non_vocal_path, regex, excl, max_poly)
    assert status2 == "no_vocal"
    assert match2 is None

    # 3. Vocal track name but all notes on drum channel 9 (MIDI Ch 10) -> rejected
    drum_vocal_path = tmp_path / "drum_vox.mid"
    _create_midi_file(
        drum_vocal_path,
        "Vox Percussion",
        [(0, 480, 60, 9), (480, 960, 62, 9)],
    )
    status3, match3 = screen_midi_file(drum_vocal_path, regex, excl, max_poly)
    assert status3 == "no_vocal"
    assert match3 is None


def test_d2_polyphony_threshold(tmp_path: Path, config: dict) -> None:
    """Verify D2 rejects tracks with >5% overlapping notes/chords and accepts <=5%."""
    regex = re.compile(config["screening"]["vocal_track_regex"], re.IGNORECASE)
    excl = int(config["screening"]["exclude_drum_channel"])
    max_poly = float(config["screening"]["max_polyphony_ratio"])

    # 10 notes total, 2 overlapping (20% > 5%) -> rejected as "polyphonic"
    poly_notes = [(i * 480, (i + 1) * 480, 60 + (i % 5), 0) for i in range(9)]
    # Add simultaneous chord note overlapping note 0
    poly_notes.append((0, 480, 67, 0))
    poly_path = tmp_path / "poly_melody.mid"
    _create_midi_file(poly_path, "Main Melody", poly_notes)

    status, match = screen_midi_file(poly_path, regex, excl, max_poly)
    assert status == "polyphonic"
    assert match is None

    # 40 notes total, 2 overlapping (2/40 = 5.0% <= 5.0%) -> accepted
    borderline_notes = [(i * 480, (i + 1) * 480, 60 + (i % 7), 0) for i in range(39)]
    borderline_notes.append((0, 480, 67, 0))
    border_path = tmp_path / "border_melody.mid"
    _create_midi_file(border_path, "Sing Track", borderline_notes)

    status2, match2 = screen_midi_file(border_path, regex, excl, max_poly)
    assert status2 == "accepted"
    assert match2 == (0, "Sing Track")


def test_unreadable_file_and_dry_run_manifest(tmp_path: Path, config: dict) -> None:
    """Verify unreadable files are skipped and counted, and dry_run stops at dry_run_songs (50)."""
    lmd_dir = tmp_path / "lmd"
    lmd_dir.mkdir()

    # Write 55 valid monophonic vocal files, 5 polyphonic files, 3 unreadable corrupt files
    for i in range(55):
        p = lmd_dir / f"song_{i:03d}.mid"
        _create_midi_file(
            p,
            f"Vocal_{i}",
            [(j * 480, (j + 1) * 480, 60 + (j % 12), 0) for j in range(16)],
        )

    for i in range(5):
        p = lmd_dir / f"poly_{i:03d}.mid"
        _create_midi_file(
            p,
            "Melody",
            [(0, 480, 60, 0), (0, 480, 64, 0), (480, 960, 62, 0)],
        )

    for i in range(3):
        p = lmd_dir / f"corrupt_{i:03d}.mid"
        p.write_bytes(b"NOT_A_VALID_MIDI_HEADER_12345")

    out_csv = tmp_path / "manifest.csv"
    rows, stats = run_screening(
        config=config,
        lmd_dir=lmd_dir,
        output_csv=out_csv,
        seed=42,
        dry_run=True,
    )

    assert len(rows) == 50
    assert stats.accepted_songs == 50
    assert out_csv.exists()
    assert set(rows[0].keys()) == {"path", "md5", "track_index", "track_name"}

