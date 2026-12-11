"""Unit tests for M2 (`src/data/extract.py`) acceptance criteria."""

from __future__ import annotations

from pathlib import Path

import music21
import pandas as pd
import pytest

from src.data.extract import (
    extract_song_elements,
    run_extraction,
    summarize_time_signatures,
)
from src.model import load_config


@pytest.fixture(scope="module")
def config() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    return load_config(cfg_path)


def _build_handcrafted_midi(midi_path: Path) -> None:
    """Build a hand-crafted MIDI file:
    - Bar 0 (4/4): C4, D4, E4, F4 (quarter notes, 1.0 qL each)
    - Bar 1 (4/4): G4 (1.0), Rest (1.0), A4 (1.0), B4 (1.0)
    - Bar 2 (3/4): C5 (1.0), D5 (2.0)
    """
    score = music21.stream.Score()
    part = music21.stream.Part()
    part.partName = "Lead Vocal"

    # Measure 1 (4/4): C4 (60), D4 (62), E4 (64), F4 (65)
    m0 = music21.stream.Measure(number=1)
    m0.timeSignature = music21.meter.TimeSignature("4/4")
    for pitch_midi in [60, 62, 64, 65]:
        m0.append(music21.note.Note(pitch_midi, quarterLength=1.0))
    part.append(m0)

    # Measure 2 (4/4): G4 (67), Rest (1.0), A4 (69), B4 (71)
    m1 = music21.stream.Measure(number=2)
    m1.append(music21.note.Note(67, quarterLength=1.0))
    m1.append(music21.note.Rest(quarterLength=1.0))
    m1.append(music21.note.Note(69, quarterLength=1.0))
    m1.append(music21.note.Note(71, quarterLength=1.0))
    part.append(m1)

    # Measure 3 (3/4): C5 (72, 1.0 qL), D5 (74, 2.0 qL)
    m2 = music21.stream.Measure(number=3)
    m2.timeSignature = music21.meter.TimeSignature("3/4")
    m2.append(music21.note.Note(72, quarterLength=1.0))
    m2.append(music21.note.Note(74, quarterLength=2.0))
    part.append(m2)

    score.append(part)
    score.write("midi", fp=str(midi_path))


def test_handcrafted_midi_extraction(tmp_path: Path) -> None:
    """Acceptance test: hand-built MIDI (C-major scale, one rest, one 3/4 bar) produces expected rows."""
    midi_path = tmp_path / "handcrafted_scale.mid"
    _build_handcrafted_midi(midi_path)

    rows = extract_song_elements(
        midi_path=midi_path,
        song_id="test_song_01",
        track_name="Lead Vocal",
        track_index=0,
    )
    df = pd.DataFrame(rows)

    assert list(df.columns) == ["song_id", "bar_idx", "ts_num", "ts_den", "onset_q", "R", "pitch"]
    assert len(df) == 10, f"Expected 10 elements (4 + 4 + 2), got {len(df)}:\n{df}"

    # Verify Bar 0: 4/4, C4(60), D4(62), E4(64), F4(65), onsets [0, 1, 2, 3], R=[1, 1, 1, 1]
    b0 = df[df["bar_idx"] == 0].reset_index(drop=True)
    assert list(b0["ts_num"]) == [4, 4, 4, 4]
    assert list(b0["ts_den"]) == [4, 4, 4, 4]
    assert list(b0["pitch"]) == [60, 62, 64, 65]
    assert b0["onset_q"].tolist() == pytest.approx([0.0, 1.0, 2.0, 3.0], abs=1e-2)
    assert b0["R"].tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0], abs=1e-2)

    # Verify Bar 1: 4/4, G4(67), Rest(-1), A4(69), B4(71)
    b1 = df[df["bar_idx"] == 1].reset_index(drop=True)
    assert list(b1["ts_num"]) == [4, 4, 4, 4]
    assert list(b1["pitch"]) == [67, -1, 69, 71]
    assert b1["onset_q"].tolist() == pytest.approx([0.0, 1.0, 2.0, 3.0], abs=1e-2)
    assert b1["R"].tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0], abs=1e-2)

    # Verify Bar 2: 3/4, C5(72, R=1.0), D5(74, R=2.0)
    b2 = df[df["bar_idx"] == 2].reset_index(drop=True)
    assert list(b2["ts_num"]) == [3, 3]
    assert list(b2["ts_den"]) == [4, 4]
    assert list(b2["pitch"]) == [72, 74]
    assert b2["onset_q"].tolist() == pytest.approx([0.0, 1.0], abs=1e-2)
    assert b2["R"].tolist() == pytest.approx([1.0, 2.0], abs=1e-2)

    # Verify time signature bar summary (2 bars of 4/4, 1 bar of 3/4)
    ts_counts = summarize_time_signatures(df)
    assert ts_counts == {"4/4": 2, "3/4": 1}


def test_run_extraction_writes_parquet(tmp_path: Path, config: dict) -> None:
    """Verify run_extraction reads manifest.csv and outputs extracted_elements.parquet."""
    midi_path = tmp_path / "song_a.mid"
    _build_handcrafted_midi(midi_path)

    manifest_csv = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {
                "path": str(midi_path),
                "md5": "abc123md5",
                "track_index": 0,
                "track_name": "Lead Vocal",
            }
        ]
    ).to_csv(manifest_csv, index=False)

    out_parquet = tmp_path / "extracted.parquet"
    df, ts_counts = run_extraction(
        config=config,
        manifest_csv=manifest_csv,
        output_parquet=out_parquet,
        dry_run=True,
    )

    assert out_parquet.exists()
    loaded = pd.read_parquet(out_parquet)
    assert len(loaded) == 10
    assert list(loaded.columns) == ["song_id", "bar_idx", "ts_num", "ts_den", "onset_q", "R", "pitch"]
    assert ts_counts["4/4"] == 2
    assert ts_counts["3/4"] == 1


def test_multiprocess_extraction_matches_sequential(tmp_path: Path, config: dict) -> None:
    """Verify ProcessPoolExecutor extraction with num_workers=2 matches sequential output."""
    manifest_rows = []
    for i in range(4):
        p = tmp_path / f"song_{i}.mid"
        _build_handcrafted_midi(p)
        manifest_rows.append(
            {
                "path": str(p),
                "md5": f"md5_{i:02d}",
                "track_index": 0,
                "track_name": "Lead Vocal",
            }
        )

    manifest_csv = tmp_path / "manifest_multi.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_csv, index=False)

    df_seq, ts_seq = run_extraction(
        config=config,
        manifest_csv=manifest_csv,
        output_parquet=tmp_path / "seq.parquet",
        num_workers=1,
        log_every=2,
    )
    df_mp, ts_mp = run_extraction(
        config=config,
        manifest_csv=manifest_csv,
        output_parquet=tmp_path / "mp.parquet",
        num_workers=2,
        log_every=2,
    )

    assert ts_seq == ts_mp
    pd.testing.assert_frame_equal(df_seq, df_mp)


