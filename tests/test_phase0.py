"""Unit tests for Phase 0 stratified sample selection (`src/phase0.py`)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.model import load_config
from src.phase0 import (
    build_aligned_diff_table,
    build_window_feature_views,
    compute_roundtrip_report,
    compute_step6_stats,
    generate_step5_suite,
    inspect_raw_midi_tracks,
    replay_song_segmentation,
    select_phase0_sample,
)


@pytest.fixture(scope="module")
def config() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    return load_config(cfg_path)


def test_select_phase0_sample_stratified(tmp_path: Path, config: dict) -> None:
    """Verify 12 distinct songs (3 windows each) are selected deterministically across all 5 categories."""
    res_dir = tmp_path / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(config)
    cfg["paths"]["results_dir"] = str(res_dir)

    manifest_rows = []
    ext_rows = []
    win_rows = []
    splits_test: list[int] = []
    splits_train: list[int] = []
    wid = 0

    for s_idx in range(14):
        sid = f"song_{s_idx:02d}"
        manifest_rows.append(
            {
                "path": f"/tmp/{sid}.mid",
                "md5": sid,
                "track_index": 0,
                "track_name": f"Vocal_{s_idx}",
            }
        )
        # Songs 0 & 1: identical pitch contour (near-duplicate pair)
        # Songs 2 & 3: 3/4 time signature
        ts_num, ts_den = (3, 4) if s_idx in (2, 3) else (4, 4)
        for b in range(16):
            for q in range(4):
                pitch = 60 + ((b + q) % 7) if s_idx in (0, 1) else 55 + ((s_idx + b + q) % 12)
                ext_rows.append(
                    {
                        "song_id": sid,
                        "bar_idx": b,
                        "ts_num": ts_num,
                        "ts_den": ts_den,
                        "onset_q": float(q),
                        "R": 1.0,
                        "pitch": pitch,
                    }
                )
        for w in range(3):
            if s_idx in (4, 5):
                # High-rest windows (~75% rests)
                elems = [
                    {"onset": float(i), "duration": 1.0, "pitch": -1 if i < 6 else 60 + i}
                    for i in range(8)
                ]
            elif s_idx == 6:
                elems = [{"onset": 0.0, "duration": 0.05, "pitch": 62}]
            elif s_idx == 7:
                elems = [{"onset": 0.0, "duration": 6.0, "pitch": 64}]
            else:
                elems = [{"onset": float(i), "duration": 1.0, "pitch": 60 + i} for i in range(6)]
            win_rows.append(
                {"window_id": wid, "song_id": sid, "start_bar": w * 4, "elements": elems}
            )
            if s_idx >= 8:
                splits_test.append(wid)
            else:
                splits_train.append(wid)
            wid += 1

    pd.DataFrame(manifest_rows).to_csv(res_dir / "manifest.csv", index=False)
    pd.DataFrame(ext_rows).to_parquet(res_dir / "extracted_elements.parquet", index=False)
    pd.DataFrame(win_rows).to_parquet(res_dir / "windows.parquet", index=False)
    (res_dir / "splits.json").write_text(
        json.dumps({"window_ids": {"train": splits_train, "val": [], "test": splits_test}}),
        encoding="utf-8",
    )

    out_json = res_dir / "phase0" / "sample_ids.json"
    p1 = select_phase0_sample(cfg, seed=42, results_dir=res_dir, output_json=out_json)
    p2 = select_phase0_sample(cfg, seed=42, results_dir=res_dir, output_json=out_json)

    assert out_json.exists()
    assert p1 == p2
    assert p1["num_songs"] == 12
    assert p1["total_windows"] == 36

    song_ids = [s["song_id"] for s in p1["songs"]]
    assert len(set(song_ids)) == 12
    for s in p1["songs"]:
        assert len(s["window_ids"]) == 3

    cats = pd.Series([s["category"] for s in p1["songs"]]).value_counts().to_dict()
    assert cats == {
        "random_test": 4,
        "near_duplicate": 2,
        "meter_3_4_or_2_4": 2,
        "high_rest": 2,
        "extreme_duration": 2,
    }


def test_inspect_raw_midi_tracks(tmp_path: Path) -> None:
    """Verify Step 1 raw MIDI inspection extracts tracks, drum flags, TS/tempo bars, and timings."""
    mido = pytest.importorskip("mido")

    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    # Track 0: tempo (120 BPM) + 4/4 at tick 0, then 3/4 + 90 BPM at bar 2 (tick 1920)
    t_meta = mido.MidiTrack()
    t_meta.append(mido.MetaMessage("track_name", name="TempoMap", time=0))
    t_meta.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    t_meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    t_meta.append(mido.MetaMessage("time_signature", numerator=3, denominator=4, time=1920))
    t_meta.append(mido.MetaMessage("set_tempo", tempo=666667, time=0))
    mid.tracks.append(t_meta)

    # Track 1: Vocal melody on channel 0 (1-indexed ch 1), 2 quarter notes starting at tick 0
    t_vox = mido.MidiTrack()
    t_vox.append(mido.MetaMessage("track_name", name="Lead Vocal", time=0))
    t_vox.append(mido.Message("program_change", channel=0, program=52, time=0))
    t_vox.append(mido.Message("note_on", channel=0, note=60, velocity=90, time=0))
    t_vox.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=480))
    t_vox.append(mido.Message("note_on", channel=0, note=67, velocity=95, time=0))
    t_vox.append(mido.Message("note_off", channel=0, note=67, velocity=0, time=480))
    mid.tracks.append(t_vox)

    # Track 2: Drums on channel 9 (1-indexed ch 10)
    t_drum = mido.MidiTrack()
    t_drum.append(mido.MetaMessage("track_name", name="Drums", time=0))
    t_drum.append(mido.Message("note_on", channel=9, note=36, velocity=100, time=0))
    t_drum.append(mido.Message("note_off", channel=9, note=36, velocity=0, time=240))
    mid.tracks.append(t_drum)

    midi_path = tmp_path / "synthetic_step1.mid"
    mid.save(str(midi_path))

    info = inspect_raw_midi_tracks(midi_path, chosen_track_index=1, chosen_track_name="Lead Vocal")
    tdf = info["tracks_df"]
    mdf = info["meta_df"]

    assert info["chosen_track_index"] == 1
    assert info["ticks_per_beat"] == 480
    assert len(tdf) == 3
    assert bool(tdf.loc[tdf["track_index"] == 1, "is_chosen"].iloc[0]) is True
    assert bool(tdf.loc[tdf["track_index"] == 2, "is_drum"].iloc[0]) is True
    assert int(tdf.loc[tdf["track_index"] == 1, "note_count"].iloc[0]) == 2
    assert int(tdf.loc[tdf["track_index"] == 1, "pitch_min"].iloc[0]) == 60
    assert int(tdf.loc[tdf["track_index"] == 1, "pitch_max"].iloc[0]) == 67

    # 2 quarter notes at 120 BPM => 1.0 sec total
    assert info["duration_sec"] == pytest.approx(1.0, abs=0.01)

    # TS & tempo changes at tick 1920 fall on bar 2 (bar_idx=1)
    bar2_events = mdf[mdf["tick"] == 1920]
    assert set(bar2_events["event_type"].tolist()) == {"time_signature", "tempo"}
    assert (bar2_events["bar_num"] == 2).all()


def test_roundtrip_extraction_report_and_rebuild(tmp_path: Path) -> None:
    """Verify Step 2 round-trip matching and MIDI rebuild detect exact match and dropped notes."""
    mido = pytest.importorskip("mido")

    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    t_meta = mido.MidiTrack()
    t_meta.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    t_meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    mid.tracks.append(t_meta)

    t_vox = mido.MidiTrack()
    t_vox.append(mido.MetaMessage("track_name", name="Melody", time=0))
    # Bar 0: C4 (0..1q), rest (1..2q), E4 (2..3q), G4 (3..4q)
    t_vox.append(mido.Message("note_on", channel=0, note=60, velocity=90, time=0))
    t_vox.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=480))
    t_vox.append(mido.Message("note_on", channel=0, note=64, velocity=90, time=480))
    t_vox.append(mido.Message("note_off", channel=0, note=64, velocity=0, time=480))
    t_vox.append(mido.Message("note_on", channel=0, note=67, velocity=90, time=0))
    t_vox.append(mido.Message("note_off", channel=0, note=67, velocity=0, time=480))
    # Bar 2 (bar 1 empty!): A4 (8..9q)
    t_vox.append(mido.Message("note_on", channel=0, note=69, velocity=90, time=1920))
    t_vox.append(mido.Message("note_off", channel=0, note=69, velocity=0, time=480))
    mid.tracks.append(t_vox)

    midi_path = tmp_path / "rt_orig.mid"
    mid.save(str(midi_path))
    info = inspect_raw_midi_tracks(midi_path, chosen_track_index=1, chosen_track_name="Melody")

    # Simulate extracted_elements.parquet skipping empty bar 1
    ext_df = pd.DataFrame(
        [
            {"song_id": "s1", "bar_idx": 0, "ts_num": 4, "ts_den": 4, "onset_q": 0.0, "R": 1.0, "pitch": 60},
            {"song_id": "s1", "bar_idx": 0, "ts_num": 4, "ts_den": 4, "onset_q": 1.0, "R": 1.0, "pitch": -1},
            {"song_id": "s1", "bar_idx": 0, "ts_num": 4, "ts_den": 4, "onset_q": 2.0, "R": 1.0, "pitch": 64},
            {"song_id": "s1", "bar_idx": 0, "ts_num": 4, "ts_den": 4, "onset_q": 3.0, "R": 1.0, "pitch": 67},
            {"song_id": "s1", "bar_idx": 2, "ts_num": 4, "ts_den": 4, "onset_q": 0.0, "R": 1.0, "pitch": 69},
        ]
    )

    rebuilt_path = tmp_path / "rt_rebuilt.mid"
    rep = compute_roundtrip_report(info, ext_df, tol_q=0.05, rebuilt_midi_path=rebuilt_path)

    assert rebuilt_path.exists()
    assert rep["raw_notes"] == 4
    assert rep["extracted_notes"] == 4
    assert rep["extracted_rests"] == 1
    assert rep["matched"] == 4
    assert rep["missing"] == 0
    assert rep["extra"] == 0
    assert rep["max_onset_shift_q"] == 0.0
    assert rep["first_note_shift_q"] == 0.0
    assert rep["raw_polyphony_pct"] == 0.0

    # Drop one note from extracted elements -> verify missing == 1
    rep_drop = compute_roundtrip_report(info, ext_df.iloc[:-1].copy(), tol_q=0.05)
    assert rep_drop["matched"] == 3
    assert rep_drop["missing"] == 1
    assert rep_drop["extra"] == 0


def test_replay_song_segmentation_filters_and_duplicates(config: dict) -> None:
    """Verify Step 3 segmentation replay detects kept, rest-dropped, and duplicate 8-bar windows."""
    rows = []
    # 16 bars in 3/4 (nominal 3.0q, scale 4/3):
    # - bars 0..3: identical motif A
    # - bars 4..7: identical motif A (so window 0 = bars 0..7)
    # - bars 8..11: identical motif A (window 1 = bars 4..11 -> duplicate of window 0!)
    # - bars 12..15: all rests (window 2 = bars 8..15 still <=80% rests; test 20 bars)
    for b in range(12):
        rows.append({"song_id": "dup_song", "bar_idx": b, "ts_num": 3, "ts_den": 4, "onset_q": 0.0, "R": 1.5, "pitch": 60})
        rows.append({"song_id": "dup_song", "bar_idx": b, "ts_num": 3, "ts_den": 4, "onset_q": 1.5, "R": 1.5, "pitch": 64})
    for b in range(12, 20):
        rows.append({"song_id": "dup_song", "bar_idx": b, "ts_num": 3, "ts_den": 4, "onset_q": 0.0, "R": 3.0, "pitch": -1})

    df = pd.DataFrame(rows)
    res = replay_song_segmentation(df, config)
    flog = res["filter_log_df"]
    badf = res["bar_audit_df"]

    assert res["pickup_dropped"] is False
    assert res["n_scaled_bars"] == 20
    assert res["tail_unused_bars"] == 0
    assert all(x == pytest.approx(4.0 / 3.0, abs=1e-3) for x in badf["scale_factor"])
    # Windows at start_pos = 0 (kept), 4 (dup of 0), 8 (kept: 50% rests), 12 (dropped: 100% rests)
    assert flog["status"].tolist() == ["kept", "dropped_duplicate", "kept", "dropped_rest"]
    assert int(flog.loc[1, "dup_of_pos"]) == 0


def test_build_window_feature_views_c1_diff(config: dict) -> None:
    """Verify Step 4 computes CNN image, 0.01q vs 0.1q C1 diffs, intervals, and 3-grams."""
    # Note 0: exact 1.0q (unchanged); Note 1: 0.3333q (0.33 in 0.01q vs 0.3 in 0.1q -> changed!)
    # Rest: 0.0014q (0.00 in 0.01q vs 0.0 in 0.1q); Note 2: 0.5q
    elems = [
        {"onset": 0.0, "duration": 1.0, "pitch": 60},
        {"onset": 1.0, "duration": 0.3333, "pitch": 64},
        {"onset": 1.3333, "duration": 0.0014, "pitch": -1},
        {"onset": 1.3347, "duration": 0.5, "pitch": 67},
    ]
    v = build_window_feature_views(elems, config)
    assert v["image"].shape == (128, 320)
    assert v["lit_pixels"] > 0
    assert v["tokens_001"][1] == (64, 0.33)
    assert v["tokens_01"][1] == (64, 0.3)
    assert 1 in v["c1_changed_idx"]
    assert v["tokens_pitch_only"] == [60, 64, -1, 67]
    assert v["intervals"] == [4, 3]
    assert v["unique_ngrams_001"] == 2
    assert v["unique_ngrams_01"] == 2


def test_generate_step5_suite_and_diff_table() -> None:
    """Verify Step 5 builds 16 generator×severity pairs + 1 E7 transpose pair with valid diffs."""
    elems = [
        {"onset": float(i * 2), "duration": 2.0, "pitch": 60 + (i % 7)}
        for i in range(16)
    ]
    suite = generate_step5_suite(elems, seed=42)
    assert len(suite) == 17  # 4 methods * 4 bands + 1 transpose
    for row in suite:
        assert row["n_removed_orig"] > 0 or row["n_added_plag"] > 0

    rem_k1 = next(r for r in suite if r["method"] == "remove" and r["band"] == "k1")
    diff_df = build_aligned_diff_table(rem_k1["orig_elements"], rem_k1["plag_elements"])
    assert (diff_df["op"] != "=").sum() >= 1

    tr_row = next(r for r in suite if r["method"] == "transpose")
    assert tr_row["k"] >= 1
    # Every pitch moves up 3 semitones, but the distance is 11, not 16 (one edit per note). The melody
    # repeats the scale 60..66, so most moved notes match an original note a few places later.
    assert tr_row["edit_dist_pitch"] == 11


def test_compute_step6_stats_small(config: dict) -> None:
    """Verify Step 6 computes full summary, C1 rounding %, V5.7 edit df, and NN distances."""
    ext_rows = []
    win_rows = []
    for s_idx in range(4):
        sid = f"s{s_idx}"
        for b in range(8):
            ext_rows.append({"song_id": sid, "bar_idx": b, "ts_num": 4, "ts_den": 4, "onset_q": 0.0, "R": 4.0, "pitch": 60 + s_idx})
        elems = [{"onset": float(i * 4), "duration": 4.0 if s_idx != 3 else 3.3333, "pitch": 60 + ((s_idx + i) % 5)} for i in range(8)]
        win_rows.append({"window_id": s_idx, "song_id": sid, "start_bar": 0, "elements": elems})
    splits = {"window_ids": {"train": [], "val": [], "test": [0, 1, 2, 3]}}

    res = compute_step6_stats(pd.DataFrame(ext_rows), pd.DataFrame(win_rows), splits, config, sample_edit_n=4, seed=42)
    s = res["summary"]
    assert s["num_kept_windows"] == 4
    assert s["num_test_windows"] == 4
    assert s["global_c1_changed_pct"] > 0.0
    assert len(res["edit_box_df"]) == 4 * 16
    assert len(res["nn_any_dist"]) == 4
    assert len(res["nn_diff_song_dist"]) == 4
