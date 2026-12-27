"""Tests for Phase 2 step 1 on small made-up data."""

import numpy as np
import pandas as pd
import pytest

from src import study_mistakes as sm

CONFIG = {"rendering": {"height": 128, "width": 320, "time_scale": 10.0}}


def bar_notes(pitches, start=0.0):
    """One note per bar."""
    return [{"onset": start + 4.0 * i, "duration": 1.0, "pitch": p} for i, p in enumerate(pitches)]


def window(wid, song, start_bar, pitches, plag=None, method="remove"):
    return {
        "window_id": wid, "song_id": song, "start_bar": start_bar, "method": method, "k": 1,
        "orig_elements": bar_notes(pitches), "plag_elements": bar_notes(plag or pitches),
    }  # fmt: skip


@pytest.fixture
def data():
    """Windows 0 and 1 are neighbours in song A. Windows 2 and 3 are other songs."""
    test = pd.DataFrame(
        [
            window(0, "A", 0, [60, 62, 64, 65, 67, 69, 71, 72]),
            window(1, "A", 4, [67, 69, 71, 72, 74, 76, 77, 79]),
            window(2, "B", 0, [40] * 8),
            window(3, "C", 0, [50, 52, 50, 52, 50, 52, 50, 52]),
        ]
    )
    cnn = np.array(
        [
            [0.5, 0.9, 0.1, 0.1],  # clear loss to its neighbour
            [0.1, 0.9, 0.1, 0.1],  # right
            [0.1, 0.1, 0.7, 0.7],  # tie
            [0.8, 0.6, 0.8, 0.2],  # two tied wrong picks, true original 4th
        ],
        dtype=np.float32,
    )
    ed = np.eye(4, dtype=np.float32)
    sim = np.array(
        [[1, 0.5, 0, 0.1], [0.5, 1, 0, 0], [0, 0, 1, 0], [0.1, 0, 0, 1]], dtype=np.float32
    )
    return test, ed, cnn, sim


def test_status_rank_and_picks(data):
    q, p = sm.study(*data, CONFIG)
    assert q["cnn_status"].tolist() == ["loss", "right", "tie", "loss"]
    assert q["cnn_rank"].tolist() == ["2nd", "", "tied 1st", "3rd-5th"]
    assert q["cnn_top1"].tolist() == [0.0, 1.0, 0.5, 0.0]
    assert set(q["ed_status"]) == {"right"}
    last = p[p["window_id"] == 3]
    assert last["pick_window_id"].tolist() == [0, 2]
    assert last["weight"].tolist() == [0.5, 0.5]
    assert not (p["method"] == "ed").any()


def test_any_window_of_the_song_counts(data):
    q, _ = sm.study(*data, CONFIG)
    assert q["cnn_song_top1"].tolist() == [1.0, 1.0, 0.5, 0.0]


def test_shares_four_bars_needs_matching_notes(data):
    rows = data[0].to_dict("records")
    assert sm.shares_four_bars(rows[0], rows[1]) and sm.shares_four_bars(rows[1], rows[0])
    assert not sm.shares_four_bars(rows[0], rows[2])
    changed = dict(rows[1], orig_elements=bar_notes([68, 69, 71, 72, 74, 76, 77, 79]))
    assert not sm.shares_four_bars(rows[0], changed)
    assert not sm.shares_four_bars(rows[0], dict(rows[1], start_bar=8))


def test_picture_overlap():
    a = sm.picture_cells(bar_notes([60, 62]), CONFIG)
    b = sm.picture_cells(bar_notes([60, 64]), CONFIG)
    assert sm.overlap(a, a) == 1.0
    assert sm.overlap(a, b) == pytest.approx(10 / 30)


def test_lookalike_rank_uses_the_middle_of_ties(data):
    _, p = sm.study(*data, CONFIG)
    first = p[p["window_id"] == 0].iloc[0]
    assert first["lookalike_rank"] == 1  # most similar of the three wrong windows
    tied = p[p["window_id"] == 2].iloc[0]  # all three wrong windows equally similar
    assert tied["lookalike_rank"] == 2


def test_weighted_median():
    assert sm.weighted_median(np.array([3.0, 1.0, 2.0]), np.ones(3)) == 2.0
    assert sm.weighted_median(np.array([1.0, 3.0]), np.ones(2)) == 2.0
    assert sm.weighted_median(np.array([1.0, 3.0]), np.array([2.0, 1.0])) == 1.0


def test_rank_labels_and_note_bins():
    assert [sm.rank_label(h) for h in (0, 1, 2, 4, 5, 9, 10)] == [
        "tied 1st", "2nd", "3rd-5th", "3rd-5th", "6th-10th", "6th-10th", "11th or lower"]  # fmt: skip
    assert [sm.note_bin(n) for n in (1, 7, 8, 16, 31, 46)] == ["1-7", "1-7", "8-15", "16-30", "31-45", "46+"]


def test_summary_counts_and_report(data):
    q, p = sm.study(*data, CONFIG)
    s = sm.summarize(q, p, n_resamples=50)
    cnn = s["methods"]["cnn"]
    assert (cnn["clear_losses"], cnn["ties"], cnn["mistakes"]) == (2, 1, 3)
    assert cnn["same_song"]["weighted_queries"] == 1.0
    assert cnn["same_song"]["percent_of_same_song_sharing_4_bars"] == 100.0
    assert cnn["similarity"]["different song"]["weighted_queries"] == 2.0
    assert sum(cnn["true_rank"].values()) == 3
    assert s["overlap_of_mistakes"]["only the CNN wrong"] == 3
    assert s["methods"]["ed"]["similarity"]["all"]["wrong_pick"] is None
    assert "## 7. Who gets what wrong" in sm.report(s)


def test_examples_are_clear_losses_from_different_songs(data, tmp_path):
    q, p = sm.study(*data, CONFIG)
    examples = sm.choose_examples(q, p)
    assert sorted(e["window_id"] for e in examples) == [0, 3]
    assert examples == sm.choose_examples(q, p)
    png = tmp_path / "rolls.png"
    sm.plot_examples(data[0], data[2], examples, png, CONFIG)
    assert png.stat().st_size > 0
    with pytest.raises(FileExistsError):
        sm.plot_examples(data[0], data[2], examples, png, CONFIG)


def test_summary_when_there_are_no_mistakes(data):
    test, ed, _, sim = data
    q, p = sm.study(test, ed, ed, sim, CONFIG)
    s = sm.summarize(q, p, n_resamples=50)
    assert s["methods"]["cnn"]["mistakes"] == 0
    assert "## 1. How many mistakes" in sm.report(s)
