"""Tests for the right-song score on small made-up data."""

import numpy as np

from src import right_song as rs

SONGS = np.array(["A", "A", "B", "C"])


def test_right_song_counts_any_window_of_the_song_and_shares_ties():
    scores = np.array(
        [
            [0.5, 0.9, 0.1, 0.1],  # another window of song A wins
            [0.1, 0.9, 0.9, 0.1],  # tie between song A and song B
            [0.9, 0.1, 0.2, 0.1],  # wrong song
            [0.1, 0.1, 0.1, 0.9],  # the true original
        ]
    )
    assert rs.right_song_expected(scores, SONGS).tolist() == [1.0, 0.5, 0.0, 1.0]


def test_score_set_reports_both_metrics_by_edit():
    ed = np.eye(4, dtype=np.float32)
    cnn = ed[[1, 0, 2, 3]]  # windows 0 and 1 pick each other
    edits = np.array(["remove", "remove", "switch", "switch"])
    s = rs.score_set(ed, cnn, SONGS, edits, n_resamples=50)
    assert s["exact window"]["cnn"]["point_estimate"] == 0.5
    assert s["right song"]["cnn"]["point_estimate"] == 1.0
    assert s["right song"]["gap"]["point_estimate"] == 0.0
    assert s["exact window"]["by_edit"]["remove"]["gap"]["point_estimate"] == 1.0
    assert "| clean | right song | switch | 2 |" in rs.report({"clean": s})
