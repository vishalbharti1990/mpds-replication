"""Tests for choosing the lookalike rule, on made-up data."""

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from src import hard_pairs as hp
from src import lookalike_rule as lr
from src import study_mistakes as sm
from test_phase2_step5 import CONFIG, frame, match_table

QUIET = {"log": lambda _: None}


@pytest.fixture(scope="module")
def data():
    df = frame(0, 12, 6, 4, "t")
    base = df.at[6, "orig_elements"]  # song t1
    df.at[30, "orig_elements"] = [{**e, "pitch": e["pitch"] + 4 if e["pitch"] >= 0 else -1} for e in base]  # t5: another key
    df = df.sample(frac=1, random_state=0).reset_index(drop=True)  # songs are not in order
    notes = lr.Notes(hp.Windows(df, match_table((0, 12, "t0", "t2")), CONFIG, pictures=False))
    close = lr.random_levels(notes, 5000)
    return notes, close, lr.compare_songs(notes, notes, close, chunk=17, **QUIET), lr.linked_table(notes, notes)


def song(notes, name):
    return notes.songs.tolist().index(name)


def test_song_pairs_agree_with_a_plain_version(data):
    notes, close, songs, _ = data
    full = {m: notes.compare(m, slice(None), notes) for m in (*lr.MEASURES, "picture")}
    for i in range(len(notes.songs)):
        for j in range(len(notes.songs)):
            block = np.ix_(notes.song == i, notes.song == j)
            for m in lr.MEASURES:
                assert songs[f"best_{m}"][i, j] == full[m][block].max()
            for w in lr.WAYS:
                assert np.array_equal(songs[f"close_{w}"][notes.song == i, j], (full[w][block] > close[w]).sum(axis=1))
    assert full["raw"][3, 5] == pytest.approx(notes.pair("raw", 3, 5))


def test_picture_overlap_is_the_step_1_measure(data):
    notes = data[0]
    got = notes.compare("picture", slice(0, 10), notes)
    cells = [sm.picture_cells(notes.windows.originals[r], CONFIG) for r in notes.rows]
    for i in range(10):
        for j in range(len(notes)):
            assert got[i, j] == pytest.approx(sm.overlap(cells[i], cells[j]), abs=1e-6)


def test_the_same_tune_in_another_key_leaves_out_the_whole_song_pair(data):
    notes, _, songs, linked = data
    a, b = song(notes, "t1"), song(notes, "t5")
    assert songs["best_steps"][a, b] == 1.0 and songs["best_pitch"][a, b] < 0.8
    out = lr.left_out(songs, linked, 0.8)
    assert out[a, b] and out[b, a]
    assert out[song(notes, "t0"), song(notes, "t2")] and out.diagonal().all()  # listed match, same song
    assert not out.all()


def test_examples_sit_in_their_level_and_show_the_best_windows(data):
    notes, _, songs, linked = data
    levels = ((0.4, 1.01), (0.2, 0.4))
    ex = lr.choose_examples(notes, notes, songs, linked, levels)
    assert ex["label"].str[0].value_counts()["B"] == 5
    for r in ex.itertuples(index=False):
        i, j = song(notes, r.song_a), song(notes, r.song_b)
        assert r.low <= lr.closest(songs)[i, j] + 1e-6 < r.high + 1e-6
        assert getattr(r, r.highest_on) == pytest.approx(songs[f"best_{r.highest_on}"][i, j], abs=1e-6)
        assert not linked[i, j]
    for _, part in ex.groupby("low"):
        used = part["song_a"].tolist() + part["song_b"].tolist()
        assert len(used) == len(set(used))
    assert ex.equals(lr.choose_examples(notes, notes, songs, linked, levels))


def test_counts_agree_with_a_plain_version(data):
    notes, close, songs, linked = data
    table = lr.window_table(notes, songs, linked, k=3).set_index("cutoff")
    pairs = lr.song_pair_table(songs, linked).set_index("cutoff")
    assert pairs["any"].is_monotonic_increasing
    for cutoff in (0.8, 0.45):
        allowed = ~lr.left_out(songs, linked, cutoff)[notes.song][:, notes.song]
        assert table.loc[cutoff, "3+ windows left"] == (allowed.sum(axis=1) >= 3).sum()
        for w in lr.WAYS:
            near = notes.compare(w, slice(None), notes) > close[w]
            assert table.loc[cutoff, f"3+ close: {lr.WAY_NAMES[w]}"] == ((near & allowed).sum(axis=1) >= 3).sum()


def test_sampled_pairs_are_lookalikes_from_allowed_songs(data):
    notes, _, songs, linked = data
    pairs = lr.sample_pairs(notes, songs, linked, 0.8, n=20, k=4)
    out = lr.left_out(songs, linked, 0.8)
    assert pairs.groupby("way").size().to_dict() == {"raw": 20, "pitch": 20, "picture": 20, "random": 20}
    assert not out[notes.song[pairs["i"]], notes.song[pairs["j"]]].any()
    for r in pairs[pairs["way"] != "random"].itertuples(index=False):
        sims = np.where(out[notes.song[r.i]][notes.song], -1, notes.compare(r.way, slice(r.i, r.i + 1), notes)[0])
        assert sims[r.j] == np.sort(sims)[::-1][r.rank - 1]
    assert len({tuple(g["i"]) for _, g in pairs.groupby("way")}) == 1


class Fake(nn.Module):
    def forward_branch(self, x):
        return x.flatten(1)

    def forward_head(self, a, b):
        return (a * b).sum(1, keepdim=True) - 40.0


def test_scores_belong_to_their_pairs_and_the_most_mistakes_win(data, tmp_path):
    notes, _, songs, linked = data
    pairs = lr.sample_pairs(notes, songs, linked, 0.8, n=20, k=4)
    pairs["logit"] = lr.score_pairs(Fake(), notes, pairs, torch.device("cpu"), batch=7, **QUIET)
    for r in pairs.itertuples(index=False):
        a, b = notes.columns[r.i], notes.columns[r.j]
        assert r.logit == pytest.approx(((a == b) & (a != 255)).sum() - 40)
    table, choice = lr.rank_ways(pairs, 200)
    top = table[table["way"] != "random"].sort_values(["percent", "median score"], ascending=False).iloc[0]
    assert choice["best"] == top["way"] == "picture"
    lr.plot_mistakes(notes.windows, pairs, tmp_path / "m.png", per_way=2)
    lr.plot_examples(notes.windows, notes.windows, lr.choose_examples(notes, notes, songs, linked, ((0.2, 0.4),)), tmp_path / "e.png")
    assert (tmp_path / "m.png").exists() and (tmp_path / "e.png").exists()


def test_report_against_another_split_and_saving(data, tmp_path):
    train, _, songs, _ = data
    df = frame(500, 4, 5, 8, "q")
    df.at[7, "orig_elements"] = train.windows.originals[train.rows[0]]
    test = lr.Notes(hp.Windows(df, match_table((0, 12, "t0", "t2")), CONFIG, pictures=False), train.vocabulary)
    cross = lr.compare_songs(train, test, **QUIET)
    report = lr.test_report(train, test, cross, lr.linked_table(train, test))
    assert report["song pairs"].iloc[0] >= 1 and report["test songs at this level or higher"].is_monotonic_increasing
    lr.save_songs(tmp_path / "s.npz", train, songs)
    again = lr.load_songs(tmp_path / "s.npz", train)
    assert all(np.array_equal(again[k], songs[k]) for k in songs)
    with pytest.raises(ValueError, match="other songs"):
        lr.load_songs(tmp_path / "s.npz", test)


def test_final_lookalikes_agree_with_a_plain_version(data):
    notes, _, songs, linked = data
    out = lr.left_out(songs, linked, 0.65)
    ids = notes.windows.ids[notes.rows]
    for way in lr.WAYS:
        table = lr.final_lookalikes(notes, songs, linked, 0.65, way, k=5, chunk=13)
        assert lr.final_problems(notes, table, 0.65) == []
        full = notes.compare(way, slice(None), notes)
        for i in range(len(notes)):
            options = [j for j in range(len(notes)) if not out[notes.song[i], notes.song[j]]]
            want = sorted(options, key=lambda j: (-full[i, j], j))[:5]
            assert table[table["window_id"] == ids[i]]["other_id"].tolist() == ids[want].tolist()
    pairs = hp.PairSet(notes.windows, "2", table, hp.SEED)
    assert hp.check_epoch(pairs)["problems"] == {}
    broken = table.assign(other_id=table["window_id"])
    assert lr.final_problems(notes, broken, 0.65)


def test_the_coloured_notes_are_the_ones_the_measure_lines_up(data, tmp_path):
    def tune(pitches, length=1.0):
        return [{"onset": i * length, "duration": length, "pitch": p} for i, p in enumerate(pitches)]

    a, moved = tune([60, 62, -1, 64, 65]), tune([65, 67, -1, 69, 70], 2.0)
    assert lr.shared_notes(a, moved, "steps") == {"a": [0, 1, 3, 4], "b": [0, 1, 3, 4], "longest": 4, "rests": 0, "pitches": 4}
    assert lr.shared_notes(a, tune([60, 62, 64, 71]), "pitch")["b"] == [0, 1, 2]
    assert lr.shared_notes(a, tune([60, 62, -1, 71, 72]), "raw") == {"a": [0, 1], "b": [0, 1], "longest": 2, "rests": 1, "pitches": 2}
    notes, _, songs, linked = data
    ex = lr.choose_examples(notes, notes, songs, linked, ((0.2, 0.4),))
    captions = lr.plot_explained(notes.windows, notes.windows, ex, tmp_path / "x.png")
    assert len(captions) == len(ex) and (tmp_path / "x.png").exists()
    assert lr.note_name(60) == "C4"
