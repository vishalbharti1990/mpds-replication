"""Tests for Phase 2 step 2 on made-up data."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from src import harder_copies as hc

CONFIG = {"rendering": {"height": 128, "width": 320, "time_scale": 10.0}}


def fill(per_bar):
    """A window from 8 lists of (length, pitch)."""
    out = []
    for b, bar in enumerate(per_bar):
        t = 4.0 * b
        for d, p in bar:
            out.append({"onset": t, "duration": d, "pitch": p})
            t += d
    return out


def random_window(rng, low=50, high=80):
    """Notes with and without rests between them."""
    bars = []
    for _ in range(8):
        bar, left = [], 4.0
        while left > 0:
            d = min(left, float(rng.choice([0.5, 1.0, 1.5])))
            bar.append((d, -1 if rng.random() < 0.35 else int(rng.integers(low, high))))
            left -= d
        bars.append(bar)
    return fill(bars)


def frame(n_songs, per_song, first_id, prefix, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_songs):
        for k in range(per_song):
            w = random_window(rng)
            rows.append({"window_id": first_id + len(rows), "song_id": f"{prefix}{s}", "start_bar": 4 * k,
                         "orig_elements": w, "plag_elements": w[1:], "method": "remove", "k": 1})  # fmt: skip
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def world():
    test, val = frame(8, 5, 100000, "t", 1), frame(10, 5, 200000, "v", 2)
    chosen = hc.choose_queries(test, val, n=30)
    return test, val, chosen, hc.build_all(test, val, chosen)


def test_all_copies_pass_the_independent_checks(world):
    test, val, chosen, copies = world
    assert chosen["enough"] and len(copies) == 30 * 16
    checks = hc.check_copies(copies, test, val, chosen)
    assert all(c["passed"] for c in checks.values()), checks
    assert (copies["skipped"] == "").mean() > 0.8


def test_queries_are_spread_across_songs(world):
    test, _, chosen, _ = world
    per_song = test[test["window_id"].isin(chosen["queries"])]["song_id"].value_counts()
    assert len(set(chosen["queries"])) == 30 and per_song.max() - per_song.min() <= 1


def test_same_seed_gives_the_same_copies(world):
    test, val, chosen, copies = world
    assert hc.choose_queries(test, val, n=30) == chosen
    pd.testing.assert_frame_equal(hc.build_all(test, val, chosen), copies)


def tamper(row, change):
    row = copy.deepcopy(row)
    change(row["elements"])
    return row


@pytest.mark.parametrize("name", hc.CONDITIONS)
def test_checker_catches_a_wrong_copy(world, name):
    test, val, _, copies = world
    originals, hosts = test.set_index("window_id"), val.set_index("window_id")
    row = copies[(copies["condition"] == name) & (copies["skipped"] == "")].iloc[0].to_dict()
    w = hc.as_window(originals.loc[row["window_id"], "orig_elements"])
    control = hc.as_window(originals.loc[row["window_id"], "plag_elements"])
    host = hc.as_window(hosts.loc[row["host_window_id"], "orig_elements"]) if row["host_window_id"] >= 0 else None
    assert hc.problem(row, w, control, host) == ""
    for i in (1, len(row["elements"]) - 2):  # one wrong pitch anywhere

        def wrong_pitch(e, i=i):
            e[i]["pitch"] = 1 if e[i]["pitch"] != 1 else 2

        assert hc.problem(tamper(row, wrong_pitch), w, control, host)
    assert hc.problem(tamper(row, lambda e: e.pop()), w, control, host)


def test_bars_must_fill_four_beats():
    good = fill([[(2.0, 60), (2.0, -1)]] * 8)
    assert hc.bars_filled(good)
    short = fill([[(2.0, 60), (2.0, -1)]] * 7 + [[(2.0, 60), (1.0, -1)]])
    long = fill([[(2.0, 60), (3.0, -1)]] + [[(4.0, 60)]] * 7)
    assert not hc.bars_filled(short) and not hc.bars_filled(long)
    assert not hc.bars_filled(good[2:])


def test_filter_counts_and_stop(world):
    test, val, *_ = world
    test = test.copy()
    test.at[0, "orig_elements"] = test.at[0, "orig_elements"][1:]  # a gap in bar 1
    c = hc.choose_queries(test, val, n=40)
    assert not c["enough"]
    rule = next(r for r in c["query_counts"] if r["after"] == "every bar fills 4 beats")
    assert (rule["windows_removed"], rule["songs_removed"]) == (1, 0)


def test_level_counts():
    assert [hc.level_count(8, p) for p in hc.LEVELS] == [1, 2, 4]
    assert [hc.level_count(30, p) for p in hc.LEVELS] == [3, 8, 15]


def test_key_change_near_the_edge_picks_the_direction_that_fits_or_skips():
    high = fill([[(2.0, 126), (2.0, 100)]] * 8)
    for wid in range(20):
        assert hc.key_plan(high, wid) == {2: -2, 5: -5}
    wide = fill([[(2.0, 0), (2.0, 127)]] * 8)
    assert hc.key_plan(wide, 1) == {}
    rows = hc.build_query(wide, wide[1:], "remove", 1, 1, None, None, {})
    skipped = {r["condition"]: r["skipped"] for r in rows if r["skipped"]}
    assert {"key_2", "key_5", "combined", "partial_2", "partial_4_moved"} <= set(skipped) and "pitch_10" not in skipped


def test_rhythm_absorbs_and_does_not_move_later_notes():
    w = fill([[(1.0, 60), (1.0, -1), (1.0, 62), (1.0, 64)]] * 8)
    out, absorbed = hc.change_rhythm(w, {0: 1.5})
    assert (out[0]["duration"], out[1]["onset"], out[1]["duration"]) == (1.5, 1.5, 0.5)
    assert absorbed == [1] and out[2:] == w[2:]
    out, absorbed = hc.change_rhythm(w, {2: 0.5})  # the next note starts earlier and ends in place
    assert (out[3]["onset"], out[3]["duration"]) == (2.5, 1.5) and absorbed == [3] and out[4:] == w[4:]
    assert hc.change_rhythm(w, {0: 2.0}) is None  # would use up the whole rest
    assert hc.change_rhythm(w, {31: 0.5}) is None  # nothing after the last note to absorb


def test_time_shift_adds_one_rest_and_cuts():
    w = fill([[(3.0, 60), (1.0, 62)]] * 8)
    out, ch = hc.shift_time(w, 2.0)
    assert out[0] == {"onset": 0.0, "duration": 2.0, "pitch": -1}
    assert ch["cut"] == [15] and ch["shortened"] == [14] and ch["notes_cut"] == 1
    assert out[-1]["onset"] + out[-1]["duration"] == 32.0
    with pytest.raises(hc.Skip):
        hc.shift_time(fill([[(4.0, -1)]] * 7 + [[(3.0, -1), (1.0, 60)]]), 2.0)


def test_moved_partial_has_the_same_bars_and_host(world):
    *_, copies = world
    for _, g in copies[copies["skipped"] == ""].groupby("window_id"):
        rows = {r["condition"]: r for r in g.to_dict("records")}
        if "partial_4_moved" not in rows:
            continue
        a, b = rows["partial_4"], rows["partial_4_moved"]
        ca, cb = json.loads(a["changes"]), json.loads(b["changes"])
        assert a["host_window_id"] == b["host_window_id"] and ca["from_bar"] == cb["from_bar"]
        assert cb["to_bar"] != ca["to_bar"]


def test_distances_and_report(world, tmp_path):
    test, val, chosen, copies = world
    d = hc.distances(copies, test)
    key = d[(d["tokens"] == "pitch steps") & (d["condition"].isin(["key_2", "key_5"]))]
    assert (key["edits_original"] == 0).all()
    shift = d[(d["tokens"] == "raw notes") & (d["condition"] == "shift_0.5")]
    assert (shift["edits_original"] >= 1).all()
    pitch = d[(d["tokens"] == "raw notes") & (d["condition"] == "pitch_10")]
    notes = {r.window_id: len(hc.note_ids(r.orig_elements)) for r in test.itertuples()}
    assert all(e <= hc.level_count(notes[w], 10) for w, e in zip(pitch["window_id"], pitch["edits_original"]))
    s = hc.summarize(copies, d, test, CONFIG)
    assert len(s["conditions"]) == 16 and all(c["same_picture"] == 0 for c in s["conditions"] if c["condition"].startswith("key"))
    text = hc.report(chosen, s, hc.check_copies(copies, test, val, chosen))
    assert "partial_4_moved" in text and "nan" not in text.lower()
    hc.plot_examples(copies, test, hc.choose_examples(copies), hc.CONDITIONS[12:], tmp_path / "x.png", CONFIG)
    assert (tmp_path / "x.png").stat().st_size > 0


def test_copies_survive_saving(world, tmp_path):
    test, val, chosen, copies = world
    copies.to_parquet(tmp_path / "c.parquet", index=False)
    back = pd.read_parquet(tmp_path / "c.parquet")
    assert all(c["passed"] for c in hc.check_copies(back, test, val, chosen).values())


def test_moved_bars_with_midi_tick_timing_are_not_false_alarms():
    """With 480 ticks per beat, the first checker could round the same time in two ways."""
    rng = np.random.default_rng(0)

    def ticks(per_beat):
        bars = []
        for _ in range(8):
            cuts = sorted({0, *map(int, rng.integers(1, 4 * per_beat, 6))})
            bars.append([((b - a) / per_beat, int(rng.integers(50, 80))) for a, b in zip(cuts, [*cuts[1:], 4 * per_beat])])
        return hc.as_window(fill(bars))

    for i in range(400):
        per_beat = (96, 120, 384, 480)[i % 4]
        w, host = ticks(per_beat), ticks(per_beat)
        start = hc.span_plan(w, i)[4]
        to = hc.moved_start(host, start, i)
        row = {
            "condition": "partial_4_moved", "elements": hc.paste_bars(w, host, 4, start, to),
            "changes": json.dumps({"bars": 4, "from_bar": start, "to_bar": to}),
        }  # fmt: skip
        assert hc.problem(row, w, w, host) == ""
        late = copy.deepcopy(row)
        late["elements"][0]["duration"] += 0.001
        assert hc.problem(late, w, w, host)
