"""Tests for Phase 2 step 5b on made-up data."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from src import hard_pairs as hp
from src import harder_copies as hc
from src import light_edits as le
from src import score_methods as sc
from src import unseen_edits as ue
from src.score_clean_baseline import EDITS
from test_phase2_step5 import CONFIG, CPU, data, frame, melody, pairs  # noqa: F401
from test_retrain_score import Fake

TEST, VAL = frame(7000, 8, 3, 3, "q"), frame(5000, 8, 3, 4, "v")
QUERIES = [int(q) for q in TEST["window_id"] if q not in (7001, 7002)]


@pytest.fixture(scope="module")
def step2():
    rows = []
    for n, q in enumerate(QUERIES):
        w = hc.as_window(TEST.set_index("window_id").at[q, "orig_elements"])
        host = hc.as_window(VAL.at[3 + n % 20, "orig_elements"])
        made = hc.build_query(w, w[1:], "remove", 1, q, host, 5003 + n % 20, {2: 1, 4: 1, 6: 1})
        rows += [{**r, "skipped": ""} for r in made]
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def copies(step2):
    return ue.build_all(TEST, VAL, step2, QUERIES)


def test_every_copy_is_what_its_label_says(copies, step2):
    c = ue.check_copies(copies, TEST, VAL, step2, QUERIES, CONFIG)
    assert c["passed"] and c["enough"], c["problems"]
    assert all(r["built"] == len(QUERIES) for r in c["conditions"]) and "PASS" in ue.copies_report(c)
    again = ue.build_all(TEST, VAL, step2, QUERIES)
    assert again["changes"].tolist() == copies["changes"].tolist()


@pytest.mark.parametrize("condition", ue.CONDITIONS)
def test_the_checker_notices_a_wrong_copy(copies, step2, condition):
    rows = copies.to_dict("records")
    i = next(i for i, r in enumerate(rows) if r["condition"] == condition)
    for change in ({"pitch": 90}, {"onset": 0.07}, {"duration": 0.33}):
        e = [dict(x) for x in rows[i]["elements"]]
        k = next(j for j, x in enumerate(e) if x["pitch"] >= 0 and j > 4)
        e[k] |= {f: v if f == "pitch" else e[k][f] + v for f, v in change.items()}
        bad = pd.DataFrame(rows[:i] + [{**rows[i], "elements": e}] + rows[i + 1 :])
        assert not ue.check_copies(bad, TEST, VAL, step2, QUERIES, CONFIG)["passed"], change


def test_edits_on_a_small_example():
    w = [hc._el(i * 4.0, 4.0, 60 + i) for i in range(8)]
    fast, lost = ue.change_tempo(w, 1 / ue.SPEED)
    assert fast[-1]["onset"] + fast[-1]["duration"] == pytest.approx(25.6) and not lost
    slow, lost = ue.change_tempo(w, ue.SPEED)
    assert [e["onset"] for e in slow] == [0, 5, 10, 15, 20, 25, 30] and slow[-1]["duration"] == 2 and lost == [7]
    more = ue.add_notes(w, [(2, 64)])
    assert len(more) == 9 and more[2] == hc._el(8, 2, 62) and more[3] == hc._el(10, 2, 64) and more[4:] == w[3:]
    short = [hc._el(i * 0.1, 0.1, 60) for i in range(320)]
    assert ue.added_plan(short, 1) == []
    rows = ue.build_query(short, 1, {"pitch_25": {"notes": [[0, 1]]}, "key_5": {"semitones": 5}, "host": 9,
                                     "partial_4": {"bars": 4, "from_bar": 0, "to_bar": 0}}, w)  # fmt: skip
    assert {r["condition"] for r in rows if r["skipped"]} == {"added_10", "added_25"}
    assert abs(ue.octave_plan([hc._el(0, 1, 120)], 1, [0])[0][1]) == 12 and ue.octave_plan([hc._el(0, 1, 120)], 1, [0])[0][1] < 0


def test_too_many_skipped_queries_are_noticed(copies, step2, monkeypatch):
    monkeypatch.setattr(ue, "MAX_SKIPPED", 1)
    bad = copies.copy()
    bad.loc[bad.index[bad["condition"] == "added_10"][:2], "skipped"] = "x"
    c = ue.check_copies(bad, TEST, VAL, step2, QUERIES, CONFIG)
    assert not c["enough"] and "STOP" in ue.copies_report(c)


# --- Training copies ---


def test_new_edits_would_be_found_in_training(copies):
    own = TEST.set_index("window_id")["orig_elements"]
    for r in copies.itertuples(index=False):
        w, copy = hc.as_window(own[r.window_id]), hc.as_window(r.elements)
        if r.condition.startswith("tempo"):
            assert ue.tempo_ratio(copy, w) == pytest.approx(0.8 if r.condition == "tempo_fast" else 1.25, abs=0.01)
            assert ue.tempo_ratio(hc.shift_key(copy, 3), w) is not None
        elif r.condition.startswith("added"):
            assert ue._forbidden(copy, w) == "added notes"
        elif r.condition == "octave_25":
            assert ue.octave_share(copy, w) == pytest.approx(0.25, abs=0.08) and not ue._forbidden(copy, w)


def test_real_training_copies_are_clean_and_octaves_are_counted(data):  # noqa: F811
    train = data[0]
    light = ue.check_light(train, ["remove"] * len(train))
    drawn = ue.check_drawn(pairs(data, "2"), (0, 3), log=lambda _: None)
    assert not light["found"] and not drawn["found"] and "key + partial" in drawn["kinds"]
    assert drawn["all copies"]["copies"] == sum(drawn["kinds"].values())
    assert "PASS" in ue.training_report({"train": light}, drawn)
    with pytest.raises(RuntimeError, match="unknown light edits"):
        ue.check_light(train, ["transpose"] * len(train))


def test_switch_octaves_do_not_stop_but_tempo_does():
    w = [hc._el(i * 2.0, 2.0, p) for i, p in enumerate((60, 72, 64, 65, 67, 69, 71, 74))]
    swapped = [{**e, "pitch": {0: 72, 1: 60}.get(i, e["pitch"])} for i, e in enumerate(w)]
    df = pd.DataFrame({"window_id": [1, 2], "song_id": ["a", "b"], "orig_elements": [w, w], "plag_elements": [swapped, w[1:]]})
    empty = pd.DataFrame(columns=["window_a", "window_b", "song_a", "song_b"])
    out = ue.check_light(hp.Windows(df, empty, CONFIG, pictures=False), ["switch", "remove"])
    assert out["switch"]["with_octave"] == 1 and out["switch"]["notes_affected"] == 25 and not out["found"]
    assert out["all light"]["share_with_octave"] == 50 and out["all light"]["notes_affected_all"] == 12.5
    df.at[1, "plag_elements"] = ue.change_tempo(w, 1.25)[0]
    out = ue.check_light(hp.Windows(df, empty, CONFIG, pictures=False), ["switch", "remove"])
    drawn = {"found": [], "kinds": {"light": 1}, "all copies": ue._octaves([0.0])}
    assert out["found"] and "STOP" in ue.training_report({"train": out}, drawn)


# --- Reading rules ---


@pytest.mark.parametrize("gap, low, other, seen, want", [
    (15, 2, 60, False, "carries over"), (14.99, 5, 60, False, "no clear gain"), (30, -1, 60, False, "no clear gain"),
    (2, 1, 86, False, "no room"), (2, 1, 85, False, "no clear gain"), (-15, -40, 90, False, "FLAG"), (-14.9, -20, 90, False, "no room"),
    (40, 30, 20, True, "seen in training"),
])  # fmt: skip
def test_reading_rules(gap, low, other, seen, want):
    assert want in ue.reading(gap, low, other, seen)


def test_own_levels():
    assert [ue.own_level(x) for x in (100, 85, 84.99, 50, 49.99)] == ["handles it", "handles it", "partly", "partly", "fails"]


# --- Scoring ---


def test_scoring_continues_and_the_report_is_complete(copies, step2, tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "load_cnn", lambda *a: Fake().eval())
    monkeypatch.setattr(sc, "cnn_features", lambda model, w, *a: model.forward_branch(torch.tensor(
        np.array([[len(x), sum(e["pitch"] for e in x), x[0]["pitch"], x[-1]["pitch"]] for x in w]), dtype=torch.float32)).detach())  # fmt: skip
    monkeypatch.setattr(sc, "cnn_scores", lambda model, a, b, *_: -torch.cdist(a, b, p=1).numpy())
    saved, out, said = tmp_path / "saved", tmp_path / "out", []
    ids, w = sc.built(step2, "control")
    f = sc.cnn_features(Fake(), sc.originals(TEST))
    sc.save_cnn(sc.cnn_path(saved, "control"), sc.cnn_scores(None, sc.cnn_features(Fake(), w), f), ids, TEST)
    args = (saved, out, TEST, copies, step2, CONFIG, CPU, torch.device("cpu"))
    ue.run_cpu(out, TEST, copies, log=said.append)
    assert ue.n_left(out) == 18
    for m in ue.MODELS:
        ue.score_cnn(m, tmp_path / "w.pt", "abc", *args, log=said.append)
    assert ue.n_left(out) == 0
    ue.cnn_path(out, "2", "added_10").unlink()
    said.clear()
    ue.score_cnn("2", tmp_path / "w.pt", "abc", *args, log=said.append)
    assert len(said) == 2 and "PASS" in said[0] and "added_10" in said[1]
    with pytest.raises(RuntimeError, match="other weights"):
        ue.score_cnn("2", tmp_path / "w.pt", "xyz", *args)

    results = ue.load_all(out, TEST)
    table = ue.compare(results, TEST, 50)
    assert len(table) == 2 * 6 * 11 and (table.loc[table["method"].isin(["1b", "current"]), "gap"] == 0).all()
    row = table[(table["score"] == "exact") & (table["condition"] == "octave_25") & (table["method"] == "ed_raw")].iloc[0]
    part = results[(results["condition"] == "octave_25")].groupby("method")["exact"].mean()
    assert row["gap"] == pytest.approx(100 * (part["2"] - part["ed_raw"]))
    text = ue.results_report(table)
    assert "partial_4_key_5" not in text.split("## Seen in training")[0] and text.count("| 8 best section") == 4
    bad = np.load(sc.cnn_path(saved, "control"))
    sc.cnn_path(saved, "control").unlink()
    sc.save_cnn(sc.cnn_path(saved, "control"), bad["scores"] + 1, ids, TEST)
    ue.cnn_path(out, "2", "added_10").unlink()
    with pytest.raises(RuntimeError, match="does not repeat"):
        ue.score_cnn("2", tmp_path / "w.pt", "abc", *args)


def save_step5b(out, scores_of, ids_of=None):
    """Score files of every condition. `scores_of` gives each CNN its own score table."""
    ids = TEST["window_id"].astype(int).tolist()[:6]
    for c in ue.CONDITIONS:
        path = out / "cpu" / f"{ue.stem(c)}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"window_id": ids, "right_song": 1.0, "exact": 1.0, "method": "ed_raw"}).to_csv(path, index=False)
        for m in ue.MODELS:
            sc.save_cnn(ue.cnn_path(out, m, c), scores_of[m], (ids_of or {}).get((m, c), ids), TEST)
    return ids


def test_each_cnn_keeps_its_own_scores(tmp_path):
    right = np.eye(6, len(TEST), dtype=np.float32)
    save_step5b(tmp_path, {"2": right, "1b": -right, "current": np.zeros_like(right)})  # right, wrong, all tied
    results = ue.load_all(tmp_path, TEST)
    n = len(TEST)
    for c in ue.CONDITIONS:
        got = results[results["condition"] == c].groupby("method")["exact"].mean()
        assert [got[m] for m in ("2", "1b", "current")] == pytest.approx([1, 0, 1 / n]), c


@pytest.mark.parametrize("model", ue.MODELS)
def test_a_cnn_file_with_another_query_is_refused(tmp_path, model):
    ids = TEST["window_id"].astype(int).tolist()
    same = dict.fromkeys(ue.MODELS, np.eye(6, len(TEST), dtype=np.float32))
    save_step5b(tmp_path, same, {(model, "octave_25"): [*ids[:5], ids[6]]})
    with pytest.raises(ValueError, match="different queries"):
        ue.load_all(tmp_path, TEST)


def test_examples_are_drawn(copies, tmp_path):
    examples = ue.choose_examples(copies)
    assert all(len(v) == 2 for v in examples.values()) and examples == ue.choose_examples(copies)
    ue.plot_examples(copies, TEST, examples, ue.CONDITIONS, tmp_path / "x.png")
    assert (tmp_path / "x.png").stat().st_size > 10000
    assert json.dumps(examples)


# --- All light edits ---


def test_light_edits_continue_and_repeat_the_saved_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(le, "CHUNK", 10)
    monkeypatch.setattr(sc, "load_cnn", lambda *a: Fake().eval())
    monkeypatch.setattr(sc, "cnn_features", lambda model, w, *a: model.forward_branch(torch.tensor(
        np.array([[len(x), sum(e["pitch"] for e in x), x[0]["pitch"], x[-1]["pitch"]] for x in w]), dtype=torch.float32)).detach())  # fmt: skip
    monkeypatch.setattr(sc, "cnn_scores", lambda model, a, b, *_: -torch.cdist(a, b, p=1).numpy())
    test = TEST.assign(method=[EDITS[i % 4] for i in range(len(TEST))])
    f = sc.cnn_features(Fake(), sc.originals(test))
    ids = [7005, 7003, 7020]
    w = [hc.as_window(test.set_index("window_id").at[q, "plag_elements"]) for q in ids]
    old = sc.cnn_scores(None, sc.cnn_features(Fake(), w), f)
    sc.save_cnn(sc.cnn_path(tmp_path / "saved", "control"), old, ids, test)
    args, said = (tmp_path / "saved", tmp_path, test, CONFIG, CPU, torch.device("cpu")), []
    for m in le.MODELS:
        le.score(m, tmp_path / "w.pt", "abc", *args, log=said.append)
    assert sum("scored" in s for s in said) == 6 and sum("PASS" in s for s in said) == 2
    le.path_of(tmp_path, "2", range(10, 20)).unlink()
    said.clear()
    le.score("2", tmp_path / "w.pt", "abc", *args, log=said.append)
    assert len(said) == 2 and "11 to 20" in said[0]
    with pytest.raises(RuntimeError, match="other weights"):
        le.score("2", tmp_path / "w.pt", "xyz", *args)

    frames = [sc.per_query(*le.load(m, tmp_path, test), test).assign(method=m) for m in le.MODELS]
    frames += [frames[0].assign(method=m, right_song=1.0) for m in ("current", "ed")]
    table = le.compare(pd.concat(frames), test, 50)
    row = table[(table["score"] == "right_song") & (table["edit"] == "switch")].set_index("what")["value"]
    mine = frames[0].merge(test[["window_id", "method"]], on="window_id", suffixes=("", "_edit"))
    assert row["model 2"] == pytest.approx(100 * mine.loc[mine["method_edit"] == "switch", "right_song"].mean())
    assert row["2 - ed"] == pytest.approx(row["model 2"] - 100) and row["2 - 1b"] == 0
    assert le.report(table).count("| transfer |") == 4

    sc.cnn_path(tmp_path / "saved", "control").unlink()
    sc.save_cnn(sc.cnn_path(tmp_path / "saved", "control"), old + 1, ids, test)
    with pytest.raises(RuntimeError, match="does not repeat"):
        le.score("2", tmp_path / "w.pt", "abc", *args)


def test_light_edit_gaps_use_the_same_resampled_songs():
    test = TEST.assign(method=[EDITS[i % 4] for i in range(len(TEST))])
    low = np.random.default_rng(7).random(len(test)) * 0.98
    values = {"2": low + 0.02, "1b": low, "current": low, "ed": low}
    frames = [pd.DataFrame({"window_id": test["window_id"], "method": m, "right_song": v, "exact": v}) for m, v in values.items()]
    table = le.compare(pd.concat(frames), test, 200)
    gaps = table[table["what"].isin(["2 - 1b", "2 - current", "2 - ed"])]
    assert len(gaps) == 2 * 5 * 3 and np.allclose(gaps[["value", "low", "high"]], 2)
    assert np.allclose(table.loc[table["what"].isin(["1b - current", "1b - ed"]), ["value", "low", "high"]], 0)


def test_forecast_counts_what_is_left(tmp_path):
    run = {"forecast": {"used_hours": 8.15}}
    f = le.forecast(tmp_path, tmp_path / "none", run, 3929, 300, False)
    assert f["new"] == pytest.approx(18 * 64 / 3600) and f["light"] == pytest.approx(2 * 3929 * 64 / 300 / 3600)
    assert f["total"] == pytest.approx(9.136, abs=0.01) and f["ok"] and "PASS" in le.forecast_report(f)
    for part in le.chunks(3929):
        le.path_of(tmp_path, "2", part).parent.mkdir(parents=True, exist_ok=True)
        le.path_of(tmp_path, "2", part).write_text("x")
    assert le.forecast(tmp_path, tmp_path / "none", run, 3929, 300, True)["light"] == pytest.approx(f["light"] / 2)
    late = le.forecast(tmp_path, tmp_path / "none", {"forecast": {"used_hours": 9.2}}, 3929, 300, False)
    assert not late["ok"] and "STOP" in le.forecast_report(late)
