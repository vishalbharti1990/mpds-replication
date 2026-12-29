"""Tests for Phase 2 step 4 on made-up data."""

import json
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from src import harder_copies as hc
from src import pool_size as ps
from src import score_methods as sc

SIZES = (2, 4, 8)


def frame(n_songs=6, per_song=4):
    rng = np.random.default_rng(3)
    rows = []
    for i in range(n_songs * per_song):
        w = [{"onset": 2.0 * j, "duration": 2.0, "pitch": int(p)} for j, p in enumerate(rng.integers(60, 66, 12))]
        rows.append({"window_id": 100 + i, "song_id": f"s{i // per_song}", "orig_elements": w, "plag_elements": w[1:]})
    return pd.DataFrame(rows)


def test_pools_are_nested_without_repeats_and_depend_only_on_the_query():
    ids = list(range(500, 520))
    pools = ps.make_pools(ids, SIZES, 5)
    assert pools.shape == (5, 20, 7) and all(ps.check_pools(pools, ids, SIZES).values())
    assert np.array_equal(pools, ps.make_pools(ids, SIZES, 5))
    assert np.array_equal(pools[:, :, :3], ps.make_pools(ids, (4,), 5))  # smaller pools are prefixes


def test_every_query_gets_its_own_pool_order():
    n = 20
    pools = ps.make_pools(list(range(500, 500 + n)), SIZES, 3)
    own = np.arange(n)[:, None]
    for draw in pools:
        order = draw - (draw > own)  # undo the step over the query itself, which differs even in a shared order
        assert len({tuple(row) for row in order.tolist()}) == n


def test_formula_equals_the_average_over_every_possible_pool():
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 3, (5, 9)).astype(float)  # many ties
    own = np.array([0, 3, 4, 8, 2])
    got = ps.exact_formula(scores, own, SIZES)
    for p, k in enumerate((*SIZES, 9)):
        for q in range(5):
            others = [j for j in range(9) if j != own[q]]
            values = []
            for pool in combinations(others, k - 1):
                s = scores[q, [own[q], *pool]]
                values.append((s[0] == s.max()) / (s == s.max()).sum())
            assert got[p, q] == pytest.approx(np.mean(values))


def test_scores_agree_with_a_plain_version():
    test = frame()
    ids = test["window_id"].tolist()
    pools = ps.make_pools(ids, SIZES, 3)
    scores = np.random.default_rng(1).integers(0, 4, (5, len(test))).astype(float)
    query_ids = ids[3:8]
    values, _ = ps.score_pools(scores, query_ids, test, pools, SIZES)
    songs = test["song_id"].to_numpy()
    for d in range(3):
        for p, k in enumerate((*SIZES, len(test))):
            for q, wid in enumerate(query_ids):
                own = ids.index(wid)
                if p < len(SIZES):
                    members = [own, *pools[d, own, : k - 1]]
                else:
                    members = list(range(len(test)))
                top = [m for m in members if scores[q, m] == max(scores[q, members])]
                assert values[p, d, q, 0] == pytest.approx(np.mean([songs[m] == songs[own] for m in top]))
                assert values[p, d, q, 1] == pytest.approx(top.count(own) / len(top))
    full = sc.per_query(scores, query_ids, test)
    assert np.allclose(values[-1, 0, :, 0], full["right_song"]) and np.allclose(values[-1, 0, :, 1], full["exact"])


def fake(methods, means, n_q=40, noise=0.0):
    """means[m][p] is the score of method m at pool p; every query and draw gets it."""
    values = np.zeros((len(methods), 4, 3, n_q, 2))
    for m, row in enumerate(means):
        for p, x in enumerate(row):
            values[m, p, :, : int(round(x * n_q)), :] = 1
    return {"methods": np.array(methods), "query_ids": np.arange(n_q), "values": values,
            "formula": values[:, :, 0, :, 1]}  # fmt: skip


def test_clear_and_weak_changes_of_winner():
    songs = {i: f"s{i}" for i in range(40)}
    head = {"part": "B", "number": 1, "condition": "control"}
    data = fake(["ed_raw", "cnn"], [[1.0, 0.9, 0.3, 0.2], [0.5, 0.5, 0.5, 0.5]])
    rows, ranks = ps._group(data, songs, SIZES, 500, head)
    changes = ps.winner_changes(ranks, SIZES)
    clear = changes["clear"][0]
    assert clear["a"] == "ed_raw" and clear["a_at"] == ["2", "4"] and clear["b_at"] == ["8", "all"]
    assert changes["cnn_clear"][0]["cnn_at"] == ["8", "all"] and not changes["weak"]
    assert {r["gap_cnn"] for r in rows if r["method"] == "cnn"} == {0.0}

    close = fake(["ed_raw", "cnn"], [[0.525, 0.5, 0.5, 0.475], [0.5, 0.5, 0.5, 0.5]])
    values = close["values"]
    values[0, :, :, :, :] = np.roll(values[0], 7, axis=2)  # not the same queries, so the intervals are wide
    changes = ps.winner_changes(ps._group(close, songs, SIZES, 500, head)[1], SIZES)
    assert not changes["clear"] and not changes["cnn_clear"]


def copies_of(test, queries=10):
    rows = []
    for c in hc.CONDITIONS:
        for r in test.head(queries).itertuples(index=False):
            elements = [dict(e) for e in r.orig_elements]
            if c == "key_5":
                elements = [{**e, "pitch": e["pitch"] + 5} for e in elements]
            rows.append({"window_id": r.window_id, "condition": c, "skipped": "", "elements": elements,
                         "changes": json.dumps({})})  # fmt: skip
    return pd.DataFrame(rows)


def test_whole_run_matches_step3_and_restarts(tmp_path, monkeypatch):
    test = frame()
    ids = test["window_id"].tolist()
    copies = copies_of(test)
    step3, out = tmp_path / "step3", tmp_path / "step4"
    sc.run_cpu(step3, test, copies, log=lambda _: None)
    rng = np.random.default_rng(4)
    for c in hc.CONDITIONS:
        q, _ = sc.built(copies, c)
        sc.save_cnn(sc.cnn_path(step3, c), rng.random((len(q), len(test))).astype(np.float32), q, test)
    sc.summarize(sc.load_results(step3, test), test, set(), n_resamples=50, sets=("all",)).to_csv(
        step3 / "results.csv", index=False)  # fmt: skip

    pools = ps.make_pools(ids, SIZES, 3)
    ps.run_part_b(out, step3, test, copies, pools, log=lambda _: None, sizes=SIZES)
    messages = []
    ps.run_part_b(out, step3, test, copies, pools, log=messages.append, sizes=SIZES)
    assert all("done earlier" in m for m in messages)

    light = {"ed_raw": np.eye(len(test)), "cnn": rng.random((len(test), len(test)))}
    values, formula = ps.score_all(light, ids, test, pools, SIZES)
    ps.save(ps.part_a_path(out), list(light), ids, values, formula)
    checks = ps.check_part_a(list(light), values)
    assert not all(c["passed"] for c in checks.values())  # made-up data is not the baseline

    table, ranks = ps.summarize(out, test, SIZES, n_resamples=50)
    changes = ps.winner_changes(ranks, SIZES)
    text = ps.report(table, changes)
    assert text.index("## Main result") < text.index("## Are 20 draws enough?") < text.index("## Part A")
    assert "Edit distance (version A)" in text and "spread between draws" in text
    ps.plot_chart(table, len(test), out / "chart.png", SIZES)
    assert (out / "chart.png").stat().st_size > 1000

    wrong = table.copy()
    wrong.loc[(wrong["score"] == "exact") & (wrong["pool"] == "2"), "from_formula"] = 0.6
    assert "differences are over 0.5 points" in "\n".join(ps.formula_lines(wrong))

    old = pd.read_csv(step3 / "cpu" / "01_control.csv")
    old.loc[0, "exact"] += 0.5
    old.to_csv(step3 / "cpu" / "01_control.csv", index=False)
    with pytest.raises(RuntimeError, match="does not match step 3"):
        ps.run_part_b(tmp_path / "again", step3, test, copies, pools, log=lambda _: None, sizes=SIZES)
    assert not ps.part_b_path(tmp_path / "again", "control").exists()
