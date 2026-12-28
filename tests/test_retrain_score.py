"""Tests for scoring, comparing and cleaning up a finished step 5 model, on made-up data."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from src import harder_copies as hc
from src import hard_pairs as hp
from src import retrain as rt
from src import retrain_score as rs
from src import score_methods as sc
from test_phase2_step5 import CONFIG, CPU, QUICK, Tiny, frame, match_table, pairs

TEST = frame(7000, 8, 3, 3, "q")
QUERIES = TEST["window_id"].tolist()[::2]


@pytest.fixture(scope="module")
def data():
    train = hp.Windows(frame(100, 8, 5, 1, "t"), match_table((100, 105, "t0", "t1")), CONFIG)
    val = hp.Windows(frame(900, 5, 4, 2, "v"), match_table((100, 105, "t0", "t1")), CONFIG)
    return train, val, {"train": None, "val": None}


@pytest.fixture
def finished(tmp_path, data):
    root = tmp_path / "checkpoints"
    run_dir = root / "phase2_step5" / "1a_seed42"
    val = pairs(data, "1a", hp.VAL_SEED, "val")
    rt.train("1a", pairs(data, "1a"), val, CONFIG, run_dir, tmp_path / "log.csv", max_epochs=6, patience=3, save_every=2, **QUICK)
    check = rs.check_weights(run_dir, val, CONFIG, CPU, torch.device("cpu"), build=Tiny, workers=0)
    out = tmp_path / "scores"
    (out / "cnn").mkdir(parents=True)
    (out / "weights.json").write_text(json.dumps({"sha256": check["sha256"]}))
    for c in hc.CONDITIONS:
        sc.cnn_path(out, c).write_text("x")
    keep = root / "e1_seed42" / "last.pt"
    keep.parent.mkdir()
    keep.write_text("original")
    test_run = root / "phase2_step5_test" / "speed_1b"
    test_run.mkdir(parents=True)
    for name in ("last_0.pt", "last_0.json", "best_0.pt", "best_0.json"):
        (test_run / name).write_text("x")
    (test_run.parent / "speed_1b.csv").write_text("x")
    return root, run_dir, val, check, out


def test_best_weights_give_the_logged_loss_again(finished):
    root, run_dir, val, check, _ = finished
    assert check["passed"] and check["same_pairs"] and abs(check["logged_loss"] - check["loss_again"]) < 1e-6
    done = json.loads((run_dir / "done.json").read_text())
    done["history"][done["best_epoch"] - 1]["val_loss"] += 0.01
    (run_dir / "done.json").write_text(json.dumps(done))
    assert not rs.check_weights(run_dir, val, CONFIG, CPU, torch.device("cpu"), build=Tiny, workers=0)["passed"]


def test_only_the_resume_files_and_the_test_run_are_deleted(finished):
    root, run_dir, _, check, out = finished
    best = {p.name: p.read_bytes() for p in run_dir.glob("best_*")}
    files = rs.files_to_delete(root, "1a", check, out)
    assert not any("e1_seed42" in p.parts for p in files)
    rs.delete_files(files, root, "1a")
    assert not (root / "phase2_step5_test").exists() and not list(run_dir.glob("last_*"))
    assert {p.name: p.read_bytes() for p in run_dir.glob("best_*")} == best and (run_dir / "done.json").exists()
    assert (root / "e1_seed42" / "last.pt").read_text() == "original"
    assert rs.files_to_delete(root, "1a", check, out) == []  # safe to run again


@pytest.mark.parametrize("problem", ["unchecked", "other weights", "not scored", "not finished", "strange file", "damaged", "link"])
def test_nothing_is_listed_when_something_is_wrong(finished, problem):
    root, run_dir, _, check, out = finished
    if problem == "unchecked":
        check["passed"] = False
    elif problem == "other weights":
        check["sha256"] = "0"
    elif problem == "not scored":
        sc.cnn_path(out, "combined").unlink()
    elif problem == "not finished":
        (run_dir / "done.json").unlink()
    elif problem == "strange file":
        (root / "phase2_step5_test" / "thesis.txt").write_text("mine")
    elif problem == "damaged":
        (run_dir / check["file"]).write_bytes(b"x")
    else:
        (root / "phase2_step5_test" / "best_1.pt").symlink_to(root / "e1_seed42" / "last.pt")
    with pytest.raises(RuntimeError, match="STOP"):
        rs.files_to_delete(root, "1a", check, out)


# --- Scoring and results ---


class Fake(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1))

    def forward_branch(self, x):
        return x.flatten(1) * self.w

    def forward_head(self, a, b):
        return -torch.abs(a - b).sum(1, keepdim=True)


@pytest.fixture
def scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "load_cnn", lambda *a: Fake().eval())
    monkeypatch.setattr(sc, "cnn_features", lambda model, w, *a: model.forward_branch(torch.tensor(
        np.array([[len(x), sum(e["pitch"] for e in x), x[0]["pitch"], x[-1]["pitch"]] for x in w]), dtype=torch.float32)).detach())  # fmt: skip
    monkeypatch.setattr(sc, "cnn_scores", lambda model, a, b, *_: -torch.cdist(a, b, p=1).numpy())
    copies = pd.DataFrame([
        {"window_id": w, "condition": c, "skipped": "", "elements": e if i % 3 else TEST.at[0, "orig_elements"]}
        for i, (w, e) in enumerate(zip(TEST["window_id"], TEST["orig_elements"])) for c in hc.CONDITIONS
    ])  # fmt: skip
    step3 = tmp_path / "step3"
    sc.run_cpu(step3, TEST, copies, log=lambda _: None)
    model, f = Fake(), sc.cnn_features(Fake(), sc.originals(TEST))
    for c in hc.CONDITIONS:
        ids, w = sc.built(copies, c)
        sc.save_cnn(sc.cnn_path(step3, c), sc.cnn_scores(model, sc.cnn_features(model, w), f), ids, TEST)
    return step3, copies


def test_scoring_continues_and_refuses_other_weights(scoring, tmp_path):
    step3, copies = scoring
    part, said = rs.chosen_copies(copies, QUERIES), []
    args = (TEST, part, CONFIG, CPU, torch.device("cpu"))
    rs.score_model(tmp_path / "w.pt", "abc", tmp_path / "1a", *args, log=said.append)
    assert rs.n_scored(tmp_path / "1a") == 16 and len(said) == 16
    sc.cnn_path(tmp_path / "1a", "key_5").unlink()
    said.clear()
    rs.score_model(tmp_path / "w.pt", "abc", tmp_path / "1a", *args, log=said.append)
    assert sum("done earlier" in s for s in said) == 15 and rs.n_scored(tmp_path / "1a") == 16
    with pytest.raises(RuntimeError, match="other weights"):
        rs.score_model(tmp_path / "w.pt", "xyz", tmp_path / "1a", *args)
    with pytest.raises(ValueError, match="16 copies"):
        rs.chosen_copies(copies[copies["condition"] != "control"], QUERIES)
    f = sc.cnn_features(Fake(), sc.originals(TEST))
    assert rs.check_current_cnn(Fake(), f, TEST, part, step3, CONFIG, CPU, torch.device("cpu"), n=5) == 0


def test_gaps_agree_with_a_plain_version(scoring, tmp_path):
    step3, copies = scoring
    rs.score_model(tmp_path / "w.pt", "abc", tmp_path / "1a", TEST, rs.chosen_copies(copies, QUERIES), CONFIG, CPU,
                   torch.device("cpu"), log=lambda _: None)  # fmt: skip
    results = rs.load_all(step3, {"1a": tmp_path / "1a"}, QUERIES, TEST)
    table = rs.compare_with(results, "1a", TEST, 100)
    assert set(table["queries"]) == {len(QUERIES)}
    same = table[table["method"] == "current"]
    assert (same[["gap", "gap_low", "gap_high"]] == 0).all().all()  # the same made-up network
    row = table[(table["score"] == "right_song") & (table["condition"] == "key_5") & (table["method"] == "ed_raw")].iloc[0]
    mean = {m: results[(results["condition"] == "key_5") & (results["method"] == m)]["right_song"].mean() for m in ("1a", "ed_raw")}
    assert row["gap"] == pytest.approx(100 * (mean["1a"] - mean["ed_raw"])) and row["accuracy"] == pytest.approx(100 * mean["ed_raw"])
    text = rs.results_report(table, "1a")
    assert "current CNN" in text and "partial_4_moved" in text.split("secondary")[0]
    both = rs.load_all(step3, {"1a": tmp_path / "1a", "1b": tmp_path / "1a"}, QUERIES, TEST)
    text = rs.results_report(rs.compare_with(both, "1b", TEST, 50), "1b", against="1a")
    assert "| condition | model 1b | model 1a | gap" in text and "| condition | model 1b | current CNN | 1 ED" in text
    sc.cnn_path(tmp_path / "1a", "key_5").unlink()
    with pytest.raises(FileNotFoundError):
        rs.load_all(step3, {"1a": tmp_path / "1a"}, QUERIES, TEST)


# --- Hours ---


def test_time_left_counts_sessions_and_finished_models(tmp_path):
    test_run = {"forecast": {"used_hours": 0.3}, "scoring": {"seconds_per_pair": 5e-5},
                "speed": {"1b": {"epoch_seconds": 54, "save_seconds": 43, "startup_seconds": 20},
                          "2": {"epoch_seconds": 60, "save_seconds": 35, "startup_seconds": 20}}}  # fmt: skip
    clock = rs.Clock(tmp_path / "hours", rs.time.time() - 3600)
    clock.log("hello")
    root = tmp_path / "phase2_step5"
    first = rs.time_left(tmp_path / "hours", test_run, root, lambda m: 0, {})
    assert first["used_hours"] == pytest.approx(1.3, abs=0.01) and first["ok"] == (first["total_hours"] <= rt.LIMIT_HOURS)
    half = rs.time_left(tmp_path / "hours", test_run, root, lambda m: 0, {"1a": 50})
    assert first["total_hours"] - half["total_hours"] == pytest.approx((50 * 54 + 10 * 43) / 3600, abs=0.01)
    (root / "1a_seed42").mkdir(parents=True)
    (root / "1a_seed42" / "done.json").write_text(json.dumps({"history": [{"seconds": 108}]}))
    after = rs.time_left(tmp_path / "hours", test_run, root, lambda m: 16 if m == "1a" else 0, {})
    assert after["hours_left"]["1a"] == 0 and after["hours_left"]["1b"] > 1.45 * first["hours_left"]["1b"]
    assert not after["ok"] or after["total_hours"] <= rt.LIMIT_HOURS


def watch_for(folder, hours_used, said):
    test_run = {"forecast": {"used_hours": hours_used}, "scoring": {"seconds_per_pair": 5.4e-5},
                "speed": {"1b": {"epoch_seconds": 54}, "2": {"epoch_seconds": 60}}}  # fmt: skip
    clock = rs.Clock(folder, rs.time.time())
    clock.log = said.append
    return rs.Watch(clock, test_run, "2", status=lambda: "gpu state")


def test_watch_warns_after_three_slow_epochs_in_a_row(tmp_path):
    said = []
    watch, history = watch_for(tmp_path, 0, said), []
    for i, s in enumerate([91, 95, 60, 91, 91, 90, 91, 92, 93, 120, 120, 120], 1):
        history.append({"seconds": s, "save_seconds": 0})
        assert watch(history, False) is None
        assert len(said) == (0 if i < 9 else 1 if i < 12 else 2)
    assert "WARNING: 3 epochs in a row took more than 90 s" in said[0] and "gpu state" in said[0] and "6 epochs" in said[1]


def test_watch_stops_only_above_the_limit(tmp_path):
    history = [{"seconds": 60, "save_seconds": 0}] * 4 + [{"seconds": 60, "save_seconds": 40}]
    left = (95 * 60 + 19 * 40) / 3600 + 300 * 16 * 3929 * 5.4e-5 / 3600 + rs.OTHER_HOURS
    for name, spare, stops in (("a", 0.01, False), ("b", -0.01, True)):
        watch = watch_for(tmp_path / name, rt.LIMIT_HOURS - left - spare, [])
        assert watch(history, False) is None and bool(watch(history, True)) == stops


def test_a_stop_at_the_limit_keeps_everything_and_continues_exactly(tmp_path, data):
    kw = QUICK | {"max_epochs": 6, "patience": 6, "save_every": 2}
    sets = lambda: (pairs(data, "1a"), pairs(data, "1a", hp.VAL_SEED, "val"))  # noqa: E731
    whole = rt.train("1a", *sets(), CONFIG, tmp_path / "a" / "phase2_step5" / "1a", tmp_path / "a.csv", **kw)
    run_dir, seen = tmp_path / "b" / "phase2_step5" / "1a", []

    def watch(history, saved):
        seen.append((len(history), saved))
        return "too long" if len(history) >= 3 else None

    part = rt.train("1a", *sets(), CONFIG, run_dir, tmp_path / "b.csv", watch=watch, **kw)
    assert seen == [(1, False), (2, True), (3, False), (4, True)]  # not in the middle, only at a save
    assert not part["finished"] and part["stopped"] == "too long" and rs.saved_epochs(run_dir) == 4
    with pytest.raises(RuntimeError, match="training has not finished"):
        rs.check_weights(run_dir, sets()[1], CONFIG, CPU, torch.device("cpu"), build=Tiny, workers=0)
    done = rt.train("1a", *sets(), CONFIG, run_dir, tmp_path / "b.csv", watch=lambda h, s: "too long", **kw)
    assert done["finished"] and [h["val_loss"] for h in done["history"]] == [h["val_loss"] for h in whole["history"]]


@pytest.mark.parametrize("used, busy, apps, own, expect", [
    (5, 0, [], 0, "PASS"), (9000, 0, [], 0, "8.8 GB"), (500, 60, [], 0, "60% busy"), (500, 0, [["1", "400"]], 0, "1 programs"),
    (9000, 0, [["1", "8000"]], 8.8, "PASS"), (9000, 0, [["1", "1"], ["2", "1"]], 8.8, "2 programs"), (5, None, [], 0, "use unknown"),
])  # fmt: skip
def test_gpu_report_notices_other_work(monkeypatch, used, busy, apps, own, expect):
    gpu = [str(used), "40960", "[N/A]" if busy is None else str(busy), "35", "1410"]
    monkeypatch.setattr(rs, "_smi", lambda kind, fields: apps if kind == "compute-apps" else [gpu])
    monkeypatch.setattr(rs, "_own_gb", lambda: own)
    text = rs.gpu_report(wait=0)
    assert expect in text and ("WARNING" in text) == (expect not in ("PASS", "use unknown"))


def test_gpu_report_survives_a_missing_tool(monkeypatch):
    def missing(*a):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(rs, "_smi", missing)
    assert "could not be read" in rs.gpu_report()
