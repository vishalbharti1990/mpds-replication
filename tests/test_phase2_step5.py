"""Tests for Phase 2 step 5 on made-up data. They run on the CPU with a tiny network."""

import copy
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from rapidfuzz.distance import Levenshtein

from src import hard_pairs as hp
from src import harder_copies as hc
from src import retrain as rt
from src import step5_checks as s5
from src.bench import RuntimeProfile
from src.check_baseline_timing import tokenize_elements
from src.check_rest_and_duplicates import elements_to_intervals
from src.model import load_config

CONFIG = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
CPU = RuntimeProfile("cpu", "cpu", (0, 0), "fp32", False, False)


def melody(rng, bars=8, notes_per_bar=4):
    step = 4.0 / notes_per_bar
    return [
        {"onset": i * step, "duration": step, "pitch": -1 if rng.random() < 0.15 else int(rng.integers(55, 75))}
        for i in range(bars * notes_per_bar)
    ]


def frame(first_id, n_songs, per_song, seed, prefix):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_songs * per_song):
        w = melody(rng, notes_per_bar=int(rng.choice([2, 4])))
        if i == 1:  # short: 4 notes
            w = [{"onset": 8.0 * j, "duration": 8.0, "pitch": 60 + j} for j in range(4)]
        if i == 2:  # uneven bars
            w = w[:-1]
        rows.append({"window_id": first_id + i, "song_id": f"{prefix}{i // per_song}", "orig_elements": w, "plag_elements": w[1:]})
    return pd.DataFrame(rows)


def match_table(*pairs):
    return pd.DataFrame(pairs, columns=["window_a", "window_b", "song_a", "song_b"])


MATCHES = match_table((100, 105, "t0", "t1"), (100, 101, "t0", "t0"))


@pytest.fixture(scope="module")
def data():
    train = hp.Windows(frame(100, 8, 5, 1, "t"), MATCHES, CONFIG)
    val = hp.Windows(frame(900, 5, 4, 2, "v"), MATCHES, CONFIG, not_hosts={903, 904})
    quiet = {"log": lambda _: None, "k": 5}
    return train, val, {"train": hp.find_lookalikes(train, **quiet), "val": hp.find_lookalikes(val, **quiet)}


def pairs(data, model, seed=hp.SEED, side="train"):
    return hp.PairSet(data[0] if side == "train" else data[1], model, data[2][side], seed)


# --- Lookalikes ---


def test_lookalikes_agree_with_a_plain_version(data):
    train, _, tables = data
    n = len(train)
    raw, b, steps = [], [], []
    for w in train.originals:
        raw.append(tokenize_elements(w, "A_round_001"))
        b.append(tokenize_elements(w, "B_round_01"))
        steps.append(elements_to_intervals(w, min_notes=1) or [])
    sim = Levenshtein.normalized_similarity
    usable = [i for i in range(n) if train.notes[i] >= 8 and train.pitches[i] >= 3]
    for i in range(n):
        got = tables["train"][tables["train"]["window_id"] == train.ids[i]]["other_id"].tolist()
        options = [
            j for j in usable
            if i in usable and train.songs[j] not in train.linked(i)
            and max(sim(x[i], x[j]) for x in (raw, b, steps)) < 0.8
        ]  # fmt: skip
        want = sorted(options, key=lambda j: (-np.float32(sim(raw[i], raw[j])), j))[:5]
        assert got == [int(train.ids[j]) for j in want]
    assert hp.lookalike_problems(train, tables["train"]) == []


def test_near_copies_linked_songs_and_poor_windows_are_never_lookalikes():
    df = frame(0, 6, 1, 5, "s").iloc[[0, 3, 4, 5]].reset_index(drop=True)
    base = df.at[0, "orig_elements"]
    df.at[1, "orig_elements"] = [dict(e) for e in base]  # identical
    df.at[2, "orig_elements"] = [{**e, "pitch": e["pitch"] + 3 if e["pitch"] >= 0 else -1} for e in base]  # another key
    same = [{"onset": float(i), "duration": 1.0, "pitch": 60} for i in range(32)]
    df = pd.concat([df, pd.DataFrame([{"window_id": 50, "song_id": "x", "orig_elements": same, "plag_elements": same}])], ignore_index=True)
    w = hp.Windows(df, match_table((0, 999, "s0", "s5")), CONFIG)
    table = hp.find_lookalikes(w, log=lambda _: None)
    assert table[table["window_id"] == 0].empty  # 3 and 4 are too similar, s5 is linked, 50 has one pitch
    assert 50 not in set(table["window_id"]) | set(table["other_id"])
    wrong = pd.DataFrame({"window_id": [0], "rank": [1], "other_id": [3], "similarity": [1.0]})
    assert hp.lookalike_problems(w, wrong)


# --- Pairs ---


def test_models_share_random_non_copies_and_lookalikes(data):
    a, b, c = (pairs(data, m) for m in ("1a", "1b", "2"))
    shares = []
    for epoch in range(6):
        for p in (a, b, c):
            p.set_epoch(epoch)
        assert not a.is_lookalike.any()
        assert np.array_equal(b.partners, c.partners) and np.array_equal(b.is_lookalike, c.is_lookalike)
        assert np.array_equal(a.partners[~b.is_lookalike], b.partners[~b.is_lookalike])
        assert np.array_equal(a.use_copy, b.use_copy) and np.array_equal(b.use_copy, c.use_copy)
        shares.append(b.is_lookalike.mean())
    assert 0.35 < np.mean(shares) < 0.65
    first = c.partners.copy()
    c.set_epoch(0)
    assert not np.array_equal(first, c.partners)


def test_every_pair_of_several_epochs_follows_the_rules(data):
    for side in ("train", "val"):
        for model in hp.MODELS:
            p = pairs(data, model, side=side)
            for epoch in range(8):
                assert hp.check_epoch(p, epoch)["problems"] == {}, (side, model, epoch)


def test_a_listed_match_is_never_a_non_copy():
    df = frame(0, 3, 1, 9, "s")
    w = hp.Windows(df, match_table((0, 1, "s0", "s1")), CONFIG, pictures=False)
    p = hp.PairSet(w, "1a", None, 42)
    for epoch in range(50):
        p.set_epoch(epoch)
        assert p.partners[0] == 2 and p.partners[1] == 2


def test_host_song_is_never_in_the_pair_or_the_non_copy(data):
    p, seen = pairs(data, "2"), 0
    w = p.windows
    for epoch in range(20):
        p.set_epoch(epoch)
        for i in range(p.num_windows):
            c = p.plan(i)
            if c["copy"]["partial"]:
                seen += 1
                host = c["copy"]["partial"]["host_row"]
                assert w.songs[host] not in w.linked(c["anchor"]) | w.linked(int(p.partners[i]))
    assert seen > 50


def test_validation_hosts_leave_out_the_step_2_hosts(data):
    val = data[1]
    assert not {903, 904} & set(val.ids[val.hosts].tolist())
    copies = pd.DataFrame({"host_window_id": [-1, 903, 903, 904]})
    assert hp.step2_hosts(copies) == {903, 904}


def test_items_are_the_planned_pictures(data):
    p = pairs(data, "2")
    p.set_epoch(3)
    for index in (0, 7, p.num_windows + 1, 2 * p.num_windows - 1):
        a, b, label, info = p[index]
        plan = p.plan(index)
        assert np.array_equal(a[0].numpy(), p.windows.pictures["original"][plan["anchor"]])
        assert float(label) == (index < p.num_windows) and b.shape == (1, 128, 320) and b.dtype == torch.uint8
        assert torch.equal(b, p[index][1]) and torch.equal(info, p[index][3])


# --- Harder copies ---


def test_harder_copies_cover_the_planned_kinds_and_ranges(data):
    train = data[0]
    rng, row = np.random.default_rng(0), int(np.argmax(data[0].notes))
    copies = [hp.draw_copy(train, row, rng, train.linked(row)) for _ in range(4000)]
    for kind, share in zip(hp.KINDS, hp.SHARES):
        assert abs(np.mean([c["kind"] == kind for c in copies]) - share) < 0.03
    assert {abs(c["key"]) for c in copies if c["kind"] == "key"} == set(range(1, 8))
    delays = {c["delay"] for c in copies if c["kind"] == "shift"}
    assert min(delays) == 0.1 and max(delays) == 4.0
    parts = [c["partial"] for c in copies if c["kind"] == "partial"]
    assert {p["bars"] for p in parts} == {2, 3, 4, 5, 6}
    assert 0.35 < np.mean([p["from_bar"] != p["to_bar"] for p in parts]) < 0.65
    notes = train.notes[row]
    for kind, key in (("pitch", "pitch_notes"), ("rhythm", "rhythm_notes")):
        n = [c[key] for c in copies if c["kind"] == kind]
        assert min(n) == max(1, int(notes * 0.05 + 0.5)) and max(n) == int(notes * 0.6 + 0.5)
    assert {c["second"] for c in copies if c["kind"] == "two"} == {"rhythm", "shift", "partial"}
    assert not any(c["key"] and c["pitch_notes"] for c in copies)
    assert all(hp.copy_problem(train, row, c, train.linked(row)) == "" for c in copies)


def test_short_and_uneven_windows_get_only_the_allowed_kinds(data):
    train, rng = data[0], np.random.default_rng(1)
    assert train.notes[1] < 8 and not train.even[2]
    assert {hp.draw_copy(train, 1, rng, train.linked(1))["kind"] for _ in range(200)} == {"light", "key"}
    assert {hp.draw_copy(train, 2, rng, train.linked(2))["kind"] for _ in range(300)} == {"light", "key", "pitch"}


def test_an_impossible_edit_is_redrawn_and_counted(data):
    train, rng = data[0], np.random.default_rng(2)
    everyone = frozenset(train.songs)  # no host is allowed
    copies = [hp.draw_copy(train, 0, rng, everyone) for _ in range(300)]
    assert not any(c["partial"] for c in copies)
    assert sum(c["redraws"] >= hp.MAX_REDRAWS for c in copies) > 20


def test_a_wrong_label_is_noticed(data):
    train, rng = data[0], np.random.default_rng(3)
    for kind in ("key", "pitch", "shift", "partial"):
        while (c := hp.draw_copy(train, 0, rng, train.linked(0)))["kind"] != kind:
            pass
        broken = copy.deepcopy(c)
        broken["elements"][-1]["pitch"] = 5
        assert hp.copy_problem(train, 0, broken, train.linked(0))
    both = np.array([[1, 0, -1, 3, 2, -1, 0]])
    with pytest.raises(RuntimeError, match="STOP"):
        hp.tally(both, np.array([1]))


# --- Stopping, saving and resuming ---


def test_stopping_rule():
    losses = [5.0, 4.0, 4.0, 4.5, 4.5]
    assert rt.best_epoch(losses) == 2  # a tie keeps the earlier epoch, and is no improvement
    assert not rt.should_stop(losses, patience=4) and rt.should_stop(losses, patience=3)
    assert not rt.should_stop([1.0] + [2.0] * 24) and rt.should_stop([1.0] + [2.0] * 25)
    assert rt.should_stop(list(range(100, 0, -1))) and not rt.should_stop(list(range(99, 0, -1)))
    r = rt.replay([3.0, 2.0, 2.5, 2.5, 1.0], patience=2)
    assert (r["stops_at"], r["best_epoch"], r["full_best_epoch"], r["stopped"]) == (4, 2, 5, True)
    assert not rt.replay([3.0, 2.0], patience=5)["stopped"]


def test_slots_keep_the_previous_save_and_notice_damage(tmp_path):
    for epoch in (5, 10, 15):
        rt.save_slot(tmp_path, "last", epoch, {"x": torch.full((1000,), float(epoch))}, keep=epoch - 5)
    path, note = rt.find_slot(tmp_path, "last")
    assert note["epoch"] == 15 and torch.load(path)["x"][0] == 15
    os.truncate(path, path.stat().st_size // 2)
    path, note = rt.find_slot(tmp_path, "last", log=lambda _: None)
    assert note["epoch"] == 10 and torch.load(path)["x"][0] == 10
    with open(path, "r+b") as f:  # same size, one changed byte
        f.seek(path.stat().st_size // 2)
        old = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([old[0] ^ 1]))
    assert rt.find_slot(tmp_path, "last", log=lambda _: None) is None


class Tiny(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.f = nn.Sequential(nn.AvgPool2d(8), nn.Flatten(), nn.Linear(640, 16), nn.BatchNorm1d(16), nn.ReLU())
        self.out = nn.Linear(16, 1)

    def forward(self, a, b):
        return self.out(torch.abs(self.f(a) - self.f(b)))


QUICK = {"build": Tiny, "profile": CPU, "device": torch.device("cpu"), "workers": 0, "log": lambda _: None}


def run(data, folder, model="2", **kw):
    sets = pairs(data, model), pairs(data, model, hp.VAL_SEED, "val")
    folder = Path(folder) / "phase2_step5"
    return rt.train(model, *sets, CONFIG, folder / model, folder / "log.csv", **({"save_every": 3} | QUICK | kw))


def strip(history):
    return [{k: v for k, v in h.items() if k not in ("seconds", "save_seconds")} for h in history]


def test_a_stopped_run_continues_exactly_and_stops_at_the_same_epoch(data, tmp_path):
    rule = {"max_epochs": 14, "patience": 4}
    whole = run(data, tmp_path / "a", **rule)
    assert whole["finished"] and rt.should_stop([h["val_loss"] for h in whole["history"]], 4, 14)
    for n in (2, 4, 7):  # nothing saved yet, then between two saves
        assert not run(data, tmp_path / "b", stop_after=min(n, whole["epochs"] - 1), **rule)["finished"]
    parts = run(data, tmp_path / "b", **rule)
    assert strip(parts["history"]) == strip(whole["history"]) and parts["best_epoch"] == whole["best_epoch"]
    folder = tmp_path / "b" / "phase2_step5"
    log = pd.read_csv(folder / "log.csv")
    assert log["epoch"].tolist() == list(range(1, whole["epochs"] + 1))
    a, b = (torch.load(tmp_path / x / "phase2_step5" / "2" / y["best_file"]) for x, y in (("a", whole), ("b", parts)))
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_saved_best_weights_belong_to_the_best_epoch(data, tmp_path):
    done = run(data, tmp_path, max_epochs=9, patience=9)
    model = Tiny(CONFIG)
    model.load_state_dict(torch.load(tmp_path / "phase2_step5" / "2" / done["best_file"]))
    val = pairs(data, "2", hp.VAL_SEED, "val")
    loss, _, _ = rt.run_epoch(model, rt.make_loader(val, CONFIG, hp.VAL_SEED, False, 0), CPU, torch.device("cpu"))
    assert loss == pytest.approx(done["best_val_loss"], abs=1e-6)
    assert done["best_val_loss"] == min(h["val_loss"] for h in done["history"])


def test_replayed_epochs_do_not_overwrite_the_best_weights_in_use(tmp_path):
    rt.save_slot(tmp_path, "best", 21, {"x": torch.tensor(21)})
    rt.save_slot(tmp_path, "best", 33, {"x": torch.tensor(33)}, keep=21)  # then lost before the checkpoint was saved
    rt.save_slot(tmp_path, "best", 34, {"x": torch.tensor(34)}, keep=21)
    assert rt.find_slot(tmp_path, "best", 21) and rt.find_slot(tmp_path, "best", 34)


def test_other_settings_and_forbidden_folders_stop_the_run(data, tmp_path):
    run(data, tmp_path, stop_after=3, max_epochs=9, patience=9)
    with pytest.raises(RuntimeError, match="other settings.*patience"):
        run(data, tmp_path, stop_after=4, max_epochs=9, patience=8)
    sets = pairs(data, "2"), pairs(data, "2", hp.VAL_SEED, "val")
    for folder in ("checkpoints/e1_seed42", "phase2_step5/e1_seed42", "checkpoints/other"):
        with pytest.raises(ValueError, match="Refusing"):
            rt.train("2", *sets, CONFIG, tmp_path / folder, tmp_path / "x.csv", **QUICK)
    with pytest.raises(ValueError, match="never used"):
        hp.load_split(tmp_path, "test")


def test_all_models_start_from_the_same_weights_and_window_order(data, tmp_path):
    starts = []
    for model in hp.MODELS:
        def build(config):
            starts.append(Tiny(config))
            return starts[-1]

        run(data, tmp_path / model, model, max_epochs=5, patience=5, stop_after=0, build=build)
    first = starts[0].state_dict()
    assert all(torch.equal(first[k], s.state_dict()[k]) for s in starts for k in first)


# --- The test run and the other checks ---


def test_the_short_test_run_on_the_cpu(data, tmp_path):
    train, val, tables = data
    folder = tmp_path / "phase2_step5_test"
    sets = s5.make_pairs("2", train, val, tables, small=True)
    r = s5.check_resume(sets, CONFIG, folder, **QUICK)
    assert r["resume_passed"] and r["damage_passed"] and (r["damaged_epoch"], r["used_epoch"]) == (4, 2)
    learning = s5.check_learning("1a", s5.make_pairs("1a", train, val, tables, small=True), CONFIG, folder, epochs=6, **QUICK)
    assert learning["epochs"] == 6 and learning["first"] > 0
    speed = s5.time_epoch("1b", s5.make_pairs("1b", train, val, tables), CONFIG, folder, **QUICK)
    assert speed["epoch_seconds"] > 0 and speed["save_seconds"] > 0
    path, note = rt.find_slot(folder / "speed_1b", "best")
    assert note["epoch"] == 1 and path.exists()


def test_forecast_uses_the_limit():
    f = rt.forecast(0.5, {"1a": 60, "1b": 60, "2": 72}, 20, 10, 60, 17)
    hand = 0.5 + sum((60 + 100 * s + 20 * 30) / 3600 + 17 / 60 for s in (60, 60, 72))
    assert f["total_hours"] == pytest.approx(hand) and f["ok"]
    assert not rt.forecast(0.5, {"1a": 90, "1b": 90, "2": 90}, 20, 10, 60, 17)["ok"]
    assert "STOP" in s5.forecast_report(rt.forecast(rt.LIMIT_HOURS + 0.1, {}, 0, 0, 0, 0))


def test_queries_have_all_copies_and_are_spread_over_songs():
    test = pd.DataFrame({"window_id": range(40), "song_id": [f"s{i // 4}" for i in range(40)]})
    copies = pd.DataFrame([{"window_id": w, "condition": c, "skipped": "no" if (w == 3 and c == "partial_6") else ""}
                           for w in range(40) for c in hc.CONDITIONS])  # fmt: skip
    q = hp.choose_test_queries(copies, test, n=10)
    assert q["with_all_copies"] == 39 and q["songs"] == 10 and len(set(q["queries"])) == 10
    assert q == hp.choose_test_queries(copies, test, n=10) and json.dumps(q)
    assert 3 not in hp.choose_test_queries(copies, test, n=39)["queries"]


def test_log_reader_notices_missing_epochs(tmp_path):
    log = pd.DataFrame({"epoch": [0, 1, 2], "val_loss": [0.3, 0.1, 0.2], "epoch_time_s": [60.0] * 3, "gpu_name": ["A100"] * 3})
    log.to_csv(tmp_path / "a.csv", index=False)
    assert "at epoch 2" in s5.log_report("E1", s5.read_train_log(tmp_path / "a.csv"))
    log.drop(index=1).to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(ValueError, match="missing"):
        s5.read_train_log(tmp_path / "b.csv")
