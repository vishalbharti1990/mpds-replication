"""Tests for Phase 2 step 0 on small made-up data."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.dedup as dd
from src.dedup_v2 import composition, query_breakdown
from src.check_group_and_pool import (
    draw_songs,
    few_pitch_step_match,
    pool_control,
    sample_group_links,
    split_group,
)
from src.check_rest_and_duplicates import label_similarity
from src.check_training_labels import (
    PairLookup,
    check_training_labels,
    find_best_epoch,
    make_pair_dataset,
)
from src.count_unused_lakh import count_unused, screening_order
from src.data.pairs import SiamesePairDataset
from src.model import load_config
from src.score_clean_baseline import build_report, phase1_checks, score_clean_test


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config(Path(__file__).resolve().parent.parent / "config.yaml")


def mel(pitches: list[int], dur: float = 1.0) -> list[dict]:
    return [{"onset": i * dur, "duration": dur, "pitch": int(p)} for i, p in enumerate(pitches)]


def rand_mel(seed: int, n: int = 20) -> list[dict]:
    return mel([random.Random(seed).randint(40, 90) for _ in range(1)] + [random.Random(seed * 1000 + i).randint(40, 90) for i in range(n - 1)])


def make_info(rows: list[tuple[str, str, list[dict]]], tmp_path: Path) -> pd.DataFrame:
    """rows: (song, split, elements). Window IDs are 0, 1, 2, ..."""
    df = pd.DataFrame(
        [{"window_id": i, "song_id": s, "start_bar": 0, "elements": e} for i, (s, _, e) in enumerate(rows)]
    )
    path = tmp_path / "w.parquet"
    df.to_parquet(path, index=False)
    ids = {k: [i for i, r in enumerate(rows) if r[1] == k] for k in dd.SPLITS}
    return dd.load_window_info(path, {"window_ids": ids})


def fake_info(songs: dict[str, tuple[str, int]], tokens: dict[int, str] | None = None) -> pd.DataFrame:
    """songs: name -> (split, number of windows). All windows eligible."""
    rows, w = [], 0
    for s, (split, n) in songs.items():
        for _ in range(n):
            rows.append({"window_id": w, "song_id": s, "split": split, "notes": 8, "eligible": True,
                         "tokens_b": (tokens or {}).get(w, f"t{w}")})
            w += 1
    return pd.DataFrame(rows)


def fake_matches(info: pd.DataFrame, pairs: list[tuple[int, int]]) -> pd.DataFrame:
    x = info.set_index("window_id")
    return pd.DataFrame(
        [{"window_a": a, "window_b": b, "song_a": x.at[a, "song_id"], "song_b": x.at[b, "song_id"],
          "split_a": x.at[a, "split"], "split_b": x.at[b, "split"], "exact": True,
          "same_song": x.at[a, "song_id"] == x.at[b, "song_id"]} for a, b in pairs],
        columns=["window_a", "window_b", "song_a", "song_b", "split_a", "split_b", "exact", "same_song"],
    ).astype({"same_song": bool, "exact": bool})


NO_GROUPS = pd.DataFrame({"song_id": [], "kept": []})


# --- Rule 1 -----------------------------------------------------------


def test_exactly_90_percent_matches_but_phase1_rejects_it(tmp_path):
    base = [60, 62, 64, 65, 67, 69, 71, 72, 74, 76]
    one_in_ten = base[:-1] + [80]
    info = make_info([("a", "train", mel(base)), ("b", "test", mel(one_in_ten))], tmp_path)
    m = dd.find_matches(info)
    assert len(m) == 1 and m.loc[0, "match_type"] == "b"  # steps: 1 edit in 9 is below 90%
    assert (m.loc[0, "dist_b"], m.loc[0, "len_b"]) == (1, 10)
    assert bool(m.loc[0, "only_at_exactly_0.9"])
    assert label_similarity(float(np.float32(0.9))) == "neither"  # what Phase 1 did
    extra = dd.summarize_matches(info, m)["extra_from_whole_number_cutoff"]["different_songs"]
    assert extra["version_b_pairs"] == 1 and extra["windows_matching_only_because_of_cutoff"] == 2


def test_whole_number_cutoff_differs_from_phase1_only_at_exactly_90():
    for longer in range(1, 400):
        d = np.arange(longer + 1)
        differs = dd.is_match(d, longer) != dd.phase1_is_match(d, np.full(longer + 1, longer))
        assert d[differs].tolist() == ([longer // 10] if longer % 10 == 0 else [])


def test_just_below_90_percent_is_not_a_match(tmp_path):
    base = [60, 62, 64, 65, 67, 69, 71, 72, 74]
    info = make_info([("a", "train", mel(base)), ("b", "test", mel(base[:-1] + [80]))], tmp_path)
    assert dd.find_matches(info).empty


def test_eight_note_minimum_and_key_change(tmp_path):
    eight = [60, 62, 64, 65, 67, 69, 71, 72]
    info = make_info(
        [("a", "train", mel(eight)), ("b", "test", mel([p + 5 for p in eight])),
         ("c", "train", mel(eight[:7] + [-1])), ("d", "test", mel(eight[:7] + [-1]))], tmp_path)  # fmt: skip
    m = dd.find_matches(info)
    assert m[["window_a", "window_b", "match_type"]].values.tolist() == [[0, 1, "steps"]]


def test_find_matches_agrees_with_brute_force(tmp_path):
    rng = random.Random(0)
    rows = []
    for i in range(60):
        p = [rng.choice([60, 62, 64]) for _ in range(rng.randint(6, 24))]
        rows.append((f"s{i % 20}", "train", mel(p)))
        q = list(p)
        q[rng.randrange(len(q))] = 65
        rows.append((f"t{i % 20}", "test", mel(q)))
    info = make_info(rows, tmp_path)
    m = dd.find_matches(info, chunk=7)
    from rapidfuzz.distance import Levenshtein as L
    want = set()
    x = info[info["eligible"]]
    for i, a in enumerate(x.itertuples()):
        for b in list(x.itertuples())[i + 1 :]:
            if any(10 * L.distance(s, t) <= max(len(s), len(t)) for s, t in ((a.tokens_b, b.tokens_b), (a.steps, b.steps))):
                want.add((a.window_id, b.window_id))
    assert len(want) > 20
    assert set(zip(m["window_a"], m["window_b"])) == want


# --- Rules 2 and 3 ----------------------------------------------------


def test_song_link_boundary_and_two_window_minimum():
    info = fake_info({"a": ("train", 4), "b": ("test", 10), "c": ("test", 1), "d": ("test", 5)})
    # a-b: 2 of 4 (50%). a-c: 1 of 1 (100%, one window). a-d: 1 of 4 (25%).
    links = dd.link_songs(info, fake_matches(info, [(0, 4), (1, 5), (2, 14), (3, 15)])).set_index("song_b")
    assert bool(links.at["b", "linked_50"]) and not links.at["b", "linked_70"] and links.at["b", "linked_30"]
    assert not links.at["c", "linked_50"] and bool(links.at["c", "prevented_50"]) and links.at["c", "prevented_70"]
    assert not links.at["d", "linked_30"] and not links.at["d", "prevented_30"]


def test_two_matching_edges_from_one_window_count_once():
    info = fake_info({"a": ("train", 2), "b": ("test", 5)})
    links = dd.link_songs(info, fake_matches(info, [(0, 2), (0, 3)]))
    assert links.loc[0, "matched_a"] == 1 and not links.loc[0, "linked_50"]


def test_equal_size_uses_higher_direction():
    info = fake_info({"a": ("train", 4), "b": ("test", 4)})
    links = dd.link_songs(info, fake_matches(info, [(0, 4), (0, 5)]))  # 1 of 4 vs 2 of 4
    assert links.loc[0, "share_of_smaller"] == 0.5 and links.loc[0, "linked_50"]


def test_chain_and_which_song_stays():
    info = fake_info({"a": ("test", 2), "b": ("val", 2), "c": ("train", 2), "e": ("test", 2), "d": ("test", 3), "f": ("test", 3)})
    pairs = [(0, 2), (1, 3), (2, 4), (3, 5), (6, 8), (7, 9), (6, 11), (7, 12)]
    links = dd.link_songs(info, fake_matches(info, pairs))
    g = dd.group_songs(info, links, 50).set_index("song_id")
    assert g.at["a", "group_id"] == g.at["b", "group_id"] == g.at["c", "group_id"]
    assert g.at["a", "kept_song_id"] == "c" and not g.at["a", "linked_to_kept"]
    assert g.at["e", "kept_song_id"] == "d"  # most windows, then song ID (d and f both have 3)


# --- Rules 4 and 5 ----------------------------------------------------


def dropped(info, pairs, groups=NO_GROUPS):
    status, counts = dd.clean_windows(info, fake_matches(info, pairs), groups)
    return status.dropna(subset=["dropped_by"]).set_index("window_id")["dropped_by"].to_dict(), counts


def test_leftover_windows_between_splits():
    info = fake_info({"tr": ("train", 2), "va": ("val", 2), "te": ("test", 2)})
    # test window 4 is dropped because of training, so validation window 2 is free to stay
    assert dropped(info, [(0, 4), (2, 4)])[0] == {4: "rule4_train"}
    assert dropped(info, [(3, 5)])[0] == {3: "rule4_val_test"}
    assert dropped(info, [(0, 1)])[0] == {}  # same song


def test_leftover_windows_between_test_songs():
    info = fake_info({"big": ("test", 3), "mid": ("test", 2), "small": ("test", 1)})
    # small-mid and mid-big: mid goes, which frees big
    assert dropped(info, [(3, 5), (0, 3)])[0] == {3: "rule4_test_test"}
    tie = fake_info({"b": ("test", 1), "a": ("test", 1)})
    assert dropped(tie, [(0, 1)])[0] == {0: "rule4_test_test"}


def test_training_matches_stay():
    info = fake_info({"a": ("train", 3), "b": ("train", 3)})
    assert dropped(info, [(0, 3)])[0] == {}


def test_identical_test_windows_any_length_and_within_song():
    info = fake_info({"a": ("test", 3), "b": ("test", 1), "t": ("train", 2)}, tokens={0: "x", 1: "x", 3: "y", 2: "y", 4: "z", 5: "z"})
    info["eligible"], info["notes"] = False, 3
    got, counts = dropped(info, [])
    assert got == {1: "rule5", 2: "rule5"}  # the copy in the smaller song stays; training is untouched
    end = counts[(counts["stage"] == "rule5") & (counts["split"] == "test")].iloc[0]
    assert (end["songs"], end["windows"], end["windows_removed"]) == (2, 2, 2)


# --- Training labels --------------------------------------------------


def label_setup(tmp_path):
    info = fake_info({"a": ("train", 6), "b": ("train", 6), "c": ("train", 6), "v": ("val", 3), "w": ("val", 3)})
    matches = fake_matches(info, [(0, 6), (1, 7), (2, 8), (3, 9), (18, 21)])
    info["tokens_b"] = [((60, 1.0),)] * len(info)
    plag = pd.DataFrame({"window_id": info["window_id"], "song_id": info["song_id"], "method": "remove",
                         "orig_elements": [mel([60])] * len(info), "plag_elements": [mel([61])] * len(info)})
    splits = {"window_ids": {s: info.loc[info["split"] == s, "window_id"].tolist() for s in dd.SPLITS}}
    log = tmp_path / "log.csv"
    pd.DataFrame({"epoch": range(6), "val_loss": [0.5, 0.4, 0.1, 0.3, 0.1, 0.2]}).to_csv(log, index=False)
    return info, matches, plag, splits, log


def test_redrawn_pairs_equal_the_original_class(tmp_path, config):
    info, _, plag, _, _ = label_setup(tmp_path)
    train = plag.iloc[:18].reset_index(drop=True)
    real = SiamesePairDataset(train, config=config, seed=42, preload=False)
    ours = make_pair_dataset(train, config, 42)
    for epoch in (0, 1, 7):
        real.resample_negatives(epoch)
        ours.resample_negatives(epoch)
        assert ours.negatives == real.negatives


def test_label_counts_stop_at_best_epoch(tmp_path, config):
    info, matches, plag, splits, log = label_setup(tmp_path)
    assert find_best_epoch(log) == (4, [2, 4])
    by_epoch, s = check_training_labels(info, matches, dd.link_songs(info, matches), plag, splits, config, log)
    bad = {frozenset(p) for p in [(0, 6), (1, 7), (2, 8), (3, 9)]}
    want = []
    for epoch in range(5):
        ds = make_pair_dataset(plag.iloc[:18].reset_index(drop=True), config, 42)
        ds.resample_negatives(epoch)
        want.append(sum(frozenset((a, b)) in bad for a, b, _ in ds.negatives))
    assert by_epoch["matching"].tolist() == want and sum(want) > 0
    assert s["total_pairs"] == 5 * 18 and s["total_matching"] == sum(want)
    assert s["worst_epoch"]["epoch"] == want.index(max(want))
    assert s["training_songs_duplicating_another"] == 2 and s["training_windows_matching_another_song"] == 8


def test_pair_lookup_ignores_order():
    info = fake_info({"a": ("train", 2), "b": ("train", 2)})
    look = PairLookup(info, fake_matches(info, [(1, 2)]))
    assert np.isin(look._key([2, 1, 0], [1, 2, 3]), look.all).tolist() == [True, True, False]


# --- Whole run --------------------------------------------------------


def build_drive(root: Path) -> dict:
    """A tiny copy of the Drive layout with planted duplicates."""
    res = root / "results"
    (res / "phase1").mkdir(parents=True)
    (res / "phase0").mkdir()
    (root / "checkpoints" / "e1_seed42").mkdir(parents=True)
    songs = [(f"train{i}", "train") for i in range(6)] + [(f"val{i}", "val") for i in range(3)] + [(f"test{i}", "test") for i in range(8)]
    wins = {s: [rand_mel(100 * n + k) for k in range(4)] for n, (s, _) in enumerate(songs)}
    wins["test0"] = copy.deepcopy(wins["train0"])  # whole-song duplicate
    wins["test1"][0] = copy.deepcopy(wins["train1"][0])  # one leftover window
    wins["val1"][0] = copy.deepcopy(wins["test2"][0])
    wins["test3"][0] = copy.deepcopy(wins["test4"][0])
    wins["test5"][0] = wins["test5"][1] = mel([60, 61, 62])  # short, identical, same song
    wins["train2"][0] = mel([60, 61, 62])  # short exact match that must be reported
    wrows, prows, ids, w = [], [], {s: [] for s in dd.SPLITS}, 0
    for s, split in songs:
        for e in wins[s]:
            ids[split].append(w)
            wrows.append({"window_id": w, "song_id": s, "start_bar": 4 * w, "elements": e})
            prows.append({"window_id": w, "song_id": s, "start_bar": 4 * w, "orig_elements": e, "plag_elements": e[1:],
                          "method": ("remove", "reverse", "switch", "transfer")[w % 4], "k": 1})
            w += 1
    pd.DataFrame(wrows).to_parquet(res / "windows.parquet", index=False)
    pd.DataFrame(prows).to_parquet(res / "plagiarized_windows.parquet", index=False)
    (res / "splits.json").write_text(json.dumps({"split_by": "song", "seed": 42, "window_ids": ids}))
    test = pd.DataFrame(prows).iloc[ids["test"]].reset_index(drop=True)
    np.save(res / "phase1" / "e1_fp32_scores.npy", np.eye(len(test), dtype=np.float32))
    test[["window_id", "song_id", "method", "k"]].to_csv(res / "phase1" / "e1_fp32_rows.csv", index_label="row_idx")
    pd.DataFrame({"epoch": range(3), "val_loss": [0.3, 0.1, 0.2]}).to_csv(res / "train_log_e1_seed42.csv", index=False)
    for f in ("results/manifest.csv", "results/extracted_elements.parquet", "checkpoints/e1_seed42/best.pt", "results/phase0/x.json"):
        (root / f).write_text("x")
    return ids


def test_whole_run_leaves_originals_alone(tmp_path, config, monkeypatch):
    monkeypatch.setattr(dd, "MIN_TEST_SONGS", 2)
    monkeypatch.setattr(dd, "MIN_TEST_WINDOWS", 5)
    build_drive(tmp_path)
    cfg = copy.deepcopy(config)
    res = tmp_path / "results"
    cfg["paths"]["results_dir"] = str(res)
    out = res / "phase2" / "step0"
    before = dd.checksum_originals(tmp_path)

    p1 = phase1_checks(cfg, out / "phase1_rule_check.json")
    assert p1["Phase 1 duplicate windows"]["got"] == 7  # test0 (4), test1 (1), and two short windows (no 8-note minimum there)

    info = dd.load_window_info(res / "windows.parquet", dd.read_json(res / "splits.json"))
    matches = dd.find_matches(info)
    links = dd.link_songs(info, matches)
    groups = dd.group_songs(info, links, 50)
    status, counts = dd.clean_windows(info, matches, groups)
    by_rule = status["dropped_by"].value_counts().to_dict()
    assert by_rule == {"rule3": 4, "rule4_train": 1, "rule4_val_test": 1, "rule4_test_test": 1, "rule5": 1}

    dd.write_json(out / "match_summary.json", dd.summarize_matches(info, matches))
    dd.write_json(out / "group_summary.json", dd.summarize_groups(info, links))
    dd.write_csv(out / "song_groups.csv", groups)
    dd.write_csv(out / "cleaning_counts.csv", counts)
    clean = dd.save_clean_data(res, out, status)
    checks = dd.verify_clean_data(res, clean, status)
    assert all(checks.values()), checks
    dd.write_json(out / "clean_checks.json", {k: bool(v) for k, v in checks.items()})
    short = dd.short_exact_matches(info[info["window_id"].isin(status.loc[status["kept"], "window_id"])])
    assert len(short) == 1 and {short.loc[0, "split_a"], short.loc[0, "split_b"]} == {"train", "test"}
    dd.write_csv(out / "short_exact_matches.csv", short)
    dd.write_json(out / "example_pairs.json", dd.example_pairs(info, matches, links, groups))
    plag = pd.read_parquet(res / "plagiarized_windows.parquet")
    _, labels = check_training_labels(info, matches, links, plag, dd.read_json(res / "splits.json"), cfg, res / "train_log_e1_seed42.csv")
    dd.write_json(out / "label_check.json", labels)
    base, per_query = score_clean_test(res, status, n_resamples=50)
    assert base["cnn"]["point_estimate"] == 1.0 and base["windows"] == len(per_query) == 25
    dd.write_json(out / "clean_baseline.json", base)

    text = build_report(out, [], p1)
    assert "## New baseline" in text and "nan" not in text.lower()
    assert dd.compare_checksums(before, dd.checksum_originals(tmp_path)) == []
    outside = {p for p in tmp_path.rglob("*") if p.is_file() and out not in p.parents}
    assert len(outside) == len(before)
    assert not list(out.rglob("*.tmp"))
    with pytest.raises(FileExistsError):
        dd.write_json(out / "clean_baseline.json", {})


def test_verification_catches_a_bad_clean_set(tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "MIN_TEST_SONGS", 1)
    monkeypatch.setattr(dd, "MIN_TEST_WINDOWS", 1)
    build_drive(tmp_path)
    res = tmp_path / "results"
    info = dd.load_window_info(res / "windows.parquet", dd.read_json(res / "splits.json"))
    nothing, _ = dd.clean_windows(info, fake_matches(info, []), NO_GROUPS)
    nothing["kept"] = True
    checks = dd.verify_clean_data(res, dd.save_clean_data(res, tmp_path / "out", nothing), nothing)
    assert not checks["no matches between splits"]
    assert not checks["no matches between different test songs"]
    assert not checks["no identical test windows"]


def test_stop_rule_blocks_saving(tmp_path):
    build_drive(tmp_path)
    res = tmp_path / "results"
    info = dd.load_window_info(res / "windows.parquet", dd.read_json(res / "splits.json"))
    status, _ = dd.clean_windows(info, fake_matches(info, []), NO_GROUPS)
    with pytest.raises(RuntimeError, match="STOP"):
        dd.save_clean_data(res, tmp_path / "out", status)
    assert not (tmp_path / "out").exists()


def test_checksums_notice_changes(tmp_path):
    build_drive(tmp_path)
    before = dd.checksum_originals(tmp_path)
    (tmp_path / "results" / "phase1" / "new.json").write_text("{}")
    (tmp_path / "results" / "manifest.csv").write_text("y")
    assert dd.compare_checksums(before, dd.checksum_originals(tmp_path)) == ["results/manifest.csv", "results/phase1/new.json"]
    (tmp_path / "results" / "manifest.csv").unlink()
    with pytest.raises(FileNotFoundError):
        dd.checksum_originals(tmp_path)


# --- Optional Lakh count ----------------------------------------------


def test_unused_lakh_count(tmp_path, config):
    import mido

    lmd = tmp_path / "lmd"
    lmd.mkdir()
    for i in range(12):
        mid, track = mido.MidiFile(), mido.MidiTrack()
        track.append(mido.MetaMessage("track_name", name="Melody" if i % 2 else "Piano"))
        track += [mido.Message("note_on", note=60, velocity=64, time=0), mido.Message("note_off", note=60, time=100)]
        mid.tracks.append(track)
        mid.save(lmd / f"{i}.mid")
    cfg = copy.deepcopy(config)
    cfg["paths"]["lmd_raw_dir"] = str(lmd)
    order = screening_order(lmd)
    pd.DataFrame({"path": [str(order[4])]}).to_csv(tmp_path / "m.csv", index=False)
    r = count_unused(cfg, tmp_path / "m.csv", tmp_path / "o.json", files_examined=5, chunk=3, workers=2)
    assert r["files_screened_now"] == 7
    assert r["songs_passing_screening"] == sum(int(p.stem) % 2 for p in order[5:])
    with pytest.raises(RuntimeError, match="STOP"):
        count_unused(cfg, tmp_path / "m.csv", tmp_path / "o2.json", files_examined=6)


# --- Diagnostics after step 0 -----------------------------------------


def test_stricter_rule_breaks_a_repeated_note_chain(tmp_path):
    real = [60, 62, 64, 65, 67, 69, 71, 72, 74, 76]
    info = make_info(
        [("a", "train", mel([40] * 10)), ("a", "train", mel([41] * 12)),
         ("b", "test", mel([80] * 10)), ("b", "test", mel([81] * 12)),
         ("c", "train", mel(real)), ("c", "train", mel(real[::-1])),
         ("d", "test", mel(real)), ("d", "test", mel(real[::-1]))], tmp_path)  # fmt: skip
    m = dd.find_matches(info)
    weak = few_pitch_step_match(info, m)
    assert set(zip(m.loc[weak, "song_a"], m.loc[weak, "song_b"])) == {("a", "b")}
    links = dd.link_songs(info, m)
    groups = dd.group_songs(info, links, 50)
    status, _ = dd.clean_windows(info, m, groups)
    gid = int(groups.loc[groups["song_id"] == "a", "group_id"].iloc[0])
    s = sample_group_links(info, m, links, groups, group_id=gid)
    assert s["links"] == s["links_resting_only_on_weak_pitch_step_matches"] == 1
    assert [w["different_pitches"] for w in s["samples"][0]["windows"]] == [1, 1]
    r = split_group(info, m, groups, status, group_id=gid)
    assert r["new_groups_from_old_group"] == [] and r["old_group_songs_no_longer_grouped"] == 2
    assert r["change_for_old_group_songs"]["test"] == {"songs_back": 1, "windows_back": 2, "windows_newly_dropped": 0}
    assert r["clean_windows_under_stricter_rule"] == {"train": 4, "val": 0, "test": 2}


def test_draw_takes_whole_songs_near_the_target():
    songs = np.array([f"s{i // 7}" for i in range(700)])
    idx = draw_songs(songs, 300, np.random.default_rng(0))
    assert abs(len(idx) - 300) <= 3 and len(idx) % 7 == 0
    assert len(draw_songs(songs, 10_000, np.random.default_rng(0))) == 700


def test_pool_control(tmp_path):
    build_drive(tmp_path)
    draws, s = pool_control(tmp_path / "results", target_windows=20, n_draws=5)
    assert len(draws) == 5 and s["full_pool"]["cnn"] == 1.0 and s["cnn"]["mean"] == 1.0
    assert (draws["windows"] == 20).all() and s["original_test_windows"] == 32


# --- Version 2 --------------------------------------------------------


def test_v2_needs_three_pitches_for_step_matches_only(tmp_path):
    two = [40, 40, 40, 40, 45, 40, 40, 40, 40, 40]
    three = [60, 60, 60, 62, 60, 60, 64, 60, 60, 60]
    info = make_info(
        [("a", "train", mel(two)), ("b", "test", mel([p + 7 for p in two])),  # steps, 2 pitches
         ("c", "train", mel(three)), ("d", "test", mel([p + 7 for p in three])),  # steps, 3 pitches
         ("e", "train", mel([50] * 9)), ("f", "test", mel([50] * 9))], tmp_path)  # fmt: skip
    v1 = dd.find_matches(info)
    v2 = dd.find_matches(info, min_step_pitches=dd.MIN_STEP_PITCHES)
    pairs = lambda m: {(r.window_a, r.window_b): r.match_type for r in m.itertuples()}
    assert pairs(v1) == {(0, 1): "steps", (2, 3): "steps", (4, 5): "both"}
    assert pairs(v2) == {(2, 3): "steps", (4, 5): "b"}  # identical tokens still count
    assert v2["exact"].all()
    assert dd.summarize_matches(info, v2)["pitch_step_only_with_2_or_fewer_pitches"] == 0


def test_composition_and_breakdown(tmp_path):
    info = make_info([("a", "test", mel([30] * 9)), ("b", "test", mel([60, 62, 64, 65, 67, 69, 71, 72]))], tmp_path)
    c = composition(info, {1}).set_index(["dataset", "measure", "split"])
    assert c.loc[("original", "1 or 2 different pitches", "test"), "windows"] == 1
    assert c.loc[("original", "median pitch below 40", "test"), "songs"] == 1
    assert c.loc[("clean v2", "median pitch below 40", "test"), "windows"] == 0
    per_query = pd.DataFrame({"window_id": [0, 1], "song_id": ["a", "b"], "ed_expected": [0.5, 1.0], "cnn_expected": [0.0, 1.0]})
    low, high = query_breakdown(per_query, info, n_resamples=20)
    assert (low["windows"], low["edit_distance"], low["cnn"]) == (1, 0.5, 0.0) and high["cnn"] == 1.0
