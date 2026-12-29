"""Tests for Phase 2 step 3 on made-up data."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from src import harder_copies as hc
from src import score_methods as sc
from src.baselines import edit_distance_similarity, extract_ngrams, ukkonen_similarity
from src.check_baseline_timing import cluster_bootstrap_ci

CONFIG = {"rendering": {"height": 128, "width": 320, "time_scale": 10.0}}


def window(*pitches, length=1.0):
    return [{"onset": i * length, "duration": length, "pitch": p} for i, p in enumerate(pitches)]


def random_window(rng):
    pitches = [int(rng.integers(60, 66)) if rng.random() > 0.3 else -1 for _ in range(int(rng.integers(3, 25)))]
    return window(*pitches, length=float(rng.choice([0.5, 1.0])))


def test_pitch_steps_ignore_a_key_change_and_raw_notes_do_not():
    original, up = window(60, 62, 64, 67), window(65, 67, 69, 72)
    m = sc.cpu_matrices([up], [original, window(65, 60, 72, 50)])
    assert m["ed_steps"][0, 0] == 1 and m["ed_raw"][0, 0] == 0 and m["ed_pitch"][0, 0] == 0
    assert m["combined"][0, 0] == 1
    assert m["section_steps"][0, 0] == 6  # 3 matching steps


def test_pitches_only_ignores_rests_and_lengths():
    a, b = window(60, -1, 62, -1, 64), window(60, 62, 64, length=2.0)
    m = sc.cpu_matrices([a], [b])
    assert m["ed_pitch"][0, 0] == 1 and m["ed_raw"][0, 0] < 1
    assert m["section_notes"][0, 0] == 0  # the lengths differ


def test_best_section_on_notes_ignores_rests():
    plain, rests = window(60, 62, 64), window(60, -1, 62, -1, 64)
    assert sc.cpu_matrices([plain, rests], [plain, rests])["section_notes"].tolist() == [[6, 6], [6, 6]]


def test_windows_with_too_few_notes_are_similar_to_nothing():
    one, rests = window(60), window(-1, -1)
    m = sc.cpu_matrices([one, rests], [one, rests, window(60, 62)])
    assert not m["ed_steps"].any() and not m["ngram_steps"].any() and not m["section_steps"].any()
    assert not m["ed_pitch"][1].any() and not m["ed_pitch"][:, 1].any()


def best_alignment(a, b):
    """Every pair of sections, aligned from end to end."""
    best = 0
    for i in range(len(a) + 1):
        for j in range(len(b) + 1):
            row = [-y for y in range(len(b) - j + 1)]
            for x, ta in enumerate(a[i:], 1):
                new = [-x]
                for y, tb in enumerate(b[j:], 1):
                    new.append(max(row[y - 1] + (2 if ta == tb else -1), row[y] - 1, new[y - 1] - 1))
                row = new
                best = max(best, max(row))
    return best


def test_fast_methods_agree_with_plain_versions():
    rng = np.random.default_rng(0)
    a, b = [random_window(rng) for _ in range(6)], [random_window(rng) for _ in range(9)]
    m = sc.cpu_matrices(a, b)
    for kind, edit, gram, section in (("raw", "ed_raw", "ngram_raw", None), ("steps", "ed_steps", "ngram_steps", "section_steps")):
        ta, tb = sc.tokens(a, kind), sc.tokens(b, kind)
        for i, x in enumerate(ta):
            for j, y in enumerate(tb):
                empty = not x or not y
                assert m[edit][i, j] == pytest.approx(0 if empty else edit_distance_similarity(x, y))
                ca, cb = extract_ngrams(x), extract_ngrams(y)
                want = 0 if empty else ukkonen_similarity(ca, cb, sum(ca.values()), sum(cb.values()))
                assert m[gram][i, j] == pytest.approx(want)
                if section:
                    assert m[section][i, j] == best_alignment(x, y)


def test_ties_are_averaged_for_both_scores():
    test = pd.DataFrame({"window_id": [1, 2, 3, 4], "song_id": ["a", "a", "b", "c"]})
    r = sc.per_query(np.array([[1.0, 1, 1, 0], [0, 0, 1, 0]]), [1, 4], test)
    assert r["exact"].tolist() == [pytest.approx(1 / 3), 0]
    assert r["right_song"].tolist() == [pytest.approx(2 / 3), 0]


def test_bootstrap_equals_phase1():
    rng = np.random.default_rng(1)
    values, songs = rng.random((50, 2)), [f"s{i}" for i in rng.integers(0, 12, 50)]
    boot = sc.song_bootstrap(values, songs, 300)
    old = cluster_bootstrap_ci(values[:, 0], songs, n_resamples=300, seed=42, compare_scores=values[:, 1])
    assert np.percentile(boot[:, 0], 2.5) == pytest.approx(old["ci95_low"])
    assert np.percentile(boot[:, 0] - boot[:, 1], 97.5) == pytest.approx(old["gap_vs_ref"]["ci95_high"])


def test_best_method_and_its_equals_are_marked():
    ids = list(range(40))
    songs = {i: f"s{i // 2}" for i in ids}
    values = {"ed_raw": [1.0] * 40, "ed_steps": [0.0] * 2 + [1.0] * 38, "ed_pitch": [0.0] * 40, "cnn": [1.0] * 40}
    part = pd.DataFrame([{"window_id": i, "method": m, "exact": v[i]} for m, v in values.items() for i in ids])
    out = {r["method"]: r for r in sc.compare(part, "exact", songs, 500)}
    assert out["ed_raw"]["best_mark"] and out["cnn"]["best_mark"] and not out["ed_pitch"]["best_mark"]
    assert out["ed_steps"]["best_mark"]  # its gap to the best has an interval that includes zero
    assert out["ed_pitch"]["gap_cnn"] == -100


def two_points_apart():
    """The method is exactly 2 points ahead of the CNN on every query. Songs and scores vary a lot."""
    rng = np.random.default_rng(5)
    cnn = rng.random(60) * 0.98
    songs = {i: f"s{s}" for i, s in enumerate(rng.integers(0, 15, 60))}
    values = {"ed_raw": cnn + 0.02, "cnn": cnn}
    part = pd.DataFrame([{"window_id": i, "method": m, "exact": v[i]} for m, v in values.items() for i in range(60)])
    return {r["method"]: r for r in sc.compare(part, "exact", songs, 500)}


def test_the_gap_to_the_cnn_uses_the_same_resampled_songs():
    ahead = two_points_apart()["ed_raw"]
    assert [ahead[k] for k in ("gap_cnn", "gap_low", "gap_high")] == pytest.approx([2, 2, 2])


def test_the_gap_to_the_best_uses_the_same_resampled_songs():
    out = two_points_apart()
    assert out["ed_raw"]["best_mark"] and not out["cnn"]["best_mark"]  # always 2 points behind, so not equal


def test_compare_gives_the_phase1_interval():
    rng = np.random.default_rng(6)
    ids = rng.permutation(50) + 100  # not in order, so songs must be looked up by query
    songs = {int(w): f"s{s}" for w, s in zip(ids, rng.integers(0, 12, 50))}
    values = {int(w): float(int(songs[int(w)][1:]) / 12 + 0.05 * rng.random()) for w in ids}  # depends on the song
    part = pd.DataFrame([{"window_id": w, "method": "ed_raw", "exact": v} for w, v in values.items()])
    got = sc.compare(part, "exact", songs, 300)[0]
    old = cluster_bootstrap_ci(np.array(list(values.values())), [songs[w] for w in values], n_resamples=300, seed=42)
    assert [got["low"], got["high"]] == pytest.approx([100 * old["ci95_low"], 100 * old["ci95_high"]])


def frame(n_songs, per_song):
    rng = np.random.default_rng(3)
    rows = []
    for i in range(n_songs * per_song):
        w = window(*(int(p) for p in rng.integers(50, 80, 12)), length=2.0)
        rows.append({"window_id": 100 + i, "song_id": f"s{i // per_song}", "orig_elements": w})
    return pd.DataFrame(rows)


def copies_of(test, queries=10):
    """Every condition is an unchanged copy, except that one query is skipped once."""
    rows = []
    for c in hc.CONDITIONS:
        for r in test.head(queries).itertuples(index=False):
            skipped = "too short" if (c == "partial_6" and r.window_id == 100) else ""
            changes = {"notes": [[0, 0.5], [1, 2.0]] if r.window_id % 2 else [[0, 0.5]], "absorbed": []}
            elements = [dict(e) for e in r.orig_elements]
            if c == "key_2":
                elements = [{**e, "pitch": e["pitch"] + 2} for e in elements]
            rows.append({"window_id": r.window_id, "condition": c, "skipped": skipped,
                         "elements": [] if skipped else elements,
                         "changes": json.dumps(changes) if c in sc.RHYTHM else "{}"})  # fmt: skip
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("step3")
    test = frame(6, 4)
    copies = copies_of(test)
    sc.run_cpu(out, test, copies, log=lambda _: None)
    rng = np.random.default_rng(4)
    for c in hc.CONDITIONS:
        ids, _ = sc.built(copies, c)
        sc.save_cnn(sc.cnn_path(out, c), rng.random((len(ids), len(test))).astype(np.float32), ids, test)
    return out, test, copies


def test_a_restart_keeps_finished_conditions(run):
    out, test, copies = run
    path = out / "cpu" / "01_control.csv"
    before, messages = path.stat().st_mtime_ns, []
    sc.run_cpu(out, test, copies, log=messages.append)
    assert path.stat().st_mtime_ns == before and all("done earlier" in m for m in messages)
    with pytest.raises(FileExistsError):
        sc.save_cnn(sc.cnn_path(out, "control"), np.zeros((1, len(test))), [100], test)


def test_tables_and_query_sets(run):
    out, test, copies = run
    results = sc.load_results(out, test)
    same = sc.same_picture(copies, test, CONFIG)
    assert ("control", 101) in same and ("key_2", 101) not in same
    assert len(sc.query_set(results, "all", same)) == (16 * 10 - 1) * 9
    assert sc.query_set(results, "all_16", same)["window_id"].nunique() == 9
    assert set(sc.query_set(results, "new_picture", same)["condition"]) == {"key_2"}

    summary = sc.summarize(results, test, same, n_resamples=50)
    split = sc.rhythm_split(results, test, copies, n_resamples=50)
    _, notes = sc.rhythm_groups(copies)
    text = sc.report(summary, split, notes)
    assert "added after step 2" in text and "gap to the CNN" in text and "shorter only" in text
    control = summary[(summary["set"] == "all") & (summary["condition"] == "control")]
    assert control[control["method"] == "ed_raw"]["accuracy"].tolist() == [100, 100]
    for name in sc.CHARTS:
        sc.plot_chart(summary, name, out / f"{name}.png")
        assert (out / f"{name}.png").stat().st_size > 1000

    cpu_only = sc.summarize(sc.load_results(out, test, sc.CPU_METHODS), test, same, n_resamples=50, sets=("all",))
    assert "CNN not included yet" in sc.report(cpu_only, sc.rhythm_split(
        sc.load_results(out, test, sc.CPU_METHODS), test, copies, n_resamples=50), notes)  # fmt: skip


def test_scores_saved_for_another_candidate_order_are_refused(tmp_path):
    test = frame(3, 4)
    path = tmp_path / "scores.npz"
    sc.save_cnn(path, np.zeros((1, len(test)), dtype=np.float32), [100], test.iloc[::-1])
    with pytest.raises(ValueError, match="other candidates"):
        sc.load_cnn_scores(path, test)


def test_a_cnn_file_with_another_query_is_refused(run, tmp_path):
    out, test, _ = run
    shutil.copytree(out, tmp_path / "copy")
    path = sc.cnn_path(tmp_path / "copy", "control")
    scores, ids = sc.load_cnn_scores(path, test)
    path.unlink()
    other = next(int(w) for w in test["window_id"] if w not in ids)
    sc.save_cnn(path, scores, [*ids[:-1], other], test)
    with pytest.raises(ValueError, match="different queries"):
        sc.load_results(tmp_path / "copy", test)


def test_control_check_passes_only_within_both_limits(run):
    out, test, copies = run
    scores, ids = sc.load_cnn_scores(sc.cnn_path(out, "control"), test)
    saved_test = test.sample(frac=1, random_state=0).reset_index(drop=True)  # saved in another order
    full = np.zeros((len(test), len(test)), dtype=np.float32)
    rows = {int(w): i for i, w in enumerate(saved_test["window_id"])}
    full[np.ix_([rows[w] for w in ids], [rows[w] for w in test["window_id"]])] = scores

    same = sc.check_control(scores, ids, test, saved_test, full)
    assert same["passed"] and same["difference"]["max"] == 0 and same["changed_queries"] == []
    shifted = sc.check_control(scores + 0.002, ids, test, saved_test, full)  # same ranks, different scores
    assert not shifted["passed"] and shifted["accuracy_ok"] and not shifted["scores_ok"]
    assert "limit is not changed" in sc.control_report(shifted)
    assert shifted["pairs_over"]["0.001"] == shifted["pairs"] and shifted["pairs_over"]["0.01"] == 0


def test_cnn_wrappers_with_a_stand_in_model():
    torch = pytest.importorskip("torch")

    class Fake(torch.nn.Module):
        def forward_branch(self, x):
            return x.sum(dim=(1, 2))

        def forward_head(self, a, b):
            return -(a - b).abs().sum(dim=1, keepdim=True)

    class Profile:
        precision, gpu_name, name = "fp32", "none", "a100"

    config = {**CONFIG, "model": {"flatten_dim": 320}, "eval_batch_size": 2, "evaluation": {"eval_precision": "fp32"}}
    windows = [window(60, 62), window(70, 72, 74), window(50)]
    device = torch.device("cpu")
    f = sc.cnn_features(Fake(), windows, config, Profile(), device)
    scores = sc.cnn_scores(Fake(), f, f, Profile(), device)
    assert scores.shape == (3, 3) and scores.argmax(axis=1).tolist() == [0, 1, 2]
    minutes = sc.expected_minutes(copies_of(frame(3, 4)), 100, 0.001, 1e-6)
    assert minutes["pairs"] == (16 * 10 - 1) * 100 and minutes["pictures"] == 16 * 10 - 1 + 100
