"""Unit tests for Phase 1 Part 1 (Version E rest check) & Part 2 (cross-split duplicates)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.check_rest_and_duplicates import (
    _evaluate_filtered_pool,
    count_version_e_stats,
    elements_to_intervals,
    find_nearest_train_matches,
    label_similarity,
    run_cross_split_duplicate_check,
    run_rest_check,
    tokenize_version_e,
)
from src.model import load_config


@pytest.fixture(scope="module")
def config() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    return load_config(cfg_path)


def test_tokenize_version_e_and_collapse_stats() -> None:
    """Verify Version E strips all rests and counts empty & identical windows accurately."""
    e_with_rest = [
        {"onset": 0.0, "duration": 1.0, "pitch": 60},
        {"onset": 1.0, "duration": 2.0, "pitch": -1},
        {"onset": 3.0, "duration": 1.0, "pitch": 64},
    ]
    e_no_rest = [
        {"onset": 0.0, "duration": 0.5, "pitch": 60},
        {"onset": 0.5, "duration": 0.5, "pitch": 64},
    ]
    e_all_rest = [{"onset": 0.0, "duration": 4.0, "pitch": -1}]

    t1 = tokenize_version_e(e_with_rest)
    t2 = tokenize_version_e(e_no_rest)
    t3 = tokenize_version_e(e_all_rest)

    assert t1 == [(60, 0.0), (64, 0.0)]
    assert t2 == [(60, 0.0), (64, 0.0)]
    assert t3 == []

    stats = count_version_e_stats([t1, t2, t3], [t1, t1, t3], ["sA", "sB", "sC"])
    assert stats["empty_orig_windows"] == 1
    assert stats["dup_orig_groups"] == 1
    assert stats["orig_windows_in_dup_groups"] == 2
    assert stats["identical_orig_pairs_diff_song"] == 1
    assert stats["identical_orig_pairs_same_song"] == 0
    assert stats["orig_eq_plag_after_rest_removal"] == 3


def test_intervals_transposition_and_min_notes() -> None:
    """Verify interval match excludes <8 notes, strips rests, and matches transposed copies."""
    short = [{"onset": float(i), "duration": 1.0, "pitch": 60 + i} for i in range(7)]
    assert elements_to_intervals(short, min_notes=8) is None

    orig = [
        {"onset": float(i), "duration": 1.0, "pitch": (-1 if i == 3 else 60 + i)}
        for i in range(9)  # 8 pitched notes + 1 rest
    ]
    transposed = [
        {"onset": float(i), "duration": 1.0, "pitch": (-1 if i == 3 else 65 + i)}
        for i in range(9)  # shifted +5 semitones
    ]
    int_o = elements_to_intervals(orig, min_notes=8)
    int_t = elements_to_intervals(transposed, min_notes=8)
    assert int_o is not None and int_t is not None
    assert int_o == int_t

    sims, idxs = find_nearest_train_matches([int_o, None], [int_t], label="test_int")
    assert sims[0] == pytest.approx(1.0)
    assert idxs[0] == 0
    assert sims[1] is None and idxs[1] is None


def test_fixed_label_cutoffs() -> None:
    """Verify exact (1.0), near (>=0.9), neither (<0.9), and excluded_lt8 cutoffs."""
    assert label_similarity(1.0) == "exact"
    assert label_similarity(0.9999999999) == "exact"
    assert label_similarity(0.90) == "near"
    assert label_similarity(0.95) == "near"
    assert label_similarity(0.8999) == "neither"
    assert label_similarity(0.0) == "neither"
    assert label_similarity(None) == "excluded_lt8"


def test_filtered_pool_removes_both_rows_and_columns() -> None:
    """Verify removing an exact/near window removes it both as a query and as a candidate."""
    # Query 1 originally loses to candidate 0 (score 10 vs 5). Once candidate 0 is removed,
    # query 1 becomes uniquely top-1 (5 vs 1)!
    ed_mat = np.array(
        [
            [9.0, 2.0, 1.0],
            [10.0, 5.0, 1.0],
            [1.0, 2.0, 8.0],
        ],
        dtype=np.float32,
    )
    cnn_mat = np.array(
        [
            [9.0, 1.0, 1.0],
            [2.0, 6.0, 1.0],
            [1.0, 1.0, 7.0],
        ],
        dtype=np.float32,
    )
    res = _evaluate_filtered_pool([1, 2], ["s0", "s1", "s2"], ed_mat, cnn_mat, n_bootstrap=100, seed=42)
    assert res["num_kept_windows"] == 2
    assert res["num_removed_windows"] == 1
    assert res["ed_a_song_bootstrap_ci"]["point_estimate"] == pytest.approx(1.0)
    assert res["cnn_song_bootstrap_ci"]["point_estimate"] == pytest.approx(1.0)
    assert res["ed_a_song_bootstrap_ci"]["gap_vs_ref"]["point_estimate"] == pytest.approx(0.0)


def test_end_to_end_and_no_overwrite(tmp_path: Path, config: dict) -> None:
    """Verify Part 1 and Part 2 run end-to-end on tiny fixtures and refuse to overwrite."""
    cfg = json.loads(json.dumps(config))
    res_dir = tmp_path / "results"
    p1_dir = res_dir / "phase1"
    p1_dir.mkdir(parents=True, exist_ok=True)
    cfg["paths"]["results_dir"] = str(res_dir)

    def _mel(shift: int, n: int = 8) -> list[dict]:
        return [{"onset": float(i), "duration": 1.0, "pitch": 60 + shift + (i % 5)} for i in range(n)]

    win_rows = [
        {"window_id": 0, "song_id": "tr0", "start_bar": 0, "elements": _mel(0)},
        {"window_id": 1, "song_id": "tr1", "start_bar": 0, "elements": _mel(10)},
        {"window_id": 2, "song_id": "te0", "start_bar": 0, "elements": _mel(0)},   # exact dup of tr0
        {"window_id": 3, "song_id": "te1", "start_bar": 0, "elements": _mel(4)},   # transposed dup of tr0
        {"window_id": 4, "song_id": "te2", "start_bar": 0, "elements": [{"onset": 0.0, "duration": 1.0, "pitch": 72}]},
    ]
    plag_rows = [
        {"window_id": 2, "song_id": "te0", "start_bar": 0, "orig_elements": _mel(0), "plag_elements": _mel(0)[:-1], "method": "remove", "k": 1},
        {"window_id": 3, "song_id": "te1", "start_bar": 0, "orig_elements": _mel(4), "plag_elements": _mel(4)[:-1], "method": "remove", "k": 1},
        {"window_id": 4, "song_id": "te2", "start_bar": 0, "orig_elements": [{"onset": 0.0, "duration": 1.0, "pitch": 72}], "plag_elements": [{"onset": 0.0, "duration": 1.0, "pitch": 74}], "method": "switch", "k": 1},
    ]
    pd.DataFrame(win_rows).to_parquet(res_dir / "windows.parquet", index=False)
    pd.DataFrame(plag_rows).to_parquet(res_dir / "plagiarized_windows.parquet", index=False)
    (res_dir / "splits.json").write_text(json.dumps({"window_ids": {"train": [0, 1], "val": [], "test": [2, 3, 4]}}))

    np.save(p1_dir / "e1_fp32_scores.npy", np.eye(3, dtype=np.float32))
    pd.DataFrame({"row_idx": [0, 1, 2], "window_id": [2, 3, 4], "song_id": ["te0", "te1", "te2"], "method": ["remove", "remove", "switch"], "k": [1, 1, 1]}).to_csv(p1_dir / "e1_fp32_rows.csv", index=False)

    re_out = p1_dir / "rest_check_version_e.json"
    dp_out = p1_dir / "cross_split_duplicates.json"

    r1 = run_rest_check(cfg, output_json=re_out, n_bootstrap=50)
    assert re_out.exists()
    assert r1["cnn_fp32"] is not None

    r2 = run_cross_split_duplicate_check(cfg, output_json=dp_out, n_bootstrap=50)
    assert dp_out.exists()
    assert r2["version_b"]["groups"]["exact"]["windows"] == 1
    assert r2["pitch_interval"]["groups"]["exact"]["windows"] == 2
    assert r2["pitch_interval"]["groups"]["excluded_lt8"]["windows"] == 1

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_rest_check(cfg, output_json=re_out, n_bootstrap=50)
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_cross_split_duplicate_check(cfg, output_json=dp_out, n_bootstrap=50)
