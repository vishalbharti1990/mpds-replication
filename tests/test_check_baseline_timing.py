"""Unit tests for Phase 1 (V6/C1) baseline timing-precision parity check."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.check_baseline_timing import (
    cluster_bootstrap_ci,
    compute_per_query_expected_top1,
    evaluate_decision_rule,
    run_timing_parity_check,
    tokenize_elements,
)
from src.model import load_config


@pytest.fixture(scope="module")
def config() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    return load_config(cfg_path)


def test_tokenize_all_four_versions(config: dict) -> None:
    """Verify A (0.01), B (round 0.1), C (CNN 0.1 grid), and D (pitch-only keeping rests)."""
    elems = [
        # Regular note with repeating triplet duration
        {"onset": 0.0, "duration": 0.3333, "pitch": 60},
        # Second triplet: onset 0.3333 -> col 3, end 0.6666 -> col 7 => grid dur = 0.4!
        {"onset": 0.3333, "duration": 0.3333, "pitch": 62},
        # Micro-rest (<0.05q): rounded 0.00 in A, 0.0 in B, 0.0 in C, (-1, 0.0) in D
        {"onset": 0.6666, "duration": 0.0014, "pitch": -1},
        # Very short pitched note (<0.05q): CNN renders min 1 pixel => grid dur = 0.1!
        {"onset": 1.0, "duration": 0.02, "pitch": 64},
        # Clipped note past 32.0q window boundary
        {"onset": 32.5, "duration": 1.0, "pitch": 67},
    ]

    tok_a = tokenize_elements(elems, "A_round_001", config)
    tok_b = tokenize_elements(elems, "B_round_01", config)
    tok_c = tokenize_elements(elems, "C_cnn_grid_01", config)
    tok_d = tokenize_elements(elems, "D_pitch_only", config)

    assert tok_a == [(60, 0.33), (62, 0.33), (-1, 0.0), (64, 0.02), (67, 1.0)]
    assert tok_b == [(60, 0.3), (62, 0.3), (-1, 0.0), (64, 0.0), (67, 1.0)]
    assert tok_c == [(60, 0.3), (62, 0.4), (-1, 0.0), (64, 0.1), (67, 0.0)]
    assert tok_d == [(60, 0.0), (62, 0.0), (-1, 0.0), (64, 0.0), (67, 0.0)]

    with pytest.raises(ValueError, match="Unknown token version"):
        tokenize_elements(elems, "invalid", config)


def test_per_query_expected_top1_and_song_bootstrap() -> None:
    """Verify exact expected top-1 under ties and deterministic song-level cluster bootstrap."""
    mat = np.array(
        [
            [5.0, 1.0, 1.0, 1.0],  # true=0 unique top -> 1.0
            [5.0, 5.0, 1.0, 1.0],  # true=1 tied with 0 -> 0.5
            [1.0, 1.0, 9.0, 9.0],  # true=2 tied with 3 -> 0.5
            [9.0, 1.0, 1.0, 2.0],  # true=3 beaten by 0 -> 0.0
        ],
        dtype=np.float32,
    )
    pq = compute_per_query_expected_top1(mat)
    np.testing.assert_allclose(pq, [1.0, 0.5, 0.5, 0.0])

    songs = ["sA", "sA", "sB", "sC"]
    ref = np.array([1.0, 0.0, 0.0, 0.0])
    ci1 = cluster_bootstrap_ci(pq, songs, n_resamples=500, seed=42, compare_scores=ref)
    ci2 = cluster_bootstrap_ci(pq, songs, n_resamples=500, seed=42, compare_scores=ref)
    assert ci1 == ci2
    assert ci1["num_songs"] == 3
    assert ci1["num_windows"] == 4
    assert ci1["point_estimate"] == pytest.approx(0.5)
    assert ci1["ci95_low"] <= ci1["point_estimate"] <= ci1["ci95_high"]
    assert ci1["gap_vs_ref"]["point_estimate"] == pytest.approx(0.25)
    assert ci1["gap_vs_ref"]["ci95_low"] <= ci1["gap_vs_ref"]["point_estimate"] <= ci1["gap_vs_ref"]["ci95_high"]


def test_evaluate_decision_rule() -> None:
    """Verify all 3 pre-registered decision-rule branches."""
    assert evaluate_decision_rule(0.92) == "the lead doesn't depend on fine timing"
    assert evaluate_decision_rule(0.90) == "the lead doesn't depend on fine timing"
    assert evaluate_decision_rule(0.86) == "it partly depends on it"
    assert evaluate_decision_rule(0.8331) == "it partly depends on it"
    assert evaluate_decision_rule(0.8330) == "it came from fine timing"


def test_run_timing_parity_skips_missing_cnn_and_refuses_overwrite(
    tmp_path: Path, config: dict
) -> None:
    """Verify missing CNN matrix skips CNN gracefully and existing output is never overwritten."""
    cfg = json.loads(json.dumps(config))
    res_dir = tmp_path / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    cfg["paths"]["results_dir"] = str(res_dir)

    rows = []
    for i in range(4):
        orig = [{"onset": float(k * 2), "duration": 2.0, "pitch": 60 + ((i + k) % 7)} for k in range(6)]
        plag = [{"onset": float(k * 2), "duration": 2.0, "pitch": 60 + ((i + k) % 7)} for k in range(5)]
        rows.append(
            {
                "window_id": i,
                "song_id": f"s{i}",
                "start_bar": 0,
                "orig_elements": orig,
                "plag_elements": plag,
                "method": "remove",
                "k": 1,
            }
        )
    plag_path = res_dir / "plagiarized_windows.parquet"
    splits_path = res_dir / "splits.json"
    out_path = res_dir / "phase1" / "baseline_timing_parity.json"
    pd.DataFrame(rows).to_parquet(plag_path, index=False)
    splits_path.write_text(json.dumps({"window_ids": {"train": [], "val": [], "test": [0, 1, 2, 3]}}))

    payload = run_timing_parity_check(
        config=cfg,
        plag_parquet=plag_path,
        splits_json=splits_path,
        cnn_scores_npy=res_dir / "phase1" / "does_not_exist.npy",
        cnn_rows_csv=res_dir / "phase1" / "does_not_exist.csv",
        output_json=out_path,
        n_bootstrap=100,
        enforce_version_a_gate=False,
    )
    assert out_path.exists()
    assert payload["cnn_fp32"] is None
    assert "Missing saved CNN score matrix" in payload["cnn_status"]
    assert set(payload["token_versions"].keys()) == {
        "A_round_001",
        "B_round_01",
        "C_cnn_grid_01",
        "D_pitch_only",
    }

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_timing_parity_check(
            config=cfg,
            plag_parquet=plag_path,
            splits_json=splits_path,
            output_json=out_path,
            enforce_version_a_gate=False,
        )
