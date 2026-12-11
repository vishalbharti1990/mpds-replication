"""Unit tests for M10 (`src/baselines.py`) acceptance criteria."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.baselines import (
    compute_baseline_score_matrices,
    edit_distance_similarity,
    elements_to_tokens,
    evaluate_baselines,
    extract_ngrams,
    sum_common_similarity,
    tversky_similarity,
    ukkonen_similarity,
)
from src.data.plagiarize import apply_plagiarism_method
from src.model import load_config


@pytest.fixture(scope="module")
def config() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    return load_config(cfg_path)


def test_tokenization_and_measure_identities(config: dict) -> None:
    """Acceptance: identical sequences score 1.0, disjoint score 0.0, single edit matches manual math."""
    seq_a = [
        {"onset": 0.0, "duration": 1.0, "pitch": 60},
        {"onset": 1.0, "duration": 1.0, "pitch": 62},
        {"onset": 2.0, "duration": 1.0, "pitch": 64},
        {"onset": 3.0, "duration": 1.0, "pitch": 65},
    ]
    seq_b_edit = [
        {"onset": 0.0, "duration": 1.0, "pitch": 60},
        {"onset": 1.0, "duration": 1.0, "pitch": 62},
        {"onset": 2.0, "duration": 1.0, "pitch": 64},
        {"onset": 3.0, "duration": 1.0, "pitch": 67},
    ]
    seq_c_disjoint = [
        {"onset": 0.0, "duration": 0.5, "pitch": 80},
        {"onset": 0.5, "duration": 0.5, "pitch": 81},
        {"onset": 1.0, "duration": 0.5, "pitch": 82},
        {"onset": 1.5, "duration": 0.5, "pitch": 83},
    ]

    tok_a = elements_to_tokens(seq_a)
    tok_b = elements_to_tokens(seq_b_edit)
    tok_c = elements_to_tokens(seq_c_disjoint)
    assert tok_a == [(60, 1.0), (62, 1.0), (64, 1.0), (65, 1.0)]

    n = int(config["baselines"]["ngram_n"])
    alpha = float(config["baselines"]["tversky_alpha"])
    beta = float(config["baselines"]["tversky_beta"])

    cnt_a = extract_ngrams(tok_a, n=n)
    cnt_b = extract_ngrams(tok_b, n=n)
    cnt_c = extract_ngrams(tok_c, n=n)
    tot_a, tot_b, tot_c = sum(cnt_a.values()), sum(cnt_b.values()), sum(cnt_c.values())
    set_a, set_b, set_c = set(cnt_a.keys()), set(cnt_b.keys()), set(cnt_c.keys())

    # Identical sequences -> 1.0
    assert sum_common_similarity(cnt_a, cnt_a, tot_a) == pytest.approx(1.0)
    assert ukkonen_similarity(cnt_a, cnt_a, tot_a, tot_a) == pytest.approx(1.0)
    assert tversky_similarity(set_a, set_a, alpha=alpha, beta=beta) == pytest.approx(1.0)
    assert edit_distance_similarity(tok_a, tok_a) == pytest.approx(1.0)

    # Disjoint sequences -> 0.0
    assert sum_common_similarity(cnt_a, cnt_c, tot_a) == pytest.approx(0.0)
    assert ukkonen_similarity(cnt_a, cnt_c, tot_a, tot_c) == pytest.approx(0.0)
    assert tversky_similarity(set_a, set_c, alpha=alpha, beta=beta) == pytest.approx(0.0)
    assert edit_distance_similarity(tok_a, tok_c) == pytest.approx(0.0)

    # Single last-note edit: 1 of 2 trigrams shared, 1 of 4 tokens substituted
    assert sum_common_similarity(cnt_a, cnt_b, tot_a) == pytest.approx(0.5)
    assert ukkonen_similarity(cnt_a, cnt_b, tot_a, tot_b) == pytest.approx(0.5)
    assert tversky_similarity(set_a, set_b, alpha=alpha, beta=beta) == pytest.approx(0.5)
    assert edit_distance_similarity(tok_a, tok_b) == pytest.approx(0.75)


def test_baseline_ranking_ordering_matches_table4(config: dict) -> None:
    """Acceptance: Table 4 ordering holds (edit_distance highest, 3-gram measures below)."""
    cfg = copy.deepcopy(config)
    rng = random.Random(42)
    pentatonic = [60, 62, 64, 67, 69]
    methods = ["remove", "reverse", "switch", "transfer"]

    rows: list[dict[str, Any]] = []
    for wid in range(60):
        n_len = rng.choice([8, 10, 12, 16])
        orig = [
            {"onset": float(i * 2.0), "duration": 2.0, "pitch": rng.choice(pentatonic)}
            for i in range(n_len)
        ]
        plag, used_method = apply_plagiarism_method(orig, methods[wid % 4], rng=rng, k=4)
        rows.append(
            {
                "window_id": wid,
                "song_id": f"song_{wid // 2:03d}",
                "start_bar": (wid % 2) * 4,
                "orig_elements": orig,
                "plag_elements": plag,
                "method": used_method,
                "k": 4,
            }
        )

    test_df = pd.DataFrame(rows)
    res = evaluate_baselines(test_df=test_df, config=cfg, seed=42)
    measures = res["measures"]
    assert set(measures.keys()) == {"sum_common", "ukkonen", "tversky_equal", "edit_distance"}

    all_accs = {name: m["ranking_accuracy_by_pool"]["all"] for name, m in measures.items()}
    print(f"[M10 Test] Baseline full-pool accuracies: {all_accs}")

    for name, m in measures.items():
        for pool_key in ("10", "100", "1000", "all"):
            assert 0.0 <= m["ranking_accuracy_by_pool"][pool_key] <= 1.0
            assert len(m["per_method_ranking_accuracy"][pool_key]) == 4

    ngram_max = max(all_accs["sum_common"], all_accs["ukkonen"], all_accs["tversky_equal"])
    assert all_accs["edit_distance"] > ngram_max, (
        f"Expected edit_distance to beat all 3-gram measures (Table 4 ordering), got {all_accs}"
    )


def test_fast_matrices_match_pairwise_reference(config: dict) -> None:
    """Verify fast inverted-postings & RapidFuzz cdist match naive pairwise math exactly."""
    cfg = copy.deepcopy(config)
    n = int(cfg["baselines"]["ngram_n"])
    alpha = float(cfg["baselines"]["tversky_alpha"])
    beta = float(cfg["baselines"]["tversky_beta"])

    repeated = [{"onset": float(i), "duration": 1.0, "pitch": 60} for i in range(6)]
    short = [
        {"onset": 0.0, "duration": 0.5, "pitch": 64},
        {"onset": 0.5, "duration": 0.5, "pitch": 67},
    ]
    empty: list[dict[str, Any]] = []
    varied = [
        {"onset": float(i), "duration": 1.0, "pitch": p}
        for i, p in enumerate([60, 62, 64, 60, 62, 64, 65])
    ]

    seqs = [repeated, short, empty, varied]
    df = pd.DataFrame(
        [{"orig_elements": o, "plag_elements": p} for o, p in zip(seqs, reversed(seqs))]
    )
    fast = compute_baseline_score_matrices(df, cfg)

    tok_orig = [elements_to_tokens(e) for e in df["orig_elements"].tolist()]
    tok_plag = [elements_to_tokens(e) for e in df["plag_elements"].tolist()]
    cnt_orig = [extract_ngrams(t, n=n) for t in tok_orig]
    cnt_plag = [extract_ngrams(t, n=n) for t in tok_plag]

    num = len(df)
    for i in range(num):
        cp, np_tot, up = cnt_plag[i], sum(cnt_plag[i].values()), set(cnt_plag[i].keys())
        for j in range(num):
            co, no_tot, uo = cnt_orig[j], sum(cnt_orig[j].values()), set(cnt_orig[j].keys())
            assert fast["sum_common"][i, j] == pytest.approx(
                sum_common_similarity(cp, co, np_tot), abs=1e-5
            )
            assert fast["ukkonen"][i, j] == pytest.approx(
                ukkonen_similarity(cp, co, np_tot, no_tot), abs=1e-5
            )
            assert fast["tversky_equal"][i, j] == pytest.approx(
                tversky_similarity(up, uo, alpha=alpha, beta=beta), abs=1e-5
            )
            assert fast["edit_distance"][i, j] == pytest.approx(
                edit_distance_similarity(tok_plag[i], tok_orig[j]), abs=1e-5
            )
