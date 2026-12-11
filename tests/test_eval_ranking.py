"""Unit tests for M9 (`src/eval_ranking.py`) acceptance criteria."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from src.bench import RuntimeProfile, resolve_device_profile, seed_everything
from src.data.plagiarize import apply_plagiarism_method
from src.eval_ranking import (
    aggregate_seed_metrics,
    compute_head_similarity_matrix,
    evaluate_model_ranking,
    evaluate_ranking_from_score_matrix,
    extract_branch_features,
)
from src.model import MPDSiameseCNN, load_config


@pytest.fixture(scope="module")
def config() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    return load_config(cfg_path)


def _build_synthetic_test_df(num_songs: int = 20, windows_per_song: int = 2) -> pd.DataFrame:
    """Create 40 synthetic test windows across 20 songs and all 4 plagiarism methods."""
    rng = random.Random(42)
    methods = ["remove", "reverse", "switch", "transfer"]
    rows: list[dict[str, Any]] = []
    wid = 0
    for s_idx in range(num_songs):
        song_id = f"test_song_{s_idx:03d}"
        for w_idx in range(windows_per_song):
            base_pitch = 30 + (wid * 2) % 70
            orig = [
                {"onset": float(b * 4 + q), "duration": 1.0, "pitch": base_pitch + (b + q) % 8}
                for b in range(8)
                for q in range(4)
            ]
            method = methods[wid % 4]
            plag, used_method = apply_plagiarism_method(
                orig, method=method, rng=rng, k=rng.randint(1, 4)
            )
            rows.append(
                {
                    "window_id": wid,
                    "song_id": song_id,
                    "start_bar": w_idx * 4,
                    "orig_elements": orig,
                    "plag_elements": plag,
                    "method": used_method,
                    "k": 1,
                }
            )
            wid += 1
    return pd.DataFrame(rows)


def test_oracle_scorer_scores_100_percent(config: dict) -> None:
    """Acceptance: an oracle scorer scores 100% across all pool sizes and generator methods."""
    test_df = _build_synthetic_test_df(num_songs=20, windows_per_song=2)
    n = len(test_df)
    methods = [str(m) for m in test_df["method"].tolist()]

    oracle_matrix = np.eye(n, dtype=np.float32)
    res = evaluate_ranking_from_score_matrix(
        score_matrix=oracle_matrix,
        methods=methods,
        pool_sizes=[10, 20, "all"],
        seed=42,
    )
    for pool_key in ("10", "20", "all"):
        assert res["ranking_accuracy_by_pool"][pool_key] == pytest.approx(1.0)
        for m in sorted(set(methods)):
            assert res["per_method_ranking_accuracy"][pool_key][m] == pytest.approx(1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for M9 GPU evaluation")
def test_untrained_model_scores_approx_inverse_pool_size(config: dict) -> None:
    """Acceptance: cached-branch fp16/bf16 extraction works and untrained model scores ~ 1/K."""
    cfg = copy.deepcopy(config)
    # Use smaller FC dimensions so evaluating 10 untrained initializations takes ~2 seconds
    # while keeping the full 5-layer CNN branch (98,560-d cached embeddings) and 3-layer head.
    cfg["model"]["fc_dims"] = [64, 32, 1]
    cfg["evaluation"]["pool_sizes"] = [5, 10, 20, "all"]

    test_df = _build_synthetic_test_df(num_songs=20, windows_per_song=2)
    profile = resolve_device_profile(cfg)
    device = torch.device("cuda:0")

    # 1. Verify branch embedding caching produces (N, 98560) fp16/bf16 tensor
    seed_everything(0)
    probe_model = MPDSiameseCNN(cfg).to(device)
    orig_elems = [[dict(e) for e in elems] for elems in test_df["orig_elements"].tolist()]
    f_orig = extract_branch_features(probe_model, orig_elems, cfg, profile, device)
    expected_dtype = torch.float16 if profile.precision == "fp16" else torch.bfloat16
    assert f_orig.shape == (40, int(cfg["model"]["flatten_dim"]))
    assert f_orig.dtype == expected_dtype
    del probe_model, f_orig
    torch.cuda.empty_cache()

    # 2. Evaluate across 10 random untrained model initializations and aggregate via D19 helper
    seed_results: list[dict[str, Any]] = []
    for s in range(10):
        seed_everything(s)
        untrained = MPDSiameseCNN(cfg)
        metrics = evaluate_model_ranking(
            model=untrained,
            test_df=test_df,
            config=cfg,
            seed=s,
        )
        assert metrics["gpu_name"] == profile.gpu_name
        assert 0.0 <= metrics["pair_accuracy"] <= 1.0
        assert 0.0 <= metrics["roc_auc"] <= 1.0
        assert len(metrics["per_method_ranking_accuracy"]["all"]) == 4
        seed_results.append(metrics)

    agg = aggregate_seed_metrics(seed_results)
    assert agg["gpu_name"] == profile.gpu_name
    assert agg["num_seeds"] == 10
    assert "mean" in agg["pair_accuracy"] and "std" in agg["pair_accuracy"]
    assert "mean" in agg["roc_auc"] and "std" in agg["roc_auc"]

    expected_targets = {
        "5": 1.0 / 5.0,
        "10": 1.0 / 10.0,
        "20": 1.0 / 20.0,
        "all": 1.0 / 40.0,
    }
    print(f"[M9 Test] Untrained 10-seed ranking means: {agg['ranking_accuracy_by_pool']}")
    for pool_key, target in expected_targets.items():
        observed = agg["ranking_accuracy_by_pool"][pool_key]["mean"]
        assert abs(observed - target) <= 0.12, (
            f"Pool {pool_key}: expected ~{target:.3f} (±0.12), got {observed:.3f}"
        )


def test_high_logit_ranking_avoids_bf16_sigmoid_ties() -> None:
    """Verify compute_head_similarity_matrix avoids bfloat16 sigmoid saturation ties."""

    class _MockHeadModel(torch.nn.Module):
        def forward_head(self, f_a: torch.Tensor, f_b: torch.Tensor) -> torch.Tensor:
            same = f_a[:, 0] == f_b[:, 0]
            logits = torch.where(same, torch.tensor(15.0, dtype=torch.bfloat16), torch.tensor(8.0, dtype=torch.bfloat16))
            return logits.unsqueeze(-1)

    # Confirm both 15.0 and 8.0 collapse to exact 1.0 under bfloat16 sigmoid
    assert float(torch.sigmoid(torch.tensor(15.0, dtype=torch.bfloat16))) == 1.0
    assert float(torch.sigmoid(torch.tensor(8.0, dtype=torch.bfloat16))) == 1.0

    feats = torch.arange(8, dtype=torch.bfloat16).unsqueeze(1)
    profile = RuntimeProfile(
        profile_name="a100",
        gpu_name="MockA100",
        compute_capability=(8, 0),
        precision="bf16",
        use_grad_scaler=False,
        allow_tf32=True,
    )
    mat = compute_head_similarity_matrix(
        model=_MockHeadModel(),  # type: ignore[arg-type]
        f_plag=feats,
        f_orig=feats,
        profile=profile,
        device=torch.device("cpu"),
        head_batch_size=16,
    )
    assert mat[0, 0] > mat[0, 1]
    res = evaluate_ranking_from_score_matrix(
        score_matrix=mat,
        methods=["remove", "reverse", "switch", "transfer"] * 2,
        pool_sizes=["all"],
        seed=42,
    )
    assert res["ranking_accuracy_by_pool"]["all"] == pytest.approx(1.0)

