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
    compute_tie_rate,
    evaluate_model_ranking,
    evaluate_pair_classification,
    evaluate_ranking_from_score_matrix,
    extract_branch_features,
    resolve_eval_precision,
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

    # 1. Verify legacy amp branch embedding caching produces (N, 98560) fp16/bf16 tensor
    seed_everything(0)
    probe_model = MPDSiameseCNN(cfg).to(device)
    orig_elems = [[dict(e) for e in elems] for elems in test_df["orig_elements"].tolist()]
    f_orig = extract_branch_features(
        probe_model, orig_elems, cfg, profile, device, eval_precision="amp"
    )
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
        eval_precision="amp",
    )
    assert mat[0, 0] > mat[0, 1]
    res = evaluate_ranking_from_score_matrix(
        score_matrix=mat,
        methods=["remove", "reverse", "switch", "transfer"] * 2,
        pool_sizes=["all"],
        seed=42,
    )
    assert res["ranking_accuracy_by_pool"]["all"] == pytest.approx(1.0)


def _make_toy_model_and_cfg(config: dict) -> tuple[MPDSiameseCNN, dict]:
    """Build a tiny MPDSiameseCNN for fast CPU-only precision unit tests."""
    cfg = copy.deepcopy(config)
    cfg["rendering"]["height"] = 16
    cfg["rendering"]["width"] = 32
    cfg["rendering"]["time_scale"] = 1.0
    cfg["model"]["conv_channels"] = [2, 4, 4, 4, 4]
    cfg["model"]["conv_strides"] = [1, 1, 1, 1, 1]
    cfg["model"]["conv_padding"] = 0
    # 5 conv layers k=3, s=1, p=0 subtract 10 from H and W: (16-10)*(32-10)*4 = 6*22*4 = 528
    cfg["model"]["flatten_dim"] = 528
    cfg["model"]["fc_dims"] = [16, 8, 1]
    seed_everything(7)
    model = MPDSiameseCNN(cfg).eval()
    return model, cfg


def _make_toy_df(n: int = 6) -> pd.DataFrame:
    methods = ["remove", "reverse", "switch", "transfer"]
    rows = []
    for i in range(n):
        orig = [{"onset": float(k * 4), "duration": 2.0, "pitch": (i + k) % 14} for k in range(4)]
        plag = [{"onset": float(k * 4), "duration": 2.0, "pitch": (i + k + 1) % 14} for k in range(4)]
        rows.append(
            {
                "window_id": i,
                "song_id": f"toy_song_{i}",
                "start_bar": 0,
                "orig_elements": orig,
                "plag_elements": plag,
                "method": methods[i % 4],
                "k": 1,
            }
        )
    return pd.DataFrame(rows)


def _mock_bf16_profile() -> RuntimeProfile:
    return RuntimeProfile(
        profile_name="a100",
        gpu_name="MockA100",
        compute_capability=(8, 0),
        precision="bf16",
        use_grad_scaler=False,
        allow_tf32=True,
    )


def test_fp32_mode_features_and_raw_logits_are_float32_before_cast(
    config: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fp32 mode keeps features and raw head logits float32 BEFORE any conversion."""
    model, cfg = _make_toy_model_and_cfg(config)
    df = _make_toy_df(6)
    profile = _mock_bf16_profile()
    device = torch.device("cpu")

    seen_branch_in: list[torch.dtype] = []
    seen_branch_out: list[torch.dtype] = []
    seen_head_in: list[tuple[torch.dtype, torch.dtype]] = []
    seen_head_out: list[torch.dtype] = []
    seen_autocast: list[tuple[torch.dtype, bool]] = []

    orig_branch = model.forward_branch
    orig_head = model.forward_head
    orig_autocast = torch.amp.autocast

    def spy_branch(x: torch.Tensor) -> torch.Tensor:
        seen_branch_in.append(x.dtype)
        out = orig_branch(x)
        seen_branch_out.append(out.dtype)
        return out

    def spy_head(fa: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
        seen_head_in.append((fa.dtype, fb.dtype))
        out = orig_head(fa, fb)
        seen_head_out.append(out.dtype)
        return out

    def spy_autocast(device_type: str, dtype: Any = None, enabled: bool = True, **kw: Any) -> Any:
        seen_autocast.append((dtype, enabled))
        return orig_autocast(device_type, dtype=dtype, enabled=enabled, **kw)

    monkeypatch.setattr(model, "forward_branch", spy_branch)
    monkeypatch.setattr(model, "forward_head", spy_head)
    monkeypatch.setattr(torch.amp, "autocast", spy_autocast)

    orig_elems = [list(e) for e in df["orig_elements"].tolist()]
    plag_elems = [list(e) for e in df["plag_elements"].tolist()]
    assert resolve_eval_precision(cfg) == "fp32"

    f_orig = extract_branch_features(model, orig_elems, cfg, profile, device, batch_size=3)
    f_plag = extract_branch_features(model, plag_elems, cfg, profile, device, batch_size=3)
    assert f_orig.dtype == torch.float32
    assert f_plag.dtype == torch.float32

    mat = compute_head_similarity_matrix(model, f_plag, f_orig, profile, device, head_batch_size=8)
    assert mat.dtype == np.float32

    _ = evaluate_pair_classification(model, f_plag, f_orig, df, cfg, profile, device, head_batch_size=8)

    assert all(dt == torch.float32 for dt in seen_branch_in)
    assert all(dt == torch.float32 for dt in seen_branch_out)
    assert all(a == torch.float32 and b == torch.float32 for a, b in seen_head_in)
    assert all(dt == torch.float32 for dt in seen_head_out)
    assert seen_autocast and all(enabled is False for _, enabled in seen_autocast)


def test_fp32_mode_matches_plain_float32_forward(config: dict) -> None:
    """Verify fp32-mode scores match a plain direct float32 model forward pass."""
    from src.data.render import render_from_config

    model, cfg = _make_toy_model_and_cfg(config)
    df = _make_toy_df(5)
    profile = _mock_bf16_profile()
    device = torch.device("cpu")

    orig_elems = [list(e) for e in df["orig_elements"].tolist()]
    plag_elems = [list(e) for e in df["plag_elements"].tolist()]

    f_orig = extract_branch_features(model, orig_elems, cfg, profile, device, eval_precision="fp32")
    f_plag = extract_branch_features(model, plag_elems, cfg, profile, device, eval_precision="fp32")
    mat = compute_head_similarity_matrix(
        model, f_plag, f_orig, profile, device, head_batch_size=7, eval_precision="fp32"
    )

    with torch.no_grad():
        ref = np.zeros((5, 5), dtype=np.float32)
        for i in range(5):
            img_p = torch.from_numpy(render_from_config(plag_elems[i], cfg)).unsqueeze(0).unsqueeze(0).float() / 255.0
            for j in range(5):
                img_o = torch.from_numpy(render_from_config(orig_elems[j], cfg)).unsqueeze(0).unsqueeze(0).float() / 255.0
                ref[i, j] = float(model(img_p, img_o).item())

    np.testing.assert_allclose(mat, ref, atol=1e-5, rtol=1e-5)


def test_amp_mode_follows_legacy_code_path(config: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 'amp' mode still caches bf16/fp16 features and passes amp dtype to autocast."""
    model, cfg = _make_toy_model_and_cfg(config)
    df = _make_toy_df(4)
    profile = _mock_bf16_profile()
    device = torch.device("cpu")

    seen_autocast: list[tuple[torch.dtype, bool]] = []
    orig_autocast = torch.amp.autocast

    def spy_autocast(device_type: str, dtype: Any = None, enabled: bool = True, **kw: Any) -> Any:
        seen_autocast.append((dtype, enabled))
        return orig_autocast(device_type, dtype=dtype, enabled=enabled, **kw)

    monkeypatch.setattr(torch.amp, "autocast", spy_autocast)

    orig_elems = [list(e) for e in df["orig_elements"].tolist()]
    plag_elems = [list(e) for e in df["plag_elements"].tolist()]

    f_orig = extract_branch_features(model, orig_elems, cfg, profile, device, eval_precision="amp")
    f_plag = extract_branch_features(model, plag_elems, cfg, profile, device, eval_precision="amp")
    assert f_orig.dtype == torch.bfloat16
    assert f_plag.dtype == torch.bfloat16

    # On CPU, autocast is disabled by _amp_dtype while cached features are already bf16;
    # stub forward_head to accept bf16 on CPU without altering production amp behavior.
    seen_head_dtypes: list[tuple[torch.dtype, torch.dtype]] = []

    def bf16_head(fa: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
        seen_head_dtypes.append((fa.dtype, fb.dtype))
        return (fa.float().mean(dim=1, keepdim=True) - fb.float().mean(dim=1, keepdim=True)).abs().to(torch.bfloat16)

    monkeypatch.setattr(model, "forward_head", bf16_head)

    _ = compute_head_similarity_matrix(model, f_plag, f_orig, profile, device, eval_precision="amp")
    _ = evaluate_pair_classification(model, f_plag, f_orig, df, cfg, profile, device, eval_precision="amp")
    assert seen_autocast and all(dt == torch.bfloat16 for dt, _ in seen_autocast)
    assert seen_head_dtypes and all(a == torch.bfloat16 and b == torch.bfloat16 for a, b in seen_head_dtypes)


def test_fp32_disables_and_restores_tf32_even_on_error(
    config: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify TF32 flags are forced False during fp32 eval and restored even if eval raises."""
    model, cfg = _make_toy_model_and_cfg(config)
    df = _make_toy_df(4)
    profile = _mock_bf16_profile()
    device = torch.device("cpu")

    prev_m = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_c = bool(torch.backends.cudnn.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        observed_inside: list[tuple[bool, bool]] = []

        def boom_head(fa: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
            observed_inside.append(
                (bool(torch.backends.cuda.matmul.allow_tf32), bool(torch.backends.cudnn.allow_tf32))
            )
            raise RuntimeError("boom during head eval")

        monkeypatch.setattr(model, "forward_head", boom_head)

        f_zero = torch.zeros((4, cfg["model"]["flatten_dim"]), dtype=torch.float32)
        with pytest.raises(RuntimeError, match="boom during head eval"):
            compute_head_similarity_matrix(model, f_zero, f_zero, profile, device, eval_precision="fp32")

        assert observed_inside == [(False, False)]
        assert bool(torch.backends.cuda.matmul.allow_tf32) is True
        assert bool(torch.backends.cudnn.allow_tf32) is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_m
        torch.backends.cudnn.allow_tf32 = prev_c


def test_compute_tie_rate() -> None:
    """Verify tie_rate counts share of rows with >1 candidate at exact top score."""
    mat = np.array(
        [
            [5.0, 4.0, 3.0],  # unique top
            [5.0, 5.0, 3.0],  # tie (2)
            [2.0, 2.0, 2.0],  # tie (3)
            [1.0, 9.0, 2.0],  # unique top
        ],
        dtype=np.float32,
    )
    assert compute_tie_rate(mat) == pytest.approx(0.5)

