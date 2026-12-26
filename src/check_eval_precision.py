"""Phase 1 — 500-Query Evaluation Precision Check (`amp` vs `fp32`).

Uses an existing `best.pt` checkpoint and the song-level test split to compare:
- Legacy `"amp"` evaluation (bf16/fp16 autocast + bf16/fp16 cached branch features)
- Fixed `"fp32"` evaluation (no autocast, TF32 disabled, float32 cached features & logits)

Picks 500 queries via `np.random.default_rng(42)` without replacement, ranks each
against ALL test originals, recomputes branch features independently for each mode,
reports tie rate, expected top-1 under random tie-breaking, strict unique top-1 flips
(wrong -> right, right -> wrong), runtime, and full-run fp32 runtime estimate.
Saves output to `results/phase1/precision_check_500.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.bench import resolve_device_profile, seed_everything
from src.eval_ranking import (
    _disable_tf32_if_fp32,
    compute_head_similarity_matrix,
    compute_tie_rate,
    extract_branch_features,
)
from src.model import MPDSiameseCNN, load_config


def _score_query_subset(
    score_matrix: np.ndarray,
    true_orig_indices: np.ndarray,
) -> dict[str, Any]:
    """Compute tie rate, expected top-1 (random tie-break), and strict unique top-1 flags."""
    scores = np.asarray(score_matrix, dtype=np.float64)
    n_q = int(scores.shape[0])
    row_max = scores.max(axis=1, keepdims=True)
    is_top = scores == row_max
    n_tied = is_top.sum(axis=1)
    true_is_top = is_top[np.arange(n_q), true_orig_indices]

    expected_top1_arr = np.where(true_is_top, 1.0 / n_tied.astype(np.float64), 0.0)
    strict_right_arr = true_is_top & (n_tied == 1)

    return {
        "tie_rate": compute_tie_rate(scores),
        "num_tied_queries": int(np.sum(n_tied > 1)),
        "expected_top1": float(np.mean(expected_top1_arr)),
        "strict_top1": float(np.mean(strict_right_arr)),
        "max_tie_count": int(np.max(n_tied)) if n_q > 0 else 0,
        "mean_tie_count_when_tied": (
            float(np.mean(n_tied[n_tied > 1])) if np.any(n_tied > 1) else 0.0
        ),
        "strict_right_flags": strict_right_arr,
        "n_tied": n_tied,
    }


def _run_mode(
    mode: str,
    model: MPDSiameseCNN,
    orig_elems: list[list[dict[str, Any]]],
    query_elems: list[list[dict[str, Any]]],
    config: dict[str, Any],
    profile: Any,
    device: torch.device,
    head_batch_size: int,
    batch_size: int | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run feature extraction + head scoring for one mode (`'amp'` or `'fp32'`)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    with _disable_tf32_if_fp32(mode) as tf32_settings:
        t_feat0 = time.perf_counter()
        f_orig = extract_branch_features(
            model=model,
            elements_list=orig_elems,
            config=config,
            profile=profile,
            device=device,
            batch_size=batch_size,
            eval_precision=mode,
        )
        f_query = extract_branch_features(
            model=model,
            elements_list=query_elems,
            config=config,
            profile=profile,
            device=device,
            batch_size=batch_size,
            eval_precision=mode,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        feat_sec = time.perf_counter() - t_feat0

        f_orig_dtype = str(f_orig.dtype)
        f_query_dtype = str(f_query.dtype)

        t_head0 = time.perf_counter()
        score_matrix = compute_head_similarity_matrix(
            model=model,
            f_plag=f_query,
            f_orig=f_orig,
            profile=profile,
            device=device,
            head_batch_size=head_batch_size,
            eval_precision=mode,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        head_sec = time.perf_counter() - t_head0

    total_sec = time.perf_counter() - t0
    del f_orig, f_query
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    timing = {
        "eval_precision": mode,
        "tf32_during_eval": tf32_settings,
        "feature_dtype_orig": f_orig_dtype,
        "feature_dtype_query": f_query_dtype,
        "feature_extract_sec": round(feat_sec, 3),
        "head_score_sec": round(head_sec, 3),
        "runtime_sec": round(total_sec, 3),
    }
    return score_matrix, timing


def run_precision_check(
    config: dict[str, Any],
    checkpoint_path: str | Path,
    plag_parquet: str | Path | None = None,
    splits_json: str | Path | None = None,
    output_json: str | Path | None = None,
    num_queries: int = 500,
    seed: int = 42,
    head_batch_size: int = 1024,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Compare `'amp'` and `'fp32'` ranking precision on `num_queries` test queries vs all originals."""
    seed_everything(int(seed))
    profile = resolve_device_profile(config)
    device = torch.device("cuda:0")

    res_dir = Path(config["paths"]["results_dir"])
    plag_path = Path(plag_parquet) if plag_parquet is not None else (res_dir / "plagiarized_windows.parquet")
    splits_path = Path(splits_json) if splits_json is not None else (res_dir / "splits.json")
    out_path = (
        Path(output_json)
        if output_json is not None
        else (res_dir / "phase1" / "precision_check_500.json")
    )

    plag_df = pd.read_parquet(plag_path)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    test_ids = set(int(w) for w in splits["window_ids"]["test"])
    train_ids = set(int(w) for w in splits["window_ids"]["train"])
    val_ids = set(int(w) for w in splits["window_ids"]["val"])

    # Sanity-check song-level split integrity
    test_df = plag_df[plag_df["window_id"].astype(int).isin(test_ids)].reset_index(drop=True)
    test_songs = set(test_df["song_id"].astype(str))
    train_songs = set(plag_df[plag_df["window_id"].astype(int).isin(train_ids)]["song_id"].astype(str))
    val_songs = set(plag_df[plag_df["window_id"].astype(int).isin(val_ids)]["song_id"].astype(str))
    cross_song_overlap = len(test_songs & (train_songs | val_songs))
    split_by = splits.get("split_by", "unknown")

    n_total = len(test_df)
    n_q = min(int(num_queries), n_total)
    rng = np.random.default_rng(int(seed))
    query_indices = rng.choice(n_total, size=n_q, replace=False)

    orig_elems = [[dict(e) for e in elems] for elems in test_df["orig_elements"].tolist()]
    query_elems = [
        [dict(e) for e in test_df.iloc[int(idx)]["plag_elements"]] for idx in query_indices
    ]

    model = MPDSiameseCNN(config)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    print(
        f"[Precision Check] GPU={profile.gpu_name} | profile_precision={profile.precision} | "
        f"queries={n_q}/{n_total} | split_by={split_by} | cross_split_songs={cross_song_overlap}"
    )

    scores_amp, meta_amp = _run_mode(
        "amp", model, orig_elems, query_elems, config, profile, device, head_batch_size, batch_size
    )
    res_amp = _score_query_subset(scores_amp, query_indices)

    scores_fp32, meta_fp32 = _run_mode(
        "fp32", model, orig_elems, query_elems, config, profile, device, head_batch_size, batch_size
    )
    res_fp32 = _score_query_subset(scores_fp32, query_indices)

    # Compare strict unique top-1 flips
    amp_right = res_amp.pop("strict_right_flags")
    fp32_right = res_fp32.pop("strict_right_flags")
    res_amp.pop("n_tied")
    res_fp32.pop("n_tied")

    w2r_mask = (~amp_right) & fp32_right
    r2w_mask = amp_right & (~fp32_right)
    both_right = int(np.sum(amp_right & fp32_right))
    both_wrong = int(np.sum((~amp_right) & (~fp32_right)))

    abs_diff = np.abs(scores_fp32.astype(np.float64) - scores_amp.astype(np.float64))

    # Full-run fp32 estimate:
    # - `f_orig` is already full (n_total); `f_plag` scales from n_q -> n_total
    #   (approximate total feature extraction as `meta_fp32['feature_extract_sec'] * 2 * n_total / (n_total + n_q)`)
    # - head scoring scales linearly with number of queries (n_total / n_q)
    est_feat_full = meta_fp32["feature_extract_sec"] * (2.0 * n_total) / max(n_total + n_q, 1)
    est_head_full = meta_fp32["head_score_sec"] * (float(n_total) / max(n_q, 1))
    est_full_sec = est_feat_full + est_head_full

    payload: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "gpu_name": profile.gpu_name,
        "profile_precision": profile.precision,
        "split_by": split_by,
        "cross_split_song_overlap": cross_song_overlap,
        "seed": int(seed),
        "num_queries": n_q,
        "pool_size_all": n_total,
        "amp": {**meta_amp, **res_amp},
        "fp32": {**meta_fp32, **res_fp32},
        "flips_strict_unique_top1": {
            "wrong_to_right": int(np.sum(w2r_mask)),
            "right_to_wrong": int(np.sum(r2w_mask)),
            "both_right": both_right,
            "both_wrong": both_wrong,
            "net_gain_queries": int(np.sum(w2r_mask) - np.sum(r2w_mask)),
            "wrong_to_right_window_ids": [
                int(test_df.iloc[int(query_indices[i])]["window_id"])
                for i in np.flatnonzero(w2r_mask)[:25]
            ],
            "right_to_wrong_window_ids": [
                int(test_df.iloc[int(query_indices[i])]["window_id"])
                for i in np.flatnonzero(r2w_mask)[:25]
            ],
        },
        "score_abs_diff_fp32_vs_amp": {
            "mean": float(np.mean(abs_diff)),
            "median": float(np.median(abs_diff)),
            "p99": float(np.percentile(abs_diff, 99)),
            "max": float(np.max(abs_diff)),
        },
        "estimated_full_fp32_run": {
            "est_feature_extract_sec": round(est_feat_full, 1),
            "est_head_score_sec": round(est_head_full, 1),
            "est_total_sec": round(est_full_sec, 1),
            "est_total_min": round(est_full_sec / 60.0, 2),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== 500-Query Precision Check (all 5,112 test originals) ===")
    print(f"Saved -> {out_path}")
    print(
        f"AMP : tie_rate={payload['amp']['tie_rate']:.4f} | "
        f"expected_top1={payload['amp']['expected_top1']:.4f} | "
        f"strict_top1={payload['amp']['strict_top1']:.4f} | "
        f"runtime={payload['amp']['runtime_sec']:.2f}s "
        f"(feat={payload['amp']['feature_extract_sec']:.2f}s, head={payload['amp']['head_score_sec']:.2f}s) | "
        f"feat_dtype={payload['amp']['feature_dtype_orig']} | TF32={payload['amp']['tf32_during_eval']}"
    )
    print(
        f"FP32: tie_rate={payload['fp32']['tie_rate']:.4f} | "
        f"expected_top1={payload['fp32']['expected_top1']:.4f} | "
        f"strict_top1={payload['fp32']['strict_top1']:.4f} | "
        f"runtime={payload['fp32']['runtime_sec']:.2f}s "
        f"(feat={payload['fp32']['feature_extract_sec']:.2f}s, head={payload['fp32']['head_score_sec']:.2f}s) | "
        f"feat_dtype={payload['fp32']['feature_dtype_orig']} | TF32={payload['fp32']['tf32_during_eval']}"
    )
    flips = payload["flips_strict_unique_top1"]
    print(
        f"Flips (strict unique top-1): wrong->right={flips['wrong_to_right']} | "
        f"right->wrong={flips['right_to_wrong']} | both_right={flips['both_right']} | "
        f"both_wrong={flips['both_wrong']}"
    )
    print(
        f"Score |fp32 - amp|: mean={payload['score_abs_diff_fp32_vs_amp']['mean']:.6f} | "
        f"median={payload['score_abs_diff_fp32_vs_amp']['median']:.6f} | "
        f"p99={payload['score_abs_diff_fp32_vs_amp']['p99']:.6f} | "
        f"max={payload['score_abs_diff_fp32_vs_amp']['max']:.6f}"
    )
    est = payload["estimated_full_fp32_run"]
    print(
        f"Estimated full FP32 run ({n_total}x{n_total}): "
        f"{est['est_total_sec']:.1f}s (~{est['est_total_min']:.2f} min) "
        f"[feat={est['est_feature_extract_sec']:.1f}s + head={est['est_head_score_sec']:.1f}s]"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 — 500-Query AMP vs FP32 Precision Check")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to best.pt checkpoint")
    parser.add_argument("--plag_parquet", type=str, default=None, help="Override plagiarized parquet")
    parser.add_argument("--splits_json", type=str, default=None, help="Override splits.json")
    parser.add_argument("--output", type=str, default=None, help="Override output JSON path")
    parser.add_argument("--num_queries", type=int, default=500, help="Number of sampled queries (default: 500)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--head_batch_size", type=int, default=1024, help="Head pair batch size")
    parser.add_argument("--batch_size", type=int, default=None, help="Override branch feature batch size")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt_path = (
        args.checkpoint
        if args.checkpoint is not None
        else str(Path(cfg["paths"]["checkpoints_dir"]) / "best.pt")
    )
    run_precision_check(
        config=cfg,
        checkpoint_path=ckpt_path,
        plag_parquet=args.plag_parquet,
        splits_json=args.splits_json,
        output_json=args.output,
        num_queries=args.num_queries,
        seed=args.seed,
        head_batch_size=args.head_batch_size,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
