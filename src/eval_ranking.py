"""M9 — Cached-Branch Ranking & Pair Evaluation (`src/eval_ranking.py`).

Implements:
- Section 5 (`M9 — Ranking evaluation`) & Decisions `D17`, `D18`, `D19`:
  - Extracts 98,560-d branch embeddings (`forward_branch`) once per test window and
    caches them in hardware precision (`fp16` on T4, `bf16` on L4/A100/G4).
  - Scores all `(plagiarized_i, original_j)` pairs through `forward_head` in batches,
    producing an `(N, N)` similarity matrix.
  - Ranks each test plagiarized window against original pools for all pool sizes in
    `D18` (`{10, 100, 1000, "all"}`), with seeded random tie-breaking so tied scores
    yield unbiased `1 / pool_size` chance accuracy.
  - Reports balanced test-pair accuracy at threshold `0.5`, `ROC-AUC`, per-generator
    accuracy (`remove`, `reverse`, `switch`, `transfer`), `mean ± std` over seeds,
    and GPU type (`D19`).
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.bench import RuntimeProfile, resolve_device_profile, seed_everything
from src.data.pairs import SiamesePairDataset
from src.data.render import render_from_config
from src.model import MPDSiameseCNN, load_config


def _amp_dtype(profile: RuntimeProfile, device: torch.device) -> tuple[torch.dtype, bool]:
    """Return `(amp_dtype, use_autocast)` for the given device and RuntimeProfile."""
    dtype = (
        torch.float16
        if profile.precision == "fp16"
        else (torch.bfloat16 if profile.precision == "bf16" else torch.float32)
    )
    use_autocast = device.type == "cuda" and profile.precision in ("fp16", "bf16")
    return dtype, use_autocast


def resolve_eval_batch_size(config: dict[str, Any], profile: RuntimeProfile) -> int:
    """Resolve `eval_batch_size` ('auto' -> 128 on T4 <= 16 GB VRAM, 256 on larger GPUs)."""
    val = config.get("eval_batch_size", "auto")
    if str(val).lower() != "auto":
        return max(1, int(val))
    if torch.cuda.is_available():
        total_bytes = torch.cuda.get_device_properties(0).total_memory
        if total_bytes <= 16.5 * (1024.0**3) or profile.profile_name == "t4":
            return 128
        return 256
    return 128


@torch.no_grad()
def extract_branch_features(
    model: MPDSiameseCNN,
    elements_list: list[list[dict[str, Any]]],
    config: dict[str, Any],
    profile: RuntimeProfile,
    device: torch.device,
    batch_size: int | None = None,
) -> torch.Tensor:
    """Compute and cache `(N, flatten_dim)` branch embeddings in `fp16`/`bf16`."""
    model.eval()
    bs = resolve_eval_batch_size(config, profile) if batch_size is None else max(1, int(batch_size))
    amp_dtype, use_autocast = _amp_dtype(profile, device)
    flatten_dim = int(config["model"].get("flatten_dim", 98560))

    n = len(elements_list)
    if n == 0:
        return torch.empty((0, flatten_dim), dtype=amp_dtype, device=device)

    chunks: list[torch.Tensor] = []
    for start in range(0, n, bs):
        batch_elems = elements_list[start : start + bs]
        imgs = [render_from_config(elems, config) for elems in batch_elems]
        batch_tensor = (
            torch.from_numpy(np.stack(imgs, axis=0))
            .unsqueeze(1)
            .to(device=device, dtype=torch.float32)
            / 255.0
        )
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_autocast):
            feats = model.forward_branch(batch_tensor)
        chunks.append(feats.to(dtype=amp_dtype))

    return torch.cat(chunks, dim=0)


@torch.no_grad()
def compute_head_similarity_matrix(
    model: MPDSiameseCNN,
    f_plag: torch.Tensor,
    f_orig: torch.Tensor,
    profile: RuntimeProfile,
    device: torch.device,
    head_batch_size: int = 1024,
) -> np.ndarray:
    """Score all `(i, j)` pairs through `forward_head` as raw `float32` logits `(N, M)`.

    Ranks on pre-sigmoid `float32` logits rather than `bf16`/`fp16` `sigmoid(logits)`
    because `bfloat16` `sigmoid` saturates to exact `1.0` above `logit ~ 6.24`,
    causing artificial ties while monotonic ranking order is identical.
    """
    model.eval()
    n_plag = int(f_plag.shape[0])
    n_orig = int(f_orig.shape[0])
    if n_plag == 0 or n_orig == 0:
        return np.zeros((n_plag, n_orig), dtype=np.float32)

    amp_dtype, use_autocast = _amp_dtype(profile, device)
    total_pairs = n_plag * n_orig
    flat_scores = np.empty(total_pairs, dtype=np.float32)
    step = max(1, int(head_batch_size))

    for p_start in range(0, total_pairs, step):
        p_end = min(total_pairs, p_start + step)
        pair_indices = torch.arange(p_start, p_end, device=device, dtype=torch.long)
        i_idx = torch.div(pair_indices, n_orig, rounding_mode="floor")
        j_idx = pair_indices % n_orig

        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_autocast):
            logits = model.forward_head(f_plag[i_idx], f_orig[j_idx]).squeeze(-1)

        flat_scores[p_start:p_end] = logits.detach().cpu().to(torch.float32).numpy()

    return flat_scores.reshape(n_plag, n_orig)


def evaluate_ranking_from_score_matrix(
    score_matrix: np.ndarray,
    methods: list[str],
    pool_sizes: list[int | str],
    seed: int = 42,
) -> dict[str, Any]:
    """Compute top-1 retrieval accuracy across `pool_sizes` with unbiased tie-breaking.

    `score_matrix[i, j]` is the similarity score between plagiarized query `i` and original `j`.
    """
    scores = np.asarray(score_matrix, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError(f"Expected square (N, N) score_matrix, got shape {scores.shape}")
    n = int(scores.shape[0])
    if len(methods) != n:
        raise ValueError(f"Expected {n} method labels matching score_matrix rows, got {len(methods)}")

    unique_methods = sorted({str(m) for m in methods})
    resolved_sizes: dict[str, int] = {}
    ranking_accuracy_by_pool: dict[str, float] = {}
    per_method_ranking_accuracy: dict[str, dict[str, float]] = {}

    if n == 0:
        for spec in pool_sizes:
            key = "all" if str(spec).lower() == "all" else str(int(spec))
            resolved_sizes[key] = 0
            ranking_accuracy_by_pool[key] = 0.0
            per_method_ranking_accuracy[key] = {}
        return {
            "num_queries": 0,
            "pool_sizes_resolved": resolved_sizes,
            "ranking_accuracy_by_pool": ranking_accuracy_by_pool,
            "per_method_ranking_accuracy": per_method_ranking_accuracy,
        }

    all_indices = np.arange(n, dtype=np.int64)
    for spec in pool_sizes:
        is_all = str(spec).lower() == "all"
        pool_key = "all" if is_all else str(int(spec))
        k = n if is_all else min(max(1, int(spec)), n)
        resolved_sizes[pool_key] = int(k)

        pool_offset = 999983 if is_all else int(spec) * 1009
        rng = np.random.default_rng(int(seed) + pool_offset)

        correct_flags = np.zeros(n, dtype=np.float64)
        for i in range(n):
            if k >= n:
                pool_indices = all_indices
            else:
                others = np.concatenate([all_indices[:i], all_indices[i + 1 :]])
                distractors = rng.choice(others, size=k - 1, replace=False)
                pool_indices = np.concatenate([np.array([i], dtype=np.int64), distractors])

            cand_scores = scores[i, pool_indices]
            max_score = float(np.max(cand_scores))
            tied_positions = np.flatnonzero(cand_scores == max_score)
            winner_pos = int(rng.choice(tied_positions))
            correct_flags[i] = 1.0 if int(pool_indices[winner_pos]) == i else 0.0

        ranking_accuracy_by_pool[pool_key] = float(np.mean(correct_flags))
        method_dict: dict[str, float] = {}
        for m in unique_methods:
            mask = np.array([str(meth) == m for meth in methods], dtype=bool)
            if np.any(mask):
                method_dict[m] = float(np.mean(correct_flags[mask]))
        per_method_ranking_accuracy[pool_key] = method_dict

    return {
        "num_queries": n,
        "pool_sizes_resolved": resolved_sizes,
        "ranking_accuracy_by_pool": ranking_accuracy_by_pool,
        "per_method_ranking_accuracy": per_method_ranking_accuracy,
    }


@torch.no_grad()
def evaluate_pair_classification(
    model: MPDSiameseCNN,
    f_plag: torch.Tensor,
    f_orig: torch.Tensor,
    test_df: pd.DataFrame,
    config: dict[str, Any],
    profile: RuntimeProfile,
    device: torch.device,
    seed: int = 42,
    head_batch_size: int = 1024,
) -> dict[str, Any]:
    """Evaluate threshold-0.5 accuracy, ROC-AUC, and per-method accuracy on balanced pairs.

    Uses cached `f_orig` and `f_plag` branch embeddings for all `N` positive pairs and
    `N` D10 cross-song negative pairs built by `SiamesePairDataset`. `per_method_pair_accuracy`
    reports positive-pair accuracy at `threshold` per plagiarism generator method.
    """
    from sklearn.metrics import roc_auc_score

    model.eval()
    threshold = float(config["evaluation"].get("threshold", 0.5))
    df = test_df.reset_index(drop=True)
    n = len(df)
    if n == 0:
        return {
            "num_pairs": 0,
            "threshold": threshold,
            "pair_accuracy": 0.0,
            "roc_auc": float("nan"),
            "per_method_pair_accuracy": {},
        }

    ds = SiamesePairDataset(df, config=config, seed=int(seed), preload=False)
    amp_dtype, use_autocast = _amp_dtype(profile, device)

    # Index positive pairs (0..N-1) and D10 negative pairs (N..2N-1)
    idx_a_list: list[int] = list(range(n))
    idx_b_list: list[int] = list(range(n))
    use_plag_b: list[bool] = [True] * n
    y_true: list[float] = [1.0] * n

    for anchor_i, partner_j, is_plag in ds.negatives:
        idx_a_list.append(int(anchor_i))
        idx_b_list.append(int(partner_j))
        use_plag_b.append(bool(is_plag))
        y_true.append(0.0)

    total_pairs = len(y_true)
    y_score = np.empty(total_pairs, dtype=np.float32)
    step = max(1, int(head_batch_size))

    idx_a_t = torch.tensor(idx_a_list, device=device, dtype=torch.long)
    idx_b_t = torch.tensor(idx_b_list, device=device, dtype=torch.long)
    use_plag_t = torch.tensor(use_plag_b, device=device, dtype=torch.bool)

    for start in range(0, total_pairs, step):
        end = min(total_pairs, start + step)
        fa = f_orig[idx_a_t[start:end]]
        b_indices = idx_b_t[start:end]
        plag_mask = use_plag_t[start:end].unsqueeze(-1)
        fb = torch.where(plag_mask, f_plag[b_indices], f_orig[b_indices])

        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_autocast):
            logits = model.forward_head(fa, fb)
        probs = torch.sigmoid(logits.squeeze(-1).to(torch.float32))
        y_score[start:end] = probs.detach().cpu().numpy()

    y_true_arr = np.asarray(y_true, dtype=np.float32)
    y_pred = (y_score >= threshold).astype(np.float32)
    pair_acc = float(np.mean(y_pred == y_true_arr))
    roc_auc = float(roc_auc_score(y_true_arr, y_score)) if len(np.unique(y_true_arr)) > 1 else float("nan")

    pos_pred = y_pred[:n]
    pos_true = y_true_arr[:n]
    methods = [str(m) for m in ds.methods]
    per_method_pair_acc: dict[str, float] = {}
    for m in sorted(set(methods)):
        mask = np.array([meth == m for meth in methods], dtype=bool)
        if np.any(mask):
            per_method_pair_acc[m] = float(np.mean(pos_pred[mask] == pos_true[mask]))

    return {
        "num_pairs": total_pairs,
        "threshold": threshold,
        "pair_accuracy": pair_acc,
        "roc_auc": roc_auc,
        "per_method_pair_accuracy": per_method_pair_acc,
    }


def evaluate_model_ranking(
    model: MPDSiameseCNN,
    test_df: pd.DataFrame,
    config: dict[str, Any],
    seed: int = 42,
    head_batch_size: int = 1024,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Run full M9 ranking & balanced pair evaluation on `test_df` using GPU cached branches."""
    actual_seed = int(seed)
    seed_everything(actual_seed)

    profile = resolve_device_profile(config)
    device = torch.device("cuda:0")
    model = model.to(device)
    model.eval()

    df = test_df.reset_index(drop=True)
    orig_elems = [[dict(e) for e in elems] for elems in df["orig_elements"].tolist()]
    plag_elems = [[dict(e) for e in elems] for elems in df["plag_elements"].tolist()]
    methods = [str(m) for m in df["method"].tolist()]

    f_orig = extract_branch_features(
        model=model,
        elements_list=orig_elems,
        config=config,
        profile=profile,
        device=device,
        batch_size=batch_size,
    )
    f_plag = extract_branch_features(
        model=model,
        elements_list=plag_elems,
        config=config,
        profile=profile,
        device=device,
        batch_size=batch_size,
    )

    score_matrix = compute_head_similarity_matrix(
        model=model,
        f_plag=f_plag,
        f_orig=f_orig,
        profile=profile,
        device=device,
        head_batch_size=head_batch_size,
    )
    pool_sizes = list(config["evaluation"]["pool_sizes"])
    ranking_res = evaluate_ranking_from_score_matrix(
        score_matrix=score_matrix,
        methods=methods,
        pool_sizes=pool_sizes,
        seed=actual_seed,
    )
    pair_res = evaluate_pair_classification(
        model=model,
        f_plag=f_plag,
        f_orig=f_orig,
        test_df=df,
        config=config,
        profile=profile,
        device=device,
        seed=actual_seed,
        head_batch_size=head_batch_size,
    )

    del f_orig, f_plag
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "seed": actual_seed,
        "gpu_name": profile.gpu_name,
        "precision": profile.precision,
        "num_test_windows": len(df),
        "ranking_accuracy_by_pool": ranking_res["ranking_accuracy_by_pool"],
        "per_method_ranking_accuracy": ranking_res["per_method_ranking_accuracy"],
        "pool_sizes_resolved": ranking_res["pool_sizes_resolved"],
        "pair_accuracy": pair_res["pair_accuracy"],
        "roc_auc": pair_res["roc_auc"],
        "per_method_pair_accuracy": pair_res["per_method_pair_accuracy"],
        "threshold": pair_res["threshold"],
    }


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    ddof = 1 if len(arr) > 1 else 0
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=ddof)),
    }


def aggregate_seed_metrics(seed_metrics_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate `mean ± std` across multiple seed evaluations and enforce D19 GPU consistency."""
    if not seed_metrics_list:
        raise ValueError("seed_metrics_list must not be empty")

    gpu_names = {str(m["gpu_name"]) for m in seed_metrics_list}
    if len(gpu_names) > 1:
        raise ValueError(
            f"D19 hardware consistency violated: seeds ran on multiple GPUs {sorted(gpu_names)}"
        )
    gpu_name = next(iter(gpu_names))

    pool_keys = list(seed_metrics_list[0]["ranking_accuracy_by_pool"].keys())
    agg_ranking: dict[str, dict[str, float]] = {}
    agg_per_method_ranking: dict[str, dict[str, dict[str, float]]] = {}

    for pk in pool_keys:
        agg_ranking[pk] = _mean_std([float(m["ranking_accuracy_by_pool"][pk]) for m in seed_metrics_list])
        method_keys = sorted(seed_metrics_list[0]["per_method_ranking_accuracy"].get(pk, {}).keys())
        agg_per_method_ranking[pk] = {
            mk: _mean_std(
                [float(m["per_method_ranking_accuracy"][pk][mk]) for m in seed_metrics_list]
            )
            for mk in method_keys
        }

    pair_methods = sorted(seed_metrics_list[0].get("per_method_pair_accuracy", {}).keys())
    agg_per_method_pair = {
        mk: _mean_std([float(m["per_method_pair_accuracy"][mk]) for m in seed_metrics_list])
        for mk in pair_methods
    }

    return {
        "gpu_name": gpu_name,
        "num_seeds": len(seed_metrics_list),
        "seeds": [int(m["seed"]) for m in seed_metrics_list],
        "pair_accuracy": _mean_std([float(m["pair_accuracy"]) for m in seed_metrics_list]),
        "roc_auc": _mean_std([float(m["roc_auc"]) for m in seed_metrics_list]),
        "ranking_accuracy_by_pool": agg_ranking,
        "per_method_ranking_accuracy": agg_per_method_ranking,
        "per_method_pair_accuracy": agg_per_method_pair,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="M9 — Cached-Branch Ranking & Pair Evaluation")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint (default best.pt)")
    parser.add_argument("--plag_parquet", type=str, default=None, help="Override plagiarized parquet")
    parser.add_argument("--splits_json", type=str, default=None, help="Override splits.json")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    parser.add_argument("--dry_run", action="store_true", help="Evaluate on dry-run artifacts")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    res_dir = Path(cfg["paths"]["results_dir"])
    ckpt_path = Path(
        args.checkpoint
        if args.checkpoint is not None
        else (Path(cfg["paths"]["checkpoints_dir"]) / "best.pt")
    )
    plag_path = Path(
        args.plag_parquet
        if args.plag_parquet is not None
        else (res_dir / "plagiarized_windows.parquet")
    )
    splits_path = Path(
        args.splits_json if args.splits_json is not None else (res_dir / "splits.json")
    )
    out_path = Path(args.output if args.output is not None else (res_dir / "eval_ranking.json"))

    plag_df = pd.read_parquet(plag_path)
    splits = json.loads(splits_path.read_text())
    test_df = plag_df[plag_df["window_id"].isin(splits["window_ids"]["test"])].reset_index(drop=True)

    model = MPDSiameseCNN(cfg)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)

    metrics = evaluate_model_ranking(model=model, test_df=test_df, config=cfg, seed=seed)
    metrics["checkpoint"] = str(ckpt_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2))
    print(f"[M9] Ranking evaluation saved to {out_path}")
    print(
        f"[M9] Ranking={metrics['ranking_accuracy_by_pool']} | "
        f"PairAcc={metrics['pair_accuracy']:.4f} | ROC-AUC={metrics['roc_auc']:.4f}"
    )


if __name__ == "__main__":
    main()

