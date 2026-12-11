"""M10 — Symbolic N-Gram & Edit-Distance Baselines (`src/baselines.py`).

Implements the four symbolic melody similarity baselines from Table 4 of Park et al. (2022)
under the exact same ranking protocol (`D18`, `evaluate_ranking_from_score_matrix`) as M9:
- Tokens: each `(pitch, R)` element in a window becomes one discrete token `(pitch, round(duration, 2))`.
- Measures (default `ngram_n = 3`, `tversky_alpha = tversky_beta = 0.5` from `config.yaml`):
  1. `sum_common`: shared n-gram overlap normalized by query n-gram count.
  2. `ukkonen`: normalized L1 n-gram count-difference similarity.
  3. `tversky_equal`: Tversky set similarity on unique n-grams with `alpha = beta = 0.5`.
  4. `edit_distance`: normalized Levenshtein similarity `1 - dist / max_len` via `rapidfuzz`.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from rapidfuzz import process as _RFProcess
    from rapidfuzz.distance import Levenshtein as _RFLevenshtein
except ImportError:  # pragma: no cover - pure-Python fallback if rapidfuzz is absent
    _RFProcess = None
    _RFLevenshtein = None

from src.eval_ranking import evaluate_ranking_from_score_matrix
from src.model import load_config

Token = tuple[int, float]
NGram = tuple[Token, ...]


def elements_to_tokens(elements: list[dict[str, Any]]) -> list[Token]:
    """Convert window element dicts into `(pitch, rounded_R)` token sequences."""
    return [(int(el["pitch"]), round(float(el["duration"]), 2)) for el in elements]


def extract_ngrams(tokens: list[Token], n: int = 3) -> Counter[NGram]:
    """Extract contiguous token n-grams; shorter non-empty sequences form a single tuple."""
    if not tokens:
        return Counter()
    if len(tokens) < n:
        return Counter([tuple(tokens)])
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def sum_common_similarity(
    c_a: Counter[NGram], c_b: Counter[NGram], n_a: int
) -> float:
    """Shared n-gram count divided by query n-gram count `N_A`."""
    if n_a == 0:
        return 1.0 if len(c_b) == 0 else 0.0
    shared = sum(min(c_a[g], c_b[g]) for g in (c_a.keys() & c_b.keys()))
    return float(shared) / float(n_a)


def ukkonen_similarity(
    c_a: Counter[NGram], c_b: Counter[NGram], n_a: int, n_b: int
) -> float:
    """Normalized Ukkonen L1 n-gram count-difference similarity in `[0, 1]`."""
    total = n_a + n_b
    if total == 0:
        return 1.0
    diff = sum(abs(c_a[g] - c_b[g]) for g in (c_a.keys() | c_b.keys()))
    return 1.0 - (float(diff) / float(total))


def tversky_similarity(
    u_a: set[NGram], u_b: set[NGram], alpha: float = 0.5, beta: float = 0.5
) -> float:
    """Tversky set similarity on unique n-gram sets with weights `alpha` and `beta`."""
    inter = len(u_a & u_b)
    denom = float(inter) + float(alpha) * len(u_a - u_b) + float(beta) * len(u_b - u_a)
    if denom == 0.0:
        return 1.0
    return float(inter) / denom


def _python_levenshtein_normalized(tokens_a: list[Token], tokens_b: list[Token]) -> float:
    """Pure-Python normalized Levenshtein similarity fallback."""
    la, lb = len(tokens_a), len(tokens_b)
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev = dp[0]
        dp[0] = i
        tok_i = tokens_a[i - 1]
        for j in range(1, lb + 1):
            temp = dp[j]
            cost = 0 if tok_i == tokens_b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return 1.0 - float(dp[lb]) / float(max(la, lb))


def edit_distance_similarity(tokens_a: list[Token], tokens_b: list[Token]) -> float:
    """Normalized Levenshtein similarity `1 - dist / max_len` via `rapidfuzz`."""
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0
    if _RFLevenshtein is not None:
        return float(_RFLevenshtein.normalized_similarity(tokens_a, tokens_b))
    return _python_levenshtein_normalized(tokens_a, tokens_b)


def _compute_ngram_matrices(
    cnt_plag: list[Counter[NGram]],
    cnt_orig: list[Counter[NGram]],
    alpha: float,
    beta: float,
    mat_sum_common: np.ndarray,
    mat_ukkonen: np.ndarray,
    mat_tversky: np.ndarray,
) -> None:
    """Populate n-gram baseline matrices using inverted postings over `orig` (exact match)."""
    num = len(cnt_plag)
    raw_postings: dict[NGram, list[tuple[int, int]]] = defaultdict(list)
    for j, cnt in enumerate(cnt_orig):
        for gram, count in cnt.items():
            raw_postings[gram].append((j, int(count)))

    orig_postings: dict[NGram, tuple[np.ndarray, np.ndarray]] = {
        gram: (
            np.fromiter((p[0] for p in plist), dtype=np.int32, count=len(plist)),
            np.fromiter((p[1] for p in plist), dtype=np.int32, count=len(plist)),
        )
        for gram, plist in raw_postings.items()
    }

    tot_orig = np.fromiter((sum(c.values()) for c in cnt_orig), dtype=np.float64, count=num)
    uniq_orig = np.fromiter((len(c) for c in cnt_orig), dtype=np.float64, count=num)
    empty_orig = uniq_orig == 0.0

    for i, c_a in enumerate(cnt_plag):
        inter_u_row = np.zeros(num, dtype=np.int32)
        shared_row = np.zeros(num, dtype=np.int32)
        n_a = sum(c_a.values())
        u_a = float(len(c_a))

        for gram, ca in c_a.items():
            posting = orig_postings.get(gram)
            if posting is None:
                continue
            j_idx, j_cnt = posting
            inter_u_row[j_idx] += 1
            if ca == 1:
                shared_row[j_idx] += 1
            else:
                shared_row[j_idx] += np.minimum(ca, j_cnt)

        shared_f = shared_row.astype(np.float64)
        if n_a == 0:
            mat_sum_common[i, :] = np.where(empty_orig, 1.0, 0.0).astype(np.float32)
        else:
            mat_sum_common[i, :] = (shared_f / float(n_a)).astype(np.float32)

        total = float(n_a) + tot_orig
        diff = total - 2.0 * shared_f
        safe_total = np.where(total == 0.0, 1.0, total)
        mat_ukkonen[i, :] = np.where(total == 0.0, 1.0, 1.0 - (diff / safe_total)).astype(
            np.float32
        )

        inter_f = inter_u_row.astype(np.float64)
        denom = inter_f + alpha * (u_a - inter_f) + beta * (uniq_orig - inter_f)
        safe_denom = np.where(denom == 0.0, 1.0, denom)
        mat_tversky[i, :] = np.where(denom == 0.0, 1.0, inter_f / safe_denom).astype(np.float32)


def _compute_edit_distance_matrix(
    tok_plag: list[list[Token]],
    tok_orig: list[list[Token]],
    mat_edit: np.ndarray,
) -> None:
    """Populate `(N, N)` Levenshtein similarity matrix using multi-core RapidFuzz C++ `cdist`."""
    num = len(tok_plag)
    if _RFLevenshtein is not None and _RFProcess is not None:
        token_to_id: dict[Token, int] = {}
        for seq in (*tok_plag, *tok_orig):
            for tok in seq:
                if tok not in token_to_id:
                    token_to_id[tok] = len(token_to_id)
        if len(token_to_id) + 33 < 0xD800:
            str_plag = ["".join(chr(33 + token_to_id[t]) for t in seq) for seq in tok_plag]
            str_orig = ["".join(chr(33 + token_to_id[t]) for t in seq) for seq in tok_orig]
            ed = _RFProcess.cdist(
                str_plag,
                str_orig,
                scorer=_RFLevenshtein.normalized_similarity,
                workers=-1,
            )
            mat_edit[:, :] = np.asarray(ed, dtype=np.float32)
            return

    for i in range(num):
        tp = tok_plag[i]
        for j in range(num):
            mat_edit[i, j] = edit_distance_similarity(tp, tok_orig[j])


def compute_baseline_score_matrices(
    test_df: pd.DataFrame, config: dict[str, Any]
) -> dict[str, np.ndarray]:
    """Compute `(N, N)` similarity matrices `[plag_i, orig_j]` for all four Table 4 baselines."""
    bcfg = config.get("baselines", {})
    n = int(bcfg.get("ngram_n", 3))
    alpha = float(bcfg.get("tversky_alpha", 0.5))
    beta = float(bcfg.get("tversky_beta", 0.5))

    df = test_df.reset_index(drop=True)
    num = len(df)
    shape = (num, num)
    matrices = {
        "sum_common": np.empty(shape, dtype=np.float32),
        "ukkonen": np.empty(shape, dtype=np.float32),
        "tversky_equal": np.empty(shape, dtype=np.float32),
        "edit_distance": np.empty(shape, dtype=np.float32),
    }
    if num == 0:
        return matrices

    t0 = time.perf_counter()
    if num >= 200:
        print(
            f"[M10] Computing {num}x{num} ({num * num:,} pairs) baseline matrices...",
            flush=True,
        )

    tok_orig = [elements_to_tokens(elems) for elems in df["orig_elements"].tolist()]
    tok_plag = [elements_to_tokens(elems) for elems in df["plag_elements"].tolist()]

    cnt_orig = [extract_ngrams(t, n=n) for t in tok_orig]
    cnt_plag = [extract_ngrams(t, n=n) for t in tok_plag]

    t_ng = time.perf_counter()
    _compute_ngram_matrices(
        cnt_plag=cnt_plag,
        cnt_orig=cnt_orig,
        alpha=alpha,
        beta=beta,
        mat_sum_common=matrices["sum_common"],
        mat_ukkonen=matrices["ukkonen"],
        mat_tversky=matrices["tversky_equal"],
    )
    if num >= 200:
        print(
            f"[M10] 3-gram matrices (sum_common, ukkonen, tversky_equal) done in {time.perf_counter() - t_ng:.2f}s",
            flush=True,
        )

    t_ed = time.perf_counter()
    _compute_edit_distance_matrix(
        tok_plag=tok_plag,
        tok_orig=tok_orig,
        mat_edit=matrices["edit_distance"],
    )
    if num >= 200:
        print(
            f"[M10] Edit-distance matrix done in {time.perf_counter() - t_ed:.2f}s "
            f"(total {time.perf_counter() - t0:.2f}s)",
            flush=True,
        )

    return matrices


def evaluate_baselines(
    test_df: pd.DataFrame, config: dict[str, Any], seed: int | None = None
) -> dict[str, Any]:
    """Evaluate all four symbolic baselines under the exact M9 ranking protocol."""
    actual_seed = int(seed if seed is not None else config.get("seed", 42))
    df = test_df.reset_index(drop=True)
    methods = [str(m) for m in df["method"].tolist()]
    pool_sizes = list(config["evaluation"]["pool_sizes"])

    matrices = compute_baseline_score_matrices(df, config)
    results_by_measure: dict[str, Any] = {}
    for measure_name, mat in matrices.items():
        results_by_measure[measure_name] = evaluate_ranking_from_score_matrix(
            score_matrix=mat,
            methods=methods,
            pool_sizes=pool_sizes,
            seed=actual_seed,
        )

    bcfg = config.get("baselines", {})
    return {
        "seed": actual_seed,
        "num_test_windows": len(df),
        "ngram_n": int(bcfg.get("ngram_n", 3)),
        "tversky_alpha": float(bcfg.get("tversky_alpha", 0.5)),
        "tversky_beta": float(bcfg.get("tversky_beta", 0.5)),
        "measures": results_by_measure,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="M10 — Evaluate Symbolic Baselines")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    parser.add_argument("--plag_parquet", type=str, default=None, help="Override plagiarized parquet")
    parser.add_argument("--splits_json", type=str, default=None, help="Override splits.json")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    parser.add_argument("--dry_run", action="store_true", help="Evaluate on dry-run artifacts")
    args = parser.parse_args()

    cfg = load_config(args.config)
    res_dir = Path(cfg["paths"]["results_dir"])
    plag_path = Path(
        args.plag_parquet
        if args.plag_parquet is not None
        else (res_dir / "plagiarized_windows.parquet")
    )
    splits_path = Path(
        args.splits_json if args.splits_json is not None else (res_dir / "splits.json")
    )
    out_path = Path(args.output if args.output is not None else (res_dir / "baselines.json"))

    plag_df = pd.read_parquet(plag_path)
    splits = json.loads(splits_path.read_text())
    test_df = plag_df[plag_df["window_id"].isin(splits["window_ids"]["test"])].reset_index(drop=True)

    summary = evaluate_baselines(test_df=test_df, config=cfg, seed=args.seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[M10] Baselines saved to {out_path}")
    for name, res in summary["measures"].items():
        print(f"  {name}: {res['ranking_accuracy_by_pool']}")


if __name__ == "__main__":
    main()
