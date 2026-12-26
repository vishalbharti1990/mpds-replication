"""Phase 1 (V6 / C1) — Baseline Timing-Precision Parity Check (`src/check_baseline_timing.py`).

Tests whether `edit_distance` (97.10% full-pool top-1) beats the Siamese CNN (83.31%
full-pool top-1, exact fp32) solely because it sees finer note durations (`0.01q`).

Four token versions (CPU-only; leaves `src/baselines.py`, data, edits, splits, and
`evaluate_ranking_from_score_matrix` completely unchanged):
- `A_round_001`:   `(pitch, round(duration, 2))` via `src.baselines.elements_to_tokens`
                   (must reproduce 97.10%; stops with diagnostics otherwise).
- `B_round_01`:    `(pitch, round(duration, 1))` — duration rounded directly to 0.1 beat.
- `C_cnn_grid_01`: `(pitch, grid_dur_01)` — duration measured on the CNN's 0.1-beat
                   pixel grid via `src.data.render.quantize_time_col(onset)` and
                   `quantize_time_col(onset + duration)`.
                   - For pitched notes (`pitch >= 0`), matches `render.py` D7/D8 minimum
                     1-pixel width (`c_end = min(width, c_start + 1)` when `c_end <= c_start`
                     and `c_start < width`).
                   - For rests (`pitch == -1`), uses raw grid span `max(0, c_end - c_start) / 10`
                     (`0.0` for micro-rests `< 0.05q`, matching blank pixels in the CNN image).
- `D_pitch_only`:  `(pitch, 0.0)` — pitch only, keeping rests as `(-1, 0.0)`.

Pre-registered decision rule (fixed in advance, using `edit_distance` full-pool top-1 in B):
- `>= 0.90`          : "the lead doesn't depend on fine timing"
- `0.8331 <= x < 0.90`: "it partly depends on it"
- `< 0.8331`         : "it came from fine timing"
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.baselines import (
    Token,
    _compute_edit_distance_matrix,
    _compute_ngram_matrices,
    elements_to_tokens,
    extract_ngrams,
)
from src.data.render import quantize_time_col
from src.eval_ranking import evaluate_ranking_from_score_matrix
from src.model import load_config


def _compute_tie_rate(score_matrix: np.ndarray) -> float:
    """Return fraction of query rows where >1 candidate has the exact top score."""
    scores = np.asarray(score_matrix)
    if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] == 0:
        return 0.0
    row_max = scores.max(axis=1, keepdims=True)
    return float(np.mean(np.sum(scores == row_max, axis=1) > 1))

TOKEN_VERSIONS = (
    "A_round_001",
    "B_round_01",
    "C_cnn_grid_01",
    "D_pitch_only",
)
BASELINE_MEASURES = ("sum_common", "ukkonen", "tversky_equal", "edit_distance")
REF_VERSION_A_ED = 0.9710
CNN_FP32_FULL_POOL_REF = 0.8331


def tokenize_elements(
    elements: list[dict[str, Any]],
    version: str,
    config: dict[str, Any] | None = None,
) -> list[Token]:
    """Convert window elements into tokens according to `version` (A, B, C, or D)."""
    if version == "A_round_001":
        return elements_to_tokens(elements)

    if version == "B_round_01":
        return [(int(el["pitch"]), round(float(el["duration"]), 1)) for el in elements]

    if version == "C_cnn_grid_01":
        rcfg = config.get("rendering", {}) if config is not None else {}
        width = int(rcfg.get("width", 320))
        time_scale = float(rcfg.get("time_scale", 10.0))
        out: list[Token] = []
        for el in elements:
            pitch = int(el["pitch"])
            onset = float(el["onset"])
            dur = float(el["duration"])
            c_start = quantize_time_col(onset, time_scale=time_scale, width=width)
            if c_start >= width:
                out.append((pitch, 0.0))
                continue
            c_end = quantize_time_col(onset + dur, time_scale=time_scale, width=width)
            if pitch >= 0 and c_end <= c_start:
                c_end = min(width, c_start + 1)
            dur_01 = round(max(0, c_end - c_start) / time_scale, 1)
            out.append((pitch, dur_01))
        return out

    if version == "D_pitch_only":
        return [(int(el["pitch"]), 0.0) for el in elements]

    raise ValueError(f"Unknown token version {version!r}; expected one of {TOKEN_VERSIONS}")


def compute_per_query_expected_top1(score_matrix: np.ndarray) -> np.ndarray:
    """Return per-query expected top-1 accuracy under unbiased random tie-breaking.

    For query `i`, returns `1 / n_tied` if the true original `i` (diagonal) is among
    the exact row-maximum candidates, else `0.0`.
    """
    scores = np.asarray(score_matrix, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError(f"Expected square (N, N) score matrix, got {scores.shape}")
    n = int(scores.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    row_max = scores.max(axis=1, keepdims=True)
    is_top = scores == row_max
    n_tied = is_top.sum(axis=1).astype(np.float64)
    diag_is_top = is_top[np.arange(n), np.arange(n)]
    return np.where(diag_is_top, 1.0 / n_tied, 0.0)


def cluster_bootstrap_ci(
    per_query_scores: np.ndarray,
    song_ids: list[str],
    n_resamples: int = 2000,
    seed: int = 42,
    compare_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    """Bootstrap 95% confidence interval by **song** (cluster bootstrap, not by window).

    Each resample draws `S` unique songs with replacement and computes the window-weighted
    mean accuracy across all windows belonging to the sampled songs. When `compare_scores`
    is provided, also returns the paired difference CI (`per_query_scores - compare_scores`)
    computed over the exact same resampled song draws.
    """
    y = np.asarray(per_query_scores, dtype=np.float64)
    n = len(y)
    if len(song_ids) != n:
        raise ValueError(f"Length mismatch: {n} scores vs {len(song_ids)} song_ids")
    if n == 0:
        out: dict[str, Any] = {
            "point_estimate": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "num_songs": 0,
            "num_windows": 0,
            "n_resamples": int(n_resamples),
        }
        if compare_scores is not None:
            out["gap_vs_ref"] = {"point_estimate": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
        return out

    # Aggregate sums & counts per unique song (preserves deterministic order via sorted keys)
    unique_songs = sorted({str(s) for s in song_ids})
    song_to_idx = {s: idx for idx, s in enumerate(unique_songs)}
    n_songs = len(unique_songs)
    s_indices = np.fromiter((song_to_idx[str(s)] for s in song_ids), dtype=np.int64, count=n)

    counts = np.bincount(s_indices, minlength=n_songs).astype(np.float64)
    sums_y = np.bincount(s_indices, weights=y, minlength=n_songs).astype(np.float64)

    has_cmp = compare_scores is not None
    if has_cmp:
        c = np.asarray(compare_scores, dtype=np.float64)
        if len(c) != n:
            raise ValueError(f"Length mismatch: {n} scores vs {len(c)} compare_scores")
        sums_c = np.bincount(s_indices, weights=c, minlength=n_songs).astype(np.float64)

    rng = np.random.default_rng(int(seed))
    boot_y = np.empty(int(n_resamples), dtype=np.float64)
    boot_gap = np.empty(int(n_resamples), dtype=np.float64) if has_cmp else None

    for b in range(int(n_resamples)):
        drawn = rng.integers(0, n_songs, size=n_songs)
        # Weight by multiplicity of each song in this draw
        mult = np.bincount(drawn, minlength=n_songs).astype(np.float64)
        denom = float(np.dot(mult, counts))
        mean_y = float(np.dot(mult, sums_y)) / denom
        boot_y[b] = mean_y
        if has_cmp and boot_gap is not None:
            mean_c = float(np.dot(mult, sums_c)) / denom
            boot_gap[b] = mean_y - mean_c

    result: dict[str, Any] = {
        "point_estimate": float(np.mean(y)),
        "ci95_low": float(np.percentile(boot_y, 2.5)),
        "ci95_high": float(np.percentile(boot_y, 97.5)),
        "num_songs": n_songs,
        "num_windows": n,
        "n_resamples": int(n_resamples),
    }
    if has_cmp and boot_gap is not None:
        result["gap_vs_ref"] = {
            "point_estimate": float(np.mean(y) - np.mean(c)),
            "ci95_low": float(np.percentile(boot_gap, 2.5)),
            "ci95_high": float(np.percentile(boot_gap, 97.5)),
        }
    return result


def evaluate_decision_rule(version_b_ed_all: float) -> str:
    """Apply the pre-registered decision rule on Version B edit-distance full-pool top-1."""
    val = float(version_b_ed_all)
    if val >= 0.90:
        return "the lead doesn't depend on fine timing"
    if val >= CNN_FP32_FULL_POOL_REF:
        return "it partly depends on it"
    return "it came from fine timing"


def _compute_version_matrices(
    test_df: pd.DataFrame,
    version: str,
    config: dict[str, Any],
) -> tuple[dict[str, np.ndarray], float]:
    """Compute `(N, N)` baseline similarity matrices for one token version."""
    bcfg = config.get("baselines", {})
    n = int(bcfg.get("ngram_n", 3))
    alpha = float(bcfg.get("tversky_alpha", 0.5))
    beta = float(bcfg.get("tversky_beta", 0.5))

    t0 = time.perf_counter()
    num = len(test_df)
    shape = (num, num)
    matrices = {name: np.empty(shape, dtype=np.float32) for name in BASELINE_MEASURES}
    if num == 0:
        return matrices, 0.0

    tok_orig = [tokenize_elements(e, version, config) for e in test_df["orig_elements"].tolist()]
    tok_plag = [tokenize_elements(e, version, config) for e in test_df["plag_elements"].tolist()]
    cnt_orig = [extract_ngrams(t, n=n) for t in tok_orig]
    cnt_plag = [extract_ngrams(t, n=n) for t in tok_plag]

    _compute_ngram_matrices(
        cnt_plag=cnt_plag,
        cnt_orig=cnt_orig,
        alpha=alpha,
        beta=beta,
        mat_sum_common=matrices["sum_common"],
        mat_ukkonen=matrices["ukkonen"],
        mat_tversky=matrices["tversky_equal"],
    )
    _compute_edit_distance_matrix(
        tok_plag=tok_plag,
        tok_orig=tok_orig,
        mat_edit=matrices["edit_distance"],
    )
    return matrices, round(time.perf_counter() - t0, 3)


def _load_cnn_scores(
    cnn_scores_path: Path,
    cnn_rows_path: Path,
    test_df: pd.DataFrame,
) -> tuple[np.ndarray | None, str]:
    """Load saved fp32 CNN score matrix and verify exact alignment with `test_df`."""
    if not cnn_scores_path.exists() or not cnn_rows_path.exists():
        return (
            None,
            f"Missing saved CNN score matrix ({cnn_scores_path} or {cnn_rows_path}); skipping CNN CIs.",
        )
    cnn_mat = np.load(cnn_scores_path)
    cnn_rows = pd.read_csv(cnn_rows_path)
    if cnn_mat.shape != (len(test_df), len(test_df)):
        raise ValueError(
            f"CNN score matrix shape {cnn_mat.shape} does not match test_df length {len(test_df)}"
        )
    if not np.array_equal(
        cnn_rows["window_id"].astype(int).to_numpy(),
        test_df["window_id"].astype(int).to_numpy(),
    ):
        raise ValueError("CNN rows window_id ordering does not match test_df!")
    if not np.array_equal(
        cnn_rows["song_id"].astype(str).to_numpy(),
        test_df["song_id"].astype(str).to_numpy(),
    ):
        raise ValueError("CNN rows song_id ordering does not match test_df!")
    return cnn_mat, "ok"


def _inspect_existing_baseline_refs(res_dir: Path) -> dict[str, Any]:
    """Read existing legacy baseline result JSONs (if present) for Version-A diagnostics."""
    refs: dict[str, Any] = {}
    for fname in ("baselines.json", "eval_e6_severity.json"):
        fpath = res_dir / fname
        if fpath.exists():
            try:
                refs[fname] = json.loads(fpath.read_text(encoding="utf-8"))
            except Exception as exc:
                refs[fname] = {"error": str(exc)}
    return refs


def run_timing_parity_check(
    config: dict[str, Any],
    plag_parquet: str | Path | None = None,
    splits_json: str | Path | None = None,
    cnn_scores_npy: str | Path | None = None,
    cnn_rows_csv: str | Path | None = None,
    output_json: str | Path | None = None,
    seed: int = 42,
    n_bootstrap: int = 2000,
    version_a_tol: float = 0.001,
    enforce_version_a_gate: bool = True,
) -> dict[str, Any]:
    """Execute the full Phase 1 V6/C1 baseline timing-precision parity check on CPU."""
    res_dir = Path(config["paths"]["results_dir"])
    plag_path = Path(plag_parquet) if plag_parquet is not None else (res_dir / "plagiarized_windows.parquet")
    splits_path = Path(splits_json) if splits_json is not None else (res_dir / "splits.json")
    cnn_npy = Path(cnn_scores_npy) if cnn_scores_npy is not None else (res_dir / "phase1" / "e1_fp32_scores.npy")
    cnn_csv = Path(cnn_rows_csv) if cnn_rows_csv is not None else (res_dir / "phase1" / "e1_fp32_rows.csv")
    out_path = (
        Path(output_json)
        if output_json is not None
        else (res_dir / "phase1" / "baseline_timing_parity.json")
    )

    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {out_path}")

    plag_df = pd.read_parquet(plag_path)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    test_ids = {int(w) for w in splits["window_ids"]["test"]}
    test_df = plag_df[plag_df["window_id"].astype(int).isin(test_ids)].reset_index(drop=True)
    methods = [str(m) for m in test_df["method"].tolist()]
    song_ids = [str(s) for s in test_df["song_id"].tolist()]
    pool_sizes = list(config["evaluation"]["pool_sizes"])

    # Load saved CNN score matrix if available (skip cleanly if absent)
    cnn_mat, cnn_status = _load_cnn_scores(cnn_npy, cnn_csv, test_df)
    cnn_per_q: np.ndarray | None = None
    cnn_ci: dict[str, Any] | None = None
    cnn_tie_rate: float | None = None
    if cnn_mat is not None:
        cnn_per_q = compute_per_query_expected_top1(cnn_mat)
        cnn_tie_rate = _compute_tie_rate(cnn_mat)
        cnn_ci = cluster_bootstrap_ci(
            cnn_per_q, song_ids, n_resamples=n_bootstrap, seed=seed
        )
        print(
            f"[V6/C1] Loaded CNN fp32 scores {cnn_mat.shape} | "
            f"expected_top1={cnn_ci['point_estimate']:.4f} "
            f"95% CI=[{cnn_ci['ci95_low']:.4f}, {cnn_ci['ci95_high']:.4f}] | "
            f"tie_rate={cnn_tie_rate:.4f}"
        )
    else:
        print(f"[V6/C1 WARN] {cnn_status}")

    versions_out: dict[str, Any] = {}
    for version in TOKEN_VERSIONS:
        print(f"\n[V6/C1] Running token version `{version}` on {len(test_df)} test windows...", flush=True)
        mats, runtime_sec = _compute_version_matrices(test_df, version, config)

        measure_summaries: dict[str, Any] = {}
        for m_name in BASELINE_MEASURES:
            mat = mats[m_name]
            rk = evaluate_ranking_from_score_matrix(
                score_matrix=mat,
                methods=methods,
                pool_sizes=pool_sizes,
                seed=seed,
            )
            tr = _compute_tie_rate(mat)
            m_entry: dict[str, Any] = {
                "top1_all": float(rk["ranking_accuracy_by_pool"]["all"]),
                "ranking_accuracy_by_pool": rk["ranking_accuracy_by_pool"],
                "tie_rate": tr,
            }
            if m_name == "edit_distance":
                m_entry["per_method_top1_all"] = rk["per_method_ranking_accuracy"]["all"]
                ed_per_q = compute_per_query_expected_top1(mat)
                m_entry["song_bootstrap_ci"] = cluster_bootstrap_ci(
                    ed_per_q,
                    song_ids,
                    n_resamples=n_bootstrap,
                    seed=seed,
                    compare_scores=cnn_per_q,
                )
            measure_summaries[m_name] = m_entry

        versions_out[version] = {
            "runtime_sec": runtime_sec,
            "measures": measure_summaries,
        }

        ed_all = measure_summaries["edit_distance"]["top1_all"]
        ed_tr = measure_summaries["edit_distance"]["tie_rate"]
        print(
            f"  [{version}] runtime={runtime_sec:.2f}s | "
            + " | ".join(
                f"{mn}={measure_summaries[mn]['top1_all']:.4f} (tie={measure_summaries[mn]['tie_rate']:.4f})"
                for mn in BASELINE_MEASURES
            )
        )
        print(f"    edit_distance per-edit (all): {measure_summaries['edit_distance']['per_method_top1_all']}")

        # Hard gate on Version A reproducing 97.10%
        if version == "A_round_001" and enforce_version_a_gate:
            diff_a = ed_all - REF_VERSION_A_ED
            print(
                f"  [Gate A] Version A edit_distance={ed_all:.6f} ({100*ed_all:.2f}%) "
                f"vs ref {REF_VERSION_A_ED:.4f} ({100*REF_VERSION_A_ED:.2f}%) -> "
                f"diff={100*diff_a:+.2f} pp (tol ±{100*version_a_tol:.2f} pp)"
            )
            if abs(diff_a) > version_a_tol:
                refs = _inspect_existing_baseline_refs(res_dir)
                diag = {
                    "reason": "Version A edit_distance did not reproduce 97.10% within tolerance",
                    "version_a_edit_distance": ed_all,
                    "ref_edit_distance": REF_VERSION_A_ED,
                    "diff_pp": round(100.0 * diff_a, 4),
                    "test_df_k_value_counts": test_df["k"].value_counts().sort_index().to_dict(),
                    "test_df_method_counts": test_df["method"].value_counts().sort_index().to_dict(),
                    "plag_parquet": str(plag_path),
                    "splits_json": str(splits_path),
                    "existing_baseline_refs_keys": list(refs.keys()),
                }
                if "baselines.json" in refs and "measures" in refs["baselines.json"]:
                    diag["baselines_json_edit_distance_all"] = (
                        refs["baselines.json"]["measures"]["edit_distance"]["ranking_accuracy_by_pool"]["all"]
                    )
                if "eval_e6_severity.json" in refs:
                    diag["eval_e6_severity_all"] = {
                        k_lbl: v.get("measures", {}).get("edit_distance", {}).get("ranking_accuracy_by_pool", {}).get("all")
                        for k_lbl, v in refs["eval_e6_severity.json"].items()
                        if isinstance(v, dict)
                    }
                print("[GATE A STOPPED] Diagnostics:")
                print(json.dumps(diag, indent=2))
                raise RuntimeError(
                    f"Version A edit_distance={100*ed_all:.2f}% did not reproduce 97.10% "
                    f"(diff={100*diff_a:+.2f} pp). STOPPED before Versions B/C/D."
                )

    ver_b_ed = float(versions_out["B_round_01"]["measures"]["edit_distance"]["top1_all"])
    decision = evaluate_decision_rule(ver_b_ed)

    payload: dict[str, Any] = {
        "seed": int(seed),
        "n_bootstrap": int(n_bootstrap),
        "bootstrap_cluster": "song_id",
        "num_test_windows": len(test_df),
        "num_test_songs": len(set(song_ids)),
        "cnn_status": cnn_status,
        "cnn_fp32": (
            {
                "scores_path": str(cnn_npy),
                "rows_path": str(cnn_csv),
                "tie_rate": cnn_tie_rate,
                "song_bootstrap_ci": cnn_ci,
            }
            if cnn_ci is not None
            else None
        ),
        "token_versions": versions_out,
        "decision_rule": {
            "metric": "B_round_01.edit_distance.top1_all",
            "observed": ver_b_ed,
            "thresholds": {
                ">= 0.90": "the lead doesn't depend on fine timing",
                "0.8331 <= x < 0.90": "it partly depends on it",
                "< 0.8331": "it came from fine timing",
            },
            "verdict": decision,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[V6/C1] Saved -> {out_path}")
    print(f"[V6/C1 VERDICT] Version B edit_distance={100*ver_b_ed:.2f}% -> \"{decision}\"")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 (V6/C1) — Baseline Timing-Precision Parity Check")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--n_bootstrap", type=int, default=2000, help="Song-level bootstrap resamples")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_timing_parity_check(
        config=cfg,
        output_json=args.output,
        seed=args.seed,
        n_bootstrap=args.n_bootstrap,
    )


if __name__ == "__main__":
    main()
