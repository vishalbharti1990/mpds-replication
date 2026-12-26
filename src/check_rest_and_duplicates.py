"""Phase 1 — Part 1 (Version E Rest Check) & Part 2 (Cross-Split Train/Test Duplicates).

Follows existing Phase 1 conventions (CPU-only, never modifies data/splits/existing
results, never overwrites existing output JSONs, uses saved `e1_fp32_scores.npy`).

Outputs:
- `results/phase1/rest_check_version_e.json`
- `results/phase1/cross_split_duplicates.json`
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from rapidfuzz import process as _RFProcess
    from rapidfuzz.distance import Levenshtein as _RFLevenshtein
except ImportError:  # pragma: no cover
    _RFProcess = None
    _RFLevenshtein = None

from src.baselines import (
    Token,
    _compute_edit_distance_matrix,
    _compute_ngram_matrices,
    extract_ngrams,
)
from src.check_baseline_timing import (
    BASELINE_MEASURES,
    _compute_tie_rate,
    _load_cnn_scores,
    cluster_bootstrap_ci,
    compute_per_query_expected_top1,
    tokenize_elements,
)
from src.eval_ranking import evaluate_ranking_from_score_matrix
from src.model import load_config

# Fixed pre-registered cutoffs (do NOT adjust after seeing results)
EXACT_SIM_CUTOFF = 1.0 - 1e-9
NEAR_SIM_CUTOFF = 0.9
MIN_NOTES_INTERVAL = 8


# ======================================================================
# PART 1: Token Version E — Pitch only, ALL rests removed
# ======================================================================


def tokenize_version_e(elements: list[dict[str, Any]]) -> list[Token]:
    """Convert elements to pitch-only tokens `(pitch, 0.0)` with all rests (`-1`) removed."""
    return [(int(el["pitch"]), 0.0) for el in elements if int(el["pitch"]) >= 0]


def count_version_e_stats(
    orig_tokens: list[list[Token]],
    plag_tokens: list[list[Token]],
    song_ids: list[str],
) -> dict[str, Any]:
    """Count empty and identical windows under Version E tokenization."""
    n = len(orig_tokens)
    empty_orig = sum(1 for seq in orig_tokens if len(seq) == 0)
    empty_plag = sum(1 for seq in plag_tokens if len(seq) == 0)

    seq_to_indices: dict[tuple[Token, ...], list[int]] = defaultdict(list)
    for idx, seq in enumerate(orig_tokens):
        seq_to_indices[tuple(seq)].append(idx)

    dup_groups = [idxs for idxs in seq_to_indices.values() if len(idxs) > 1]
    windows_in_dup_groups = sum(len(idxs) for idxs in dup_groups)
    excess_dup_windows = n - len(seq_to_indices)

    same_song_pairs = 0
    diff_song_pairs = 0
    for idxs in dup_groups:
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                if str(song_ids[idxs[a]]) == str(song_ids[idxs[b]]):
                    same_song_pairs += 1
                else:
                    diff_song_pairs += 1

    plag_equals_orig = sum(
        1 for o, p in zip(orig_tokens, plag_tokens) if o == p
    )
    plag_seq_set = {tuple(seq) for seq in plag_tokens}
    unique_plag = len(plag_seq_set)

    return {
        "num_test_windows": n,
        "empty_orig_windows": empty_orig,
        "empty_plag_windows": empty_plag,
        "unique_orig_sequences": len(seq_to_indices),
        "unique_plag_sequences": unique_plag,
        "dup_orig_groups": len(dup_groups),
        "orig_windows_in_dup_groups": windows_in_dup_groups,
        "orig_excess_duplicate_windows": excess_dup_windows,
        "identical_orig_pairs_total": same_song_pairs + diff_song_pairs,
        "identical_orig_pairs_same_song": same_song_pairs,
        "identical_orig_pairs_diff_song": diff_song_pairs,
        "orig_eq_plag_after_rest_removal": plag_equals_orig,
    }


def run_rest_check(
    config: dict[str, Any],
    plag_parquet: str | Path | None = None,
    splits_json: str | Path | None = None,
    cnn_scores_npy: str | Path | None = None,
    cnn_rows_csv: str | Path | None = None,
    output_json: str | Path | None = None,
    seed: int = 42,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    """Run all 4 symbolic baselines on Version E (pitch only, rests removed) + CNN gap CI."""
    res_dir = Path(config["paths"]["results_dir"])
    plag_path = Path(plag_parquet) if plag_parquet is not None else (res_dir / "plagiarized_windows.parquet")
    splits_path = Path(splits_json) if splits_json is not None else (res_dir / "splits.json")
    cnn_npy = Path(cnn_scores_npy) if cnn_scores_npy is not None else (res_dir / "phase1" / "e1_fp32_scores.npy")
    cnn_csv = Path(cnn_rows_csv) if cnn_rows_csv is not None else (res_dir / "phase1" / "e1_fp32_rows.csv")
    out_path = (
        Path(output_json)
        if output_json is not None
        else (res_dir / "phase1" / "rest_check_version_e.json")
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

    cnn_mat, cnn_status = _load_cnn_scores(cnn_npy, cnn_csv, test_df)
    cnn_per_q = compute_per_query_expected_top1(cnn_mat) if cnn_mat is not None else None
    cnn_ci = (
        cluster_bootstrap_ci(cnn_per_q, song_ids, n_resamples=n_bootstrap, seed=seed)
        if cnn_per_q is not None
        else None
    )
    cnn_tie_rate = _compute_tie_rate(cnn_mat) if cnn_mat is not None else None

    t0 = time.perf_counter()
    tok_orig = [tokenize_version_e(list(e)) for e in test_df["orig_elements"].tolist()]
    tok_plag = [tokenize_version_e(list(e)) for e in test_df["plag_elements"].tolist()]
    ve_stats = count_version_e_stats(tok_orig, tok_plag, song_ids)

    bcfg = config.get("baselines", {})
    n = int(bcfg.get("ngram_n", 3))
    alpha = float(bcfg.get("tversky_alpha", 0.5))
    beta = float(bcfg.get("tversky_beta", 0.5))
    num = len(test_df)
    mats = {name: np.empty((num, num), dtype=np.float32) for name in BASELINE_MEASURES}
    if num > 0:
        cnt_orig = [extract_ngrams(t, n=n) for t in tok_orig]
        cnt_plag = [extract_ngrams(t, n=n) for t in tok_plag]
        _compute_ngram_matrices(
            cnt_plag=cnt_plag,
            cnt_orig=cnt_orig,
            alpha=alpha,
            beta=beta,
            mat_sum_common=mats["sum_common"],
            mat_ukkonen=mats["ukkonen"],
            mat_tversky=mats["tversky_equal"],
        )
        _compute_edit_distance_matrix(
            tok_plag=tok_plag,
            tok_orig=tok_orig,
            mat_edit=mats["edit_distance"],
        )
    runtime_sec = round(time.perf_counter() - t0, 3)

    measures_out: dict[str, Any] = {}
    for m_name in BASELINE_MEASURES:
        mat = mats[m_name]
        rk = evaluate_ranking_from_score_matrix(
            score_matrix=mat, methods=methods, pool_sizes=pool_sizes, seed=seed
        )
        tr = _compute_tie_rate(mat)
        entry: dict[str, Any] = {
            "top1_all": float(rk["ranking_accuracy_by_pool"]["all"]),
            "ranking_accuracy_by_pool": rk["ranking_accuracy_by_pool"],
            "tie_rate": tr,
        }
        if m_name == "edit_distance":
            entry["per_method_top1_all"] = rk["per_method_ranking_accuracy"]["all"]
            ed_per_q = compute_per_query_expected_top1(mat)
            entry["song_bootstrap_ci"] = cluster_bootstrap_ci(
                ed_per_q, song_ids, n_resamples=n_bootstrap, seed=seed, compare_scores=cnn_per_q
            )
        measures_out[m_name] = entry

    payload: dict[str, Any] = {
        "version": "E_pitch_only_no_rests",
        "seed": int(seed),
        "n_bootstrap": int(n_bootstrap),
        "bootstrap_cluster": "song_id",
        "num_test_windows": num,
        "num_test_songs": len(set(song_ids)),
        "runtime_sec": runtime_sec,
        "version_e_collapse_stats": ve_stats,
        "cnn_status": cnn_status,
        "cnn_fp32": (
            {"tie_rate": cnn_tie_rate, "song_bootstrap_ci": cnn_ci}
            if cnn_ci is not None
            else None
        ),
        "measures": measures_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"[Part 1 — Version E] Saved -> {out_path} ({runtime_sec:.2f}s)")
    print(f"  Collapse stats: {ve_stats}")
    for mn in BASELINE_MEASURES:
        print(f"  {mn:14s}: top1_all={measures_out[mn]['top1_all']:.4f} | tie_rate={measures_out[mn]['tie_rate']:.4f}")
    ed = measures_out["edit_distance"]
    print(f"  ED per-edit (all): {ed['per_method_top1_all']}")
    ci = ed["song_bootstrap_ci"]
    print(f"  ED 95% CI (by song): [{ci['ci95_low']:.4f}, {ci['ci95_high']:.4f}]")
    if "gap_vs_ref" in ci:
        g = ci["gap_vs_ref"]
        print(f"  Gap vs CNN (ED − CNN): {100*g['point_estimate']:+.2f} pp [{100*g['ci95_low']:+.2f}, {100*g['ci95_high']:+.2f}]")
    return payload


# ======================================================================
# PART 2: Cross-split duplicates between training and test
# ======================================================================


def elements_to_intervals(
    elements: list[dict[str, Any]], min_notes: int = MIN_NOTES_INTERVAL
) -> list[int] | None:
    """Extract consecutive semitone intervals (rests removed); None if `< min_notes` pitched notes."""
    pitches = [int(el["pitch"]) for el in elements if int(el["pitch"]) >= 0]
    if len(pitches) < int(min_notes):
        return None
    return [pitches[i + 1] - pitches[i] for i in range(len(pitches) - 1)]


def label_similarity(sim: float | None) -> str:
    """Apply fixed pre-registered cutoffs: exact (1.0), near (>=0.9), neither (<0.9), or excluded."""
    if sim is None:
        return "excluded_lt8"
    if float(sim) >= EXACT_SIM_CUTOFF:
        return "exact"
    if float(sim) >= NEAR_SIM_CUTOFF:
        return "near"
    return "neither"


def _encode_seqs_to_strings(
    seqs_a: list[list[Any]], seqs_b: list[list[Any]]
) -> tuple[list[str], list[str]]:
    """Map token sequences to non-surrogate Unicode strings for RapidFuzz C++ `cdist`."""
    tok2id: dict[Any, int] = {}
    for seq in seqs_a:
        for t in seq:
            if t not in tok2id:
                tok2id[t] = len(tok2id)
    for seq in seqs_b:
        for t in seq:
            if t not in tok2id:
                tok2id[t] = len(tok2id)
    if len(tok2id) + 33 >= 0xD800:
        raise RuntimeError(f"Vocabulary size {len(tok2id)} exceeds Unicode BMP range for RapidFuzz")
    sa = ["".join(chr(33 + tok2id[t]) for t in seq) for seq in seqs_a]
    sb = ["".join(chr(33 + tok2id[t]) for t in seq) for seq in seqs_b]
    return sa, sb


def find_nearest_train_matches(
    test_seqs: list[list[Any] | None],
    train_seqs: list[list[Any] | None],
    chunk_size: int = 512,
    label: str = "measure",
) -> tuple[list[float | None], list[int | None]]:
    """For each test sequence, find the closest training sequence by normalized edit similarity."""
    n_test = len(test_seqs)
    best_sims: list[float | None] = [None] * n_test
    best_train_idx: list[int | None] = [None] * n_test

    valid_test_pos = [i for i, s in enumerate(test_seqs) if s is not None]
    valid_train_pos = [j for j, s in enumerate(train_seqs) if s is not None]
    if not valid_test_pos or not valid_train_pos:
        return best_sims, best_train_idx

    vt_seqs = [test_seqs[i] for i in valid_test_pos]  # type: ignore[misc]
    vr_seqs = [train_seqs[j] for j in valid_train_pos]  # type: ignore[misc]

    t0 = time.perf_counter()
    if _RFProcess is not None and _RFLevenshtein is not None:
        str_test, str_train = _encode_seqs_to_strings(vt_seqs, vr_seqs)
        step = max(1, int(chunk_size))
        for start in range(0, len(str_test), step):
            end = min(len(str_test), start + step)
            sim_chunk = np.asarray(
                _RFProcess.cdist(
                    str_test[start:end],
                    str_train,
                    scorer=_RFLevenshtein.normalized_similarity,
                    workers=-1,
                ),
                dtype=np.float32,
            )
            argm = np.argmax(sim_chunk, axis=1)
            maxv = sim_chunk[np.arange(end - start), argm]
            for local_i in range(end - start):
                orig_ti = valid_test_pos[start + local_i]
                best_sims[orig_ti] = float(maxv[local_i])
                best_train_idx[orig_ti] = int(valid_train_pos[int(argm[local_i])])
            if len(str_test) >= 1000 and (end % (step * 4) == 0 or end == len(str_test)):
                print(
                    f"  [{label}] matched {end}/{len(str_test)} test windows vs "
                    f"{len(str_train)} train windows ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
    else:
        if len(valid_test_pos) * len(valid_train_pos) > 500_000:
            raise RuntimeError("rapidfuzz is required for full cross-split matching.")
        from src.baselines import _python_levenshtein_normalized

        for t_pos, t_seq in zip(valid_test_pos, vt_seqs):
            bs = -1.0
            bj = -1
            for r_pos, r_seq in zip(valid_train_pos, vr_seqs):
                sv = 1.0 if (not t_seq and not r_seq) else (0.0 if (not t_seq or not r_seq) else _python_levenshtein_normalized(t_seq, r_seq))
                if sv > bs:
                    bs = sv
                    bj = r_pos
            best_sims[t_pos] = float(bs)
            best_train_idx[t_pos] = int(bj)

    return best_sims, best_train_idx


def _summarize_match_groups(
    labels: list[str],
    song_ids: list[str],
    cnn_per_q: np.ndarray | None,
    ed_per_q: np.ndarray,
) -> dict[str, Any]:
    """Report window count, unique song count, and CNN / ED-A top-1 per label group."""
    order = ("exact", "near", "neither", "excluded_lt8")
    out: dict[str, Any] = {}
    for lbl in order:
        idxs = [i for i, l in enumerate(labels) if l == lbl]
        if not idxs:
            out[lbl] = {
                "windows": 0,
                "unique_songs": 0,
                "cnn_top1_expected": None,
                "ed_a_top1_expected": None,
            }
            continue
        out[lbl] = {
            "windows": len(idxs),
            "unique_songs": len({song_ids[i] for i in idxs}),
            "cnn_top1_expected": float(np.mean(cnn_per_q[idxs])) if cnn_per_q is not None else None,
            "ed_a_top1_expected": float(np.mean(ed_per_q[idxs])),
        }
    return out


def _evaluate_filtered_pool(
    keep_indices: list[int],
    song_ids: list[str],
    ed_mat: np.ndarray,
    cnn_mat: np.ndarray | None,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Subset BOTH rows (queries) and columns (candidates) to `keep_indices` and bootstrap gap."""
    idx_arr = np.asarray(keep_indices, dtype=np.int64)
    kept_songs = [song_ids[int(i)] for i in idx_arr]
    ed_sub = ed_mat[np.ix_(idx_arr, idx_arr)]
    ed_pq = compute_per_query_expected_top1(ed_sub)
    ed_tie = _compute_tie_rate(ed_sub)

    cnn_pq = None
    cnn_tie = None
    cnn_ci = None
    if cnn_mat is not None:
        cnn_sub = cnn_mat[np.ix_(idx_arr, idx_arr)]
        cnn_pq = compute_per_query_expected_top1(cnn_sub)
        cnn_tie = _compute_tie_rate(cnn_sub)
        cnn_ci = cluster_bootstrap_ci(cnn_pq, kept_songs, n_resamples=n_bootstrap, seed=seed)

    ed_ci = cluster_bootstrap_ci(
        ed_pq, kept_songs, n_resamples=n_bootstrap, seed=seed, compare_scores=cnn_pq
    )
    return {
        "num_kept_windows": len(keep_indices),
        "num_removed_windows": int(ed_mat.shape[0] - len(keep_indices)),
        "num_kept_songs": len(set(kept_songs)),
        "ed_a_tie_rate": ed_tie,
        "ed_a_song_bootstrap_ci": ed_ci,
        "cnn_tie_rate": cnn_tie,
        "cnn_song_bootstrap_ci": cnn_ci,
    }


def _top_pairs_preview(
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    best_sims: list[float | None],
    best_train_idx: list[int | None],
    test_seqs: list[list[Any] | None],
    train_seqs: list[list[Any] | None],
    k: int = 10,
) -> list[dict[str, Any]]:
    """Return top-`k` closest cross-split pairs with song IDs and compact token previews."""
    ranked = [
        (float(s), ti, int(rj))
        for ti, (s, rj) in enumerate(zip(best_sims, best_train_idx))
        if s is not None and rj is not None
    ]
    ranked.sort(key=lambda x: (-x[0], x[1]))
    out: list[dict[str, Any]] = []
    for sim, ti, rj in ranked[:k]:
        t_row = test_df.iloc[ti]
        r_row = train_df.iloc[rj]
        out.append(
            {
                "similarity": round(sim, 6),
                "test_window_id": int(t_row["window_id"]),
                "test_song_id": str(t_row["song_id"]),
                "train_window_id": int(r_row["window_id"]),
                "train_song_id": str(r_row["song_id"]),
                "test_tokens_preview": str((test_seqs[ti] or [])[:16]),
                "train_tokens_preview": str((train_seqs[rj] or [])[:16]),
            }
        )
    return out


def run_cross_split_duplicate_check(
    config: dict[str, Any],
    windows_parquet: str | Path | None = None,
    plag_parquet: str | Path | None = None,
    splits_json: str | Path | None = None,
    cnn_scores_npy: str | Path | None = None,
    cnn_rows_csv: str | Path | None = None,
    output_json: str | Path | None = None,
    seed: int = 42,
    n_bootstrap: int = 2000,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Run Part 2: cross-split train↔test duplicate audit (Version B & pitch intervals)."""
    res_dir = Path(config["paths"]["results_dir"])
    win_path = Path(windows_parquet) if windows_parquet is not None else (res_dir / "windows.parquet")
    plag_path = Path(plag_parquet) if plag_parquet is not None else (res_dir / "plagiarized_windows.parquet")
    splits_path = Path(splits_json) if splits_json is not None else (res_dir / "splits.json")
    cnn_npy = Path(cnn_scores_npy) if cnn_scores_npy is not None else (res_dir / "phase1" / "e1_fp32_scores.npy")
    cnn_csv = Path(cnn_rows_csv) if cnn_rows_csv is not None else (res_dir / "phase1" / "e1_fp32_rows.csv")
    out_path = (
        Path(output_json)
        if output_json is not None
        else (res_dir / "phase1" / "cross_split_duplicates.json")
    )
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {out_path}")

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    train_ids = {int(w) for w in splits["window_ids"]["train"]}
    test_ids = {int(w) for w in splits["window_ids"]["test"]}

    win_df = pd.read_parquet(win_path)
    train_df = win_df[win_df["window_id"].astype(int).isin(train_ids)].reset_index(drop=True)
    plag_df = pd.read_parquet(plag_path)
    test_df = plag_df[plag_df["window_id"].astype(int).isin(test_ids)].reset_index(drop=True)

    test_songs = [str(s) for s in test_df["song_id"].tolist()]
    n_test = len(test_df)
    n_train = len(train_df)
    print(f"[Part 2] Test originals: {n_test:,} | Train originals: {n_train:,}")

    # Load saved CNN fp32 score matrix
    cnn_mat, cnn_status = _load_cnn_scores(cnn_npy, cnn_csv, test_df)
    cnn_per_q = compute_per_query_expected_top1(cnn_mat) if cnn_mat is not None else None
    if cnn_mat is None:
        print(f"[Part 2 WARN] {cnn_status}")

    # Compute Version-A edit-distance matrix on test (5,112 x 5,112)
    t_ed0 = time.perf_counter()
    tok_a_orig = [tokenize_elements(list(e), "A_round_001", config) for e in test_df["orig_elements"].tolist()]
    tok_a_plag = [tokenize_elements(list(e), "A_round_001", config) for e in test_df["plag_elements"].tolist()]
    ed_a_mat = np.empty((n_test, n_test), dtype=np.float32)
    if n_test > 0:
        _compute_edit_distance_matrix(tok_a_plag, tok_a_orig, ed_a_mat)
    ed_a_per_q = compute_per_query_expected_top1(ed_a_mat)
    print(f"[Part 2] Version-A ED test matrix done in {time.perf_counter()-t_ed0:.2f}s")

    # 1. Version B cross-split nearest-train matching
    test_b_seqs: list[list[Any] | None] = [
        tokenize_elements(list(e), "B_round_01", config) for e in test_df["orig_elements"].tolist()
    ]
    train_b_seqs: list[list[Any] | None] = [
        tokenize_elements(list(e), "B_round_01", config) for e in train_df["elements"].tolist()
    ]
    print("[Part 2] Finding nearest training original by Version-B tokens...")
    b_sims, b_ridx = find_nearest_train_matches(
        test_b_seqs, train_b_seqs, chunk_size=chunk_size, label="version_B"
    )
    b_labels = [label_similarity(s) for s in b_sims]
    b_groups = _summarize_match_groups(b_labels, test_songs, cnn_per_q, ed_a_per_q)
    b_top10 = _top_pairs_preview(test_df, train_df, b_sims, b_ridx, test_b_seqs, train_b_seqs, k=10)
    b_keep = [i for i, l in enumerate(b_labels) if l not in ("exact", "near")]
    b_filtered = _evaluate_filtered_pool(b_keep, test_songs, ed_a_mat, cnn_mat, n_bootstrap, seed)

    # 2. Pitch-interval (rests removed, >= 8 pitched notes) cross-split matching
    test_int_seqs: list[list[Any] | None] = [
        elements_to_intervals(list(e), min_notes=MIN_NOTES_INTERVAL)
        for e in test_df["orig_elements"].tolist()
    ]
    train_int_seqs: list[list[Any] | None] = [
        elements_to_intervals(list(e), min_notes=MIN_NOTES_INTERVAL)
        for e in train_df["elements"].tolist()
    ]
    print("[Part 2] Finding nearest training original by pitch intervals (rests removed, >=8 notes)...")
    i_sims, i_ridx = find_nearest_train_matches(
        test_int_seqs, train_int_seqs, chunk_size=chunk_size, label="pitch_interval"
    )
    i_labels = [label_similarity(s) for s in i_sims]
    i_groups = _summarize_match_groups(i_labels, test_songs, cnn_per_q, ed_a_per_q)
    i_top10 = _top_pairs_preview(test_df, train_df, i_sims, i_ridx, test_int_seqs, train_int_seqs, k=10)
    i_keep = [i for i, l in enumerate(i_labels) if l not in ("exact", "near")]
    i_filtered = _evaluate_filtered_pool(i_keep, test_songs, ed_a_mat, cnn_mat, n_bootstrap, seed)

    # 3. Union: remove any test window flagged exact/near by EITHER Version B or pitch intervals
    union_keep = [
        i for i in range(n_test)
        if b_labels[i] not in ("exact", "near") and i_labels[i] not in ("exact", "near")
    ]
    union_filtered = _evaluate_filtered_pool(union_keep, test_songs, ed_a_mat, cnn_mat, n_bootstrap, seed)

    # Full baseline (before removing any duplicates) for reference
    full_pool_ref = _evaluate_filtered_pool(list(range(n_test)), test_songs, ed_a_mat, cnn_mat, n_bootstrap, seed)

    payload: dict[str, Any] = {
        "seed": int(seed),
        "n_bootstrap": int(n_bootstrap),
        "cutoffs": {
            "exact": 1.0,
            "near_min": NEAR_SIM_CUTOFF,
            "min_notes_for_interval": MIN_NOTES_INTERVAL,
        },
        "num_test_windows": n_test,
        "num_train_windows": n_train,
        "num_test_songs": len(set(test_songs)),
        "cnn_status": cnn_status,
        "full_pool_reference": full_pool_ref,
        "version_b": {
            "groups": b_groups,
            "top_10_pairs": b_top10,
            "filtered_clean_pool": b_filtered,
        },
        "pitch_interval": {
            "train_windows_ge8_notes": sum(1 for s in train_int_seqs if s is not None),
            "groups": i_groups,
            "top_10_pairs": i_top10,
            "filtered_clean_pool": i_filtered,
        },
        "union_clean_pool": union_filtered,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Part 2] Saved -> {out_path}")

    for m_label, sec in (("Version B (0.1q tokens)", payload["version_b"]), ("Pitch Intervals (>=8 notes)", payload["pitch_interval"])):
        print(f"\n=== {m_label} ===")
        for lbl, g in sec["groups"].items():
            c_s = f"{100*g['cnn_top1_expected']:.2f}%" if g["cnn_top1_expected"] is not None else "—"
            e_s = f"{100*g['ed_a_top1_expected']:.2f}%" if g["ed_a_top1_expected"] is not None else "—"
            print(f"  {lbl:13s}: windows={g['windows']:5d} | songs={g['unique_songs']:4d} | CNN={c_s} | ED-A={e_s}")
        fc = sec["filtered_clean_pool"]
        ed_ci = fc["ed_a_song_bootstrap_ci"]
        print(f"  Clean pool (removed {fc['num_removed_windows']}): {fc['num_kept_windows']} windows / {fc['num_kept_songs']} songs")
        print(f"    ED-A={100*ed_ci['point_estimate']:.2f}% [{100*ed_ci['ci95_low']:.2f}, {100*ed_ci['ci95_high']:.2f}] (tie={100*fc['ed_a_tie_rate']:.2f}%)")
        if fc["cnn_song_bootstrap_ci"] is not None:
            cc = fc["cnn_song_bootstrap_ci"]
            gp = ed_ci["gap_vs_ref"]
            print(f"    CNN ={100*cc['point_estimate']:.2f}% [{100*cc['ci95_low']:.2f}, {100*cc['ci95_high']:.2f}] (tie={100*fc['cnn_tie_rate']:.2f}%)")
            print(f"    Gap (ED-A − CNN): {100*gp['point_estimate']:+.2f} pp [{100*gp['ci95_low']:+.2f}, {100*gp['ci95_high']:+.2f}]")
        print("  Top 10 closest cross-split pairs:")
        for rk_i, pair in enumerate(sec["top_10_pairs"], start=1):
            print(
                f"    #{rk_i:2d} sim={pair['similarity']:.4f} | "
                f"test_wid={pair['test_window_id']} (song={pair['test_song_id']}) vs "
                f"train_wid={pair['train_window_id']} (song={pair['train_song_id']})"
            )
            print(f"        test : {pair['test_tokens_preview']}")
            print(f"        train: {pair['train_tokens_preview']}")

    uc = payload["union_clean_pool"]
    ue = uc["ed_a_song_bootstrap_ci"]
    print(f"\n=== Union Clean Pool (removed {uc['num_removed_windows']} flagged by EITHER measure) ===")
    print(f"  Kept: {uc['num_kept_windows']} windows / {uc['num_kept_songs']} songs")
    print(f"  ED-A={100*ue['point_estimate']:.2f}% [{100*ue['ci95_low']:.2f}, {100*ue['ci95_high']:.2f}] (tie={100*uc['ed_a_tie_rate']:.2f}%)")
    if uc["cnn_song_bootstrap_ci"] is not None:
        ucc = uc["cnn_song_bootstrap_ci"]
        ugp = ue["gap_vs_ref"]
        print(f"  CNN ={100*ucc['point_estimate']:.2f}% [{100*ucc['ci95_low']:.2f}, {100*ucc['ci95_high']:.2f}] (tie={100*uc['cnn_tie_rate']:.2f}%)")
        print(f"  Gap (ED-A − CNN): {100*ugp['point_estimate']:+.2f} pp [{100*ugp['ci95_low']:+.2f}, {100*ugp['ci95_high']:+.2f}]")

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 — Version E Rest Check & Cross-Split Duplicate Audit")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--part", type=str, choices=["rest", "dups", "both"], default="both")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_bootstrap", type=int, default=2000)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.part in ("rest", "both"):
        run_rest_check(cfg, seed=args.seed, n_bootstrap=args.n_bootstrap)
    if args.part in ("dups", "both"):
        run_cross_split_duplicate_check(cfg, seed=args.seed, n_bootstrap=args.n_bootstrap)


if __name__ == "__main__":
    main()
