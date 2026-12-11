"""M4 — Plagiarism Generators (`src/data/plagiarize.py`).

Implements pure functions `(elements, rng, k) -> elements` for each plagiarism method:
- `remove`: Delete k elements; later elements shift earlier by the removed durations.
- `reverse`: Reverse a span of k consecutive elements (both pitch and rhythm/duration).
- `switch`: Swap the pitches of two non-rest notes (repeated k times); redraw if pitches are equal.
- `transfer`: Swap the full contents of two different bars in the 8-bar window.
- `transpose` (Off by default, E7 extension): Shift all non-rest pitches by ±1..5 semitones,
  clipped to [0, 127].

Each original window in `windows.parquet` gets one plagiarized copy using one method
chosen uniformly at random, with k drawn uniformly from `{k_min..k_max}` (D9).
Guarantees that the output always differs from the input, total duration stays within
the 32.0-quarter window, and all non-rest pitches remain in `[0, 127]`.
"""

from __future__ import annotations

import argparse
import copy
import random
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from src.model import load_config


Element = dict[str, Any]


def _clone_elements(elements: list[Element]) -> list[Element]:
    """Deep-copy a list of element dicts and normalize types."""
    return [
        {
            "onset": round(float(el["onset"]), 6),
            "duration": round(float(el["duration"]), 6),
            "pitch": int(el["pitch"]),
        }
        for el in elements
    ]


def _elements_equal(a: list[Element], b: list[Element]) -> bool:
    """Check whether two element lists have identical (onset, duration, pitch) sequences."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if (
            int(x["pitch"]) != int(y["pitch"])
            or abs(float(x["onset"]) - float(y["onset"])) > 1e-4
            or abs(float(x["duration"]) - float(y["duration"])) > 1e-4
        ):
            return False
    return True


def _recompute_onsets_from_durations(
    elements: list[Element], start_onset: float = 0.0
) -> list[Element]:
    """Recompute sequential onsets starting from `start_onset` using each element's duration."""
    cur = float(start_onset)
    out: list[Element] = []
    for el in elements:
        dur = round(float(el["duration"]), 6)
        out.append(
            {
                "onset": round(cur, 6),
                "duration": dur,
                "pitch": int(el["pitch"]),
            }
        )
        cur += dur
    return out


def gen_remove(elements: list[Element], rng: random.Random, k: int) -> list[Element]:
    """Delete k elements; later elements shift earlier by the removed durations."""
    n = len(elements)
    if n <= 1:
        return _clone_elements(elements)

    k_eff = max(1, min(int(k), n - 1))
    drop_indices = set(rng.sample(range(n), k_eff))

    out: list[Element] = []
    shifted_left = 0.0
    for idx, el in enumerate(elements):
        dur = float(el["duration"])
        if idx in drop_indices:
            shifted_left += dur
        else:
            new_onset = max(0.0, float(el["onset"]) - shifted_left)
            out.append(
                {
                    "onset": round(new_onset, 6),
                    "duration": round(dur, 6),
                    "pitch": int(el["pitch"]),
                }
            )
    return out


def gen_reverse(elements: list[Element], rng: random.Random, k: int) -> list[Element]:
    """Reverse a span of k consecutive elements (both pitch and rhythm/duration)."""
    n = len(elements)
    if n <= 1:
        return _clone_elements(elements)

    # reversing a span of length 1 is a no-op, so use at least span length 2
    span_len = max(2, min(int(k) if int(k) >= 2 else 2, n))

    # Find all candidate start indices whose reversal changes either pitch or duration
    valid_starts: list[int] = []
    for s in range(0, n - span_len + 1):
        sub = elements[s : s + span_len]
        rev_sub = list(reversed(sub))
        if any(
            int(x["pitch"]) != int(y["pitch"])
            or abs(float(x["duration"]) - float(y["duration"])) > 1e-4
            for x, y in zip(sub, rev_sub)
        ):
            valid_starts.append(s)

    # If no span of length `span_len` changes the sequence (e.g. local palindrome), try larger spans
    if not valid_starts:
        for alt_len in range(2, n + 1):
            for s in range(0, n - alt_len + 1):
                sub = elements[s : s + alt_len]
                rev_sub = list(reversed(sub))
                if any(
                    int(x["pitch"]) != int(y["pitch"])
                    or abs(float(x["duration"]) - float(y["duration"])) > 1e-4
                    for x, y in zip(sub, rev_sub)
                ):
                    valid_starts.append(s)
            if valid_starts:
                span_len = alt_len
                break

    out = _clone_elements(elements)
    if not valid_starts:
        # Entire window is uniform in pitch and duration; modify one element duration/pitch fallback
        return gen_remove(out, rng, 1)

    start_idx = rng.choice(valid_starts)
    span_start_onset = float(out[start_idx]["onset"])
    reversed_span = list(reversed(out[start_idx : start_idx + span_len]))

    cur_onset = span_start_onset
    for offset_idx, el in enumerate(reversed_span):
        dur = float(el["duration"])
        out[start_idx + offset_idx] = {
            "onset": round(cur_onset, 6),
            "duration": round(dur, 6),
            "pitch": int(el["pitch"]),
        }
        cur_onset += dur

    return out


def gen_switch(elements: list[Element], rng: random.Random, k: int) -> list[Element]:
    """Swap the pitches of two non-rest notes; redraw if pitches are equal."""
    out = _clone_elements(elements)
    non_rest_indices = [i for i, el in enumerate(out) if int(el["pitch"]) >= 0]

    # Collect all pairs of non-rest indices with distinct pitches
    distinct_pairs = [
        (i, j)
        for idx_a, i in enumerate(non_rest_indices)
        for j in non_rest_indices[idx_a + 1 :]
        if int(out[i]["pitch"]) != int(out[j]["pitch"])
    ]
    if not distinct_pairs:
        return gen_remove(out, rng, 1)

    num_swaps = max(1, int(k))
    for _ in range(num_swaps):
        valid_pairs = [
            (i, j)
            for idx_a, i in enumerate(non_rest_indices)
            for j in non_rest_indices[idx_a + 1 :]
            if int(out[i]["pitch"]) != int(out[j]["pitch"])
        ]
        if not valid_pairs:
            break
        idx1, idx2 = rng.choice(valid_pairs)
        out[idx1]["pitch"], out[idx2]["pitch"] = out[idx2]["pitch"], out[idx1]["pitch"]

    # Guarantee output differs from input (in case multiple swaps cancelled out)
    if _elements_equal(out, elements):
        idx1, idx2 = rng.choice(distinct_pairs)
        out = _clone_elements(elements)
        out[idx1]["pitch"], out[idx2]["pitch"] = out[idx2]["pitch"], out[idx1]["pitch"]

    return out


def gen_transfer(
    elements: list[Element],
    rng: random.Random,
    k: int = 1,
    bar_quarters: float = 4.0,
    window_bars: int = 8,
) -> list[Element]:
    """Swap the full contents of two different bars in the 8-bar window."""
    bars: list[list[Element]] = [[] for _ in range(window_bars)]
    for el in elements:
        onset = float(el["onset"])
        b_idx = min(max(int(onset // bar_quarters), 0), window_bars - 1)
        rel_onset = onset - b_idx * bar_quarters
        bars[b_idx].append(
            {
                "onset": round(rel_onset, 6),
                "duration": round(float(el["duration"]), 6),
                "pitch": int(el["pitch"]),
            }
        )

    diff_bar_pairs = [
        (b1, b2)
        for b1 in range(window_bars)
        for b2 in range(b1 + 1, window_bars)
        if not _elements_equal(bars[b1], bars[b2])
    ]
    if not diff_bar_pairs:
        return gen_remove(elements, rng, 1)

    b1, b2 = rng.choice(diff_bar_pairs)
    bars[b1], bars[b2] = bars[b2], bars[b1]

    out: list[Element] = []
    for b_idx, bar_elems in enumerate(bars):
        bar_offset = b_idx * bar_quarters
        for el in bar_elems:
            out.append(
                {
                    "onset": round(bar_offset + float(el["onset"]), 6),
                    "duration": round(float(el["duration"]), 6),
                    "pitch": int(el["pitch"]),
                }
            )
    return out


def gen_transpose(
    elements: list[Element],
    rng: random.Random,
    k: int = 1,
    semitone_choices: list[int] | None = None,
) -> list[Element]:
    """Shift all non-rest pitches by ±1..5 semitones, clipped to [0, 127] (E7 extension)."""
    choices = semitone_choices if semitone_choices else [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]
    delta = int(rng.choice(choices))
    out: list[Element] = []
    for el in elements:
        p = int(el["pitch"])
        new_p = min(127, max(0, p + delta)) if p >= 0 else -1
        out.append(
            {
                "onset": round(float(el["onset"]), 6),
                "duration": round(float(el["duration"]), 6),
                "pitch": int(new_p),
            }
        )
    if _elements_equal(out, elements):
        # Fallback if all notes were clipped at boundary 0 or 127
        delta = -delta
        out = [
            {
                "onset": round(float(el["onset"]), 6),
                "duration": round(float(el["duration"]), 6),
                "pitch": (min(127, max(0, int(el["pitch"]) + delta)) if int(el["pitch"]) >= 0 else -1),
            }
            for el in elements
        ]
    return out


GENERATORS = {
    "remove": gen_remove,
    "reverse": gen_reverse,
    "switch": gen_switch,
    "transfer": gen_transfer,
    "transpose": gen_transpose,
}


def apply_plagiarism_method(
    elements: list[Element],
    method: str,
    rng: random.Random,
    k: int,
    max_window_quarters: float = 32.0,
) -> tuple[list[Element], str]:
    """Apply `method` with fallback to another method if input cannot be altered by `method`."""
    if method not in GENERATORS:
        raise ValueError(f"Unknown plagiarism method: {method}")

    edited = GENERATORS[method](elements, rng, k)

    # Ensure output differs from input; if a particular window is invariant under `method`,
    # try alternative methods before falling back to `remove`.
    used_method = method
    if _elements_equal(edited, elements):
        for alt_method in ("switch", "reverse", "transfer", "remove"):
            alt_edited = GENERATORS[alt_method](elements, rng, max(1, k))
            if not _elements_equal(alt_edited, elements):
                edited = alt_edited
                used_method = alt_method
                break

    # Clip any element exceeding the 32.0-quarter window and verify pitch bounds
    sanitized: list[Element] = []
    for el in edited:
        onset = max(0.0, float(el["onset"]))
        if onset >= max_window_quarters:
            continue
        dur = max(1e-4, min(float(el["duration"]), max_window_quarters - onset))
        p = int(el["pitch"])
        if p != -1:
            p = min(127, max(0, p))
        sanitized.append(
            {
                "onset": round(onset, 6),
                "duration": round(dur, 6),
                "pitch": p,
            }
        )

    return sanitized, used_method


def plagiarize_windows_df(
    windows_df: pd.DataFrame,
    config: dict[str, Any],
    seed: int | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Generate one plagiarized window per original window in `windows_df`."""
    actual_seed = int(seed if seed is not None else config.get("seed", 42))
    rng = random.Random(actual_seed)

    plag_cfg = config["plagiarism"]
    methods = list(plag_cfg["methods"])
    if bool(plag_cfg.get("enable_transpose", False)) and "transpose" not in methods:
        methods.append("transpose")

    k_min = int(plag_cfg.get("k_min", 1))
    k_max = int(plag_cfg.get("k_max", 4))

    seg_cfg = config["segmentation"]
    max_window_q = float(seg_cfg.get("target_bar_quarters", 4.0)) * int(
        seg_cfg.get("window_bars", 8)
    )

    out_rows: list[dict[str, Any]] = []
    method_counts: Counter[str] = Counter()

    for _, row in windows_df.iterrows():
        orig_elems = [dict(e) for e in row["elements"]]
        chosen_method = rng.choice(methods)
        k_val = rng.randint(k_min, k_max)

        plag_elems, final_method = apply_plagiarism_method(
            orig_elems,
            method=chosen_method,
            rng=rng,
            k=k_val,
            max_window_quarters=max_window_q,
        )
        method_counts[final_method] += 1

        out_rows.append(
            {
                "window_id": int(row["window_id"]),
                "song_id": str(row["song_id"]),
                "start_bar": int(row["start_bar"]),
                "orig_elements": orig_elems,
                "plag_elements": plag_elems,
                "method": final_method,
                "k": int(k_val),
            }
        )

    out_df = pd.DataFrame(
        out_rows,
        columns=[
            "window_id",
            "song_id",
            "start_bar",
            "orig_elements",
            "plag_elements",
            "method",
            "k",
        ],
    )
    return out_df, dict(method_counts)


def run_plagiarize(
    config: dict[str, Any],
    input_parquet: str | Path | None = None,
    output_parquet: str | Path | None = None,
    seed: int | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load windows.parquet, generate plagiarized copies, and save plagiarized_windows.parquet."""
    res_dir = Path(config["paths"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    in_path = Path(input_parquet if input_parquet is not None else (res_dir / "windows.parquet"))
    out_path = Path(
        output_parquet
        if output_parquet is not None
        else (res_dir / "plagiarized_windows.parquet")
    )

    windows_df = pd.read_parquet(in_path)
    plag_df, counts = plagiarize_windows_df(windows_df, config=config, seed=seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plag_df.to_parquet(out_path, index=False)

    print(f"[M4] Generated {len(plag_df)} plagiarized windows -> {out_path}")
    print(f"[M4] Method distribution: {counts}")
    return plag_df, counts


def main() -> None:
    parser = argparse.ArgumentParser(description="M4 — Plagiarism Generators")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    parser.add_argument("--dry_run", action="store_true", help="Run on dry-run windows parquet")
    parser.add_argument("--input", type=str, default=None, help="Override input windows.parquet")
    parser.add_argument("--output", type=str, default=None, help="Override output parquet")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_plagiarize(cfg, input_parquet=args.input, output_parquet=args.output, seed=args.seed)


if __name__ == "__main__":
    main()

