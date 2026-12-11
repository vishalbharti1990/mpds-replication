"""M5 — Piano-Roll Image Rendering (`src/data/render.py`).

Converts a window's element list `(onset, duration, pitch)` into a grayscale
`np.uint8[128, 320]` image with pixel values 0 and 255:
- D7: Fill pixels from onset to onset + duration; row = 127 - pitch; rests (`pitch == -1`) blank.
- D8: Time quantization `col = floor(t * 10 + 0.5)`, clipped to `[0, 320]`.
  For `fill_duration=True`, lights columns `c_start:c_end` (`[c_start, c_end - 1]`).
Also provides `save_pair_grid_png` to save a visual inspection grid of 16
original/plagiarized pairs.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.model import load_config


def quantize_time_col(t_quarters: float, time_scale: float = 10.0, width: int = 320) -> int:
    """Quantize time in quarter notes to column boundary in `[0, width]` (D8)."""
    col = int(math.floor(float(t_quarters) * float(time_scale) + 0.5))
    return max(0, min(width, col))


def render_elements(
    elements: list[dict[str, Any]],
    height: int = 128,
    width: int = 320,
    time_scale: float = 10.0,
    fill_duration: bool = True,
    note_pixel_value: int = 255,
) -> np.ndarray:
    """Render window elements to `np.uint8[height, width]` (D7, D8)."""
    img = np.zeros((height, width), dtype=np.uint8)
    for el in elements:
        pitch = int(el["pitch"])
        if pitch < 0 or pitch >= height:
            continue

        row = (height - 1) - pitch
        onset = float(el["onset"])
        dur = float(el["duration"])

        c_start = quantize_time_col(onset, time_scale=time_scale, width=width)
        if c_start >= width:
            continue

        if fill_duration:
            c_end = quantize_time_col(onset + dur, time_scale=time_scale, width=width)
            if c_end <= c_start:
                c_end = min(width, c_start + 1)
            img[row, c_start:c_end] = note_pixel_value
        else:
            img[row, c_start] = note_pixel_value

    return img


def render_from_config(elements: list[dict[str, Any]], config: dict[str, Any]) -> np.ndarray:
    """Render window elements using the `rendering` section of `config.yaml`."""
    rcfg = config["rendering"]
    return render_elements(
        elements=elements,
        height=int(rcfg.get("height", 128)),
        width=int(rcfg.get("width", 320)),
        time_scale=float(rcfg.get("time_scale", 10.0)),
        fill_duration=bool(rcfg.get("fill_duration", True)),
        note_pixel_value=int(rcfg.get("note_pixel_value", 255)),
    )


def save_pair_grid_png(
    pairs: list[tuple[np.ndarray, np.ndarray, str]],
    out_path: str | Path,
    max_pairs: int = 16,
) -> Path:
    """Save a PNG grid of up to `max_pairs` (original, plagiarized, method) image pairs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = pairs[:max_pairs]
    n_pairs = len(selected)
    if n_pairs == 0:
        raise ValueError("No pairs provided to save_pair_grid_png")

    # 4 rows x 8 columns (each pair takes 2 adjacent columns: Original | Plagiarized)
    n_rows = math.ceil(n_pairs / 4)
    fig, axes = plt.subplots(n_rows, 8, figsize=(20, 2.6 * n_rows), squeeze=False)

    for idx in range(n_rows * 4):
        r = idx // 4
        c_orig = (idx % 4) * 2
        c_plag = c_orig + 1
        ax_orig = axes[r][c_orig]
        ax_plag = axes[r][c_plag]

        if idx < n_pairs:
            img_orig, img_plag, method = selected[idx]
            ax_orig.imshow(img_orig, cmap="gray", vmin=0, vmax=255, aspect="auto")
            ax_orig.set_title(f"#{idx} Orig", fontsize=9)
            ax_plag.imshow(img_plag, cmap="gray", vmin=0, vmax=255, aspect="auto")
            ax_plag.set_title(f"#{idx} Plag ({method})", fontsize=9)
        ax_orig.axis("off")
        ax_plag.axis("off")

    plt.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="M5 — Piano-Roll Rendering & Visual Grid")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--dry_run", action="store_true", help="Render grid from plagiarized parquet")
    parser.add_argument("--input", type=str, default=None, help="Override plagiarized_windows.parquet")
    parser.add_argument("--output", type=str, default=None, help="Override output PNG path")
    args = parser.parse_args()

    import pandas as pd

    cfg = load_config(args.config)
    res_dir = Path(cfg["paths"]["results_dir"])
    in_path = Path(
        args.input if args.input is not None else (res_dir / "plagiarized_windows.parquet")
    )
    out_png = Path(args.output if args.output is not None else (res_dir / "pair_grid_16.png"))

    df = pd.read_parquet(in_path).head(16)
    pairs = [
        (
            render_from_config(list(row["orig_elements"]), cfg),
            render_from_config(list(row["plag_elements"]), cfg),
            str(row["method"]),
        )
        for _, row in df.iterrows()
    ]
    saved = save_pair_grid_png(pairs, out_png, max_pairs=16)
    print(f"[M5] Saved 16-pair inspection grid to {saved}")


if __name__ == "__main__":
    main()

