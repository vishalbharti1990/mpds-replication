"""Unit tests for M5 (`src/data/render.py`) acceptance criteria."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.render import render_elements, render_from_config, save_pair_grid_png
from src.model import load_config


@pytest.fixture(scope="module")
def config() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    return load_config(cfg_path)


def test_single_note_lights_exact_row_and_columns(config: dict) -> None:
    """Acceptance: a single note (pitch 60, onset 0, duration 1.0) lights row 67, columns 0-9 and nothing else."""
    elements = [{"onset": 0.0, "duration": 1.0, "pitch": 60}]
    img = render_from_config(elements, config)

    assert img.shape == (128, 320)
    assert img.dtype == np.uint8

    # Row 67 (127 - 60 = 67), columns 0..9 should be 255
    assert np.all(img[67, 0:10] == 255)
    assert np.all(img[67, 10:] == 0)

    # All other rows should be completely 0
    mask = np.ones_like(img, dtype=bool)
    mask[67, 0:10] = False
    assert np.all(img[mask] == 0)


def test_rests_blank_and_boundary_clipping() -> None:
    """Verify rests (pitch == -1) leave pixels blank and time quantization clips to [0, 320]."""
    elements = [
        {"onset": 0.0, "duration": 4.0, "pitch": -1},
        {"onset": 31.5, "duration": 1.0, "pitch": 127},  # row 0, cols 315..320 (clipped)
    ]
    img = render_elements(elements)
    assert np.all(img[1:, :] == 0)
    assert np.all(img[0, 315:320] == 255)
    assert np.all(img[0, :315] == 0)


def test_save_pair_grid_png(tmp_path: Path, config: dict) -> None:
    """Acceptance: save a PNG grid of 16 original/plagiarized pairs."""
    pairs = []
    methods = ["remove", "reverse", "switch", "transfer"]
    for i in range(16):
        orig_el = [
            {"onset": float(b * 4), "duration": 2.0, "pitch": 60 + (i + b) % 12}
            for b in range(8)
        ]
        plag_el = [
            {"onset": float(b * 4), "duration": 2.0, "pitch": 62 + (i + b) % 12}
            for b in range(8)
        ]
        img_o = render_from_config(orig_el, config)
        img_p = render_from_config(plag_el, config)
        pairs.append((img_o, img_p, methods[i % 4]))

    out_png = tmp_path / "pair_grid_16.png"
    saved_path = save_pair_grid_png(pairs, out_png, max_pairs=16)
    assert saved_path.exists()
    assert saved_path.stat().st_size > 1000

