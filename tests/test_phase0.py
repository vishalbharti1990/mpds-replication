"""Unit tests for Phase 0 stratified sample selection (`src/phase0.py`)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.model import load_config
from src.phase0 import select_phase0_sample


@pytest.fixture(scope="module")
def config() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    return load_config(cfg_path)


def test_select_phase0_sample_stratified(tmp_path: Path, config: dict) -> None:
    """Verify 12 distinct songs (3 windows each) are selected deterministically across all 5 categories."""
    res_dir = tmp_path / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(config)
    cfg["paths"]["results_dir"] = str(res_dir)

    manifest_rows = []
    ext_rows = []
    win_rows = []
    splits_test: list[int] = []
    splits_train: list[int] = []
    wid = 0

    for s_idx in range(14):
        sid = f"song_{s_idx:02d}"
        manifest_rows.append(
            {
                "path": f"/tmp/{sid}.mid",
                "md5": sid,
                "track_index": 0,
                "track_name": f"Vocal_{s_idx}",
            }
        )
        # Songs 0 & 1: identical pitch contour (near-duplicate pair)
        # Songs 2 & 3: 3/4 time signature
        ts_num, ts_den = (3, 4) if s_idx in (2, 3) else (4, 4)
        for b in range(16):
            for q in range(4):
                pitch = 60 + ((b + q) % 7) if s_idx in (0, 1) else 55 + ((s_idx + b + q) % 12)
                ext_rows.append(
                    {
                        "song_id": sid,
                        "bar_idx": b,
                        "ts_num": ts_num,
                        "ts_den": ts_den,
                        "onset_q": float(q),
                        "R": 1.0,
                        "pitch": pitch,
                    }
                )
        for w in range(3):
            if s_idx in (4, 5):
                # High-rest windows (~75% rests)
                elems = [
                    {"onset": float(i), "duration": 1.0, "pitch": -1 if i < 6 else 60 + i}
                    for i in range(8)
                ]
            elif s_idx == 6:
                elems = [{"onset": 0.0, "duration": 0.05, "pitch": 62}]
            elif s_idx == 7:
                elems = [{"onset": 0.0, "duration": 6.0, "pitch": 64}]
            else:
                elems = [{"onset": float(i), "duration": 1.0, "pitch": 60 + i} for i in range(6)]
            win_rows.append(
                {"window_id": wid, "song_id": sid, "start_bar": w * 4, "elements": elems}
            )
            if s_idx >= 8:
                splits_test.append(wid)
            else:
                splits_train.append(wid)
            wid += 1

    pd.DataFrame(manifest_rows).to_csv(res_dir / "manifest.csv", index=False)
    pd.DataFrame(ext_rows).to_parquet(res_dir / "extracted_elements.parquet", index=False)
    pd.DataFrame(win_rows).to_parquet(res_dir / "windows.parquet", index=False)
    (res_dir / "splits.json").write_text(
        json.dumps({"window_ids": {"train": splits_train, "val": [], "test": splits_test}}),
        encoding="utf-8",
    )

    out_json = res_dir / "phase0" / "sample_ids.json"
    p1 = select_phase0_sample(cfg, seed=42, results_dir=res_dir, output_json=out_json)
    p2 = select_phase0_sample(cfg, seed=42, results_dir=res_dir, output_json=out_json)

    assert out_json.exists()
    assert p1 == p2
    assert p1["num_songs"] == 12
    assert p1["total_windows"] == 36

    song_ids = [s["song_id"] for s in p1["songs"]]
    assert len(set(song_ids)) == 12
    for s in p1["songs"]:
        assert len(s["window_ids"]) == 3

    cats = pd.Series([s["category"] for s in p1["songs"]]).value_counts().to_dict()
    assert cats == {
        "random_test": 4,
        "near_duplicate": 2,
        "meter_3_4_or_2_4": 2,
        "high_rest": 2,
        "extreme_duration": 2,
    }
