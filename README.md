# MPD-S Replication (`Music Plagiarism Detection Based on Siamese CNN`)

Replication and diagnostic evaluation of Park, Baek, Jeon, & Jeong (2022), *"Music Plagiarism Detection Based on Siamese CNN"*, *Human-centric Computing and Information Sciences (HCIS)*, 12, Article 38, pp. 1–10.

## Repository Structure

```text
MPD-S/
├── config.yaml                          # All D1–D19 hyperparameters & defaults
├── docs/
│   ├── decision_log.md                  # Module assumptions & post-spec fixes
│   ├── specs/
│   │   └── mpds_replication_spec.md     # Full replication specification (M0–M10, E0–E8)
│   └── roadmap/
│       └── roadmap.md                   # Completed milestones & follow-up plan
├── notebooks/
│   └── driver.ipynb                     # Google Colab execution notebook
├── results/
│   ├── replication_report.html          # Interactive HTML results report (light/dark mode)
│   ├── report_analysis.md               # Critical review of initial replication results
│   └── analysis_response.md             # Feasibility & cost breakdown for follow-ups
├── src/
│   ├── bench.py                         # M0: GPU precision & throughput benchmark
│   ├── model.py                         # M7: 406.3M-param Siamese CNN (Table 2)
│   ├── train.py                         # M8: Training loop, AMP, & checkpoint resume
│   ├── eval_ranking.py                  # M9: Cached-branch ranking & pair evaluation
│   ├── baselines.py                     # M10: Symbolic 3-gram & RapidFuzz edit distance
│   └── data/
│       ├── screen_lmd.py                # M1: LMD-full vocal & polyphony screening
│       ├── extract.py                   # M2: Multiprocess music21 bar/note extraction
│       ├── segment.py                   # M3: Meter scaling, 8-bar windowing, rest/dup filters
│       ├── plagiarize.py                # M4: remove, reverse, switch, transfer, transpose
│       ├── render.py                    # M5: 128x320 piano-roll rasterization
│       └── pairs.py                     # M6: Song/item splits & 1:1 balanced pair batches
└── tests/                               # Unit tests for M0–M10
```

## Key Findings (LMD-full, 51,448 Kept Windows, 5,112 Test Queries)

| Experiment | Description | Pool = 10 | Pool = 100 | Pool = 1,000 | All (~5,112) | Pair Acc |
|---|---|---:|---:|---:|---:|---:|
| **E1** | Song-split replication (`f32` logits) | 99.84% | 98.83% | 94.15% | 83.12% | 99.68% |
| **E2** | Paper-style item-split ablation | 99.73% | 98.89% | 96.70% | **92.21%** | 99.70% |
| **E5 (`k=5..8`)** | Higher edit severity on `E1` | 99.22% | 96.44% | 90.32% | 78.66% | — |
| **E6 (`edit_dist`)** | Symbolic baseline (`k=1..4`, `0.01`-beat) | — | — | — | 97.10% | — |
| **E7** | Zero-shot transposition (`±1..5` semitones) | 53.15% | 32.10% | 14.05% | 6.71% | 56.83% |

* **`bf16` sigmoid saturation:** Evaluating `torch.sigmoid(logits)` inside `bfloat16` autocast rounded logits $\gtrsim 6.24$ to `1.0`, depressing `E1` full-pool ranking by `13.30 pp` (`69.82% → 83.12%`). Ranking on pre-sigmoid `float32` logits fixes this without retraining.
* **Song leakage (`E2 − E1`):** Random item splitting inflates full-pool ranking by `+9.09 pp` (`83.12% → 92.21%`) even though binary pair accuracy barely moves (`99.68% → 99.70%`).
* **Zero-shot transposition (`E7`):** Without transposition augmentation or shift-invariant features, pair accuracy drops to `56.83%` under `±1..5` semitone shifts.

## Quickstart

```bash
pip install music21 mido pretty_midi torchinfo pandas pyarrow rapidfuzz pyyaml pytest
PYTHONPATH=. pytest -v tests/
```

For full Colab execution instructions, see [`docs/specs/mpds_replication_spec.md`](docs/specs/mpds_replication_spec.md) and [`notebooks/driver.ipynb`](notebooks/driver.ipynb).
