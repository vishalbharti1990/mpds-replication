# MPD-S Replication (`Music Plagiarism Detection Based on Siamese CNN`)

Replication, exploratory data audit, and validation suite for Park, Baek, Jeon, & Jeong (2022), *"Music Plagiarism Detection Based on Siamese CNN"*, *Human-centric Computing and Information Sciences (HCIS)*, 12, Article 38, pp. 1–10.

## Repository Structure

```text
MPD-S/
├── config.yaml                                                             # All D1–D19 hyperparameters & defaults
├── docs/
│   ├── decision_log.md                                                     # Module assumptions, fixes, & Phase 0/1 rules
│   ├── specs/
│   │   └── mpds_replication_spec.md                                        # Full replication spec (M0–M10, E0–E8)
│   └── roadmap/
│       ├── roadmap.md                                                      # Master roadmap index (Phases 0, 1, 2)
│       ├── Phase 0 Data Exploration Roadmap From MIDI Files to Features.md # Phase 0 EDA plan (CPU-only)
│       └── Phase 1 Validation Roadmap Verifying the MPD-S Replication Results.md # Phase 1 verification plan
├── notebooks/
│   └── mpds_replication_and_phase1.ipynb                                   # Colab notebook: initial replication (M0–M10, E0–E7) & Phase 1 (P1-A–P1-P)
├── results/
│   ├── replication_report.html                                             # Interactive HTML results report (light/dark mode)
│   ├── report_analysis.md                                                  # Critical review of initial replication results
│   └── analysis_response.md                                                # Feasibility & cost breakdown for follow-ups
├── src/
│   ├── bench.py                                                            # M0: GPU precision & throughput benchmark
│   ├── model.py                                                            # M7: 406.3M-param Siamese CNN (Table 2)
│   ├── train.py                                                            # M8: Training loop, AMP, & checkpoint resume
│   ├── eval_ranking.py                                                     # M9: Cached-branch ranking & pair evaluation
│   ├── baselines.py                                                        # M10: Symbolic 3-gram & RapidFuzz edit distance
│   └── data/
│       ├── screen_lmd.py                                                   # M1: LMD-full vocal & polyphony screening
│       ├── extract.py                                                      # M2: Multiprocess music21 bar/note extraction
│       ├── segment.py                                                      # M3: Meter scaling, 8-bar windowing, rest/dup filters
│       ├── plagiarize.py                                                   # M4: remove, reverse, switch, transfer, transpose
│       ├── render.py                                                       # M5: 128x320 piano-roll rasterization
│       └── pairs.py                                                        # M6: Song/item splits & 1:1 balanced pair batches
└── tests/                                                                  # Unit tests for M0–M10
```

## Project Phases

1. **Baseline Replication (`M0–M10`, `E0–E7`) — Completed:**
   End-to-end replication of the 406.3M-parameter Siamese CNN on LMD-full (3,299 vocal songs, 51,448 kept 8-bar windows, 5,112 test queries), plus leakage (`E2`), severity (`E5`), symbolic baseline (`E6`), and zero-shot transposition (`E7`) experiments.
2. **Phase 0 — Exploratory Data Analysis (`docs/roadmap/Phase 0 ...md`) — Next:**
   CPU-only visual and audio audit of 12 stratified songs (36 windows) from raw MIDI through `music21` extraction round-trip, meter scaling, aligned feature views (`128×320` piano roll vs. `0.01`-beat / `0.1`-beat / pitch-only / interval tokens / 3-grams), synthetic copy diffs, and dataset-level statistics (`notebooks/phase0_explore.ipynb`, `results/phase0/`).
3. **Phase 1 — Validation & Verification (`docs/roadmap/Phase 1 ...md`) — Upcoming:**
   Extends the completed experiments with no CNN retraining: clean commit-frozen reproduction (`V0`), evaluation harness & tie-breaking checks (`V3`), split & Lakh MIDI near-duplicate audit (`V4`), generator checks (`V5`), `0.1`-beat & pitch-only baseline parity (`V6` / C1), frozen CNN score-matrix checks (`V7`), and bootstrap 95% CIs + McNemar paired testing (`V8`) (`results/phase1/`).
4. **Phase 2 — Post-Validation Extensions:**
   Retraining or architectural extensions (transposition invariance, deduplicated splits, ranking losses, Table 3/5 extensions) gated on Phase 1 exit criteria. See [`docs/roadmap/roadmap.md`](docs/roadmap/roadmap.md).

## Initial Replication Results (`E1–E7`, Pre-Phase-1 Validation)

| Experiment | Description | Pool = 10 | Pool = 100 | Pool = 1,000 | All (~5,112) | Pair Acc |
|---|---|---:|---:|---:|---:|---:|
| **E1** | Song-split replication (`f32` logits) | 99.84% | 98.83% | 94.15% | 83.12% | 99.68% |
| **E2** | Paper-style item-split ablation | 99.73% | 98.89% | 96.70% | **92.21%** | 99.70% |
| **E5 (`k=5..8`)** | Higher edit severity on `E1` (eval-only) | 99.22% | 96.44% | 90.32% | 78.66% | — |
| **E6 (`edit_dist`)** | Symbolic baseline (`k=1..4`, `0.01`-beat*) | — | — | — | 97.10% | — |
| **E7** | Zero-shot transposition (`±1..5` semitones) | 53.15% | 32.10% | 14.05% | 6.71% | 56.83% |

*\*Initial `E6` baselines used `0.01`-beat durations (`round(duration, 2)`), 10× finer than the CNN's `0.1`-beat piano-roll grid; Phase 1 (`V6` / C1) re-evaluates all baselines on the shared `0.1`-beat grid and pitch-only tokens.*

* **`bf16` sigmoid saturation fix (`M9`):** Evaluating `torch.sigmoid(logits)` inside `bfloat16` autocast rounded logits $\gtrsim 6.24$ to `1.0`, depressing `E1` full-pool ranking by `13.30 pp` (`69.82% → 83.12%`). Ranking on pre-sigmoid `float32` logits resolves this without retraining.
* **Song leakage (`E2 − E1`):** Paper-style random item splitting inflates full-pool ranking by `+9.09 pp` (`83.12% → 92.21%`) even though balanced pair accuracy barely changes (`99.68% → 99.70%`).
* **Zero-shot transposition (`E7`):** Without transposition augmentation or shift-invariant features, full-pool ranking drops to `6.71%` (`PairAcc = 56.83%`) under `±1..5` semitone shifts.

## Quickstart

```bash
pip install music21 mido pretty_midi torchinfo pandas pyarrow rapidfuzz pyyaml pytest
PYTHONPATH=. pytest -v tests/
```

For full specifications and roadmaps, see [`docs/specs/mpds_replication_spec.md`](docs/specs/mpds_replication_spec.md), [`docs/decision_log.md`](docs/decision_log.md), and [`docs/roadmap/roadmap.md`](docs/roadmap/roadmap.md).
