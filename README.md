# MPD-S Replication (`Music Plagiarism Detection Based on Siamese CNN`)

Replication, exploratory data audit, and Phase 1 validation suite for Park, Baek, Jeon, & Jeong (2022), *"Music Plagiarism Detection Based on Siamese CNN"*, *Human-centric Computing and Information Sciences (HCIS)*, 12, Article 38, pp. 1–10.

> **Start here:** Read the complete experiment catalog in [`docs/experiment_log_complete.md`](docs/experiment_log_complete.md) or open the interactive visual version [`docs/experiment_log_complete.html`](docs/experiment_log_complete.html).

## Repository Structure

```text
MPD-S/
├── config.yaml                                                             # All D1–D19 defaults (eval_precision: fp32)
├── docs/
│   ├── decision_log.md                                                     # Module assumptions, fixes, & Phase 0/1 verdicts
│   ├── experiment_log_complete.md                                          # Complete log: M0–M10, E0–E7, Phase 0, Phase 1
│   ├── experiment_log_complete.html                                        # Standalone visual catalog (12 inline SVGs, dark mode)
│   ├── phase0_notes.md                                                     # Phase 0 EDA summary (7 key findings)
│   ├── phase0_guide.html                                                   # Illustrated guide to Phase 0 scripts
│   ├── specs/
│   │   └── mpds_replication_spec.md                                        # Full replication spec (M0–M10, E0–E8)
│   └── roadmap/
│       ├── roadmap.md                                                      # Master roadmap index (Phases 0, 1, 2)
│       ├── Phase 0 Data Exploration Roadmap From MIDI Files to Features.md # Phase 0 EDA plan (CPU-only)
│       └── Phase 1 Validation Roadmap Verifying the MPD-S Replication Results.md # Phase 1 verification plan
├── notebooks/
│   ├── mpds_replication_and_phase1.ipynb                                   # Colab notebook: M0–M10, E0–E7 & Phase 1 (P1-A–P1-P)
│   ├── phase0_explore.ipynb                                                # Phase 0 EDA notebook (Steps 0–6, CPU)
│   ├── phase0_explore.html                                                 # Exported HTML snapshot of Phase 0 notebook
│   ├── sync_to_drive.ipynb                                                 # Helper to sync local code to Google Drive
│   ├── embedding_benchmark_colab.ipynb                                     # Auxiliary embedding benchmark notebook
│   └── embedding_benchmark_colab_midi_pedal.ipynb                          # Auxiliary MIDI pedal benchmark notebook
├── results/
│   ├── replication_report.html                                             # Initial HTML replication report (light/dark mode)
│   ├── report_analysis.md                                                  # Critical review of initial replication results
│   └── analysis_response.md                                                # Feasibility & cost breakdown for follow-ups
├── src/
│   ├── bench.py                                                            # M0: GPU precision & throughput benchmark
│   ├── model.py                                                            # M7: 406.3M-param Siamese CNN (Table 2)
│   ├── train.py                                                            # M8: Training loop, AMP, & checkpoint resume
│   ├── eval_ranking.py                                                     # M9: Cached-branch ranking (exact fp32 & legacy amp)
│   ├── baselines.py                                                        # M10: Symbolic 3-gram & RapidFuzz edit distance
│   ├── phase0.py                                                           # Phase 0: Sampling, round-trip, audio, Step 6 stats
│   ├── check_eval_precision.py                                             # Phase 1: 500-query amp vs. fp32 precision check
│   ├── check_baseline_timing.py                                            # Phase 1: V6/C1 token versions A–D & song bootstrap
│   ├── check_rest_and_duplicates.py                                        # Phase 1: Version E rest check & train↔test dup audit
│   └── data/
│       ├── screen_lmd.py                                                   # M1: LMD-full vocal & polyphony screening
│       ├── extract.py                                                      # M2: Multiprocess music21 bar/note extraction
│       ├── segment.py                                                      # M3: Meter scaling, 8-bar windowing, rest/dup filters
│       ├── plagiarize.py                                                   # M4: remove, reverse, switch, transfer, transpose
│       ├── render.py                                                       # M5: 128x320 piano-roll rasterization
│       └── pairs.py                                                        # M6: Song/item splits & 1:1 balanced pair batches
└── tests/                                                                  # Unit tests for M0–M10, Phase 0, & Phase 1 checks
```

*Large datasets, checkpoints, JSON outputs, raw `5,112×5,112` `float32` score matrix (`e1_fp32_scores.npy`), Phase 0 media/charts, and `results/phase1/phase1_summary.md` are stored persistently on Google Drive under `/content/drive/MyDrive/mpds/`.*

## Project Phases

1. **Baseline Replication (`M0–M10`, `E0–E7`) — Complete:**
   End-to-end replication of the 406.3M-parameter Siamese CNN on LMD-full (`3,299` vocal songs, `51,448` kept 8-bar windows, `5,112` test queries), plus leakage (`E2`), severity (`E5`: `k=1, 2..4, 5..8`; `k=9..12` unrun on CNN), symbolic baselines (`E6`), and zero-shot transposition (`E7`).
2. **Phase 0 — Exploratory Data Audit (`Steps 0–6`) — Complete (Dec 22, 2026):**
   CPU-only visual and audio audit of 12 stratified songs (36 windows) plus full-dataset statistics (`notebooks/phase0_explore.ipynb`, [`docs/phase0_notes.md`](docs/phase0_notes.md), [`docs/phase0_guide.html`](docs/phase0_guide.html)). Key findings: `73.91%` of tokens change from `0.01q → 0.1q`, `122` test windows have exact `ed=0` twins from another `song_id`, `gen_transfer` ignores `k` (flat `12/12/12/12`), and Song 8 (`d5238983e5`) matched `44/123` (`35.77%`) notes due to odd-meter overflows.
3. **Phase 1 — Validation & Robustness Audits (`P1-A–P1-P`) — Closed (Dec 26, 2026):**
   No CNN retraining. Fixed evaluation to exact `fp32` with TF32 off (`eval_ranking_fp32.json`), saved the raw `5,112×5,112` score matrix (`e1_fp32_scores.npy`, 4/4 checks passed), tested baseline timing-precision parity (`A–D`) and rest removal (`E`), audited train↔test duplicates (`999/5,112` flagged), completed manual checks (`8/10` dup songs clearly same, `2` unsure; `3/3` hand-counted queries match code), and ran the edit-label mismatch audit (`12/5,112 = 0.23%`).
4. **Phase 2 — Which methods survive harder edits? — Complete (Dec 28, 2026):**
   Steps 0 (data with detected duplicates removed), 1 (the CNN's mistakes), 2 (harder copies), 3 (every method scored), 4 (pool size), 5 (retraining), 5b (unseen edits) and 6 (close out) are finished. Extra seeds of the retrained models are follow-up work, not part of Phase 2. On the clean test set (`3,929` windows), edit distance finds the exact window `98.12%` of the time and the CNN `85.88%`; counting any window of the right song, `99.58%` and `96.69%`. The single CNN training seed and `bf16` training are still open. See [`docs/phase2_summary.md`](docs/phase2_summary.md) and [`docs/roadmap/roadmap.md`](docs/roadmap/roadmap.md).

## Headline Results (`n = 5,112` Song-Level Test Pool)

### Core Replication & Ablations (`E1–E7`)

| Experiment | Description | Pool = 10 | Pool = 100 | Pool = 1,000 | All (~5,112) | Pair Acc |
|---|---|---:|---:|---:|---:|---:|
| **E1 (`fp32` exact)** | Song-split replication, TF32 off (seeded / exp) | 99.84% | 98.88% | 93.94% | **83.31% / 83.26%** | 99.68% |
| **E1 (`amp` `f32` logits)** | Legacy `amp` features, pre-sigmoid `f32` logits | 99.84% | 98.83% | 94.15% | 83.12% | 99.68% |
| **E2** | Paper-style random `item` split (`amp` `f32` logits) | 99.73% | 98.89% | 96.70% | **92.21%** | 99.70% |
| **E5 (`k=5..8`)** | Higher edit severity on frozen `E1` (`k=9..12` unrun) | 99.22% | 96.44% | 90.32% | 78.66% | — |
| **E6 (`edit_distance`)** | Symbolic baseline (`k=1..4`, `0.01`-beat tokens) | — | — | — | **97.10%** | — |
| **E7** | Zero-shot transposition (`±1..5` semitones) | 53.15% | 32.10% | 14.05% | 6.71% | 56.83% |

### Phase 1 Validation Summary (Closed Dec 26, 2026 — 2,000 Song-Bootstrap Resamples)

| Check / Comparison | Edit Distance | CNN (`exact fp32`) | Gap (`ED − CNN`, 95% CI) | Tie Rate (`ED / CNN`) |
|---|---:|---:|---:|---:|
| **Version A (`0.01q` tokens, full pool)** | 96.96% exp (97.10% seeded) | 83.26% exp (83.31% seeded) | **+13.70 pp [+11.95, +15.44]** | 3.19% / 4.38% |
| **Version B (`0.1q` rounded)** | 96.73% seeded | 83.26% exp | +13.39 pp [+11.68, +15.13] | 3.72% / 4.38% |
| **Version C (CNN `0.1`-beat pixel grid)** | 96.19% seeded | 83.26% exp | +12.79 pp [+11.12, +14.46] | 4.03% / 4.38% |
| **Version D (pitch only, keeps rests)** | 93.35% seeded | 83.26% exp | +9.92 pp [+8.36, +11.49] | 7.51% / 4.38% |
| **Version E (pitch only, no rests)** | 89.40% seeded | 83.26% exp | +6.22 pp [+4.85, +7.59] | 12.52% / 4.38% |
| **Union Clean Pool (`4,113` win, `999` removed)** | 97.35% exp | 84.47% exp | **+12.88 pp [+11.16, +14.72]** | 2.14% / 3.65% |
| **Edit-Label Clean Subpool (`5,100` win, `12` removed)** | 96.95% exp | 83.26% exp | +13.69 pp | — |

### Key Conclusions

* **Baseline reversal holds:** On the full 5,112-window song-split pool, simple edit distance (`96.96%` expected) beats the exact-`fp32` CNN (`83.26%` expected) by **`+13.70 pp`** — reversing Park et al.'s reported comparative advantage. The lead persists across `0.1`-beat tokens (`B/C`), pitch-only tokens (`D/E`), duplicate removal (`+12.88 pp`), and silent edit-label fallback removal (`+13.69 pp`).
* **Evaluation precision fixes:** Moving ranking off `bf16` sigmoid (`69.82% → 83.12%`, `+13.30 pp`) and then to exact `fp32` with TF32 disabled (`83.12% → 83.31%` seeded, tie rate `6.24% → 4.38%`) eliminated all non-duplicate ties; all `22/22` remaining `fp32` ties in the 500-query check are identical `128×320` rendered images.
* **Song leakage (`E2 − E1`):** Paper-style random item splitting inflates full-pool ranking by `+9.09 pp` (`83.12% → 92.21%`) even though balanced pair accuracy barely changes (`99.68% → 99.70%`).
* **Zero-shot transposition (`E7`):** Without transposition augmentation or shift-invariant features, full-pool ranking drops to `6.71%` (`PairAcc = 56.83%`) under `±1..5` semitone shifts.
* **Silent fallback bug (`src/data/plagiarize.py`):** `gen_switch` (L176–177), `gen_reverse` (L142–144), and `gen_transfer` (L222–223) fall back internally to `gen_remove(1)` without updating `method`, affecting `12 / 5,112` (`0.23%`) test copies (`switch: 10/1,283`, `transfer: 2/1,251`, `remove: 0/1,259`, `reverse: 0/1,319`).

## Quickstart

```bash
pip install music21 mido pretty_midi torchinfo pandas pyarrow rapidfuzz pyyaml pytest
PYTHONPATH=. pytest -v tests/
```

For full details, see [`docs/experiment_log_complete.md`](docs/experiment_log_complete.md), [`docs/experiment_log_complete.html`](docs/experiment_log_complete.html), [`docs/decision_log.md`](docs/decision_log.md), and [`docs/specs/mpds_replication_spec.md`](docs/specs/mpds_replication_spec.md).
