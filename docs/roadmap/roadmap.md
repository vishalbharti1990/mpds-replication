# MPD-S Replication & Extension Roadmap

## Phase 1 — Core Replication (`M0–M10`, `E0–E7`) [Completed]
- [x] **M0–M10 Pipeline & Unit Tests:** Implemented all 11 modules (`src/`) and pytest suite (`tests/`), verified end-to-end with `E0` dry run.
- [x] **Stage 1 (`M1–M6`) Data Prep on LMD-full:** Screened 53,216 MIDI files to 3,299 single-line vocal songs, extracted 302,672 bars, segmented 51,448 8-bar windows, generated 4-method plagiarized pairs, and created song-level splits (`41,132 / 5,204 / 5,112`).
- [x] **Stage 2 (`E1`, `E3`, `E4`) Main Run:** Trained 100 epochs on NVIDIA A100-SXM4-40GB (`best_val_loss = 0.0080`, `PairAcc = 99.68%`, `ROC-AUC = 0.9999`); identified and fixed `bfloat16` sigmoid saturation ties in `M9` (`69.82% -> 83.12%` full-pool ranking; `98.83%` at `pool = 100`).
- [x] **Stage 3 (`E2`) Leakage Ablation:** Trained 100 epochs under paper-style random item split (`92.21%` full-pool ranking, `+9.09 pp` leakage inflation over `E1`).
- [x] **Stage 4 (`E5`, `E6`, `E7`) Baselines & Stress Tests:**
  - `E6`: Symbolic baselines (`95.81%–97.10%` at `k=1..4`) and severity sweep (`k=1` to `k=9..12`).
  - `E5`: CNN severity sweep (`k=1`: `82.67%`, `k=2..4`: `82.69%`, `k=5..8`: `78.66%` on `all`).
  - `E7`: Zero-shot transposition (`±1..5` semitones) collapses to `6.71%` full-pool ranking (`PairAcc = 56.83%`).

## Phase 2 — Low-Cost Review Follow-Ups (`results/analysis_response.md`) [Next]
- [ ] **Report Framing Updates (`results/replication_report.html`):** Lead with both small-pool match (`98.83%` at `pool=100`) and full-pool reversal (`edit_distance` `97.10%` vs `E1` `83.12%`), update Table 4 wording to *"partially reproduced"*, and clarify causal wording for `E7` and `E2`.
- [ ] **0.1-Beat Re-Quantized `E6` Baselines (~10s CPU):** Re-run `E6` with durations quantized to `0.1` beats (matching the CNN piano-roll grid) and report `E6` at `pool = 100`.
- [ ] **`M3` Quantized-Dedup Count Check (~30s CPU):** Measure how many of the `51,448` windows collapse when `D6` deduplicates on the `0.1`-beat grid.
- [ ] **`pool = 1,769`, Bootstrap CIs & `E5 k=9..12` (~5 min A100 / ~20 min T4, eval-only):** Evaluate `E1`/`E2` at exact paper test scale (`1,769`), add query-level bootstrap confidence intervals, and complete `E5` at `k = 9..12`.

## Phase 3 — Future / Dissertation Extensions
- [ ] **Transposition Invariance:** Train with `enable_transpose: true` (`±1..5` semitones), pitch-interval representations, or vertical shift-invariant pooling before `Linear-1`.
- [ ] **Ranking / Metric Learning Objective:** Compare `BCEWithLogitsLoss` against contrastive, triplet, or InfoNCE ranking losses to reduce 1-vs-N distractor collisions at large pool sizes.
- [ ] **Cross-Architecture & Cross-Dataset (`E8`):** Benchmark Table 3 backbones (ResNet-50, ResNeXt-50, EfficientNet) and Table 5 datasets (POP909, MuseData, MTC).
