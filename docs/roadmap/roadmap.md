# MPD-S Master Roadmap

This index links the completed baseline replication with the detailed Phase 0 and Phase 1 roadmaps.

## Completed Baseline Replication (`M0–M10`, `E0–E7`)
- [x] Full module suite (`src/`) and unit tests (`tests/`), verified end-to-end with `E0`.
- [x] LMD-full screening, extraction, windowing, and song-level splits (`51,448` kept windows; `5,112` test queries).
- [x] `E1` (song-split, `83.12%` full pool / `98.83%` pool=100 / `99.68%` pair acc), `E2` (item-split, `92.21%` full pool, `+9.09 pp` leakage), `E3`–`E7`, and `M9` `float32`-logit bugfix (`+13.30 pp`).
- [x] Results report & critical review in [`results/replication_report.html`](../../results/replication_report.html), [`results/report_analysis.md`](../../results/report_analysis.md), and [`results/analysis_response.md`](../../results/analysis_response.md).

## Active Roadmaps
1. **[Phase 0: Data Exploration Roadmap](./Phase%200%20Data%20Exploration%20Roadmap%20From%20MIDI%20Files%20to%20Features.md)** *(Next — CPU-only, ~5–7 hrs)*
   - Stratified 12-song / 36-window inspection (`results/phase0/sample_ids.json`): raw MIDI & FluidSynth audio check, `music21` round-trip check, meter scaling & window overlap maps, aligned multi-representation feature views, generator diff strips (`4 generators × 4 severities`), and dataset-level statistics (`notebooks/phase0_explore.ipynb`, `results/phase0/`).
2. **[Phase 1: Validation Roadmap](./Phase%201%20Validation%20Roadmap%20Verifying%20the%20MPD-S%20Replication%20Results.md)** *(After Phase 0 — mostly CPU, ~11–14 hrs, no CNN retraining)*
   - Commit-frozen baseline reproduction (`V0`), evaluation harness & tie-breaking checks (`V3`), split & LMD near-duplicate audit (`V4`), generator checks (`V5`), shared `0.1`-beat & pitch-only baseline parity (`V6` / C1), frozen CNN score-matrix checks (`V7`), bootstrap CIs & McNemar test (`V8`), and pre-registered interpretation rules (`results/phase1/`).

## Phase 2 — Post-Validation Extensions *(Gated on Phase 1 Exit Criteria)*
- Decide whether to retrain `E1` on deduplicated / `0.1`-beat-deduped splits based on `V4.4`.
- Transposition-invariant modeling (transposition augmentation, interval features, or vertical shift-invariant pooling).
- Ranking/contrastive objectives and Table 3 / Table 5 (`E8`) cross-architecture & cross-dataset benchmarks.
