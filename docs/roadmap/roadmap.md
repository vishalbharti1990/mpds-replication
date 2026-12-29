# MPD-S Master Roadmap

This index links the completed baseline replication with the detailed roadmap for each phase.

**Status (Dec 28, 2026):** Phases 0 and 1 are complete. Phase 2 is under way: steps 0 to 5b are finished and reviewed, and step 6 (close out) is next.

## Completed Baseline Replication (`M0–M10`, `E0–E7`)
- [x] Full module suite (`src/`) and unit tests (`tests/`), verified end-to-end with `E0`.
- [x] LMD-full screening, extraction, windowing, and song-level splits (`51,448` kept windows; `5,112` test queries).
- [x] `E1` (song-split, `83.12%` full pool / `98.83%` pool=100 / `99.68%` pair acc), `E2` (item-split, `92.21%` full pool, `+9.09 pp` leakage), `E3`–`E7`, and `M9` `float32`-logit bugfix (`+13.30 pp`). These are the original scores; Phase 1 rescored `E1` in `fp32`.
- [x] Results report & critical review in [`results/replication_report.html`](../../results/replication_report.html), [`results/report_analysis.md`](../../results/report_analysis.md), and [`results/analysis_response.md`](../../results/analysis_response.md).

## Completed Phases
1. **[Phase 0: Data Exploration](./Phase%200%20Data%20Exploration%20Roadmap%20From%20MIDI%20Files%20to%20Features.md)** *(Complete)*
   - Checked the data, the features and the edit generators by eye and with statistics (`results/phase0/`).
2. **[Phase 1: Validation](./Phase%201%20Validation%20Roadmap%20Verifying%20the%20MPD-S%20Replication%20Results.md)** *(Complete, no retraining)*
   - Result: edit distance `96.96%`, CNN `83.26%`, gap `13.70 pp` (95% CI `11.95` to `15.44`), expected top-1 on the full pool.
   - The lead holds across token versions A–E and without the `999` test windows that match training music (`12.88 pp`).
   - Open limits: one CNN training seed and `bf16` training. Both move to Phase 2.
   - Final numbers: `results/phase1/phase1_summary.md` on Drive, with a copy in [`docs/phase1_summary.md`](../phase1_summary.md).

## Active Phase
3. **[Phase 2: Which Methods Survive Harder Edits?](./Phase%202%20roadmap.md)** *(Under way; [summary so far](../phase2_summary.md))*
   - Step 0: remove detected duplicate songs and set a new baseline *(done)*
   - Step 1: study the CNN's mistakes *(done)*
   - Step 2: build harder copies (key, pitch, rhythm, time shift, partial, combined) *(done)*
   - Step 3: score every method *(done)*
   - Step 4: vary the pool size *(done)*
   - Step 5: retrain three CNNs *(done)*
   - Step 5b: edits the retrained CNN never saw *(done)*
   - Step 6: close out

## Later
- Chapter 2: a new detection method, such as transposition-invariant or contrastive models.
- Chapter 3: real plagiarism cases.
- Optional: Table 3 / Table 5 (`E8`) cross-architecture and cross-dataset benchmarks.