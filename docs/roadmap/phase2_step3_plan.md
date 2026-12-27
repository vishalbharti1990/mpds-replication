# Phase 2, step 3: score every method on all 16 conditions

Approved Dec 26, 2026. Status: **complete**, run Dec 27, 2026. Everything below was fixed before any step 3 scoring. Results are in the [Phase 2 summary](../phase2_summary.md).

## What is scored

- **Queries:** the 1,000 step 2 queries. A skipped copy is left out of that condition.
- **Candidates:** all 3,929 originals of the version 2 clean test set.
- **Scores:** **right song** is the main score for all 16 conditions. **Exact window** is the second score, reported everywhere. This was decided before scoring; step 2 had planned right song as the main score for the partial copies only.
- Both are expected top-1, averaged over ties.

## Methods

| # | Method | What it compares |
| --- | --- | --- |
| 1 | Edit distance, raw notes | (pitch, length to 0.01 beat), rests included (version A) |
| 2 | Edit distance, pitch steps | Differences between consecutive pitches, rests removed |
| 3 | Edit distance, pitches only | Pitches of the notes, no rests and no lengths. **Added after step 2** |
| 4 | Combined | The higher of the similarities from 1 and 2, no weighting. **Added after step 2** |
| 5 | 3-grams, raw notes | Ukkonen similarity, as in Phase 1 |
| 6 | 3-grams, pitch steps | Ukkonen similarity on pitch steps |
| 7 | Best section, notes | Local alignment of (pitch, length) notes, rests removed |
| 8 | Best section, pitch steps | Local alignment of pitch steps |
| 9 | CNN | Current checkpoint, fp32, TF32 off, unchanged |

- **Why 3:** it tests whether rests and lengths are what rescue raw notes after a key change.
- **4** was chosen knowing from step 2 that it would probably do well.
- **Edit distance:** similarity = 1 - edits / longer length.
- **Best section:** match +2, mismatch -1, gap -1, not tuned. Windows are ranked by the alignment score itself, with no length correction.
- **Too few notes:** a window with fewer than 2 notes has no pitch steps. Its similarity is 0 to everything.
- **CNN:** same rendering, scoring code, batch sizes and checkpoint as Phase 1.

## Order and checks

1. CPU methods 1-8, saved after every condition.
2. A short GPU timing test that prints the expected total. Over 90 minutes: stop and send it.
3. CNN on the control only, compared with the saved Phase 1 scores for the same queries and candidates:
   - every score within 0.001 of the saved logit, and
   - exact-window and right-song accuracy within 0.1 points.
   - Queries whose result changed are listed.
   - If either rule fails, stop before the other conditions. If only the 0.001 rule fails, show the size of the differences. The limit is not loosened without a new decision.
4. CNN on the other 15 conditions, one at a time.

Each condition is written to its own file only when it is complete, so a restart continues from there.

## Report

- Main tables: every method by all 16 conditions, right song first and exact window second, with 95% intervals by song (2,000 resamples, seed 42).
- In each table, for each condition: mark the best method, and every other method whose gap to the best has a 95% interval that includes zero.
- Each method's gap to the CNN (method minus CNN), with intervals from the same resampled songs.
- Three query sets:
  - every built copy;
  - the 921 queries that have all 16 copies;
  - without copies whose picture is identical to the original (51 control, 23 rhythm 10%, 2 rhythm 25%), dropped for every method.
- Rhythm changes: results split by shorter and longer notes. A query is "shorter only", "longer only" or "both", by the chosen notes (not by the notes that absorb the difference).
- One chart per edit family (key, pitch, rhythm, time shift, partial): accuracy against strength, one line per method, both scores side by side. Condition 16 is a separate marker on the partial chart. Control and combined are a sixth chart.
- Methods 3 and 4 are marked "added after step 2" in every table.
- Predictions: not recorded.

Results go in `results/phase2/step3/`.

## Code and cells

`src/score_methods.py`, `tests/test_phase2_step3.py`, and cells 36-43 of `notebooks/phase2.ipynb`.

| Cell | Machine | What it does |
| --- | --- | --- |
| 36 | CPU | Setup, tests, checksums |
| 37 | CPU | Methods 1-8 |
| 38 | CPU | CPU results and the rhythm split |
| 39 | A100 | Setup and timing test |
| 40 | A100 | CNN on the control, checked against Phase 1 |
| 41 | A100 | CNN on the other 15 conditions |
| 42 | CPU | Final tables, intervals, gaps, charts |
| 43 | CPU | Earlier files unchanged, report |
