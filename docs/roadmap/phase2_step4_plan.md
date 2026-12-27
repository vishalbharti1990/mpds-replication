# Phase 2 step 4 plan: vary the pool size

Approved Dec 27, 2026. Status: **complete**, run Dec 27, 2026. Everything here was fixed before any smaller pool was scored. The full-pool results were already known from steps 0 and 3.

## Question

How much does the size of the candidate pool change the scores, and does it change which method wins?

## Data

- Candidates: the 3,929 originals of the clean version 2 test set.
- **Part A:** the light edits, all 3,929 queries. Edit distance (version A) and the CNN (saved Phase 1 fp32 scores).
- **Part B:** the 16 step 3 conditions, every built copy. All 9 methods. The 921-query and identical-picture sets are not repeated.
- CPU only. No GPU, no new CNN scoring. The CPU methods are recomputed with the unchanged step 3 code, because step 3 saved only their per-query results.

## Pools

- Sizes 10, 100, 1,000 and all. Each pool includes the true original.
- Each query gets its own random order of the other originals in each of 20 draws. A pool of size k is the true original plus the first k-1, so smaller pools are inside larger ones.
- The order depends only on 42, the draw number and the query. Every method, condition and part uses the same pools.
- Ties are averaged exactly, so tie-breaking uses no random numbers.
- Other windows of the query's song stay in the pool as candidates.

## Scores

- Right song (main) and exact window, expected top-1.
- Each query's score is its average over the 20 draws. 95% intervals resample songs (2,000 resamples, seed 42).
- Spread between draws: standard deviation, lowest and highest of the 20 averages.
- Gap: method minus CNN, using the same resampled songs.

## When the winner changes

- **Best group:** the best method at a pool size, plus any whose gap to it has a 95% interval that includes zero.
- **Clear change:** A is in the best group at one pool size and B at another, A beats B at the first and B beats A at the second, both intervals excluding zero.
- **Weak change:** no method has the highest score at every pool size, but there is no clear change. Listed separately.
- **Against the CNN:** the same, for each method on its own. Clear: each side is ahead at some pool size with an interval excluding zero. Weak: the sign of the gap changes without that.
- With this many comparisons, a few clear changes could be chance.

## Checks

1. Part A at the full pool gives 98.12 / 85.88 (exact window) and 99.58 / 96.69 (right song).
2. Part B at the full pool matches step 3: every query for the CPU methods, and every accuracy for the CNN.
3. Pools contain the true original, have no repeats, are nested and are the same for every method.
4. The exact window average over all possible pools has an exact formula. If the 20-draw average differs from it by more than 0.5 points anywhere, the report says so. The number of draws is not changed without a new decision. Right song has no such check.

## Report

- **First, the main result:** right song for the CNN and edit distance at 10, 100, 1,000 and all, on the light edits.
- Then the formula check, the winner changes, and full tables for both parts.
- One chart: accuracy against pool size for the control, the 5-semitone key change and the 2-bar partial copy.
- Predictions: not recorded.

## Limits

- Right song means less in small pools, which rarely hold another window from the same song.
- Small pools are easy, so many methods may sit near 100%.
- These are not the Phase 1 pool numbers, which used the original test set, one draw and random tie-breaking.

## Code and cells

`src/pool_size.py`, `tests/test_phase2_step4.py`, `notebooks/phase2.ipynb`. Results go in `results/phase2/step4/`, saved after Part A and after each condition.

| Cell | What it does |
| --- | --- |
| 44 | Setup, tests, checksums of earlier files |
| 45 | Part A, with check 1 |
| 46 | Part B, one condition at a time, with check 2 |
| 47 | Tables, winner changes and the chart |
| 48 | Earlier files unchanged, report |
