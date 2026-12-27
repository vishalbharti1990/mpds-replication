# Phase 2 Summary: which methods survive harder edits?

**Status (Dec 26, 2026):** step 0 is finished. Steps 1 to 6 have not started.

All scores are **expected top-1, averaged over ties**, on light synthetic edits. Intervals are 95%, from 2,000 bootstrap resamples by song, seed 42. The plan is in [Phase 2 roadmap](<roadmap/Phase 2 roadmap.md>) and every decision is in the [decision log](decision_log.md).

## Step 0: clean the data

### Main result

Edit distance still beats the CNN on duplicate-free test data.

| Test set | Songs / windows | Edit distance | CNN | Gap, points |
| --- | --- | --- | --- | --- |
| Original (Phase 1) | 327 / 5,112 | 96.96% | 83.26% | 13.70 (11.95 to 15.44) |
| **Clean version 2 (main)** | 262 / 3,929 | **98.12%** (97.71 to 98.54) | **85.88%** (83.97 to 87.60) | **12.24** (10.53 to 14.15) |
| Clean version 1 (sensitivity check) | 255 / 3,800 | 98.16% (97.73 to 98.57) | 86.00% (84.06 to 87.69) | 12.16 (10.42 to 14.20) |

- **Duplicates do not explain the gap.** 200 random sets of whole songs from the original test set, the same size as version 2, give a gap of 13.36 on average (range 11.94 to 14.61). The clean gap of 12.24 is inside that range.
- **Edit distance** on the clean set (98.12%) is also inside the random range (mean 97.29%, range 96.45 to 98.26).
- **The CNN** on the clean set (85.88%) is slightly above the highest random set (mean 83.94%, range 82.18 to 85.70).
- The CNN was not retrained. These results do not show what duplicates did to its training beyond the label count below.

**Phase 2 scores are compared with the version 2 baseline**, not with 96.96% and 83.26%.

### By edit type (version 2)

| Edit | Edit distance | CNN | Gap, points (95% interval) |
| --- | --- | --- | --- |
| remove | 99.79% | 80.75% | 19.04 (16.03 to 22.22) |
| reverse | 100.00% | 86.00% | 14.00 (11.03 to 17.16) |
| switch | 99.90% | 91.29% | 8.61 (6.62 to 10.85) |
| transfer | 92.60% | 85.35% | 7.24 (4.52 to 9.97) |

Tie rate: edit distance 0.81%, CNN 1.86%.

### The duplicate rule

- **Match:** at least 90% similar on notes and lengths (version B) or on pitch steps, with 8 or more notes in both windows. A pitch-step match also needs at least 3 different pitches in both windows.
- **Duplicate songs:** at least 50% of the smaller song's eligible windows match, and at least 2 windows. Linked songs form a group, and one song per group is kept (training, then validation, then test).
- **Leftovers:** single windows that still match across splits, or between test songs, are dropped. Identical test windows keep one copy.
- **No song changes split.** The original data is untouched.

The Phase 1 rule, run again as a check, flags 999 test windows.

### What was removed

| Split | Songs: original | v1 | v2 | Windows: original | v1 | v2 |
| --- | --- | --- | --- | --- | --- | --- |
| Train | 2,610 | 2,318 | 2,398 | 41,132 | 35,957 | 37,687 |
| Validation | 326 | 261 | 274 | 5,204 | 4,027 | 4,317 |
| Test | 327 | 255 | 262 | 5,112 | 3,800 | 3,929 |

In version 2 there are 446 song links. The 2-window minimum prevented 11 more. The largest group has 9 songs.

### Why there are two versions

The 3-pitch rule was added **after seeing version 1 scores**. Version 1 had a group of 109 songs chained by windows that repeat one pitch, which look identical as pitch steps. 0 of 15 sampled links in that group were the same music. The change was made because of these false links, and it is the last change to the rule. The two versions give nearly the same scores.

### Wrong labels in training

In version 2, 7 of 1,686,412 "not a copy" training pairs (0.000415%) were really the same music, counted up to the epoch of `best.pt` (40). None of the 5,204 validation pairs were. Under the same rule, 386 of 2,610 training songs duplicate another training song, but random pairing rarely drew two of them together. Version 1 counted 19 pairs (0.0011%).

### Repeated-note windows (measured, not filtered)

| Queries in the clean test set | Windows / songs | Edit distance | CNN | Gap, points (95% interval) |
| --- | --- | --- | --- | --- |
| 1 or 2 different pitches | 124 / 54 | 95.16% | 66.94% | 28.23 (20.66 to 37.29) |
| 3 or more | 3,805 / 254 | 98.22% | 86.50% | 11.72 (9.97 to 13.71) |

Both groups are ranked against the full clean pool. The CNN does much worse on windows with 1 or 2 pitches. The group is small, and this split was not predicted in advance.

| Windows with | Train (songs) | Validation (songs) | Test (songs) |
| --- | --- | --- | --- |
| 1 or 2 different pitches | 1,422 (560) | 167 (90) | 124 (54) |
| Median pitch below 40 | 224 (22) | 4 (2) | 24 (1) |

### Predictions against results

Written before step 0 ran, so they are compared with version 1.

| Question | Prediction | Version 1 result |
| --- | --- | --- |
| Clean test songs | around 250 | 255 |
| Clean test windows | 4,500 | 3,800 |
| Clean training windows | 35,000 | 35,957 |
| Clean validation windows | 4,600 | 4,027 |
| Edit distance, clean test | about 87 to 92% | 98.16% |
| CNN, clean test | about 88 to 91% | 86.00% |

Both scores rose by 1 to 3 points. Edit distance had been predicted to fall by 5 to 10.

### Checks

- All 8 clean-data checks pass for version 2, including no matches between splits or between different test songs.
- The full original test set still gives 96.96% and 83.26%.
- Original files and version 1 files are unchanged.
- At least 200 test songs and 3,000 windows remain.
- By eye, 10 random version 1 duplicate pairs: 10 same (6 exact, 2 shifted in pitch, 2 with small changes), 0 unsure, 0 different.

### Limits

- Some windows repeat one or two notes and may not be real melodies.
- 10 of the 12 known mislabeled copies are still in the version 2 test set (version 1: 6).
- 14 exact matches remain in windows with fewer than 8 notes.
- The by-eye check used version 1 pairs. Version 2 has no separate count of 10 pairs.
- The duplicate rule only finds what it can match. Other reworkings of the same music may remain.
- One CNN training run (seed 42, bf16), trained on data with duplicates.

## Steps 1 to 6

| Step | Question | Status |
| --- | --- | --- |
| 1. Study the CNN's mistakes | Does it pick lookalikes? | Not started |
| 2. Build harder copies | Do the edits do what their labels say? | Not started |
| 3. Score every method | Who survives which edit? | Not started |
| 4. Vary the pool size | How much does the test change the score? | Not started |
| 5. Retrain | Duplicates, training pairs or picture? | Not started |
| 6. Close out | What can Paper 1 claim? | Not started |

## Files

| Path | What it is |
| --- | --- |
| `results/phase2/step0_v2/` (Drive) | Version 2 data, results and `step0_v2_report.md` |
| `results/phase2/step0_v2/clean_v2/` (Drive) | Main clean dataset |
| `results/phase2/step0/` (Drive) | Version 1 data and results |
| `notebooks/phase2.ipynb` | All step 0 cells and outputs |
| `src/dedup.py`, `src/dedup_v2.py` | Duplicate removal and version comparison |
| [Step 0 plan](roadmap/phase2_step0_plan.md) | Rules and definitions |
