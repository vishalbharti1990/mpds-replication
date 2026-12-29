# Phase 2 Summary: which methods survive harder edits?

**Status (Dec 28, 2026):** steps 0 to 5b are finished and have been reviewed ([data](reviews/review_A.md), [scoring](reviews/review_B.md), [training](reviews/review_C.md)). No reported score was found to be wrong; the wording and limits below were corrected. Step 6 is finished too, so Phase 2 is closed.

All scores are **expected top-1, averaged over ties**, on synthetic edits. Steps 0 and 1 use light edits, steps 3, 5 and 5b mostly harder ones, and step 4 both. Two scores are reported: **exact window** (the true original comes first) and **right song** (any window from the correct song counts). Right song was added after seeing step 1 results. From step 3 it is the main score, and the main tables show it. In steps 0 and 1, a table with one score shows exact window unless it says otherwise. Intervals are 95%, from 2,000 bootstrap resamples by song, seed 42. The plan is in [Phase 2 roadmap](<roadmap/Phase 2 roadmap.md>) and every decision is in the [decision log](decision_log.md).

## Step 0: clean the data

### Main result

Edit distance still beats the CNN on test data with detected duplicates removed.

**Exact window**

| Test set | Songs / windows | Edit distance | CNN | Gap, points |
| --- | --- | --- | --- | --- |
| Original (Phase 1) | 327 / 5,112 | 96.96% | 83.26% | 13.70 (11.95 to 15.44) |
| **Clean version 2 (main)** | 262 / 3,929 | **98.12%** (97.71 to 98.54) | **85.88%** (83.97 to 87.60) | **12.24** (10.53 to 14.15) |
| Clean version 1 (sensitivity check) | 255 / 3,800 | 98.16% (97.73 to 98.57) | 86.00% (84.06 to 87.69) | 12.16 (10.42 to 14.20) |

**Right song**

| Test set | Songs / windows | Edit distance | CNN | Gap, points |
| --- | --- | --- | --- | --- |
| Original (Phase 1) | 327 / 5,112 | 98.36% (97.42 to 99.15) | 94.41% (93.03 to 95.70) | 3.96 (3.06 to 4.98) |
| **Clean version 2 (main)** | 262 / 3,929 | **99.58%** (99.37 to 99.76) | **96.69%** (96.06 to 97.30) | **2.88** (2.30 to 3.50) |
| Clean version 1 (sensitivity check) | 255 / 3,800 | 99.57% (99.37 to 99.76) | 96.84% (96.22 to 97.43) | 2.73 (2.14 to 3.34) |

- **The detected duplicates do not explain the gap.** 200 random sets of whole songs from the original test set, the same size as version 2, give a gap of 13.36 on average (range 11.94 to 14.61). The clean gap of 12.24 is inside that range.
- **Edit distance** on the clean set (98.12%) is also inside the random range (mean 97.29%, range 96.45 to 98.26).
- **The CNN** on the clean set (85.88%) is slightly above the highest random set (mean 83.94%, range 82.18 to 85.70).
- **Some shared tunes remain.** A later check found 122 clean test windows, from 17 songs, that share a tune with a clean training song. This is a low count: the check found only 21 of 34 known duplicates, and 414 windows were too short to test. Without them the gap barely changes:

| Test set | Songs / windows | Gap, exact window | Gap, right song |
| --- | --- | --- | --- |
| Clean version 2 | 262 / 3,929 | 12.24 (10.53 to 14.15) | 2.88 (2.30 to 3.50) |
| Without the 122 windows | 261 / 3,807 | 11.97 (10.27 to 13.89) | 2.95 (2.36 to 3.59) |
| Without all 17 songs | 245 / 3,600 | 12.01 (10.15 to 14.01) | 3.04 (2.43 to 3.74) |

- The CNN was not retrained in step 0. These results do not show what duplicates did to its training beyond the label count below.

**Phase 2 scores are compared with the version 2 baseline**, not with 96.96% and 83.26%.

### By edit type (version 2)

| Edit | Edit distance | CNN | Gap, points (95% interval) |
| --- | --- | --- | --- |
| remove | 99.79% | 80.75% | 19.04 (16.03 to 22.22) |
| reverse | 100.00% | 86.00% | 14.00 (11.03 to 17.16) |
| switch | 99.90% | 91.29% | 8.61 (6.62 to 10.85) |
| transfer | 92.60% | 85.35% | 7.24 (4.52 to 9.97) |

Tie rate: edit distance 0.81%, CNN 1.86%.

**Right song, by edit type (version 2)**

| Edit | Edit distance | CNN | Gap, points (95% interval) |
| --- | --- | --- | --- |
| remove | 100.00% | 93.50% | 6.50 (4.85 to 8.31) |
| reverse | 100.00% | 99.31% | 0.69 (0.28 to 1.22) |
| switch | 100.00% | 99.09% | 0.91 (0.40 to 1.53) |
| transfer | 98.26% | 94.67% | 3.59 (2.30 to 5.18) |

On the right-song score the gap is much smaller on every test set, and it is largest for `remove` and `transfer`. Edit distance is still ahead. On the original test set, the same music under another song ID counts as wrong.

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
- The duplicate rule only finds what it can match. The same tune shifted by a bar or two can fall below the 90% cutoff, and other reworkings may remain. The 122 windows above are a low count.
- Shared tunes inside the test set were not searched for. The later check compared test with training only.
- 2 of the 446 song links depend on windows that are nearly all one note, so they may be accidental.
- One CNN training run (seed 42, bf16), trained on data with duplicates.

## Step 1: the CNN's mistakes

Version 2 clean test set (3,929 queries), saved CNN scores, no retraining. A mistake is a query where a wrong window beats or ties the true original.

**Most CNN mistakes are lookalikes from the same song.**

| | CNN | Edit distance |
| --- | --- | --- |
| Mistakes (clear losses + ties) | 588 (520 + 68) | 86 (61 + 25) |
| Wrong pick from the same song (random: 0.49%) | 77.89% | 79.07% |
| Of those, sharing 4 bars | 9.24% | 21.32% |
| Similarity of pick to true original (random wrong window) | 0.555 (0.025) | 0.610 (0.027) |
| Median lookalike rank of the pick | 2 | 1 |
| Pick in the top 1% / 10% most similar windows | 76.36% / 92.69% | 84.26% / 92.82% |
| True original ranked 2nd | 303 | 36 |
| Ranked 3rd to 5th / 6th to 10th / lower | 124 / 41 / 52 | 9 / 2 / 14 |
| Tied for 1st | 68 | 25 |

- Both methods miss 37 queries, only the CNN 551, only edit distance 49.
- Similarity is edit distance (version A) between originals, so for edit distance's own picks it is close to circular.
- Lookalike rank for CNN picks from a different song: median 225, 73.85% in the top 10%.

### Mistake rates by group

| Group | CNN | Edit distance |
| --- | --- | --- |
| remove / reverse / switch / transfer | 20.12 / 14.89 / 9.71 / 15.26% | 0.31 / 0.00 / 0.20 / 8.46% |
| 1-7 / 8-15 / 16-30 / 31-45 / 46+ notes | 40.32 / 18.59 / 11.29 / 13.79 / 19.30% | 10.22 / 4.76 / 1.45 / 1.59 / 0.54% |
| 1-2 / 3+ different pitches | 33.87 / 14.35% | 4.84 / 2.10% |

2 of the 10 mislabeled copies in the test set are among the CNN's mistakes, none among edit distance's.

### Picture overlap

Shared note cells divided by all note cells in either piano roll.

| Queries | Copy vs true original | Copy vs CNN's top wrong pick | Pick overlaps more | Equal |
| --- | --- | --- | --- | --- |
| CNN wrong (588) | 0.608 | 0.494 | 12.41% | 16.33% |
| CNN right (3,341) | 0.690 | 0.255 | 2.48% | 0.48% |

In most CNN mistakes the true original overlaps the copy more than the wrong pick does, so the CNN is not simply choosing the most overlapping picture.

### What it shows and does not show

- The CNN has trouble telling close lookalikes apart. Its training non-copies always came from other songs, which may be why. Step 5 tried lookalike non-copies from other songs only, with no real effect on its main comparisons. Same-song lookalikes were not tested.
- Edit distance's mistakes are from the same song just as often. It makes far fewer.
- In 10 random CNN mistakes, 8 picks are from the same song and most look almost the same as the true original. Only 1 shares 4 bars.
- "Shares 4 bars" needs start bars exactly 4 apart, so songs with skipped bars may be undercounted.

## Step 2: the harder copies

16 kinds of copies of 1,000 clean test windows (258 songs). Nothing has been scored by the CNN. The definitions are in the [decision log](decision_log.md). The time shifts were added after step 1 and the moved partial copy while planning step 2, both before any scoring.

- 15,889 copies built, 111 skipped with a reason. 921 queries have all 16.
- Every copy passes a separate check that it differs from its original only as its label says. Two examples per condition were checked by eye.
- The rule that every bar fills 4 beats removed 7 test windows and no songs.

### How hard each condition is for edit distance

"Wrong song closer" means some window of another song is closer to the copy than its original is.

| Condition | Built / skipped | Raw notes: median edits to original / closest wrong song | Raw notes: % wrong song closer | Pitch steps: median edits | Pitch steps: % wrong song closer |
| --- | --- | --- | --- | --- | --- |
| 1 control | 1000 / 0 | 4 / 39 | 0.2 | 4 / 14 | 4.4 |
| 2 key 2 semitones | 1000 / 0 | 28 / 39.5 | 14.8 | 0 / 13 | 0.0 |
| 3 key 5 semitones | 1000 / 0 | 28 / 40 | 18.2 | 0 / 13 | 0.0 |
| 4 pitch 10% | 1000 / 0 | 3 / 40 | 0.0 | 5 / 15 | 0.0 |
| 5 pitch 25% | 1000 / 0 | 7 / 40 | 0.0 | 12 / 16 | 4.9 |
| 6 pitch 50% | 1000 / 0 | 14 / 40 | 0.0 | 19 / 17 | 88.5 |
| 7 rhythm 10% | 999 / 1 | 6 / 41 | 0.0 | 0 / 13 | 0.0 |
| 8 rhythm 25% | 997 / 3 | 14 / 41 | 0.0 | 0 / 13 | 0.0 |
| 9 rhythm 50% | 996 / 4 | 26 / 43 | 0.3 | 0 / 13 | 0.0 |
| 10 shift 0.5 beat | 1000 / 0 | 2 / 40 | 0.0 | 0 / 13 | 0.2 |
| 11 shift 2 beats | 1000 / 0 | 5 / 38 | 0.1 | 2 / 13 | 1.4 |
| 12 partial 2 bars | 998 / 2 | 47 / 42 | 40.1 | 21 / 15 | 94.2 |
| 13 partial 4 bars | 987 / 13 | 32 / 45 | 4.8 | 15 / 15 | 38.0 |
| 14 partial 6 bars | 925 / 75 | 16 / 44 | 0.1 | 8 / 15 | 3.5 |
| 15 combined | 1000 / 0 | 28 / 40 | 17.5 | 12 / 16 | 4.9 |
| 16 partial 4 bars, moved | 987 / 13 | 36 / 43 | 15.4 | 18 / 15 | 60.0 |

- No condition is impossible: with raw notes, the original is closer than or as close as any wrong song in at least 59.9% of queries everywhere.
- The two measures fail on different edits. Pitch steps handle key changes, raw notes handle pitch changes.
- The 2-bar partial copy is the hardest.
- Moving the same 4 bars raises the raw-note figure from 4.8% to 15.4%, so position alone matters.
- These figures come close to edit distance's step 3 score. The conditions were not changed after seeing them.

### Limits

- **Rhythm changes mostly shorten notes.** In the examples, most changed notes got shorter, probably because there is rarely room after a note to lengthen it. Step 3 counted it: about 76% of changed notes got shorter. Conditions 7-9 mainly test shorter notes.
- **Some copies give the CNN the same picture as the original:** 51 control, 23 at rhythm 10% and 2 at rhythm 25%. No other condition has any.
- Time shifts do not re-split rests and notes at the new bar lines, a best case for edit distance on raw notes.
- Partial copies in conditions 12-14 keep their position, a best case for the CNN.
- Control copies are the existing ones, so `remove` copies are shorter than 8 bars.

## Step 3: score every method

The 1,000 step 2 queries against all 3,929 version 2 clean test originals, 9 methods, 16 conditions. Right song is the main score, decided before scoring. The CNN is the Phase 1 checkpoint, unchanged; nothing was trained. The rules are in the [step 3 plan](roadmap/phase2_step3_plan.md).

**No single method survives every edit.** The CNN tested here (the current CNN, before step 5) fails on key changes, short or moved partial copies and the combined edit, and drops on the 2-beat shift.

| Edit | Survive it (right song) | Do not |
| --- | --- | --- |
| Key change | Pitch-step methods and combined (98.91 to 99.70) | CNN (30.90 at 2 semitones, 7.10 at 5), pitches only, 3-grams and best section on notes |
| Changed notes | Raw-note methods (97.19 or more) | Pitch-step methods at 50% (7.65 to 8.91) |
| Partial copy | Best section on notes (97.47 or more), 3-grams on raw notes (94.19 or more) | CNN at 2 bars (5.01) and moved (16.62); most edit distance versions at 2 bars |

No method handles both a key change and a 2-bar copy: best section on pitch steps gets 24.19% on the 2-bar copy.

### Right song (main)

Expected top-1 in percent. **Bold:** the best method for that condition, and any method whose gap to it has a 95% interval that includes zero. \* Added after step 2. Intervals and the gap of every method to the CNN are in `step3_report.md`.

| Condition | Queries | ED raw | ED steps | ED pitches* | Combined* | 3-gram raw | 3-gram steps | Section notes | Section steps | CNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 control | 1000 | **99.90** | 94.78 | 99.48 | 98.35 | **100.00** | 93.35 | **99.97** | 90.73 | 97.40 |
| 2 key_2 | 1000 | 85.94 | **99.70** | 4.09 | **99.70** | 45.31 | **99.70** | 33.88 | 98.91 | 30.90 |
| 3 key_5 | 1000 | 83.04 | **99.70** | 2.24 | **99.70** | 39.32 | **99.70** | 29.37 | 98.91 | 7.10 |
| 4 pitch_10 | 1000 | **100.00** | 99.27 | **100.00** | **100.00** | **100.00** | 97.37 | **100.00** | 95.65 | **99.80** |
| 5 pitch_25 | 1000 | **100.00** | 92.71 | **100.00** | **100.00** | **99.90** | 69.06 | **99.95** | 74.63 | **99.80** |
| 6 pitch_50 | 1000 | **100.00** | 8.91 | 97.19 | **99.85** | 98.90 | 7.65 | 99.14 | 8.30 | 88.60 |
| 7 rhythm_10 | 999 | **100.00** | 99.70 | **100.00** | 99.70 | **100.00** | 99.70 | **99.95** | 98.91 | **99.80** |
| 8 rhythm_25 | 997 | **100.00** | 99.70 | **100.00** | 99.70 | **99.77** | 99.70 | 99.73 | 98.91 | **99.90** |
| 9 rhythm_50 | 996 | 99.72 | 99.70 | **100.00** | 99.70 | 93.88 | 99.70 | 91.89 | 98.91 | **99.70** |
| 10 shift_0.5 | 1000 | **100.00** | 99.55 | **100.00** | 99.55 | **100.00** | 99.55 | **99.95** | 98.86 | 99.20 |
| 11 shift_2 | 1000 | **99.90** | 98.47 | 99.43 | 98.85 | **99.95** | 98.98 | **99.88** | 98.14 | 86.30 |
| 12 partial_2 | 998 | 63.40 | 10.31 | 18.58 | 11.02 | 94.19 | 26.47 | **97.47** | 24.19 | 5.01 |
| 13 partial_4 | 987 | 95.63 | 66.12 | 80.29 | 68.25 | **99.24** | 86.06 | **99.38** | 75.83 | 58.46 |
| 14 partial_6 | 925 | **99.80** | 96.30 | 99.11 | 97.39 | **99.51** | 98.81 | **99.55** | 96.86 | 92.54 |
| 15 combined | 1000 | 83.56 | 92.71 | 1.77 | **95.40** | 37.47 | 69.06 | 25.98 | 74.63 | 6.70 |
| 16 partial_4_moved | 987 | 93.95 | 55.86 | 73.31 | 58.74 | **99.14** | 85.66 | **99.38** | 76.67 | 16.62 |

### Exact window

| Condition | Queries | ED raw | ED steps | ED pitches* | Combined* | 3-gram raw | 3-gram steps | Section notes | Section steps | CNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 control | 1000 | **98.20** | 88.20 | 93.27 | 95.43 | **97.17** | 83.50 | 88.10 | 76.32 | 88.33 |
| 2 key_2 | 1000 | 77.54 | **96.08** | 0.70 | **96.08** | 11.19 | 95.69 | 5.14 | 86.63 | 26.70 |
| 3 key_5 | 1000 | 76.29 | **96.08** | 0.02 | **96.08** | 7.66 | 95.69 | 3.33 | 86.63 | 3.90 |
| 4 pitch_10 | 1000 | **99.90** | 94.61 | 96.24 | **99.90** | 97.98 | 84.64 | 90.12 | 81.15 | 90.68 |
| 5 pitch_25 | 1000 | **99.85** | 85.94 | 95.32 | **99.85** | 94.43 | 45.02 | 88.79 | 57.77 | 93.85 |
| 6 pitch_50 | 1000 | **99.75** | 6.89 | 89.02 | **99.60** | 84.16 | 2.65 | 78.61 | 4.12 | 83.20 |
| 7 rhythm_10 | 999 | **99.88** | 96.07 | 96.95 | 96.07 | 97.63 | 95.69 | 89.67 | 86.61 | 89.69 |
| 8 rhythm_25 | 997 | **99.47** | 96.07 | 96.94 | 96.07 | 91.28 | 95.68 | 86.40 | 86.65 | 90.17 |
| 9 rhythm_50 | 996 | **97.36** | **96.06** | **96.94** | **96.06** | 70.80 | 95.68 | 61.64 | 86.64 | 90.85 |
| 10 shift_0.5 | 1000 | **99.65** | 95.67 | 96.69 | 95.67 | **99.35** | 95.24 | 90.23 | 86.37 | 91.78 |
| 11 shift_2 | 1000 | **97.40** | 92.59 | 94.01 | 93.17 | **97.55** | 92.47 | 89.52 | 85.43 | 70.18 |
| 12 partial_2 | 998 | 40.00 | 4.08 | 8.73 | 4.83 | **45.96** | 9.12 | **43.29** | 11.04 | 3.01 |
| 13 partial_4 | 987 | **76.41** | 45.61 | 53.23 | 48.60 | 68.22 | 50.62 | 64.28 | 48.01 | 44.61 |
| 14 partial_6 | 925 | **92.83** | 83.05 | 85.36 | 85.63 | 86.52 | 78.35 | 82.76 | 77.02 | 73.17 |
| 15 combined | 1000 | 77.79 | 85.94 | 0.00 | **88.79** | 7.45 | 45.02 | 3.15 | 57.77 | 3.40 |
| 16 partial_4_moved | 987 | 51.07 | 26.03 | 34.42 | 27.98 | **67.87** | 50.08 | 64.13 | 42.41 | 1.62 |

### CNN against edit distance on raw notes (right song)

| Condition | CNN | Edit distance, raw notes | Gap, points |
| --- | --- | --- | --- |
| 1 control | 97.40 (96.32 to 98.38) | 99.90 (99.70 to 100.00) | +2.50 (+1.52 to +3.55) |
| 2 key_2 | 30.90 (27.25 to 34.58) | 85.94 (82.21 to 89.43) | +55.04 (+50.48 to +59.80) |
| 3 key_5 | 7.10 (5.14 to 9.16) | 83.04 (78.88 to 87.01) | +75.94 (+71.52 to +80.04) |
| 4 pitch_10 | 99.80 (99.39 to 100.00) | 100.00 (100.00 to 100.00) | +0.20 (+0.00 to +0.61) |
| 5 pitch_25 | 99.80 (99.50 to 100.00) | 100.00 (100.00 to 100.00) | +0.20 (+0.00 to +0.50) |
| 6 pitch_50 | 88.60 (85.95 to 91.10) | 100.00 (100.00 to 100.00) | +11.40 (+8.90 to +14.05) |
| 7 rhythm_10 | 99.80 (99.39 to 100.00) | 100.00 (100.00 to 100.00) | +0.20 (+0.00 to +0.61) |
| 8 rhythm_25 | 99.90 (99.69 to 100.00) | 100.00 (100.00 to 100.00) | +0.10 (+0.00 to +0.31) |
| 9 rhythm_50 | 99.70 (99.31 to 100.00) | 99.72 (99.38 to 99.97) | +0.02 (-0.47 to +0.46) |
| 10 shift_0.5 | 99.20 (98.57 to 99.71) | 100.00 (100.00 to 100.00) | +0.80 (+0.29 to +1.43) |
| 11 shift_2 | 86.30 (83.73 to 88.82) | 99.90 (99.69 to 100.00) | +13.60 (+11.01 to +16.18) |
| 12 partial_2 | 5.01 (3.68 to 6.43) | 63.40 (60.17 to 66.76) | +58.39 (+54.82 to +61.84) |
| 13 partial_4 | 58.46 (55.48 to 61.51) | 95.63 (94.21 to 96.95) | +37.17 (+33.99 to +40.44) |
| 14 partial_6 | 92.54 (90.74 to 94.18) | 99.80 (99.52 to 100.00) | +7.26 (+5.62 to +9.10) |
| 15 combined | 6.70 (4.79 to 8.76) | 83.56 (79.65 to 87.43) | +76.86 (+72.49 to +80.94) |
| 16 partial_4_moved | 16.62 (14.10 to 19.21) | 93.95 (92.29 to 95.48) | +77.33 (+74.25 to +80.25) |

### What else it shows

- **Position matters to the CNN.** Moving the same 4 bars takes it from 58.46% to 16.62%. Best section on notes stays at 99.38%.
- **Raw notes survive a key change probably because of the rests,** which still match when the pitches do not. At 5 semitones, edit distance gets 83.04% on raw notes and 2.24% on pitches only. Best section on notes, which keeps the lengths but drops the rests, gets 29.37%. This is a hint, not proof: rests and lengths were not tested separately, and best section is a different method.
- **Exact window is much lower on partial copies**, and the best method can differ: edit distance on raw notes leads at 4 and 6 bars.
- **The query sets agree.** Results on the 921 queries with all 16 copies, and without the copies whose picture is identical to the original, tell the same story.

### Checks

- CNN control against Phase 1: 3,929,000 scores, largest difference 0.000010 (limit 0.001). Right song 97.40% for both; exact window 88.33% against 88.28%. One query changed (47655).
- Identical pictures: 51 control, 23 at rhythm 10%, 2 at rhythm 25%, as counted in step 2.
- Earlier files unchanged: PASS.

### Limits

- **Partial copies reuse the copied bars note for note**, which favors methods that match exact sections.
- **The combined method was added after step 2**, knowing it would probably do well. So was edit distance on pitches only.
- **Lengthened notes are barely tested.** About 76% of changed notes got shorter (2,310 / 5,772 / 11,504 shorter against 732 / 1,752 / 3,548 longer). The "longer only" groups have 52, 11 and 5 queries.
- **Intervals of 100.00 to 100.00 are too narrow.** Resampling shows no uncertainty when no query fails, so comparisons close to 100% look more certain than they are.
- **Rescored with separate code:** control, key_5, partial_2, combined and partial_4_moved, with no differences. The other 11 conditions were not.
- The step 2 limits still apply. These are synthetic edits, not real plagiarism cases, and one CNN training run.

## Step 4: vary the pool size

Pools of 10, 100, 1,000 and all 3,929 originals, each holding the true original, with 20 random draws. Every method got the same pools. CPU only, with the saved CNN scores. The rules are in the [step 4 plan](roadmap/phase2_step4_plan.md).

**There is almost no difference between edit distance and the CNN at a pool of 10. The edit distance lead grows to 2.88 points with all originals.**

Right song on the light edits, 3,929 queries, with 95% intervals by song:

| Pool | Edit distance (version A) | CNN | Gap, points |
| --- | --- | --- | --- |
| 10 | 99.92 (99.88 to 99.96) | 99.86 (99.79 to 99.91) | 0.07 (0.00 to 0.13) |
| 100 | 99.67 (99.51 to 99.83) | 99.12 (98.89 to 99.33) | 0.55 (0.33 to 0.79) |
| 1,000 | 99.60 (99.41 to 99.78) | 97.58 (97.10 to 98.03) | 2.02 (1.59 to 2.50) |
| all | 99.58 (99.37 to 99.76) | 96.69 (96.06 to 97.30) | 2.88 (2.30 to 3.50) |

The table averages 20 random draws. Worked out exactly over all possible pools, the gap at 10 is 0.06 points (0.00 to 0.12).

### A small pool can hide a failure

CNN, right song:

| Condition | Pool 10 | 100 | 1,000 | All |
| --- | --- | --- | --- | --- |
| Control | 99.91 | 99.38 | 98.13 | 97.40 |
| Key change, 2 semitones | 94.36 | 77.12 | 45.23 | 30.90 |
| Key change, 5 semitones | 50.56 | 24.71 | 10.74 | 7.10 |
| Pitch change, 50% | 99.22 | 97.97 | 93.49 | 88.60 |
| Time shift, 2 beats | 99.70 | 98.19 | 92.62 | 86.30 |
| Partial copy, 2 bars | 50.37 | 23.76 | 8.66 | 5.01 |
| Partial copy, 4 bars | 93.69 | 84.60 | 67.10 | 58.46 |
| Combined | 47.11 | 22.23 | 9.80 | 6.70 |

Chance alone gives 10% in a pool of 10.

### Edit distance on raw notes, right song

| Condition | Pool 10 | 100 | 1,000 | All |
| --- | --- | --- | --- | --- |
| Control | 99.98 | 99.85 | 99.84 | 99.90 |
| Key change, 2 semitones | 98.15 | 93.33 | 88.16 | 85.94 |
| Key change, 5 semitones | 96.17 | 89.78 | 85.10 | 83.04 |
| Pitch change, 50% | 100.00 | 100.00 | 100.00 | 100.00 |
| Time shift, 2 beats | 100.00 | 100.00 | 99.97 | 99.90 |
| Partial copy, 2 bars | 90.32 | 76.24 | 65.75 | 63.40 |
| Partial copy, 4 bars | 99.26 | 97.85 | 96.22 | 95.63 |
| Combined | 96.27 | 90.24 | 85.32 | 83.56 |

### Does the winner change?

- **Light edits:** no. Edit distance is ahead at every size, but at 10 there is almost no difference.
- **The 16 conditions, right song:** no clear change in which method is best.
- **Exact window:** clear changes on the 4-bar partial copy only:

- partial_4, Exact window: 1 ED raw notes wins at pool all; 5 3-grams raw notes wins at pool 10, 100.
- partial_4, Exact window: 1 ED raw notes wins at pool 1,000, all; 7 best section notes wins at pool 10, 100.

- Weak changes (the top method changes without clear evidence): 4 cases.

**Against the CNN**, some methods swap places with it (clear changes):

- key_2, Right song (main): 5 3-grams raw notes ahead at pool all; CNN ahead at pool 10, 100.
- pitch_50, Exact window: 7 best section notes ahead at pool 10, 100; CNN ahead at pool all.
- partial_4, Right song (main): 2 ED pitch steps ahead at pool all; CNN ahead at pool 10, 100.
- partial_4, Right song (main): 4 combined 1+2 ahead at pool 1,000, all; CNN ahead at pool 100.
- partial_4, Exact window: 4 combined 1+2 ahead at pool all; CNN ahead at pool 100.
- partial_6, Right song (main): 2 ED pitch steps ahead at pool 1,000, all; CNN ahead at pool 10, 100.
- partial_6, Exact window: 2 ED pitch steps ahead at pool 1,000, all; CNN ahead at pool 10.

A further 18 are weak: only the sign of the gap changes.

### Checks

- Pool checks (true original included, nested, same for every method): PASS.
- Full pool: 98.12 / 85.88 (exact window) and 99.58 / 96.69 (right song). PASS.
- All 16 conditions matched step 3 at the full pool. Both use the same scoring code, so this shows that the result repeats, not that it is right.
- 20 draws against the exact formula: largest difference 0.382 points (3-grams on raw notes, 5-semitone key change, pool 10), under the 0.5 limit.
- Largest standard deviation between draws: 0.26 points on the light edits, 1.21 in the 16 conditions.
- Earlier files unchanged: PASS.

### Limits

- The pool check does not test directly that the true original is included or that every method got the same pools. Both follow from how the code builds the pools. A separate check of the light edits agreed; the 16 harder conditions were not rescored with separate code.
- With this many comparisons, a few clear changes could be chance.
- Right song means less in small pools, which rarely hold another window from the same song.
- These are not the Phase 1 pool numbers, which used the original test set, one draw and random tie-breaking.

## Step 5: retrain the CNN

Three new CNNs, trained on the clean version 2 data with the same network. Each was scored on the same 300 step 3 queries, against all 3,929 originals. The rules, including the harder copies used in training, are in the [step 5 plan](roadmap/phase2_step5_plan.md) and the [decision log](decision_log.md).

| Model | Copies in training | Non-copies in training | Best epoch (stopped at) |
| --- | --- | --- | --- |
| 1a | Light edits | Random, from other songs | 72 (97) |
| 1b | Light edits | Half are lookalikes from other songs | 57 (82) |
| 2 | 25% light, 75% harder (key, pitch, rhythm, time shift, partial, or two of these) | Same partner songs as 1b, but a non-copy that shows a copy uses the harder edits too | 64 (89) |

**Every CNN result here is one training run.** The intervals do not cover run-to-run variation, so gaps between CNNs under about 15 points are not treated as real effects. By the decision log, that rule was set after seeing 1a and before seeing 1b and 2. Git confirms only that it came before the model 2 results.

**Model 2 differs from 1b in two ways:** its copies and its non-copies both use harder edits. The gap between them is not only about the copies.

**Training on harder copies gave large gains on most of the edits it contained.**

Right song, 300 queries:

| Condition | Current CNN | 1a | 1b | Model 2 | Model 2 minus 1b |
| --- | --- | --- | --- | --- | --- |
| control (main) | 98.00 | 97.00 | 97.67 | 97.00 | -0.67 (-2.91 to +1.33) |
| key_5 (main) | 4.33 | 5.00 | 8.67 | 99.67 | **+91.00** (+87.75 to +94.12) |
| partial_4_moved (main) | 11.67 | 14.07 | 11.67 | 72.67 | **+61.00** (+55.08 to +66.77) |
| combined (main) | 4.67 | 5.33 | 6.00 | 98.00 | **+92.00** (+88.78 to +95.07) |
| key_2 | 26.67 | 12.33 | 38.00 | 100.00 | **+62.00** (+56.58 to +67.75) |
| pitch_50 | 90.00 | 81.67 | 81.00 | 98.67 | **+17.67** (+12.87 to +22.76) |
| partial_2 | 6.33 | 4.69 | 6.00 | 81.00 | **+75.00** (+69.93 to +79.67) |
| partial_4 | 57.00 | 46.00 | 38.67 | 91.00 | **+52.33** (+45.95 to +58.33) |
| partial_6 | 92.67 | 87.67 | 86.00 | 96.00 | +10.00 (+5.63 to +14.43) |
| shift_2 | 86.00 | 79.00 | 86.67 | 86.33 | -0.33 (-5.09 to +4.25) |

**Bold:** 15 points or more, with an interval that leaves out zero. On the six conditions not shown (pitch 10 and 25%, rhythm 10, 25 and 50%, shift 0.5) every CNN is above 96%.

- **The 2-beat shift did not improve,** although time shifts were in training.
- **`combined` was new only as a combination.** Model 2 trained on key changes and on pitch changes, never on both together.
- **Finding the exact window is harder.** On the moved 4-bar copy, model 2 finds the right song in 72.67% and the exact window in 23.17%.
- **Lookalike non-copies alone (1b against 1a)** made no real difference on the four main comparisons. The one gap above 15 points is key_2 (+25.67), where 1a was unusually low.

## Step 5b: edits model 2 never trained on

Five edits that were not in training, and one that was, on the same 300 queries. A check of the real training copies found no whole-melody time stretch and no added notes. Octave jumps happen by chance in 0.28% of the copies model 2 saw in the 5 epochs checked. The rules are in the [step 5b plan](roadmap/phase2_step5b_plan.md).

**There was no measurable gain on the unseen edits, and a large loss on the time stretch.**

**Time stretch:** all note times stretched by 1.25 against the bar grid (`tempo_slow`), or squeezed by the same factor (`tempo_fast`). The saved names say "tempo", but this is not a tempo change. Windows are stored in beats, so a real tempo change leaves the data identical.

Right song:

| Condition | Current CNN | 1b | Model 2 | Model 2 minus 1b | Reading |
| --- | --- | --- | --- | --- | --- |
| Time stretch, squeezed by 1.25 | 84.33 | 84.67 | 23.33 | **-61.33** (-67.35 to -55.15) | Large loss |
| Time stretch, stretched by 1.25 | 70.00 | 67.33 | 25.67 | **-41.67** (-48.08 to -34.88) | Large loss |
| 10% added notes | 100.00 | 99.67 | 100.00 | +0.33 (+0.00 to +1.03) | No room to show a gain |
| 25% added notes | 99.67 | 99.33 | 99.00 | -0.33 (-1.74 to +1.04) | No room to show a gain |
| 25% of notes moved an octave | 99.00 | 96.67 | 96.33 | -0.33 (-3.31 to +2.35) | No room to show a gain |
| 4 bars moved 5 semitones (**seen in training**) | 3.00 | 2.00 | 90.33 | **+88.33** (+84.51 to +91.64) | Large gain |

- **Added notes and octave jumps could not show a gain,** because 1b was already above 96% on all three. They show only that model 2 did not lose there.
- **Likely reason for the time-stretch loss: model 2 learned to ignore exact pitch. This is supported, not proven.** Model 2 is far below both 1b and the current CNN, and a review found no bug.
  - **For it:** about 25% of its training copies change key, and it scores 99.67% on key_5. In a simple search without a CNN (100 queries), the pitches used were enough to find 100% of the squeezed copies and 90% of the stretched ones. Allowing any key cut an overlap search from about 25% to 6 to 9%.
  - **Missing:** the simple search shows what information is left, not what the network uses. No model was trained without key changes.
- **4 bars in another key:** model 2 (90.33) and 3-grams on pitch steps (88.50) are not clearly different on right song. Model 2 is better on exact window, 70.00 against 53.14.

### No single method is reliable on every condition

Each method's worst right-song score across all 22 conditions (16 from step 3, 6 from step 5b), on the same 300 queries:

| Method | Worst score | Condition |
| --- | --- | --- |
| CNN, model 2 | 23.33 | Time stretch, squeezed by 1.25 |
| Combined (edit distance on raw notes or pitch steps)\* | 11.30 | Partial copy, 2 bars |
| Edit distance, pitch steps | 10.09 | Pitch change, 50% |
| 3-grams, pitch steps | 8.67 | Pitch change, 50% |
| Edit distance, raw notes | 8.15 | Time stretch, stretched by 1.25 |
| Best section, pitch steps | 8.00 | Pitch change, 50% |
| Best section, notes | 3.45 | Time stretch, stretched by 1.25 |
| Current CNN | 3.00 | 4 bars moved 5 semitones |
| CNN, model 1b | 2.00 | 4 bars moved 5 semitones |
| Edit distance, pitches only\* | 1.08 | 4 bars moved 5 semitones |
| 3-grams, raw notes | 0.71 | Time stretch, stretched by 1.25 |

\* Added after step 2. The two added-note conditions have 299 queries. Model 1a is left out because it was not scored on the step 5b conditions. This table was made after seeing the results, so it describes them and is not a planned test. Model 2 has the highest worst score, but 23.33% is still a failure.

### All light edits

3,929 queries, the full clean test set:

| | Model 2 | 1b | Current CNN | Edit distance (version A) |
| --- | --- | --- | --- | --- |
| Right song | 96.05 (95.39 to 96.67) | 97.17 (96.59 to 97.74) | 96.69 (96.06 to 97.30) | 99.58 (99.37 to 99.76) |
| Exact window | 88.32 (86.97 to 89.57) | 88.89 (87.36 to 90.39) | 85.88 (83.97 to 87.60) | 98.12 (97.71 to 98.54) |

No gap between the CNNs reaches 15 points, overall or for any edit type. Edit distance is ahead of both new models on every edit type, in both scores.

### What steps 5 and 5b show and do not show

- **They show** that this network can learn key changes, partial copies and pitch changes when copies like these are in its training.
- **They do not show that training fixes the CNN.** No gain showed on any new kind of edit. Three of the five had no room to show one, and model 2 did much worse than 1b on the two time stretches.
- **They do not rule out the network as part of the problem.** Every model used the same network and the same picture input, so neither was tested.
- **They do not separate the causes** of the differences between the current CNN and the new models: data, stopping rule and pairs changed together. Between 1b and 2, copies and non-copies changed together.

### Checks

- The best weights of each new model gave the same validation loss again.
- Saved scores were repeated before each new scoring run (largest difference 0.000024, limit 0.001).
- Every step 5b copy passed a separate check, and 12 examples were checked by eye.
- Earlier files unchanged: PASS.

### Limits

- One training run per model, seed 42.
- **Similar test and training songs:** 18 of the 262 test songs have a window at least 85% similar to a training window (41 at 80% or more), and 2 test windows are identical to a training window. The effect on the scores was not measured.
- **Shared tunes:** of the 300 queries, 7 are among the 122 windows from step 0 and 21 come from those 17 songs. Models 1a, 1b and 2 were not rescored without them.
- **Validation windows:** the 300 validation windows used as hosts in the test's partial copies were also used to choose the best epoch, for all three models. The effect is probably very small.
- **Model 2's own training pairs were not rebuilt** in the review. Its code, copy counts and log were checked. For 1a and 1b, the sets that were rebuilt matched.
- 300 queries for the 22 conditions, so scores differ from step 3's 1,000 queries (by up to 5 points for the current CNN).
- The squeezed copies leave the end of the window empty. In real music the next bars would fill it. The stretched copies lose 19.5% of their notes at the end.
- Methods that ignore note lengths see no change in the squeezed copies, an easy case for them.
- "Added notes" also changes existing notes: each new note takes the second half of an original note, which becomes half as long.
- Only five unseen edits were tested, and three of them had no room to show a gain.
- These are synthetic edits, not real plagiarism cases.

## Step 6

| Step | Question | Status |
| --- | --- | --- |
| 6. Close out | What can Paper 1 claim? | Finished (Dec 28, 2026). Git tag `phase2-reviewed` |

### Follow-up work, not part of Phase 2

- **Extra seeds of models 1b and 2.** Each has one training run, so it is not known how much runs differ. New runs would show how far the gaps between them can be trusted. Not started, and it needs a GPU.

## Files

| Path | What it is |
| --- | --- |
| `results/phase2/step0_v2/` (Drive) | Version 2 data, results and `step0_v2_report.md` |
| `results/phase2/step0_v2/clean_v2/` (Drive) | Main clean dataset |
| `results/phase2/step0/` (Drive) | Version 1 data and results |
| `notebooks/phase2.ipynb` | All step 0 cells and outputs |
| `src/dedup.py`, `src/dedup_v2.py` | Duplicate removal and version comparison |
| `results/phase2/step1/` (Drive) | Step 1 results, report and piano rolls |
| `results/phase2/right_song/` (Drive) | Both scores on the original and clean test sets |
| `src/study_mistakes.py`, `src/right_song.py` | Step 1, and the two scores |
| `results/phase2/step2/` (Drive) | The harder copies, their record of changes, and the step 2 report |
| `src/harder_copies.py` | Step 2 |
| `results/phase2/step3/` (Drive) | Step 3 scores, charts and `step3_report.md` |
| `src/score_methods.py` | Step 3 |
| `results/phase2/step4/` (Drive) | Step 4 scores, chart and `step4_report.md` |
| `src/pool_size.py` | Step 4 |
| `checkpoints/phase2_step5/` (Drive) | Best weights of models 1a, 1b and 2 |
| `results/phase2/step5/` (Drive) | Step 5 scores, training logs and reports |
| `src/hard_pairs.py`, `src/lookalike_rule.py`, `src/retrain.py`, `src/retrain_score.py` | Step 5 |
| `results/phase2/step5b/` (Drive) | Step 5b copies, scores and reports |
| `src/unseen_edits.py`, `src/light_edits.py` | Step 5b |
| [Step 0 plan](roadmap/phase2_step0_plan.md) | Rules and definitions |
