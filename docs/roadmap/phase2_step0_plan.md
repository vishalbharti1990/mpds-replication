# Phase 2 step 0 plan: build a duplicate-free dataset

Dec 26, 2026 · Status: **complete.** Approved, run and checked on Dec 26, 2026. This plan is now a record; step 0 is closed.

## Outcome

| Clean version 2 test set (262 songs, 3,929 windows) | Expected top-1 (95% interval) |
| --- | --- |
| Edit distance | 98.12% (97.71 to 98.54) |
| CNN | 85.88% (83.97 to 87.60) |
| Gap, points | 12.24 (10.53 to 14.15) |

- All checks passed, and the stop rule did not trigger, so the optional Lakh count (section 7) was not run.
- Full results, limits and predictions against results: [Phase 2 summary](../phase2_summary.md) and [decision log](../decision_log.md).
- **Added after this plan was approved:** diagnostic cells 13 to 15 (the 109-song group and the pool-size control), version 2 (below), and cell 23 (the 10 largest version 2 groups).

## Version 2 (added Dec 26, 2026, after seeing the version 1 scores)

**Version 2 is the main dataset from now on. Version 1 is a sensitivity check.**

- **One rule change:** a pitch-step match needs at least 3 different pitches in both windows. Everything else in this plan applies unchanged.
- **Why:** false links between windows that repeat one pitch (0 of 15 sampled links in the 109-song group were the same music).
- **Consequence:** windows with 1 or 2 different pitches and 8 or more notes still count as eligible, so they stay in the 50% calculation, but they can only match on version B tokens.
- **Files:** `results/phase2/step0_v2/`, with the same names as version 1 and the clean data in `clean_v2/`. Also `top_group_samples.json`, `composition.csv`, `query_breakdown.json`, `v1_checksums_before.json` and `step0_v2_report.md`.
- **Code:** `src/dedup.py` (`MIN_STEP_PITCHES`), `src/dedup_v2.py`, notebook cells 16 to 23.
- **Final:** this is the last change to the duplicate rule.

## Goal

Remove duplicate music from the data once, check how much it affected the old training labels, and score the light edits again on the clean test set. Those new scores become the baseline for the rest of Phase 2.

**Limits:** CPU only, no retraining. All cells are run by hand in Colab. Only new files are written, all under `results/phase2/step0/`. The original data, the split, `best.pt`, `results/phase0/` and `results/phase1/` are only read.

## 1. Definitions

| Term | Meaning |
| --- | --- |
| Version B tokens | (pitch, length to 0.1 beat), rests included |
| Pitch steps | Differences between consecutive notes, rests removed |
| Similarity | 1 - edit distance / longer length |
| Eligible window | Has 8 or more notes (rests not counted) |
| Match | Both windows eligible, and similarity of at least 0.9 on version B tokens **or** pitch steps |
| Exact match | Similarity of 1.0 on either one |
| Song size | Number of windows the song has in the original data, eligible or not |

**The 0.9 cutoff is checked with whole numbers:** `10 x edit distance <= longer length`. This matters because Phase 1 compared rounded decimals, where a similarity of exactly 0.9 is stored as 0.89999998 and fails the test. Phase 1 therefore only counted pairs *above* 0.9. The new rule counts pairs at exactly 0.9, as "at least 0.9" says.

**Effect of this change:** report how many extra matches the whole-number check finds compared with the Phase 1 decimal check. Both checks use the same window pairs and the same 8-note minimum, so only the cutoff differs. Give the number of extra pairs for each match type and in total, and the number of windows that match only because of it.

**Differences from the Phase 1 rule**

| | Phase 1 | Step 0 |
| --- | --- | --- |
| 8-note minimum | Pitch steps only | Both match types |
| Similarity of exactly 0.9 | Not counted | Counted |
| Windows compared | Test vs training | All 51,448, across and within splits |

The new counts are therefore not directly comparable with 999. The Phase 1 rule is rerun unchanged as a separate check.

## 2. Part 1: clean the data

### Rule 1. Find matching windows
Compare every pair of the 51,448 original windows. Only pairs from different songs are used for cleaning. Pairs within one song are counted and reported, nothing more.

### Rule 2. Link duplicate songs
- For two songs, take the one with fewer eligible windows. If at least 50% of its eligible windows match some window in the other song, **and at least 2 of its windows match**, the songs are linked.
- If both have the same number of eligible windows, use the direction with the higher percentage. The 2-window minimum applies to that same direction.
- Songs with fewer than 2 eligible windows therefore cannot be linked. Rule 4 still handles their single matches between splits or between test songs.
- Linked songs form a group, including through a chain: if A links to B and B links to C, all three are one group.
- Report links, groups and songs removed at 30%, 50% and 70%, all with the same 2-window minimum. Only 50% is applied.
- Report how many links the 2-window minimum prevented at each percentage.

### Rule 3. Keep one song per group
- Training first, then validation, then test.
- Within a split, keep the song with the most windows. If tied, keep the song ID that sorts first.
- Drop all windows of the other songs. No song changes split.

### Rule 4. Drop leftover matching windows
Applied in this order, each time using only windows still present:

1. **Training vs validation or test:** drop the validation or test window.
2. **Validation vs test:** drop the validation window.
3. **Test vs test, different songs:** drop the window from the song with more windows. Song sizes are counted once, just before this step. If tied, drop the window from the song ID that sorts later.

For item 3, windows are visited from the smallest song to the largest, then by song ID and window ID. A window is kept unless it matches a window already kept from another song. This always follows the rule above, gives the same answer on every run, and avoids dropping a window whose only match is already gone.

### Rule 5. Remove identical test windows
Among the remaining test windows, keep one of each set with identical version B tokens, whatever their length and even within one song. Use the same visiting order as rule 4, so the copy in the smallest song stays.

**This is a deliberate exception to the 8-note minimum.** Test originals that are identical to 0.1 beat are close to impossible to tell apart, however short they are, so they mostly create ties.

### Rule 6. Drop copies too
When a window is dropped, its synthetic copy goes with it. Window IDs, copies, edit labels and k values are otherwise unchanged. Nothing is regenerated.

### What stays on purpose
- Matches between two training songs, or two validation songs, that fall below the 50% song rule. They are counted and saved in `matches.parquet`, so step 5 can block them as training pairs (section 11).
- Near matches inside a single test song. Neighboring windows share 4 bars by design.

### Stop rule
If fewer than 200 test songs or 3,000 test windows remain, stop before saving the clean data and before Part 3. Then run the optional Lakh count in section 7 and decide together.

## 3. Part 2: check the old training labels

**How training drew its pairs (from the code):** "not a copy" pairs were **redrawn every epoch**, not fixed.

- `run_training` calls `resample_negatives(epoch)` at the start of each epoch, with random seed `42 + epoch x 7919`. See `src/train.py` and `src/data/pairs.py`.
- Each of the 41,132 training originals gets one partner window from a different training song. Half the time the partner's edited copy is used, otherwise its original.
- Validation pairs were drawn once, with seed `42 + 999 = 1041`, and stayed fixed.

The pairs depend only on the seed, the epoch and the row order, so they can be redrawn exactly, even if training was interrupted and resumed. They were never saved, so there is no file to compare them with. The original `SiamesePairDataset` class is used directly, not copied.

**What is counted**

1. For each epoch, from the first up to and including the epoch `best.pt` came from: pairs whose two original windows match under the step 0 rule, as a count and a percentage of that epoch's pairs. When the partner is an edited copy, its original is what gets compared.
2. The same for exact matches only, and the share of pairs where both windows are eligible.
3. Over those epochs together: the total, the percentage of all pairs drawn, and the worst epoch (highest count, earliest if tied). Later epochs are left out because they did not affect `best.pt`.
4. The fixed validation pairs, as a separate line.
5. Ten wrong pairs from those epochs, picked at random with seed 42, with full tokens.
6. Training songs linked to another training song at 50%, and training windows that match a window in another training song.

**Finding the `best.pt` epoch:** it is the epoch with the lowest validation loss in `train_log_e1_seed42.csv`. Epochs are numbered from 0, as in that file. The file rounds losses to 6 decimals, so if several epochs share the lowest value, the notebook prints all of them and uses the latest, so that no epoch that may have counted is left out.

## 4. Part 3: new baseline

**First, the check on the full original test set** (5,112 windows). Both must match to two decimals, or the notebook stops:

| Method | Must give |
| --- | --- |
| Edit distance, version A, averaged over ties | 96.96% |
| CNN, saved scores, averaged over ties | 83.26% |

This runs early, together with the Phase 1 duplicate check, so a setup problem shows up before any cleaning.

**Then the clean test set.** Dropped windows are removed both as queries and as candidates. The saved CNN scores are cut down to the remaining rows and columns, so no GPU is needed. Report for both methods:

- Expected top-1 (averaged over ties) with 95% interval, and tie rate
- Expected top-1 for `remove`, `reverse`, `switch` and `transfer`, with the number of windows
- The gap with a 95% interval: 2,000 resamples by song, seed 42

Edit labels are used as recorded. The 12 known mislabeled copies are not corrected; the report says how many remain.

## 5. Files

### To create

| File | What it does |
| --- | --- |
| `src/dedup.py` | Matching, song groups, rules 1 to 6, short-window report, saving the clean data |
| `src/check_training_labels.py` | Part 2 |
| `src/score_clean_baseline.py` | Part 3 |
| `src/count_unused_lakh.py` | Optional Lakh count, used only if the stop rule triggers |
| `tests/test_phase2_step0.py` | Tests on small made-up data |
| `notebooks/phase2.ipynb` | Short cells that call the code above |

### To reuse, unchanged

| Function | File | Used for |
| --- | --- | --- |
| `tokenize_elements` | `src/check_baseline_timing.py` | Version A and B tokens |
| `elements_to_intervals` | `src/check_rest_and_duplicates.py` | Pitch steps and the 8-note minimum |
| `run_cross_split_duplicate_check` | `src/check_rest_and_duplicates.py` | The 999 check and both full-test scores, saved to a new path |
| `_compute_edit_distance_matrix` | `src/baselines.py` | Version A edit distance scores |
| `_load_cnn_scores` | `src/check_baseline_timing.py` | Loads saved CNN scores and checks row order |
| `compute_per_query_expected_top1`, `cluster_bootstrap_ci` | `src/check_baseline_timing.py` | Top-1 averaged over ties, and intervals |
| `_evaluate_filtered_pool` | `src/check_rest_and_duplicates.py` | Scores after removing rows and columns |
| `SiamesePairDataset` | `src/data/pairs.py` | Redraws the training pairs |
| `screen_midi_file` | `src/data/screen_lmd.py` | Optional Lakh count |

No existing source file is edited.

## 6. Notebook cells

Every cell can be rerun. If a cell's output already exists, it loads and prints it instead of overwriting.

| Cell | Does | Prints |
| --- | --- | --- |
| 1. Setup | Mounts Drive, copies the latest `code_sync/` to `/content/mpds`, checks packages | Python and rapidfuzz versions, CPU count, checksum of each new source file |
| 2. Tests | Runs `tests/test_phase2_step0.py` | Pass or fail per test |
| 3. Checksums before | Checksums the original files | Number of files, and any missing file |
| 4. Phase 1 checks | Runs the Phase 1 duplicate rule and full-test scores | 999, 96.96% and 83.26%, each with PASS or STOP |
| 5. Find matches | Rule 1 | Eligible windows per split; matches by split pair, by match type, exact and near; same-song matches; extra matches found by the whole-number cutoff |
| 6. Group songs | Rule 2 | Links, groups and songs removed at 30%, 50%, 70%; links prevented by the 2-window minimum at each percentage; the 10 largest groups |
| 7. Clean | Rules 3 to 6 and the stop rule | Songs and windows before and after, per split and per rule; PASS or STOP |
| 8. Look at examples | Picks 10 random duplicate pairs from different groups, seed 42 | Full version B tokens and pitch steps for each pair, for checking by eye |
| 9. Check the clean data | Section 8, checks 2 to 5 | PASS or FAIL per check; exact matches left in windows under 8 notes |
| 10. Training labels | Part 2 | The `best.pt` epoch; wrong labels per epoch; total, percentage and worst epoch; validation pairs; 10 examples; duplicate training songs and windows |
| 11. New baseline | Part 3 | Scores, tie rates, scores per edit type, gap and interval |
| 12. Finish | Checksums again, writes the report | PASS or FAIL for unchanged files; path of the report |
| Optional. Unused Lakh songs | Section 7, only after a STOP in cell 7 | Files screened, songs passing |

**Expected time:** cell 5 should take a few minutes at most. In Phase 1, about 210 million version B comparisons took 7 seconds in Colab, and cell 5 needs at most about 1.3 billion per match type. Cell 10 has not been timed.

## 7. Outputs

All in `results/phase2/step0/` on Drive.

| File | Contents or columns |
| --- | --- |
| `checksums_before.json`, `checksums_after.json` | path, size, SHA-256 |
| `phase1_rule_check.json` | Same layout as Phase 1's `cross_split_duplicates.json` |
| `matches.parquet` | window_a, window_b, song_a, song_b, split_a, split_b, notes_a, notes_b, dist_b, len_b, sim_b, dist_steps, len_steps, sim_steps, match_type (`b`, `steps`, `both`), exact, only_at_exactly_0.9, same_song |
| `match_summary.json`, `group_summary.json` | The counts printed by cells 5 and 6 |
| `song_links.csv` | song_a, song_b, split_a, split_b, eligible_a, eligible_b, matched_a, matched_b, share_of_smaller, linked_30, linked_50, linked_70, prevented_30, prevented_50, prevented_70 |
| `song_groups.csv` | group_id, song_id, split, windows, eligible_windows, kept, kept_song_id, linked_to_kept |
| `window_status.csv` | window_id, song_id, split, notes, eligible, kept, dropped_by (`rule3`, `rule4_train`, `rule4_val_test`, `rule4_test_test`, `rule5`), matched_window_id, original_test_row |
| `cleaning_counts.csv` | split, stage, songs, windows, songs_removed, windows_removed |
| `short_exact_matches.csv` | window_a, window_b, song_a, song_b, split_a, split_b, notes, tokens_b |
| `clean_checks.json` | PASS or FAIL for each check in cell 9 |
| `example_pairs.json` | 10 pairs with IDs, similarity and full tokens |
| `clean_v1/windows.parquet` | window_id, song_id, start_bar, elements |
| `clean_v1/plagiarized_windows.parquet` | window_id, song_id, start_bar, orig_elements, plag_elements, method, k |
| `clean_v1/splits.json` | Same layout as the original, plus a note on how it was made |
| `label_check_by_epoch.csv` | epoch, pairs, both_eligible, matching, exact, percent_matching (epochs up to `best.pt` only) |
| `label_check.json` | `best.pt` epoch, total, percentage, worst epoch, validation pairs, 10 examples, duplicate training songs and windows |
| `clean_baseline.json` | Scores, tie rates, intervals and counts, overall and per edit type |
| `clean_baseline_per_query.csv` | window_id, song_id, method, k, original_test_row, ed_expected, cnn_expected |
| `step0_report.md` | The report, built from the files above |
| `unused_lakh_count.json` | Only after a STOP |

`original_test_row` is the window's row in `e1_fp32_scores.npy`, and is blank outside the test split. The `clean_v1` files keep the original layouts, so existing training and scoring code can read them. Eligible windows per song are counted on the original data, before anything is dropped.

**Exact matches in short windows:** version B tokens only, between different splits or different test songs, after cleaning. Pitch steps are left out because very short sequences match by chance. The test vs test count should be zero because of rule 5.

**Optional Lakh count:** The original screening stopped after examining 53,216 files, once 3,299 songs had passed. The count downloads Lakh again (about 1.7 GB), recreates the same file order, and first confirms that the last accepted song falls at position 53,216. It then applies the track-name and overlap filters to the files not yet examined. This gives the number of songs passing *screening*. It does not extract windows or check for duplicates, so the number of usable songs would be lower. A screening-only count was agreed on as enough for this step.

## 8. Tests and checks

**On the real data, in the notebook**

1. The Phase 1 rule on original test vs training gives 999 windows (cell 4).
2. No match under the new rule remains between splits or between different test songs. This is recomputed from the clean files, not read from the saved matches (cell 9).
3. No two remaining test windows have identical version B tokens (cell 9).
4. Every clean window has exactly one copy, its stored original is unchanged, and the clean window IDs are a subset of the originals with the same split (cell 9).
5. Each clean test window's `original_test_row` points to the same window ID and song ID in `e1_fp32_rows.csv` (cell 9).
6. Checksums of all original files are the same before and after (cell 12). The list is `manifest.csv`, `extracted_elements.parquet`, `windows.parquet`, `plagiarized_windows.parquet`, `splits.json`, `train_log_e1_seed42.csv`, `best.pt`, and everything in `results/phase0/` and `results/phase1/`.

**On small made-up data, in `tests/test_phase2_step0.py`**

- A pair that is exactly 90% similar counts as a match, although the Phase 1 decimal check rejects it; a pair just below 90% does not count
- A 7-note window never matches; an 8-note window can
- A melody moved to another key matches on pitch steps
- The 50% rule at its boundary, the equal-size case, and chains of songs
- One matching window never links two songs, even at 100%; two can; prevented links are counted
- Which song stays: across splits, by size, and on ties
- Each part of rule 4, including a window whose only match was already dropped
- Rule 5 on short windows and within one song
- Redrawn training pairs equal those from `SiamesePairDataset` for the same seed and epoch
- Label counts stop at the `best.pt` epoch and find the right worst epoch
- Nothing is written outside the output folder, and existing files are not overwritten

## 9. Known limits

- **Some windows repeat one or two notes and may not be real melodies.** They are measured, not filtered.
- **Shifted duplicates can be missed.** Windows start every 4 bars. If two versions of a song are offset by 1 to 3 bars, their windows will not line up.
- **Repeated notes can match by accident.** Pitch steps ignore rhythm, so two different songs that each repeat one note look identical. Cell 5 reports how many matches rest on pitch steps alone, and how many of those have two or fewer different pitches.
- **Chains can group songs that do not match directly.** Cell 6 reports how many removed songs do not match the song that was kept.
- **Short windows are not in the match list.** Only windows with 8 or more notes can match, so identical shorter training windows are not listed.
- **The CNN was trained on the original data.** The new baseline removes test music it had seen under this rule, but does not undo any wrong labels it was trained with.

## 10. Decision log entry

Added to `docs/decision_log.md` before cell 5 was run, with the results filled in afterwards. This is a copy of the filled entry (**version 1** results). Version 2 results are in the Outcome section above.

```markdown
### Phase 2, step 0: duplicate-free dataset (rules and predictions fixed 2026-12-26, before running)
- **Match:** similarity >= 0.9 (exact 0.9 included, checked as 10 x edits <= longer length) on version B tokens OR pitch steps, 8+ notes in both windows. Exact = 1.0.
- **Duplicate songs:** >= 50% of eligible windows in the song with fewer eligible windows, AND at least 2 matching windows. Linked songs are grouped. 30% and 70% are reported only, with the same 2-window minimum.
- **Keep:** training, then validation, then test; within a split, most windows, then song ID.
- **Leftover windows:** training vs validation/test drops the validation/test window; validation vs test drops the validation window; test vs test drops the one from the song with more windows.
- **Identical test windows:** one copy kept, any length. This is a deliberate exception to the 8-note minimum.
- **Wrong labels:** counted per epoch, up to the epoch `best.pt` came from.
- **For step 5:** no model, including 1a, may use a listed match as a "not a copy" training pair.
- **Stop rule:** fewer than 200 test songs or 3,000 test windows.
- **Differences from Phase 1:** 8-note minimum on both match types; similarity of exactly 0.9 now counts (Phase 1 left it out through decimal rounding).
- **Plan:** `docs/roadmap/phase2_step0_plan.md`

| Question | My prediction | Result |
| --- | --- | --- |
| Clean test songs (from 327) | around 250 | 255 |
| Clean test windows (from 5,112) | 4500 | 3,800 |
| Clean training windows (from 41,132) | 35000 | 35,957 |
| Clean validation windows (from 5,204) | 4600 | 4,027 |
| Wrong "not a copy" training pairs up to `best.pt`, % | no prediction (first wrote "5-8% up"; withdrawn as unclear) | 0.0011% (19 of 1,686,412; epochs 0 to 40) |
| Edit distance on clean test, expected top-1 | 5 to 10 points down: about 87 to 92% | 98.16% (95% CI 97.73 to 98.57) |
| CNN on clean test, expected top-1 | 5 to 8 points up: about 88 to 91% | 86.00% (95% CI 84.06 to 87.69) |
| Gap, with 95% interval | no prediction | 12.16 points (95% CI 10.42 to 14.20) |

- **Checks:** Phase 1 rule gives 999: PASS | Full test 96.96% / 83.26%: PASS | No matches left: PASS | Copies and rows line up: PASS | Original files unchanged: PASS
- **10 example pairs checked by eye:** 10 same (6 exact, 2 different octave/key and 2 have small changes(timing/extra note)), 0 unsure, 0 different
- **Conclusion** (written after version 2): On the duplicate-free test set (version 2, 3,929 windows), edit distance still beats the CNN: 98.12% vs 85.88%, gap 12.24 points (95% CI 10.53 to 14.15). Version 1 is close (gap 12.16). Duplicates do not explain the gap. Random test sets of the same size give a gap of 13.36 (11.94 to 14.61), so the drop from 13.70 is not clearly more than chance. Wrong "not a copy" training pairs were rare in version 2 (7 of 1,686,412). The CNN was not retrained.
```

## 11. Note for step 5

**Training pairs must never use a listed match as "not a copy".** This applies to every model, including 1a.

- The list is the different-song pairs in `results/phase2/step0_v2/matches.parquet` (version 2). The version 1 sensitivity check uses `results/phase2/step0/matches.parquet`.
- If two originals are on the list, neither the partner's original nor its edited copy may be used.
- The current `SiamesePairDataset` only checks that the songs differ, so step 5 needs new pair-drawing code. The existing class stays unchanged.
- Model 1a therefore differs from the current CNN in two linked ways: duplicates are removed, and remaining matches are blocked. Both test the same question, whether duplicates in training hurt.
