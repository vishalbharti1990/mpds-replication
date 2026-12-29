# Review B: scoring and statistics (steps 1, 3, 4 and the step 5b scoring)

**Date:** Dec 28, 2026. **Reviewer:** Claude, asked not to assume the results were right or wrong.

**Scope:** how the scores, ties, pools and 95% intervals are computed, and whether the reported numbers match the saved output. Main questions: are right song and exact window kept apart, and is every method compared fairly?

**Code version:** commit `16af2ca`, plus uncommitted edits to `docs/phase2_summary.md` and `docs/decision_log.md`. Line numbers refer to that state.

**Check notebook:** [review_checks_B.ipynb](../../notebooks/review_checks_B.ipynb), cells 0 to 3. CPU only, no project code imported. The user ran it in Colab. Every check passed, with no CHECK lines.

**Update (Dec 28, 2026):** the fixes below are applied. Line numbers and quoted wording refer to the files before the fixes. The corrections are listed in the [decision log](../decision_log.md), last entry.

## Result

- **No error was found that changes a reported result.** The three main results were repeated with separate code.
- **One count is wrong:** 19 weak changes should be 18.
- **One explanation goes further than the data:** why raw notes survive a key change.
- **The tests miss some serious bugs.** The real code is correct at those places.
- **Five fixes are suggested. All five are applied.**

## 1. Problems and status

Confidence means how sure the reviewer is that the problem is real.

| # | Problem | Severity | Status | Confidence |
| --- | --- | --- | --- | --- |
| M1 | The tests miss 10 of 31 planted bugs | Medium. No result changes | **Applied: tests added** | High |
| M2 | "Rests and lengths rescue raw notes" goes further than the data | Medium, for the claim. No score changes | **Applied: wording** | Medium |
| L1 | 19 weak changes should be 18 | Low | **Applied: count corrected** | High |
| L2 | The summary's opening and two status lines are out of date | Low | **Applied: wording** | High |
| L3 | Git cannot confirm when the 15-point rule was set | Low | **Applied: limit added** | High |
| L4 | Some PASS lines sound stronger than the check behind them | Low | **Applied: limit added** | High |
| L5 | Intervals of 100.00 to 100.00 are too narrow | Low | **Applied: limit added** | High |
| L6 | At a pool of 10, edit distance and the CNN are almost tied | Low | **Applied: wording** | High |

### M1. The tests miss some serious bugs

- **How it was tested:** 31 bugs were planted, one at a time, in a scratch copy of the code. The tests caught 21 and missed 10.
- **Effect:** no result changes. The real code is correct at all 10 places. A later edit could break one of them without any test failing.
- **The missing checks work.** Each check in the last column was tried in the scratch copy. All 10 pass on the real code, and each fails only on its own bug. **Applied Dec 28, 2026:** all 10 are now in the project's tests. Each passes on the real code and fails on its own planted bug.

| # | Planted bug | Real code | Test that should catch it | Check to add |
| --- | --- | --- | --- | --- |
| 1 | Best section on notes keeps the rests | [score_methods.py:198](../../src/score_methods.py#L198) | `test_pitches_only_ignores_rests_and_lengths` ([line 34](../../tests/test_phase2_step3.py#L34)) | The same three notes with and without rests between them must score 6 |
| 2 | The step 3 gap to the CNN uses different resampled songs | [score_methods.py:451](../../src/score_methods.py#L451) | `test_best_method_and_its_equals_are_marked` ([line 96](../../tests/test_phase2_step3.py#L96)) | A method exactly 2 points ahead on every query must get a gap of 2.00 to 2.00 |
| 3 | The step 3 gap to the best method uses different resampled songs | [score_methods.py:443](../../src/score_methods.py#L443) | Same test as 2 | A method exactly 2 points behind on every query must not be marked as equal to the best |
| 4 | The check of the candidate order is removed | [score_methods.py:279](../../src/score_methods.py#L279) | None yet. Add one in `test_phase2_step3.py` | A file saved with the candidates in another order must raise an error |
| 5 | Step 3 no longer checks that the CNN and CPU queries match | [score_methods.py:365](../../src/score_methods.py#L365) | `test_tables_and_query_sets` ([line 155](../../tests/test_phase2_step3.py#L155)) | A CNN file with one different query must raise an error |
| 6 | Songs do not line up with the queries in the step 3 intervals | [score_methods.py:437](../../src/score_methods.py#L437) | `test_bootstrap_equals_phase1` ([line 87](../../tests/test_phase2_step3.py#L87)) | `compare` must give the Phase 1 interval. The test only checks `song_bootstrap` |
| 7 | Every query gets the same pool order | [pool_size.py:51](../../src/pool_size.py#L51) | `test_pools_are_nested_without_repeats_and_depend_only_on_the_query` ([line 26](../../tests/test_phase2_step4.py#L26)) | Different queries must get different orders |
| 8 | Step 5b no longer checks that the CNN and CPU queries match | [unseen_edits.py:507](../../src/unseen_edits.py#L507) | `test_scoring_continues_and_the_report_is_complete` ([line 143](../../tests/test_phase2_step5b.py#L143)) | A CNN file with one different query must raise an error |
| 9 | Models 2 and 1b are swapped when loaded | [unseen_edits.py:509](../../src/unseen_edits.py#L509) | Same test as 8 | Give each model different scores. The test uses one stand-in model for all three, so a swap is invisible |
| 10 | The light-edit gaps use different resampled songs | [light_edits.py:168](../../src/light_edits.py#L168) | `test_light_edits_continue_and_repeat_the_saved_scores` ([line 192](../../tests/test_phase2_step5b.py#L192)) | A model exactly 2 points ahead on every query must get a gap of 2.00 to 2.00 |

### M2. "Rests and lengths rescue raw notes after a key change"

- **Where:** [phase2_summary.md:308](../phase2_summary.md).
- **Evidence:** a raw note matches only when both pitch and length match. After a key change nearly every pitch is different, so mostly the rests can still match. Best section on notes keeps the lengths but drops the rests, and gets 29.37% at 5 semitones, against 83.04% for edit distance on raw notes.
- **What is missing:** rests and lengths were never tested separately. Best section is also a different method, so this comparison is a hint, not proof.
- **Effect:** the numbers stand. The explanation should be "probably the rests".

### L1. The count of weak changes is wrong

- **Where:** [phase2_summary.md:391](../phase2_summary.md) and [decision_log.md:414](../decision_log.md).
- **Evidence:** the saved output of cell 47 in `phase2.ipynb` lists 18 weak changes against the CNN. They were counted by script and by hand. The 7 clear changes are right.
- **Effect:** the count only.

### L2. Out-of-date wording

- **Where:** [phase2_summary.md:5](../phase2_summary.md), [CLAUDE.md:5](../../CLAUDE.md) and [roadmap.md:5](../roadmap/roadmap.md).
- **Evidence:** the summary's opening says all scores are on light edits, and that a table with one score shows exact window. Steps 3 to 5b use harder edits, and their main tables show right song. CLAUDE.md still says step 5 is next, and the roadmap says step 3 is next.
- **Effect:** a reader could take a right-song score for exact window. The later tables are labelled, which lowers the risk.

### L3. When the 15-point rule was set

- **Where:** [decision_log.md:469](../decision_log.md) and [phase2_summary.md:418](../phase2_summary.md).
- **Evidence:** the log says the rule was set after 1a and before 1b and 2. Its first commit, `e7074a5`, already holds the 1b results. It does come before the model 2 results.
- **Effect:** the "before 1b" part rests on the log alone. The largest step 5b gaps against 1b (-61.33, -41.67 and +88.33) are far beyond 15 either way.

### L4. PASS lines that sound stronger than the check

- **Where:** [phase2_summary.md:395](../phase2_summary.md) and [397](../phase2_summary.md). The code is [pool_size.py:56-67](../../src/pool_size.py#L56-L67) and [pool_size.py:195](../../src/pool_size.py#L195).
- **Evidence:** "same for every method" only makes the first draw again. `check_pools` does not test that the true original is included. Both are true from how [score_pools](../../src/pool_size.py#L90) builds the pools. "Matched step 3" uses the same scoring code twice, so it shows that the result repeats, not that it is right.
- **Effect:** none on the results. Cells 1 and 2 of the check notebook now give a separate check.

### L5. Intervals of 100.00 to 100.00

- **Where:** [score_methods.py:405](../../src/score_methods.py#L405). One example is [phase2_summary.md:297](../phase2_summary.md).
- **Evidence:** resampling cannot show any uncertainty when no query fails.
- **Effect:** comparisons close to 100% look more certain than they are. The large gaps are not affected.

### L6. The gap at a pool of 10

- **Where:** [phase2_summary.md:329](../phase2_summary.md) says the lead "grows from 0.07 points at a pool of 10".
- **Evidence (cell 2):** the exact right-song gap is 0.06 points, with an interval of 0.00 to 0.12. The 0.07 comes from 20 random draws.
- **Effect:** the main finding stands. The exact gap grows from 0.06 to 0.52, 2.01 and 2.88 points.

## 2. Notebook results

**Cell 0.** 3,929 candidates from 262 songs. The reviewer's edit distance and best section match slow textbook versions.

**Cell 1: step 3, rescored.** The 8 simple methods were scored again from the notes. The CNN was scored from its saved score tables. For all 9 methods, both accuracies equal the saved ones on all 5 conditions. For the 8 simple methods, **0 queries differ**. Right song, in percent:

| Condition | Queries | Edit distance, raw notes | Best section, notes | CNN |
| --- | --- | --- | --- | --- |
| `control` | 1,000 | 99.90 | 99.97 | 97.40 |
| `key_5` | 1,000 | 83.04 | 29.37 | 7.10 |
| `partial_2` | 998 | 63.40 | 97.47 | 5.01 |
| `combined` | 1,000 | 83.56 | 25.98 | 6.70 |
| `partial_4_moved` | 987 | 93.95 | 99.38 | 16.62 |

**Cell 2: step 4 on the light edits.** Exact formulas over all possible pools, instead of 20 random draws. Expected top-1 in percent. Gaps are edit distance minus the CNN, in points, with 95% intervals by song.

| Pool | Score | Edit distance | CNN | Exact gap | Gap from the 20 draws |
| --- | --- | --- | --- | --- | --- |
| 10 | Right song | 99.924 | 99.867 | 0.057 (0.00 to 0.12) | 0.067 |
| | Exact window | 99.917 | 99.826 | 0.092 (0.03 to 0.15) | 0.106 |
| 100 | Right song | 99.678 | 99.155 | 0.523 (0.30 to 0.74) | 0.552 |
| | Exact window | 99.625 | 98.723 | 0.903 (0.65 to 1.16) | 0.958 |
| 1,000 | Right song | 99.598 | 97.588 | 2.010 (1.59 to 2.47) | 2.021 |
| | Exact window | 99.153 | 93.940 | 5.212 (4.37 to 6.16) | 5.235 |
| All 3,929 | Right song | 99.576 | 96.691 | 2.885 (2.28 to 3.54) | 2.885 |
| | Exact window | 98.121 | 85.878 | 12.243 (10.51 to 14.11) | 12.243 |

No accuracy is more than 0.07 points from the 20-draw average. At the full pool they are the same.

**Cell 3: step 5b, from the saved score tables.** Right song in percent. All 7 rows match the reported numbers. "Tempo" is the project's name for this edit; reviews [A](review_A.md) and [C](review_C.md) explain why it is the wrong name. That does not affect the scoring.

| Condition | Queries | Model 2 | Model 1b | Current CNN | Model 2 minus 1b |
| --- | --- | --- | --- | --- | --- |
| `tempo_fast` | 300 | 23.33 | 84.67 | 84.33 | -61.33 (-67.54 to -55.44) |
| `tempo_slow` | 300 | 25.67 | 67.33 | 70.00 | -41.67 (-48.04 to -34.91) |
| `added_10` | 299 | 100.00 | 99.67 | 100.00 | +0.33 (0.00 to 1.02) |
| `added_25` | 299 | 99.00 | 99.33 | 99.67 | -0.33 (-1.71 to 1.03) |
| `octave_25` | 300 | 96.33 | 96.67 | 99.00 | -0.33 (-3.23 to 2.41) |
| `partial_4_key_5` | 300 | 90.33 | 2.00 | 3.00 | +88.33 (84.36 to 91.84) |
| All light edits | 3,929 | 96.05 | 97.17 | 96.69 | -1.12 (-1.71 to -0.57) |

**Models 2 and 1b were not swapped** between step 5 and the light-edit files. Each model's step 5 control scores match its own light-edit scores (largest difference 0.00002) and no other model's (more than 17).

**Intervals.** The notebook uses other random draws than the project, so small differences are expected. No main conclusion depends on the seed.

**Could the notebook have failed?** Before the user ran it, it was tried on made-up data. It flagged all four errors planted in the saved files: shifted query IDs, wrong tie credit, changed pool values and swapped models. The right-song pool formula matched brute force in 600 of 600 cases.

## 3. Checked and found correct

- **Right song and exact window** are computed correctly and kept apart ([score_methods.py:205](../../src/score_methods.py#L205)).
- **Ties:** steps 3 and 5b use one function for every method. Step 4 has its own version with the same rule ([pool_size.py:90](../../src/pool_size.py#L90)).
- **Same queries and candidates:** the candidate order is checked when a file is loaded. Results are joined by window ID, and a mismatch raises an error. Skipped copies are left out for every method. No silent fallback was found.
- **Intervals:** songs are resampled, not queries. Gaps use the same resampled songs in steps 3, 4, 5 and 5b.
- **Pools:** they always hold the true original, smaller pools are inside larger ones, and every method gets the same pools. The exact-window formula is right.
- **Best section and 3-grams** do what the step 3 plan says.
- **Reported numbers:** 495 values from the step 3, 4, 5 and 5b tables were compared by script with the saved notebook output, with 0 differences. The step 1, first right-song and light-edit numbers were compared by eye and match.
- **Rules:** the step 3, 4 and 5b rules were committed before their results and not changed afterwards. Right song, the combined method and edit distance on pitches only are disclosed as added later. So is the worst-score table.
- **Tests:** all 99 tests run for this scope pass. They were run on a scratch copy of the code.

## 4. The five fixes

1. **M1, applied Dec 28, 2026.** Add the 10 checks listed under M1 to the tests.
2. **M2, applied Dec 28, 2026.** [phase2_summary.md:308](../phase2_summary.md): replace "Rests and lengths rescue raw notes after a key change" with "Raw notes survive a key change probably because of the rests". Add that rests and lengths were not tested separately.
3. **L1, applied Dec 28, 2026.** [phase2_summary.md:391](../phase2_summary.md) and [decision_log.md:414](../decision_log.md): change 19 to 18. The old log entry is kept, and the new entry corrects it.
4. **L2, applied Dec 28, 2026.** [phase2_summary.md:5](../phase2_summary.md): say that steps 3 to 5b use harder edits, and that their main tables show right song. Update the status lines in [CLAUDE.md:5](../../CLAUDE.md) and [roadmap.md:5](../roadmap/roadmap.md).
5. **L6, applied Dec 28, 2026.** [phase2_summary.md:329](../phase2_summary.md): replace "grows from 0.07 points at a pool of 10" with "grows from almost nothing (0.06 points) at a pool of 10".

L3, L4 and L5 are limits to know about. No fix is suggested for them. They are now stated in the summary.

## 5. What could not be checked

- **The other 11 step 3 conditions, and step 4 on the 16 harder conditions,** were not rescored with separate code. They use the same project code, and their reported numbers match the saved notebook output.
- **Which methods are marked as equal to the best, and the clear and weak changes,** were not recomputed from the Drive files. The code was read, and the reported lists were compared with the saved output.
- **The simple methods in step 5b** were not rescored here. Only the three CNNs were.
- **The CNN itself** was not run. Its saved scores are taken as given.
- **Run-to-run variation.** Each CNN is one training run, and the intervals do not cover this.
- **Outside the scope:** how the harder copies are built and how the models are trained. See reviews [A](review_A.md) and [C](review_C.md).
