# Review A: data and copies (steps 0, 2 and 5b)

**Date:** Dec 28, 2026. **Reviewer:** Claude, asked to assume there was a mistake and look for it.

**Scope:** the clean data (step 0), the harder copies (step 2) and the step 5b copies. Main questions: the duplicate rule, the version 2 clean set, and whether the tempo copies are correct.

**Code version:** commit `16af2ca`, plus uncommitted edits to `docs/phase2_summary.md` and `docs/decision_log.md`. Line numbers refer to that state.

**Check notebook:** [review_checks.ipynb](../../notebooks/review_checks.ipynb), cells 0 to 4. It uses no project functions, but reads some saved step 0 files. The user ran it in Colab.

**Update (Dec 28, 2026):** the fixes below are applied. Line numbers and quoted wording refer to the files before the fixes. The corrections are listed in the [decision log](../decision_log.md), last entry.

## Result

- **No reported score was found to be wrong.** The clean baseline (98.12 / 85.88 / 12.24) was repeated with separate code.
- **Two claims need new wording:** "duplicate-free" and "tempo".
- **Some duplicates remain,** but removing the ones found barely changes the gap between edit distance and the CNN.

## 1. Problems and final status

| # | Problem | Severity | Status |
| --- | --- | --- | --- |
| 1 | Some test windows share a tune with a training song | Medium | **Applied: wording and limit.** Real, with a small effect on the baseline |
| 2 | The "tempo" copies do not test a tempo change | High for the claim, no score changes | **Applied: wording** |
| 3 | Clean test windows could match removed training songs | None | **Closed: no effect** |
| 4 | Version 2 could still link songs by accident | Low | **Applied: limit added.** 2 of 446 song links depend on such windows |
| 5 | Smaller points | Low | **Partly applied.** Wording and status lines fixed; the three `dedup.py` points are open, because the code was not changed |

### Problem 1. The duplicate rule misses some shared tunes

- **Where:** windows start every 4 bars ([segment.py:154](../../src/data/segment.py#L154)), and a match needs 90% similarity ([dedup.py:165](../../src/dedup.py#L165)).
- **Why it can happen:** on made-up tunes, an exact copy shifted by 1 bar scored about 75%, and one shifted by 2 bars about 50%. Both are below 90%.
- **Size (cell 2):** 122 of 3,929 clean test windows, from 17 of 262 songs, were found inside a clean training song.
- **Effect on the baseline:** small (see the table in section 2). There is no sign that these tunes helped the current CNN.
- **Effect on step 5:** not tested. Of its 300 queries, 7 are flagged windows and 21 come from flagged songs.
- **Wording affected:** [phase2_summary.md](../phase2_summary.md) lines 11 and 128. The step 0 plan already lists shifted duplicates as a limit (line 254).
- **Limits of this check:**
  - 122 is a low count. The search found 21 of 34 known duplicates, and 414 windows were too short to test.
  - The search finds a tune at any position, so it does not show how many are bar shifts.
  - Of 10 pairs pictured, the reviewer judged 8 clearly the same tune and 2 doubtful (windows 2882 and 28128).
- **User's own check of the 10 pictures (AI-assisted, Dec 28, 2026):** 8 same, 2 doubtful (windows 2882 and 28128), 0 different. Three of the 8 (windows 31101, 37138 and 32610) match for a long stretch and then differ.

### Problem 2. The "tempo" copies are stretched against the beat

- **Where:** `change_tempo` ([unseen_edits.py:57](../../src/unseen_edits.py#L57)) multiplies times that are already in beats.
- **Test:** the same made-up MIDI melody at 100 and 125 BPM gave identical windows through the project's extraction code. A real tempo change therefore has no effect in this data.
- **The copies are built as planned.** All 600 match a separate rebuild (cell 3).
- **Effect:** no score changes. The claim "a large loss on tempo" is not what was tested.
- **Wording affected:** [phase2_summary.md](../phase2_summary.md) lines 446, 448, 454, 455, 462, 471, 475, 477, 481 and 499.

### Problem 3. Test music matching removed training songs (closed: no effect)

- **Where:** rule 4 skips windows that were already removed ([dedup.py:474](../../src/dedup.py#L474)). A test window matching one of the 212 removed training songs would be kept, although the current CNN was trained on those songs.
- **Result (cell 1):** 0 such windows.
- **Control (cell 4):** the same search finds 40 of the 40 test windows that rule 4 dropped, so it does work on the real data.

### Problem 4. Accidental links in version 2

- **Where:** the 3-pitch rule ([dedup.py:227](../../src/dedup.py#L227)) still allows windows that are nearly all one note.
- **Result (cell 1):** 2 of 446 song links depend on windows where one pitch is 70% or more of the notes.
- **Still missing:** a by-eye check of version 2 pairs. The 10-pair check used version 1, as the summary says (line 127). Single windows dropped by accident were not counted.

### Problem 5. Smaller points

None of these is known to change a reported result.

| Where | Point |
| --- | --- |
| [dedup.py:589](../../src/dedup.py#L589) | `verify_clean_data` uses the same `find_matches` it checks. Cell 1 now confirms the result separately |
| [dedup.py:541](../../src/dedup.py#L541), [552](../../src/dedup.py#L552) | `name` is overwritten, so the note in `splits.json` names a parquet file instead of `clean_v2`. Seen in the code only |
| [dedup.py:495](../../src/dedup.py#L495) | Rule 5 counts song sizes again. The plan (line 88) says to use rule 4's order. At most a couple of windows are affected |
| [unseen_edits.py:91](../../src/unseen_edits.py#L91) | Added notes also halve the note that is split. The decision log says so, the summary does not. **Applied: limit added** |
| [decision_log.md:214](../decision_log.md) | Says all 15 sampled links involve one repeated pitch. Line 207 says one or two, which matches the output. **Applied: corrected in a new entry** |
| `CLAUDE.md:5`, `README.md:66`, `docs/roadmap/roadmap.md:5` | The status lines are out of date. **Applied** |

## 2. Final results from cells 0 to 4

**Cell 0.** 51,448 windows loaded, 3,929 of them clean test windows.

**Cell 1: is version 2 clean by its own rule?**

| Check | Result |
| --- | --- |
| Clean test vs clean training | 0 matches |
| Clean test vs clean validation | 0 matches |
| Clean validation vs clean training | 0 matches |
| Clean test vs clean test, different songs | 0 matches |
| Clean test vs removed training songs | 0 windows |
| Song links that need nearly one-note windows | 2 of 446 |

**Cell 2: shared tunes at any position.** A window is flagged when runs of 12 or more equal pitch steps, using at least 4 pitches, cover 75% or more of its notes. These settings were fixed before the run.

| Check | Result |
| --- | --- |
| Flagged clean test windows | 122 of 3,929, from 17 songs |
| Chance level (windows played backwards) | 5 of 3,515 |
| Known duplicates found | 21 of 34 |
| Too short to test | 414 windows |

**Cells 1, 2 and 4: the baseline with and without flagged music.** Expected top-1 in percent, ties averaged. Gaps are edit distance minus the current CNN, in points, with 95% intervals by song.

| Test set | Windows / songs | Score | Edit distance | CNN | Gap |
| --- | --- | --- | --- | --- | --- |
| Version 2 | 3,929 / 262 | Exact window | 98.12 | 85.88 | 12.24 (10.48 to 14.13) |
| | | Right song | 99.58 | 96.69 | 2.88 (2.31 to 3.51) |
| Without the 122 flagged windows | 3,807 / 261 | Exact window | 98.10 | 86.13 | 11.97 (10.27 to 13.89) |
| | | Right song | 99.56 | 96.61 | 2.95 (2.36 to 3.59) |
| Without all 17 flagged songs | 3,600 / 245 | Exact window | 98.06 | 86.06 | 12.01 (10.15 to 14.01) |
| | | Right song | 99.54 | 96.50 | 3.04 (2.43 to 3.74) |

The version 2 intervals differ slightly from the summary (10.53 to 14.15 and 2.30 to 3.50) because the check uses other random draws.

**Cell 3: the tempo copies, 300 queries**

| Check | `tempo_fast` | `tempo_slow` |
| --- | --- | --- |
| Copies that differ from the separate rebuild | 0 of 300 | 0 of 300 |
| Notes cut off | 0.0% | 19.5% |
| Median end, in beats (window = 32) | 25.6 | 32.0 |
| Notes off the sixteenth-note grid, originals | 22% | 22% |
| Notes off the sixteenth-note grid, copies | 83% | 52% |

Scores, right song / exact window. All match the saved step 5b output.

| Method | `tempo_fast` | `tempo_slow` |
| --- | --- | --- |
| Edit distance, raw notes | 12.64 / 11.00 | 8.15 / 4.61 |
| Current CNN | 84.33 / 65.33 | 70.00 / 50.83 |
| Model 1b | 84.67 / 65.17 | 67.33 / 49.67 |
| Model 2 | 23.33 / 12.17 | 25.67 / 13.83 |

**Cell 4: follow-up**

| Check | Result |
| --- | --- |
| Control for cell 1: rule 4 windows found again | 40 of 40 |
| Flagged windows among the 300 step 5 queries | 7 |
| Step 5 queries from flagged songs | 21 |

## 3. Checked and found correct

- **Step 0 numbers:** song and window counts after each rule, the 446 links, both scores with intervals, the random draws and the wrong-label counts match the saved output.
- **Step 0 rules:** the 0.9 cutoff, 8-note minimum, 50% and 2-window rule, and the choice of which song to keep follow the plan.
- **Row order:** the code checks window and song order before using the saved CNN scores.
- **Step 2:** query and host counts, 15,889 built and 111 skipped copies, and the distance table match the output. Impossible edits are skipped and counted, with no silent fallback.
- **Step 5b:** copy counts, the training check, the result tables and all 11 rows of the worst-score table match the output.
- **Rule changes:** the version 2 rule, the right-song score and the methods added after step 2 are all disclosed as added after seeing results.
- **Tests:** the step 0, 2 and 5b tests pass (80, run on a CPU). They include deliberately broken copies and bad clean sets, so they can fail.

## 4. Suggested wording changes (applied)

All three are for [phase2_summary.md](../phase2_summary.md).

1. **Line 11, applied Dec 28, 2026.** Replace "duplicate-free test data" with "test data with the duplicates we could detect removed".
2. **Line 128, applied Dec 28, 2026.** Add: "A later check found 122 test windows (17 songs) that share a tune with a training song. Without them the exact-window gap is 11.97 instead of 12.24. This is a low count."
3. **Step 5b, applied Dec 28, 2026.** Replace "tempo" with "all note times stretched by 1.25 against the bar grid", and say that a real tempo change leaves the windows identical. The lines are listed under problem 2.

## 5. What could not be checked

- **All remaining duplicates.** Reworked versions and windows with 12 or fewer notes are outside the cell 2 search.
- **Shared tunes inside the test set.** Cell 2 compared test with training only.
- **The effect of shared tunes on models 1a, 1b and 2.** They were not rescored without the flagged music.
- **Why model 2 fails on the stretched copies.** The scores were repeated, but the cause was not tested.
- **The project's by-eye pictures.** The reviewer did not judge them again.
- **Whether the saved CNN scores come from the stated weights.** Only the notebook's own PASS lines were seen. Nothing was scored again on a GPU.
- **Most of the Phase 1 part of the decision log.** It was not read.
