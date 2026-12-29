# Review C: training (step 5, models 1a, 1b and 2)

**Date:** Dec 28, 2026. **Reviewer:** Claude, asked not to assume the results were right or wrong.

**Scope:** the training pairs, training runs and scores of models 1a, 1b and 2. Main question: is there a bug behind model 2's low score on the time-stretched copies (`tempo_fast` and `tempo_slow`)?

**Code version:** commit `16af2ca`, plus uncommitted edits to `docs/phase2_summary.md` and `docs/decision_log.md`. Line numbers refer to that state.

**Check notebook:** [review_checks_C.ipynb](../../notebooks/review_checks_C.ipynb), cells 0 to 5. CPU only, no project code imported. The user ran it in Colab. All cells finished without errors, with 43 OK lines and no PROBLEM lines.

**Update (Dec 28, 2026):** the fixes below are applied. Line numbers and quoted wording refer to the files before the fixes. The corrections are listed in the [decision log](../decision_log.md), last entry.

## Result

- **No bug was found, and no reported score was found to be wrong.**
- **The time-stretch failure is real.** The best-supported cause is that model 2 learned to ignore exact pitch. This is not proven.
- **Applied:** two wording fixes and two added limits. Each model still has only one training run.

## 1. Problems and final status

Confidence means how sure the reviewer is that the problem is real.

| # | Problem | Severity | Status | Confidence |
| --- | --- | --- | --- | --- |
| 1 | "Tempo" is the wrong name for the edit | Medium, for the claim. No score changes | **Applied: wording** | High |
| 2 | The summary hides that model 2's non-copies also use harder edits | Low | **Applied: wording** | High |
| 3 | Some test songs resemble training songs | Low | **Applied: limit added** | High on the counts, low on the effect |
| 4 | Validation windows used inside test copies also helped choose the best epoch | Low | **Applied: limit added** | High |
| 5 | Random non-copies can come from songs that are too similar | Low (first rated medium) | **Closed: negligible** | High |
| 6 | Model 2's training log is not in the saved notebook | Low | **Closed: confirmed from Drive** | High |
| 7 | 2 test windows are identical to a training window | Low | **Closed: too few to matter** | High on the count |

### Problem 1. "Tempo" is the wrong name

- **Where:** `change_tempo` ([unseen_edits.py:57](../../src/unseen_edits.py#L57)) multiplies times that are already in beats. The wording is in [phase2_summary.md](../phase2_summary.md) lines 446, 448, 454, 455, 462, 471, 475, 477, 481 and 499.
- **Evidence:** windows are stored in beats, so a real tempo change leaves the picture the same. The edit stretches or squeezes the notes against the bar lines.
- **Effect:** the scores stand, but "a large loss on tempo" describes something that was not tested.

### Problem 2. Model 2's non-copies also differ from 1b's

- **Where:** the summary says "As 1b" ([phase2_summary.md:416](../phase2_summary.md)). The code is [hard_pairs.py:461-463](../../src/hard_pairs.py#L461-L463).
- **Evidence:** the partner songs are the same. When a non-copy shows a copy of the other song, model 2 uses the harder recipe and 1b uses a light copy. The step 5 plan says so (line 111).
- **Effect:** the gap between model 2 and 1b is not only about the copies. About 27% of model 2's lookalikes are moved in key, time or bars, so they may be easier to reject. This is an estimate from the planned shares, not a count.

### Problem 3. Some test songs resemble training songs

- **Where:** `phase2_step5_lookalikes.ipynb`, cell 51b, part 5. The counts are not in the summary.
- **Evidence:** 18 of 262 test songs have a window at least 85% similar to a training window, and 41 have one at 80% or more.
- **Effect:** it could raise the scores of all three models a little. This was not measured.

### Problem 4. Validation windows inside the test copies

- **Where:** [step5_checks.py:35-37](../../src/step5_checks.py#L35-L37). These windows are barred as validation hosts, but they stay in the validation pairs.
- **Evidence (cell 1):** all 300 host windows inside the test's partial copies come from validation songs, so they helped choose the best epoch.
- **Effect:** probably very small, and the same for all three models. They are not test songs.

### Problem 5. Random non-copies from similar songs (closed: negligible)

- **Where:** [hard_pairs.py:435-439](../../src/hard_pairs.py#L435-L439) rejects only the same song and listed window matches. The 65% song rule and the listed-match song rule apply to lookalikes only. `check_epoch` ([hard_pairs.py:514-518](../../src/hard_pairs.py#L514-L518)) does not test random pairs for this. The plan allows it, so the code follows the plan.
- **Evidence (cell 2, best epoch of each model):**

| Non-copies | Pairs | From songs with a listed match | From song pairs at 65% or more | The two windows at 65% or more | The two windows at 80% or more |
| --- | --- | --- | --- | --- | --- |
| 1a, random | 37,687 | 2 | 571 | 13 | 1 |
| 1b, random | 19,996 | 1 | 322 | 11 | 2 |
| 1b, lookalikes | 17,691 | 0 | 0 | 0 | 0 |

- **Effect:** at most a few wrong labels per epoch.
- **Correction:** the reviewer's first estimates (about 300 and 160 song pairs) were too low by about half.

### Problem 6. Model 2's log (closed: confirmed)

- **Where:** `phase2.ipynb`, cell 68, shows only "finished earlier".
- **Evidence (cell 1):** the saved log on Drive has 89 epochs, with the best at 64, and follows the same rule as the others.

### Problem 7. Two identical windows (closed: too few to matter)

- **Evidence (cell 1):** 2 of 3,929 test windows have exactly the same notes and rests as a training window. None match a validation window.
- **Likely reason, not confirmed:** they are among the 14 short exact matches already listed as a limit ([phase2_summary.md:126](../phase2_summary.md)).

## 2. Final results from the notebook cells

**Cell 0.** Training 37,687 windows from 2,398 songs, validation 4,317 from 274, test 3,929 from 262. 300 queries.

**Cell 1: leaks and stopping rule**

- Training, validation and test share no window and no song.
- Lookalikes stay inside their own split and never come from the same song or a song with a listed match.
- 1b and 2 had the same number of lookalikes in each of the first 82 epochs.
- In every model, the validation pairs stayed fixed and the training pairs changed every epoch.

| Model | Epochs run | Best epoch | Best validation loss | Training loss, first and last epoch |
| --- | --- | --- | --- | --- |
| 1a | 97 | 72 | 0.0083 | 0.0284, 0.0032 |
| 1b | 82 | 57 | 0.0145 | 0.0692, 0.0056 |
| 2 | 89 | 64 | 0.1084 | 0.2939, 0.0850 |

Validation losses cannot be compared between models, because their pairs differ.

Model 2's copies over all epochs:

| | Light | Key | Pitch | Rhythm | Shift | Partial | Two edits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Real share | 26.8% | 16.1% | 9.6% | 9.5% | 9.5% | 18.9% | 9.5% |
| Planned | 25% | 15% | 10% | 10% | 10% | 20% | 10% |

**Cell 2: were the planned pairs and pictures used?** Yes, in all six sets rebuilt: the validation pairs, epoch 1 and the best epoch, for both 1a and 1b. The saved fingerprints match, down to the pixel. The non-copy counts are under problem 5.

**Cell 3: copies and scores.** All 1,200 rebuilt copies (300 in each of 4 conditions) match the saved ones. All eight scores match the reported ones. Right song in percent, with 95% intervals by song:

| Condition | 1b | Model 2 | Model 2 minus 1b |
| --- | --- | --- | --- |
| `key_5` | 8.67 | 99.67 | +91.00 (+87.42 to +94.08) |
| `partial_4_moved` | 11.67 | 72.67 | +61.00 (+55.02 to +66.67) |
| `tempo_fast` | 84.67 | 23.33 | -61.33 (-67.36 to -54.95) |
| `tempo_slow` | 67.33 | 25.67 | -41.67 (-48.37 to -34.67) |

The intervals differ slightly from the summary because the check uses other random draws.

More detail on the stretched copies:

| | `tempo_fast`, 1b | `tempo_fast`, model 2 | `tempo_slow`, 1b | `tempo_slow`, model 2 |
| --- | --- | --- | --- | --- |
| Median rank of the right song | 1 | 8 | 1 | 6 |
| Right song in the top 10 | 97% | 56% | 88% | 59% |
| Median score, true original | +5.7 | +1.7 | +0.6 | +1.2 |
| Median score, best wrong song | +2.7 | +4.1 | -0.6 | +3.8 |
| Wrong answers: median distance in middle pitch, semitones | 2 | 3 | 2 | 3 |
| Wrong answers more than 4 semitones away | 15% | 30% | 18% | 37% |

**Cell 4: simple searches without a CNN.** Right song in percent, 100 queries against 3,929 originals:

| Search | `tempo_fast` | `tempo_slow` | `key_5` |
| --- | --- | --- | --- |
| Pitches used, no timing | 100.0 | 90.0 | 1.0 |
| Same place, same key | 26.0 | 25.0 | 4.0 |
| Same place, any key (up to 7) | 9.0 | 6.0 | 100.0 |
| Note starts only | 1.0 | 0.0 | 99.1 |

**Cell 5: the saved weights in separately written network code.** It repeats 12,000 saved scores of models 2 and 1b. The largest difference is 0.00003.

Right song in percent, for 30 queries among only 100 candidates. These are higher than in the full search, and small drops could be hidden:

| Edit | Model 2 | 1b | 1a |
| --- | --- | --- | --- |
| Times x 0.8 (`tempo_fast`) | 50 | 97 | 97 |
| Times x 0.9 | 100 | 100 | 100 |
| Times x 0.95 | 100 | 100 | 100 |
| Times x 0.98 | 100 | 100 | 100 |
| Times x 1.02 | 100 | 100 | 100 |
| Times x 1.05 | 100 | 100 | 100 |
| Times x 1.1 | 97 | 100 | 100 |
| Times x 1.25 (`tempo_slow`) | 70 | 93 | 97 |
| Last 6.4 beats empty, no stretch | 100 | 97 | 97 |
| 5 semitones up | 100 | 43 | 10 |

Median score of the true original (above 0 means "copy"):

| Edit | Model 2 | 1b | 1a |
| --- | --- | --- | --- |
| Times x 0.8 | +2.4 | +6.2 | +7.8 |
| Times x 0.9 | +7.4 | +9.9 | +9.3 |
| Times x 0.95 | +8.9 | +10.1 | +9.8 |
| Times x 0.98 | +10.7 | +11.2 | +11.0 |
| Times x 1.02 | +11.0 | +11.0 | +10.8 |
| Times x 1.05 | +8.6 | +9.2 | +9.1 |
| Times x 1.1 | +8.2 | +8.0 | +8.1 |
| Times x 1.25 | +1.9 | +1.4 | +6.0 |
| Last 6.4 beats empty, no stretch | +7.8 | +7.1 | +6.9 |
| 5 semitones up | +11.4 | -8.0 | -8.7 |

## 3. Checked and found correct

- **Same setup:** the pair, picture and network code did not change in git between the three runs. Before model 2, the training loop gained only a longer hour limit and a time monitor.
- **Fresh weights:** the seed is reset just before each network is built ([retrain.py:238](../../src/retrain.py#L238)). Every log starts at epoch 1.
- **No test songs in training:** the loader refuses the test split ([hard_pairs.py:127](../../src/hard_pairs.py#L127)), and cell 1 confirms the splits.
- **Best epoch:** chosen from validation loss only, by the same rule for all three models.
- **Listed matches and hosts:** a listed match is never a non-copy. A partial copy's host song is never either song of the pair.
- **Model 2's copies:** the kinds, ranges and shares match the plan. Key and pitch changes are never combined.
- **Pictures:** training and scoring use the same drawing function and scaling. Training runs in bf16 and scoring in fp32, as planned.
- **Reported numbers:** the step 5 and 5b scores and intervals in the summary and decision log match the saved notebook output.
- **Rule changes:** those found are disclosed, including the 15-point rule (set after 1a) and the 65% cutoff. The step 5b rules were committed about 3 hours before its results.
- **Tests:** the 84 tests for this scope pass on a CPU. The check notebook also reported a problem when given deliberately broken made-up data.
- **Second check:** [review_checks_B.ipynb](../../notebooks/review_checks_B.ipynb), cell 3, also repeats the step 5b right-song scores. It finds that the saved scores of models 2 and 1b were not swapped.

## 4. The time-stretch question

**Question:** the edits called "tempo" stretch note times by 1.25 against the bar lines. Model 2 scores 23 to 26%, and 1b 67 to 85%. Is this a bug?

**Answer: no bug was found.** Confidence is high for the copies and the scoring. It is fairly high for training, because model 2's own training pairs were not rebuilt.

**Evidence against a bug**

- **Copies:** all 600 stretched copies match a separate rebuild.
- **Scoring:** separate network code repeats the saved scores, and the scores give the reported percentages.
- **Weights:** the same model 2 weights score 90 to 100% on the other four step 5b edits.
- **Training:** the step 5b check found no stretched copy in training, so model 2 never saw this edit. No way was found for a stretched copy to be labelled "not a copy".

**Explanations.** The rules for reading cells 4 and 5 were written before the run.

| Explanation | Verdict | Evidence for | Evidence against, or missing |
| --- | --- | --- | --- |
| Model 2 learned to ignore exact pitch | **Supported, not proven** | About 25% of its copies change key, and it scores 99.67% on `key_5`. Pitches alone find 100% and 90% of the stretched copies. Allowing any key cuts the overlap search from about 25% to 6-9%. Its wrong answers are further away in pitch than 1b's | Cell 4 shows what information is left, not what the network uses. The wrong answers come from different sets of queries. No model was trained without key changes |
| It needs exact timing | **Not supported in the planned test** | It fails at 20-25%, and its scores for the true original fall a little faster than 1b's when the copy is squeezed. It is weaker on `remove`, which shifts later notes (89.37 against 93.70) | 100% at x 0.9, 0.95 and 1.05, and 97% at x 1.1. The test had only 100 candidates, so a small weakness could be hidden |
| The empty end of the faster copy | **Ruled out as the main cause** | None | 100% with the end emptied. The slower copy has no added gap and fails too |
| Chance between training runs | **Unlikely** | Model 2 has one run. 1a and 1b differ by 25.67 points on `key_2` | The gaps here are 61 and 42 points. 1b and the current CNN score almost the same (84.67 and 84.33; 67.33 and 70.00). 1a matches 1b in the small test |
| Fewer light copies in training | **Not tested** | `remove` copies fall from about 25% to about 7% of the copies. Model 2 is weaker on `remove` | It needs retraining |
| A bug in the copies or scoring | **Ruled out for the scores checked** | None | See the list above |

**What seems to happen:** on `tempo_slow`, model 2 scores the true original about as high as 1b does (+1.2 against +0.6). Its best wrong song scores much higher (+3.8 against -0.6). So it still sees some likeness, but too many other songs look alike to it. Scores from different models are not on exactly the same scale, so this is a description, not a proof.

**A safe claim:** "Training on harder copies greatly improved most of the edits it was trained on, but made the model much worse at large time stretches (one run per model)."

**Checks that would settle more (not written, and they need a GPU):**

| Check | What it answers | Rough GPU time |
| --- | --- | --- |
| Retrain model 2 without key changes | Is ignoring pitch the cause? | 2 hours, with scoring |
| A second seed for 1b and 2 | How much do runs differ? | 2 to 2.5 hours each |
| Score 1a on both stretches in the full search | Does 1a match 1b there too? | 5 minutes |

## 5. Suggested wording changes (applied)

All are for [phase2_summary.md](../phase2_summary.md).

1. **Lines 446, 448, 454, 455, 462, 471, 475, 477, 481 and 499, applied Dec 28, 2026.** Replace "tempo" with "time stretch against the bar lines". Add once: "Windows are stored in beats, so a real tempo change leaves them the same."
2. **Line 448, applied Dec 28, 2026.** Replace with: "There was no measurable gain on the unseen edits, and a large loss when note times were stretched by 1.25 against the bar lines."
3. **Line 416, applied Dec 28, 2026.** Replace "As 1b" with "Same partner songs as 1b, but when a non-copy shows a copy, it uses the harder edits too".
4. **Line 462, applied Dec 28, 2026.** Replace "The cause of the tempo loss was not tested" with: "The cause of the time-stretch loss is not proven. Later checks found no bug, and suggest that model 2 learned to ignore exact pitch."
5. **Limits, after line 512, applied Dec 28, 2026.** Add: "18 of the 262 test songs have a window at least 85% similar to a training window (41 at 80% or more). The effect on the scores was not measured."
6. **Limits, after line 512, applied Dec 28, 2026.** Add: "The 300 validation windows used as hosts in the test's partial copies were also used to choose the best epoch, for all three models."

**Light edits:** model 2 is 1.12 points below 1b on right song (96.05 against 97.17). This is under the project's 15-point line for a single run, so it should not be called a real cost. The summary already handles this correctly, so it needs no change.

## 6. What could not be checked

- **Run-to-run variation.** Each model has one training run.
- **The cause of the time-stretch failure.** The evidence supports one explanation but does not prove it.
- **Model 2's own training pairs.** The code, copy counts and log were checked, but its pairs and pictures were not rebuilt. For 1a and 1b, only the sets listed under cell 2 were rebuilt.
- **The code on Drive during model 2's run.** For 1a and 1b, the matching fingerprints show that the planned pairs were used. Model 2 has no such check.
- **1a on the stretched copies in the full search.** It was tested only on 30 queries and 100 candidates.
- **Conditions outside cell 3.** Their reported numbers were compared with saved output, but this notebook did not rebuild their copies.
- **The effect of similar songs (problem 3) on the scores.** No model was scored without them.
