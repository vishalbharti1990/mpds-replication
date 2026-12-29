# Phase 2 roadmap: which methods survive harder edits?

Dec 26, 2026 · @VISHAL BHARTI

**Progress (Dec 28, 2026):** all steps are finished, and steps 0 to 5b are reviewed. Phase 2 is closed. Results and limits are in the [Phase 2 summary](../phase2_summary.md).

## Goal

Phase 2 finds out which methods still identify the original when the copying gets harder, and why the CNN falls behind.

It is finished when both statements can be completed with evidence:

- “These methods survive key changes, changed notes and partial copies; these do not.”
- “The CNN falls behind mainly because of the duplicates, the training pairs or the picture input.” If the runs cannot separate these, say so.

## Two scores

Every result reports both:

- **Exact window:** the true original must come first.
- **Right song:** any window from the correct song counts. Added after seeing step 1 results.

Both are averaged over ties, with 95% intervals by song.

## Starting point from Phase 1

Edit distance finds the original 96.96% of the time and the CNN 83.26%, a gap of 13.7 points (95% interval 12.0 to 15.4). Phase 2 has to deal with four things Phase 1 left open:

- **Duplicates:** 999 of 5,112 test windows match training music.
- **Easy edits:** copies only delete or rearrange existing notes.
- **One CNN training run:** seed 42, in low precision (bf16).
- **Two differences at once:** the methods differ in what they read and in how they compare.

## Steps at a glance

Only steps 3 and 5 need a GPU. Do not start a step until the one before it has passed its checkpoint.

| Step | Question | GPU | Checkpoint before moving on |
| --- | --- | --- | --- |
| 0. Clean the data | Does the Phase 1 result hold with detected duplicates removed? | No | No matches left between splits or between different test songs, under the match rule below; Phase 1 rule gives 999; at least 200 test songs and 3,000 windows |
| 1. Study the CNN’s mistakes | Does it pick lookalikes? | No | Mistakes counted for both methods |
| 2. Build harder copies | Do the edits do what their labels say? | No | Every copy differs only as its label says; two examples per condition checked by eye |
| 3. Score every method | Who survives which edit? | About 1 hour (A100) | Control condition agrees with the step 0 baseline |
| 4. Vary the pool size | How much does the test change the score? | No | Both methods scored on the same pools |
| 5. Retrain | Do harder training pairs help? | About 4 to 7 hours (A100) | The short test run passes and the forecast is at most 7.5 hours |
| 6. Close out | What can Paper 1 claim? | No | Summary, decision log and commit done |

## Step 0: Clean the data

Remove duplicate songs once, and use the clean data everywhere afterwards. The original data and Phase 1 results stay untouched.

- **Duplicate songs:** at least 50% of the smaller song’s windows match the other song. Counts at 30% and 70% are reported too.
- **Leftover windows:** after whole songs are removed, drop any single window that still matches another split (training first, then test, then validation). Also drop matches between different test songs.
- **Match:** at least 90% similar on notes and lengths or on pitch steps, with 8 or more notes in both windows for both match types. This is deliberately different from Phase 1, which applied the 8-note minimum only to pitch steps. A pitch-step match also needs at least 3 different pitches in both windows (version 2).
- **Song links:** two songs are linked only if at least 2 windows match, as well as 50%.
- **Versions:** version 2 is the main dataset. Version 1, without the 3-pitch rule, is kept as a sensitivity check. The rule was added after seeing version 1 scores, because of false links. It is the last change to the duplicate rule.
- **Check against Phase 1:** run the Phase 1 rule on the original test and training data and confirm it flags 999 windows.
- **Short windows:** report separately any exact matches that remain in windows with fewer than 8 notes.
- **Which copy stays:** training first, then validation, then test. No song changes split, so the current CNN has not trained on any remaining test window that the match rule can detect. Short windows are the exception, reported above.
- **Label check:** count how many “not a copy” training pairs were really the same music.
- **Limit found later:** 122 clean test windows (17 songs) still share a tune with a training song, and this is a low count. Without them the gap is 11.97 instead of 12.24 (exact window) and 2.95 instead of 2.88 (right song).
- **New baseline:** rescore the light edits on the clean test set. Phase 2 scores are compared with this, not with 96.96% and 83.26%.

## Step 1: Study the CNN’s mistakes

Look at every query where the CNN ranked a wrong window first, on the clean test set. Report how many wrong picks come from the same song, how many share four bars with the original, and how similar they are to it. Do the same for edit distance.

The record of this step is in [phase2_step1_plan.md](phase2_step1_plan.md).

Many lookalike picks would support the idea that its training non-copies were too easy.

## Step 2: Build harder copies

Use 1,000 test windows with at least 8 notes, spread as evenly as possible across songs. The same windows are used in all 16 conditions. Only windows where every bar fills 4 beats are used. An edit that is impossible is recorded as skipped, with the reason.

| Condition | Levels | Count |
| --- | --- | --- |
| Control (existing light edits) | 1 | 1 |
| Key change | 2 or 5 semitones | 2 |
| Pitch change | 10%, 25%, 50% of notes | 3 |
| Rhythm change | 10%, 25%, 50% of notes | 3 |
| Time shift | 0.5 or 2 beats later, end cut | 2 |
| Partial copy inside another song, same position | 2, 4, 6 bars | 3 |
| Combined | 5-semitone key change plus 25% pitch change | 1 |
| Partial copy, moved | The same 4 bars and host, at a different bar | 1 |

The time shifts were added after step 1, and the moved partial copy while planning step 2, both before any scoring.

The exact rules are in the [step 2 plan](phase2_step2_plan.md) and the [decision log](../decision_log.md).

## Step 3: Score every method

Each method searches all clean test originals with the 1,000 step 2 queries. The approved plan is in [phase2_step3_plan.md](phase2_step3_plan.md).

- Edit distance on raw notes, on pitch steps and on pitches only
- Combined: the higher of the raw-note and pitch-step edit similarities
- 3-grams on raw notes and on pitch steps
- Best-section matching on notes and on pitch steps
- The current CNN in full precision, unchanged

Edit distance on pitches only and the combined method were added after step 2.

**Main score:** right song for all 16 conditions, with exact window as the second score everywhere. Decided before scoring.

**Control:** the CNN's control scores must match the saved Phase 1 scores before the other conditions are scored.

**Skipped queries:** conditions skip different queries, so also compare them on the queries that have all 16 copies.

**Result (Dec 27, 2026):** no single method survives every edit. Pitch steps survive key changes, raw notes survive changed notes, and best-section matching on notes survives partial copies. The CNN fails on key changes (30.90% and 7.10%, right song), the 2-bar copy (5.01%), the moved 4-bar copy (16.62%) and the combined edit (6.70%). Tables: [Phase 2 summary](../phase2_summary.md).

## Step 4: Vary the pool size

Score pools of 10, 100, 1,000 and all clean test originals, each holding the true original. 20 random draws, with the same pools for every method and smaller pools inside larger ones. Ties are averaged exactly. The approved plan is in [phase2_step4_plan.md](phase2_step4_plan.md).

- **Part A:** light edits, all 3,929 queries: edit distance and the CNN. This is the main result.
- **Part B:** the 16 step 3 conditions, all 9 methods.

This shows how far the choice of test alone can move a result. It uses saved CNN scores and new code; the code behind Phase 1 stays as it is.

**Result (Dec 27, 2026):** on the light edits, there is almost no difference between edit distance and the CNN at a pool of 10, and the edit distance lead grows to 2.88 points with all originals (right song). A pool of 10 can hide a failure: the CNN scores 94.36% on the 2-semitone key change there and 30.90% with all originals. Tables: [Phase 2 summary](../phase2_summary.md).

## Step 5: Retrain, one change at a time

Three models, one seed each (42), all trained in bf16 on clean version 2. The plan is in [phase2_step5_plan.md](phase2_step5_plan.md). It was cut on Dec 27, 2026, before any retraining, because the first draft was too expensive.

| Model | Reads | Copies | Non-copies | Compare with | Tests | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| 1a | Pictures | Light | Random | Current CNN | Clean retrain | Must |
| 1b | Pictures | Light | Half lookalikes | 1a | Easy non-copies | Must |
| 2 | Pictures | Light and harder | Half lookalikes, also with harder edits | 1b | Easy copies | Must |
| 3 | Notes | Light | Random | 1a | Picture input, simple training | Optional |
| 4 | Notes | Light and harder | Half lookalikes | 2 | Picture input, hard training | Optional |

- **Dropped:** model 1 (full precision). The effect of training precision stays untested.
- **Stopping:** after 25 epochs without a lower validation loss, or at epoch 100. Validation pairs are made like each model's training pairs, from clean validation songs.
- **Scoring:** 300 of the step 3 queries on all 16 conditions, in fp32 with TF32 off, against the current CNN and the step 3 methods on the same queries. Main comparisons: control, key_5, partial_4_moved and combined.
- **Order:** 1a, 1b, 2. Each model is trained, scored and saved before the next one starts.
- **Unseen test:** key change and pitch change are never combined in training.
- **Budget:** stop and ask if the forecast goes above 7.5 A100 hours.
- **Seeds:** extra seeds of 1b and 2 are follow-up work, not part of Phase 2 (see step 6). With one seed, results are described as single runs, not as proof of a cause.

**Lookalike non-copies (models 1b, 2 and 4):** taken from different songs only, and never from listed matches. Other sections of the same song are left out, because a repeated section should not be taught as "not a copy".

Models 3 and 4 need a new network and can move to Chapter 2.

**Result (Dec 28, 2026):** 1a, 1b and 2 are trained and scored, one run each. Model 2 is far above 1b on most of the harder edits it trained on (right song: 99.67 against 8.67 on the 5-semitone key change). Its non-copies also use harder edits, so the gap is not only about the copies.

**Step 5b, edits model 2 never trained on:** no measurable gain, and a large loss on the time stretch: all note times stretched by 1.25 against the bar grid, or squeezed by the same factor (23.33 and 25.67 against 84.67 and 67.33 for 1b). The likely reason is that model 2 learned to ignore exact pitch. This is supported, not proven. The plan is in [phase2_step5b_plan.md](phase2_step5b_plan.md), which calls this edit "tempo". Tables and limits: [Phase 2 summary](../phase2_summary.md).

### What to do after step 3

Step 3 fits neither of the first two rows exactly: the CNN collapses on some edits and so does each edit distance version, but on different ones. Decided Dec 27, 2026: run 1a, 1b and 2 with one seed each. The table is the original guide, from before model 1 was dropped.

| If step 3 shows | Then |
| --- | --- |
| The CNN and edit distance both collapse | Run all the “must” models |
| A simple method survives everything | Still run model 1 with three seeds; the rest matter less for Paper 1 |
| The CNN holds up better than edit distance | Check for a bug before spending more GPU time |

## Step 6: Close out

**Finished (Dec 28, 2026).** The reviewed version has the git tag `phase2-reviewed`.

**Follow-up work, not part of Phase 2:** extra seeds of models 1b and 2, to see how much training runs differ. Not started, and it needs a GPU.

Write the Phase 2 summary from saved result files, record the known limits, commit, then update the slides and write-up once.

## Predictions

Write your own before scoring. Claude’s guesses are here for comparison.

| Question | Claude’s guess | Your guess | Result |
| --- | --- | --- | --- |
| CNN on the clean test set | 85 to 87% |  | 85.88% exact window; 96.69% right song |
| Key change | Exact pitches fail; pitch steps barely drop; CNN drops sharply |  | Pitch steps 99.70%. Raw-note edit distance 83 to 86%, other exact-pitch methods 2 to 45%. CNN 30.90% and 7.10% |
| Partial copy | Best-section matching wins; CNN drops sharply |  | On notes it is best or equal (97.47 to 99.55%). CNN 5.01 to 92.54% |
| Wrong labels in training | Well under 1% |  | 0.000415% |

## Risks

- **Too few songs after cleaning.** Below 200 songs or 3,000 windows, stop and decide whether to add unused Lakh songs to the test set only.
- **Broken edits.** Phase 1 found 12 mislabeled copies caused by a silent fallback. The new edit code must fail loudly instead.
- **Training cost.** The time per training run is not confirmed yet. The short test run measures it, and the forecast is updated after each model.
- **One seed.** Differences between the new models may be run-to-run variation.
- **Repeated-note windows.** Some windows repeat one or two notes and may not be real melodies. They are measured, not filtered.
- **Changing rules after seeing scores.** Cutoffs and predictions go in the decision log before each run. One exception is logged: the 3-pitch rule.
- **Training pairs.** No model, including 1a, may use a listed match as a “not a copy” pair.

## Not in Phase 2

Real plagiarism cases belong to Chapter 3, and a new detection method to Chapter 2.
