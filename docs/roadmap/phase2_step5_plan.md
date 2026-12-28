# Phase 2 step 5 plan: retrain the CNN

Status: **approved Dec 27, 2026, before any retraining.** The checks and the short test run passed. Model 1a is trained and scored (cells 57 to 61). Model 1b is trained and scored (cells 62 to 66). The limit was raised to 9 hours. Model 2 is trained and scored (cells 67 to 71). Numbers marked *assumed* have not been measured. Predictions: not recorded.

**Changed from the first draft** (12 to 20 hours for stage 1 alone): model 1 (full precision) and stage 2 (more seeds) are dropped, training is bf16 only and stops early, each model has its own validation pairs, and scoring uses 300 queries.

## Question

How do clean data, lookalike non-copies and harder copies change what the CNN can find?

| Model | Copies | Non-copies | Compare with | Tests |
| --- | --- | --- | --- | --- |
| 1a | Light | Random | Current CNN | Clean retrain (see the limits) |
| 1b | Light | Half lookalikes | 1a | Easy non-copies |
| 2 | Light and harder, mixed | Half lookalikes | 1b | Easy copies |

One seed each (42), all in bf16. **Order: 1a, then 1b, then 2.** Each model is trained, scored and saved before the next one starts, so the work can stop between models. A saved result does not change the settings of a later model. More seeds are a later decision and not part of this plan.

**Data:** clean version 2. Train: 37,687 windows from 2,398 songs. Validation: 4,317 windows from 274 songs. Test: 3,929 windows from 262 songs.

## 1. Time

**From the logs:** E2 (same network, settings and GPU type, random window split) took 62.2 to 67.8 s per epoch, median 63.9 s, over 80 logged epochs. The current CNN's own log (E1) gives 62.2 to 68.0 s, median 63.9 s, and 1.78 hours in total (cell 50). Scaled to the smaller clean data, expect about **58 s per epoch**.

**A100 hours for all three models:**

| | Stops at epoch 46 | Stops at epoch 66 | Runs all 100 |
| --- | --- | --- | --- |
| Short test run (*assumed*) | 0.3 | 0.3 | 0.3 |
| Training, 3 runs | 2.2 | 3.2 | 4.9 |
| Start-up and saving, 3 runs (*assumed*) | 0.75 | 0.75 | 0.75 |
| Scoring, 3 models | 0.85 | 0.85 | 0.85 |
| **Total** | **4.1** | **5.1** | **6.8** |

- **Epoch 66** is where the current CNN would have stopped, with the same best epoch (41). E2 would have run all 100. Both come from the full logs on Drive (cell 50).
- **Epoch 46** is an early-stop example only. It was first given as E2's stopping point, which was wrong: that used a notebook copy of the log with epochs 27 to 29 missing.
- **Model 2** may be slower, because it makes copies during training. If its epochs take 25% longer (*assumed*), add 0.2 to 0.4 hours. In the worst case that is about 7.2 hours.

**Limit: 7.5 hours.** The forecast is the hours used so far, plus the remaining work at the measured speed with every remaining run going to 100 epochs. It is updated after the test run and after each model. If it is above 7.5, the next cell stops and we decide. **Raised to 9 hours on Dec 28, 2026,** before model 2. During model 2 the forecast is also checked at every save (see the decision log).

## 2. Scoring

- **Queries:** 300 of the 1,000 step 3 queries, the same for all 16 conditions and every method. They are drawn once with seed 42, one per song in turn, from the 921 queries that have all 16 copies, and saved before training.
- **Search:** all 3,929 clean test originals.
- **Precision:** fp32 with TF32 off.
- **Time:** about 17 minutes per model (4,800 copies at the measured 211 s per 1,000). The current CNN and the step 3 methods need no new scoring; their saved results are filtered to the same 300 queries.
- **Scores:** right song (main) and exact window, expected top-1, with 95% intervals by song (2,000 resamples, seed 42). Gaps use the same queries and resampled songs.
- **Main comparisons,** right song: control (light edits), key_5, partial_4_moved and combined, for 1b against 1a and 2 against 1b. The other 12 conditions are secondary.
- Models are scored only after their training has finished. No test score is used to change a model.

**What 300 queries can show:** intervals are wider than in step 3. As a rough guide, before allowing for songs, about ±6 points near 50% and ±2 points near 97%. Small differences on the light edits will not be visible. All tables say "300 queries", since the numbers will differ slightly from step 3. The 921 leave out some windows with few notes per bar, so the 300 do too.

## 3. Lookalike non-copies (models 1b and 2)

Found once, on the CPU, before training:

1. Compare every training window with every training window from a different song, by version A edit similarity (pitch and length, rests kept).
2. Leave out:
   - listed matches in `results/phase2/step0_v2/matches.parquet`;
   - all windows of two songs that share even one listed match;
   - windows with fewer than 8 notes or fewer than 3 different pitches, which the match list does not fully cover;
   - pairs 80% or more similar on version A, version B or pitch steps, because they may still be the same tune.
3. Keep the 20 most similar windows left for each training window.

**Share: 50% of non-copies.** Each window gets one non-copy per epoch. Half the time it is one of its 20 lookalikes, picked at random; otherwise it is a random window from another song, never a listed match. A window without lookalikes always gets a random one. The real share is saved.

The other song's window is shown as its original or its copy, with a 50% chance each, as in the original training. Models 1b and 2 use the same lookalikes and the same draws.

The same steps, on validation songs only, give the validation lookalikes.

**Before training,** the notebook shows how similar the lookalikes are, how many windows have none, how often the most-used one appears, and 20 example pairs. If they look like the same tune, stop.

### Changing this rule (Dec 27, 2026, before any training)

Cell 51 showed two problems. All 10 of the closest pairs looked like the same tune under another song ID, at 74 to 79% similarity. And half of all lookalikes were below 23%, so many are barely alike. The rule above is therefore replaced once, in this order:

1. **Examples (cell 51b).** 5 random song pairs at each level from 75-80% down to 45-50%, shown by their most similar windows. A song pair's level is its highest similarity on raw notes, pitches only or pitch steps. The user marks the same tunes.
2. **Cutoff.** The lower edge of the lowest level with a marked same tune.
3. **Song pairs.** Two songs at or above the cutoff on **any** of the three measures are never lookalikes for each other. Pitch steps catch the same tune in another key. Song pairs with a listed match stay left out.
4. **How lookalikes are found (cell 51c).** Three ways: raw notes, pitches only, and picture overlap (the step 1 measure). The current CNN scores the same 1,000 training windows with one of their 20 lookalikes under each way, and with a random window. The way with the most pairs taken for copies (score above 0) wins; an exact tie goes to the higher median score. If the 95% interval of the gap includes zero, that is reported.
5. The cutoff and the way are logged before training, and are not changed after any test score.

Cell 51b also counts the training windows that keep enough lookalikes, and the training and test songs that look alike below 90%. That last count is a report only: the clean dataset and earlier results stay as they are.

**Cutoff: 65%,** decided before cell 51c. A5 (75-80%) and B1 (70-75%) were marked as the same tune, so step 2 gives 70%. The user lowered it by one level as a margin, because 5 examples per level are too few to rule out same tunes just below. **Way: picture overlap.** The current CNN took 7.3% of its pairs for copies, against 6.2% for pitches only, 2.3% for raw notes and 0.0% for random windows. The gap to pitches only is not clear (1.1 points, -0.99 to 3.15). Everything else in section 3 stays: 20 lookalikes per window, 50% of non-copies, and the same steps for validation.

**Limits:** 5 examples per level can miss a same tune. The CNN used to choose was trained on these same songs, so its mistakes may be rarer here than on new ones.

## 4. Harder copies (model 2)

Each time a training window is used, a new copy is drawn. The draw depends only on the seed, epoch and window, so a resumed run makes the same copies.

| Kind | Share | Random amount | Levels in the test |
| --- | --- | --- | --- |
| Light (existing copy) | 25% | As it is | As it is |
| Key change | 15% | 1 to 7 semitones, up or down | 2, 5 |
| Pitch change | 10% | 5 to 60% of notes, each by 1 to 6 semitones | 10, 25, 50% of notes, by 1 to 4 |
| Rhythm change | 10% | 5 to 60% of notes, each 0.5 to 2 times as long | 10, 25, 50% of notes, 0.5, 1.5 or 2 times |
| Time shift | 10% | 0.1 to 4 beats later, in steps of 0.1 | 0.5, 2 |
| Partial copy | 20% | 2 to 6 bars, from any bar; half in the same place, half moved | 2, 4, 6 bars; moved for 4 |
| Two edits | 10% | A key change plus a rhythm change, time shift or partial copy, equally likely | None |

- **Key change and pitch change are never used together,** in training or validation. The combined edit in the test (5 semitones plus 25% of pitches) stays unseen. A unit test and a count of every copy made check this.
- **Key change plus partial copy:** only the copied bars change key, not the host.
- **Host windows** come from **training songs only**, from a different song than the window and than the other side of the pair, and never from a song that shares a listed match with either. Hosts have 8 or more notes and every bar filled.
- **A host song is never the "not a copy" example** for its partial copy. The non-copy is drawn first, and the host is then chosen from other songs, so models 1b and 2 keep the same non-copies.
- **Partial copies** have at least 2 notes per copied bar on average, and at least one host note outside them.
- **Short or uneven windows:** fewer than 8 notes gets only light copies or key changes. Uneven bars get no rhythm change, time shift or partial copy.
- **When a kind is not allowed,** the other shares are scaled up to fill the gap. The real shares are saved.
- **Impossible edits:** draw a new amount, up to 20 times, then a new kind. Every redraw is counted, and the label is always the edit really made.
- **Non-copies too:** when a non-copy shows the other song's *copy*, it is made with the same recipe. Otherwise model 2 could learn "looks edited, so it is a copy".

## 5. Stopping and choosing the best epoch

**Same rule for every model:**

- After each epoch, measure the loss on that model's fixed validation pairs.
- **Best epoch:** the lowest validation loss. On a tie, the earliest.
- **Stop** when there has been no new lowest loss for 25 epochs in a row, or at epoch 100.
- The test set is never used.

**Validation pairs** are made the same way as the model's training pairs, from the 274 clean validation songs. They are drawn once and stay fixed.

| Model | Validation copies | Validation non-copies |
| --- | --- | --- |
| 1a | Light | Random |
| 1b | Light | Half lookalikes |
| 2 | The section 4 mix, hosts from validation songs | Half lookalikes, copies made with the same mix |

- Hosts for model 2's validation copies leave out the 1,000 validation windows that step 2 used in the test copies.
- Validation losses cannot be compared between models, because the pairs differ in difficulty.

**Known effect of stopping early:** the validation loss is noisy. Even so, on the full logs (cell 50) the rule keeps the same best epoch for both earlier runs: 41 for the current CNN, which would have stopped at 66, and 82 for E2, which would have run all 100. A new run could still stop too early.

## 6. What stays the same and what changes

**Same as the original, for every model:** network, pictures, bf16 with TF32 on, Adam (learning rate 0.0003, weight decay 0.00006), loss, batches of 32 copies and 32 non-copies, new non-copies each epoch, songs in each split, seed 42, and lowest validation loss.

**Changed for every model:** clean version 2 data, listed matches never used as non-copies, stopping after 25 epochs without improvement, and safer saving.

| Model | One change |
| --- | --- |
| 1a | Only the changes above |
| 1b | 1a, with half of the non-copies as lookalikes |
| 2 | 1b, with copies drawn from the section 4 mix |

The validation pairs change with the training pairs. All three models start from the same weights and see the windows in the same order. `src/train.py` and `src/data/pairs.py` stay unchanged; new code goes in new files.

## 7. Short test run

**CPU, free:** print the E1 log and apply the stopping rule to it; run the unit tests; build the lookalikes and show 20 examples (the 10 closest and 10 random); show example copies of each kind; choose the 300 queries; check Drive space.

**A100, about 20 minutes (*assumed*):**

| Check | Pass if |
| --- | --- |
| Learning | On 640 training windows for 20 epochs, the last training loss is at most 85% of the first, for all three models. The limit was loosened from 70% before any real run, after a dry run on made-up data: model 2's loss falls more slowly because its copies are new every epoch |
| Resume | 4 epochs in one go match 2, a restart, then 2 more: same pairs and pictures exactly, losses within 0.001. Uses model 2, with repeatable GPU settings for this check only |
| Stopping | The rule stops at the right epoch, also after a restart (unit tests on the CPU) |
| Broken save | A half-written checkpoint is detected and the previous one is used |
| Speed | One full epoch, with validation, for models 1b and 2; and one full checkpoint saved to Drive |
| Scoring | A test checkpoint can be saved, loaded and scored in fp32 on **validation** windows |
| Old files | Checksums of the original files and steps 0 to 4 are unchanged |

Then the forecast is updated and I wait for an OK before training 1a.

## 8. Resuming and saving

- **Every 5 epochs:** save the weights, optimizer, random states, history, best weights so far, and run settings. A disconnect loses at most 5 epochs, about 5 minutes.
- **To resume:** run the same cell again. A finished run is skipped.
- **Two save slots:** each save goes to the older slot and is checked, so the previous one stays usable.
- **Best weights** are held in memory and saved just before each checkpoint, also in two slots. The checkpoint names the best epoch it belongs with, so the two always match.
- **Wrong settings or GPU type:** the run stops.
- **Scoring** saves after each condition.

**Deleting full checkpoints:** only for a new run that has finished, and only after its best weights load and give the saved validation loss again (within 0.001). The delete code works only inside `checkpoints/phase2_step5/` and never deletes best weights. **`checkpoints/e1_seed42/` is never touched.**

**Drive space:** about 20 GB at the peak (*estimated*: 1.6 GB per set of weights, 4.9 GB per full checkpoint). Deleted files may stay in the Drive trash and count toward the quota. Free space is checked before each run.

**Where things go:** `checkpoints/phase2_step5/<model>_seed42/` and `results/phase2/step5/`.

## Limits

- **One seed per model.** A gap may be run-to-run variation, which the intervals do not cover. Results are described as single runs, not as proof of a cause.
- **1a against the current CNN** mixes clean data, early stopping and different batches. It shows whether a clean retrain lands close, not what the duplicates did.
- **Precision during training is no longer tested.** Neither is the picture input.
- **Lookalikes** come from different songs, while 77.89% of the current CNN's mistakes are from the same song. They do not target those directly.
- **Model 2** trains on the kinds of edits in the test. A gain there shows that training on an edit helps with that edit. The combined edit is an unseen *combination*, but model 2 has seen both of its parts.
- **Synthetic copies only.**

## Approved details

1. The 300 queries come from the 921 that have all 16 copies.
2. The 7.5-hour forecast assumes that remaining runs go to 100 epochs, so it may stop us early.
3. Approval changed four things: patience from 15 to 25 epochs, the main comparisons from two to four, the limit from 7 to 7.5 hours, and the host-song rule was added.
