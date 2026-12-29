# Phase 2 step 5b plan: edits model 2 never trained on

Status: **complete.** Approved Dec 28, 2026, before building or scoring; results are in the decision log. Predictions: not recorded. All definitions and reading rules are in the [decision log](../decision_log.md) under step 5b.

## Question

Step 5 showed large gains for model 2, but on the kinds of edits it had trained on. Do they carry over to other edits?

## Conditions

| # | Condition | In model 2's training? |
| --- | --- | --- |
| 1 | `tempo_fast`: the melody 1.25 times faster | No |
| 2 | `tempo_slow`: the melody 1.25 times slower, cut at 8 bars | No |
| 3 | `added_10`: 10% extra notes, original notes keep their start | No |
| 4 | `added_25`: 25% extra notes | No |
| 5 | `octave_25`: 25% of notes moved an octave | Not as an edit. The light `switch` edit can cause a few by chance |
| 6 | `partial_4_key_5`: 4 bars in a host, moved 5 semitones | **Yes** (key plus partial) |

Model 1b and the current CNN trained on light copies only, so all six are new to them.

## Reading the results

| Model 2 against 1b, right song | Reading |
| --- | --- |
| 15 points or more above, interval leaves out zero | Carries over |
| 1b above 85 | No room to show a gain |
| 15 points or more below | Flagged |
| Otherwise | No clear gain |

| Model 2's own right song | Reading |
| --- | --- |
| 85 or more | Handles it |
| 50 to 85 | Partly |
| Below 50 | Fails |

## Code and cells

`src/unseen_edits.py`, `src/light_edits.py`, `tests/test_phase2_step5b.py`, `notebooks/phase2.ipynb`. Outputs: `results/phase2/step5b/`.

| Cell | Where | What it does |
| --- | --- | --- |
| 72 | CPU, and again on the A100 | Setup, tests, checksums of earlier files |
| 73 | CPU | Looks for these edits in the real training copies |
| 74 | CPU | Builds the copies and checks each one separately |
| 75 | CPU | Two examples per condition, to check by eye before scoring |
| 76 | CPU | Scores the 8 simple methods |
| 77 | A100 | Repeats saved scores, then scores the three CNNs |
| 78 | A100 | Scores model 2 and 1b on all 3,929 light-edit queries |
| 79 | CPU or A100 | Results of the six conditions |
| 80 | CPU or A100 | Results of the light edits, and a check that earlier files are unchanged |

## Added before any cell was run: all light edits

Model 2 and 1b on all 3,929 light-edit queries of the clean test set, next to the current CNN and edit distance (version A), overall and by edit type. A100 forecast for all of step 5b: about 9.1 hours in total, limit 9.5.

## Limits

- `tempo_fast` leaves the end empty. In real music the next bars would fill it.
- Methods that ignore note lengths see no change in `tempo_fast`, so it is an easy case for them.
- `added` and `octave` keep every note's start, a good case for the CNN.
- Synthetic copies and one training run per model.
