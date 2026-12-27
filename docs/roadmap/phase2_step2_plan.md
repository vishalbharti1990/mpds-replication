# Phase 2 step 2 plan: build the harder copies

Dec 26, 2026 · Status: **complete.** This record was written after the step was run, from the approved plan and the [decision log](../decision_log.md).

## Question

Do the harder edits do what their labels say, so that step 3 can score them?

## Scope

- 1,000 queries from the clean version 2 test set, used in all 16 conditions.
- CPU only. No CNN scoring. The clean data and earlier results are not changed.

## Which windows are used

- **Queries:** 8 or more notes, every bar filling 4 beats (within 0.05), and none of the 10 known mislabeled copies. One per song in turn, seed 42. Fewer than 1,000: stop and report what the 4-beat rule removed.
- **Hosts** (for partial copies): version 2 validation windows under the same rules, each used once.

## The 16 conditions

| # | Condition | Rule |
| --- | --- | --- |
| 1 | Control | The existing light-edit copy, as it is. `remove` copies are shorter than 8 bars |
| 2-3 | Key change, 2 or 5 semitones | One random direction per query, the same for both when both fit in 0-127 |
| 4-6 | Pitch change, 10, 25, 50% of notes | Each changed note moves 1-4 semitones, up or down |
| 7-9 | Rhythm change, 10, 25, 50% of notes | A note becomes 0.5, 1.5 or 2 times as long, by at least 0.1 beat. The next unchosen element absorbs the difference |
| 10-11 | Time shift, 0.5 or 2 beats | One rest added at the start, end cut at 8 bars |
| 12-14 | Partial copy, 2, 4, 6 bars | Bars placed in a host at their original position. At least 2 notes per copied bar on average. The host keeps notes outside them |
| 15 | Combined | Condition 3 plus condition 5, with the same direction, notes and shifts |
| 16 | Partial copy, moved | The same 4 bars and host as condition 13, at a different random bar |

- **Levels are nested:** the 10% notes are among the 25%, which are among the 50%. The 2 copied bars are inside the 4, inside the 6. Counts are rounded, with at least 1 note.
- **Rhythm side effects:** a note that directly follows a changed one starts earlier or later but ends in place. It is recorded as absorbing. A change that does not fit is passed over for another note.
- **No fallbacks:** an impossible edit is recorded as skipped, with the reason.
- **Randomness:** each query and edit type has its own seed, so changing one edit cannot change another.

The time shifts were added after step 1. Condition 16 was added when this plan was approved. Both came before any scoring.

## Checks and reports

- A separate checker rebuilds each copy from the original and its saved change list. Any mismatch stops the notebook.
- Per condition: built and skipped with reasons, and queries with 1-2 different pitches.
- Edit distance (raw notes and pitch steps) to the original and to the closest window of a wrong song. This shows which conditions are impossible, not just hard. It comes close to edit distance's step 3 score, so the conditions are not changed after seeing it.
- Copies that give the CNN exactly the same picture as the original.
- 2 random examples per condition as piano rolls, checked by eye. Partial copies mark which bars came from the original and which from the host.

Predictions: not recorded.

## Code and cells

`src/harder_copies.py`, `tests/test_phase2_step2.py`, `notebooks/phase2.ipynb`.

| Cell | What it does |
| --- | --- |
| 30 | Setup, tests, checksums of earlier files |
| 31 | Picks the queries and hosts. Stops if there are too few |
| 32 | Builds the 16 conditions |
| 33 | Checks every copy, then reports distances and counts |
| 34 | Piano rolls |
| 35 | Confirms earlier files are unchanged, writes the report |

Outputs are in `results/phase2/step2/`.

## Limits

- Time shifts do not re-split rests and notes at the new bar lines, a best case for edit distance on raw notes.
- Partial copies 12-14 keep their position, a best case for the CNN.
- Queries with 8-11 notes can never have a 6-bar copy. Step 3 also compares conditions on the queries that have all 16.

## Outcome

- 15,889 copies built and 111 skipped. 921 queries have all 16. The 4-beat rule removed 7 test windows and no songs.
- All checks passed and earlier files were unchanged.
- The first checker run stopped on 8 moved partial copies. The cause was rounding in the checker, not in the copies. No definition changed.
- **Found in the run:** rhythm changes mostly shorten notes (seen in examples, not yet counted), and some copies give the CNN the same picture (51 control, 23 at rhythm 10%, 2 at rhythm 25%).
- Full results: [Phase 2 summary](../phase2_summary.md).

**Changed afterwards:** this step planned right song as the main score for the partial copies only. Step 3 made it the main score for all 16 conditions, before any scoring ([step 3 plan](phase2_step3_plan.md)).
