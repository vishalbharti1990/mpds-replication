# Phase 2 step 1 plan: study the CNN's mistakes

Dec 26, 2026 · Status: **complete.** This record was written after the step was run, from the approved plan and the [decision log](../decision_log.md).

## Question

When the CNN gets a query wrong, does it pick a lookalike? Compare with edit distance's mistakes.

## Data and limits on scope

- Clean version 2 test set (3,929 windows, 262 songs) and the saved Phase 1 fp32 CNN scores.
- Edit distance version A.
- CPU only. No retraining. The clean data and earlier results are not changed.

## What is reported

For every query where a wrong window beats or ties the true original, for both methods:

1. Number of mistakes, clear losses and ties counted separately.
2. Top wrong picks from the same song, and how many of those share 4 bars with the original.
3. Similarity of the wrong pick to the true original, against a random wrong window.
4. Rank of the true original: 2nd, 3rd to 5th, 6th to 10th, or lower.
5. Top-1 when any window from the correct song counts.
6. Mistakes by edit type, number of notes, and 1-2 or 3+ different pitches.
7. Queries both methods get wrong, and queries only one does.

Also 10 CNN mistakes as piano rolls: copy, true original and wrong pick.

Added when the plan was approved:

- **Picture overlap:** how much the copy's piano roll overlaps the true original and the CNN's top wrong pick, on wrong and right queries, by edit type. Also how often the wrong pick overlaps more.
- **Lookalike rank:** where the CNN's wrong pick ranks among all wrong windows by similarity to the true original. Median, top 1% and top 10%, same-song and different-song separately.

## Definitions, fixed before the run

| Term | Meaning |
| --- | --- |
| Clear loss | A wrong window scores higher than the original |
| Tie | The best wrong window scores exactly the same |
| Top wrong pick | The highest-scoring wrong window. Tied picks count in equal parts |
| Shares 4 bars | Same song, start bars 4 apart, and the notes in the shared bars match |
| Similarity of a pick | Edit distance similarity between the two originals |
| Random wrong window | The average over all wrong windows, within same song or different song |
| Lookalike rank | Tied windows share the middle rank. Top 1% and 10% mean rank / (windows - 1) at most 0.01 and 0.10 |
| Rank of the original | 1 + the number of windows scoring higher. Ties for first are listed on their own |
| Note groups | 1-7, 8-15, 16-30, 31-45, 46 or more notes in the original |
| Picture overlap | Shared note cells / all note cells in either piano roll |
| Piano rolls | CNN clear losses only, from 10 different songs, seed 42 |

Predictions: not recorded.

**Known weakness:** items 3 and the lookalike rank are close to circular for edit distance, whose picks are chosen by the same measure.

## Code and cells

`src/study_mistakes.py`, `tests/test_phase2_step1.py`, `notebooks/phase2.ipynb`.

| Cell | What it does |
| --- | --- |
| 24 | Setup, tests, checksums of earlier files |
| 25 | Rebuilds both score tables. Stops unless they give 98.12% and 85.88% |
| 26 | Items 1-7 and the two additions |
| 27 | 10 CNN mistakes as piano rolls |
| 28 | Confirms earlier files are unchanged, writes the report |

Outputs are in `results/phase2/step1/`.

## Outcome

- The rebuilt scores matched (98.12% and 85.88%), and earlier files were unchanged.
- The CNN made 588 mistakes and edit distance 86. In 77.89% of the CNN's, the pick was from the same song. The share was 79.07% for edit distance.
- The median lookalike rank of the CNN's pick was 2.
- Full results and what they do not show: [Phase 2 summary](../phase2_summary.md).

**Added after seeing these results:** the right-song score (cell 29, `src/right_song.py`), and the step 5 rule that lookalike non-copies come from different songs only.
