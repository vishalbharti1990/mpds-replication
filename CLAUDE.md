# MPD-S replication: project context

PhD research project. We replicated "Music Plagiarism Detection Based on a Siamese CNN" (MPD-S; Park et al., HCIS 2022), then found that a simple edit distance beats the CNN. The work is now a study of how the test setup changes which method wins. Paper 1 targets ISMIR 2027.

**Status (Dec 28, 2026):** Phases 0 and 1 are finished and frozen. Phase 2 steps 0 (data with detected duplicates removed), 1 (the CNN's mistakes), 2 (harder copies), 3 (scoring every method), 4 (pool size), 5 (retraining models 1a, 1b and 2) and 5b (edits model 2 never trained on) are finished; the findings are in `docs/phase2_summary.md`. Three reviews found no wrong score, and their corrections are applied. Step 6 (close out) is finished too, so Phase 2 is closed. Extra seeds of 1b and 2 are follow-up work, not part of Phase 2. The plan is in `docs/roadmap/Phase 2 roadmap.md`.

**Main dataset from now on:** clean version 2, `results/phase2/step0_v2/clean_v2/`. Version 1, `results/phase2/step0/clean_v1/`, is a sensitivity check. Version 2 adds one rule: pitch-step matches need at least 3 different pitches in both windows. It was added after seeing version 1 scores, because of false links, and is the last change to the duplicate rule.

## How we work

- You write code. The user runs every notebook cell personally in Google Colab and pastes back the output.
- Never report, guess or fill in a result you have not seen in output from the user. Leave a blank instead.
- Before a new step, give a short plan and wait for an OK.
- Put reusable code in `src/`. Keep notebook cells short and safe to rerun. Phase 2 uses a new notebook, `phase2.ipynb`.
- Fix cutoffs and predictions in `docs/decision_log.md` before a run. Do not change them after seeing scores.
- Do not ask the user for predictions. In the decision log, write "not recorded".
- Report two scores everywhere: **exact window** and **right song** (any window from the correct song counts). Right song was added after seeing step 1 results. From step 3, right song is the main score.
- Do not start GPU work or training without asking. Save after each condition so a disconnect loses nothing.
- Explain things in short, plain language.
- Use the corrected wording:
  - "Time stretch", not "tempo": all note times stretched by 1.25 against the bar grid. A real tempo change leaves the data identical. The code and files keep the names `tempo_fast` and `tempo_slow`.
  - "With detected duplicates removed", not "duplicate-free".
  - "Model 2 learned to ignore exact pitch" is the likely reason for its time-stretch loss: supported, not proven.
- Do not treat gaps between single CNN training runs under about 15 points as real effects.
- Do not rewrite old decision log entries. Add a dated correction instead.
- Commit only when the user asks.

## Never change

- The original data, the train/validation/test split and `checkpoints/e1_seed42/best.pt`
- Anything in `results/phase0/` or `results/phase1/`

New outputs go in `results/phase2/`. Cleaned data is saved as a new version.

## Where things are

Paths under "In the repo" are relative to this folder. Paths under "On Google Drive only" are relative to `/content/drive/MyDrive/mpds` and are not on the local machine. The sync notebook copies only `config.yaml`, `src/` and `tests/` to `code_sync/` on Drive, so `docs/` is not synced. Check that a path exists before relying on it.

**In the repo**

| Path | What it is |
| --- | --- |
| `docs/decision_log.md` | Every decision and why it was made |
| `docs/roadmap/Phase 2 roadmap.md` | The current plan |
| `docs/phase2_summary.md` | Phase 2 results so far |
| `docs/roadmap/phase2_step0_plan.md` | Rules and definitions for the clean data |
| `docs/roadmap/phase2_step1_plan.md`, `phase2_step2_plan.md` | Records of steps 1 and 2 |
| `notebooks/phase2.ipynb` | Phase 2 notebook |
| `src/dedup.py`, `src/dedup_v2.py` | Duplicate removal, and version 1 vs version 2 comparison |
| `docs/phase1_summary.md` | Final Phase 1 numbers. Local copy of `results/phase1/phase1_summary.md` on Drive |
| `src/data/plagiarize.py` | Makes the synthetic copies |
| `src/data/render.py` | Turns a window into a piano-roll picture |
| `src/model.py` | The Siamese CNN |
| `src/baselines.py` | Edit distance and 3-gram methods |
| `src/eval_ranking.py` | Ranking, ties, pool sizes |
| `src/check_rest_and_duplicates.py` | Rest and duplicate checks from Phase 1 |
| `src/study_mistakes.py` | Phase 2 step 1: the mistakes of both methods |
| `src/right_song.py` | Exact-window and right-song scores on all test sets |
| `src/harder_copies.py` | Phase 2 step 2: the 16 kinds of copies, and their checks |
| `src/score_methods.py` | Phase 2 step 3: every method on all 16 conditions |
| `docs/roadmap/phase2_step3_plan.md` | Rules and definitions for step 3 |
| `src/pool_size.py` | Phase 2 step 4: smaller candidate pools |
| `docs/roadmap/phase2_step4_plan.md` | Rules and definitions for step 4 |
| `src/hard_pairs.py`, `src/lookalike_rule.py`, `src/retrain.py`, `src/retrain_score.py`, `src/step5_checks.py` | Phase 2 step 5: training pairs, training, scoring and checks |
| `src/unseen_edits.py`, `src/light_edits.py` | Phase 2 step 5b: the new edits, and all light edits |
| `docs/roadmap/phase2_step5_plan.md`, `phase2_step5b_plan.md` | Rules and definitions for steps 5 and 5b |
| `docs/reviews/` | Reviews A (data), B (scoring) and C (training) of Phase 2 |
| `notebooks/review_checks.ipynb`, `review_checks_B.ipynb`, `review_checks_C.ipynb` | The check notebooks behind the reviews |

**On Google Drive only**

| Path | What it is |
| --- | --- |
| `results/phase0/`, `results/phase1/` | Frozen Phase 0 and Phase 1 outputs |
| `results/phase1/phase1_summary.md` | The original Phase 1 summary. The source of truth |
| `checkpoints/e1_seed42/best.pt` | The trained CNN from Phase 1 |
| `results/phase1/e1_fp32_scores.npy` | Saved CNN scores, 5,112 x 5,112, float32 |
| `results/phase1/e1_fp32_rows.csv` | Row order for that score matrix |
| `results/phase2/step0_v2/` | Clean data version 2 (main) and its results |
| `results/phase2/step0/` | Clean data version 1 (sensitivity check) and its results |
| `results/phase2/step1/` | Phase 2 step 1 outputs |
| `results/phase2/right_song/` | Both scores on all test sets (cell 29) |
| `results/phase2/step2/` | The harder copies (cells 30-35) |
| `results/phase2/step3/` | Step 3 scores and report (cells 36-43) |
| `results/phase2/step4/` | Step 4 pool scores and report (cells 44-48) |
| `checkpoints/phase2_step5/` | Best weights of models 1a, 1b and 2 |
| `results/phase2/step5/` | Step 5 scores, training logs and reports |
| `results/phase2/step5b/` | Step 5b copies, scores and reports |

## The experiment

- **Window:** 8 bars of melody, moving forward 4 bars at a time, so neighboring windows share 4 bars.
- **Data:** 51,448 windows from 3,299 Lakh MIDI songs, split by song into train 41,132, validation 5,204 and test 5,112 (327 test songs).
- **Songs without windows:** the splits hold 3,263 songs, not 3,299. The other 36 had no windows left after segmentation and filtering (Phase 0 stats: `num_songs_with_windows = 3263`). No windows are missing: the three splits add up to all 51,448.
- **Copies:** one per window, made with one of four edits: `remove`, `reverse`, `switch` or `transfer`. Edit level k is 1 to 4 by default.
- **Elements:** notes and rests. Rests have pitch -1. On average they are about 42% of a window's elements (`rest_ratio_mean = 0.4195`, Phase 0 full-dataset stats, in `docs/experiment_log_complete.md`).
- **Task:** given a copy, rank all test originals. Top-1 means the true original comes first.
- **Headline metric:** expected top-1, averaged over ties. Seeded top-1 breaks ties at random and is reported separately. Do not mix them.
- **Intervals:** 95%, 2,000 bootstrap resamples by song, seed 42.
- **CNN:** input is a 128 x 320 piano roll (0.1 beat per column). It was trained on pairs, with non-copies taken from different songs, in bf16, with seed 42 only.

| Term | Meaning |
| --- | --- |
| Version A | (pitch, length to 0.01 beat). Main edit distance setting |
| Version B | (pitch, length to 0.1 beat) |
| Version C | The CNN's own 0.1-beat time grid |
| Version D | Pitch only, rests kept |
| Version E | Pitch only, rests removed |
| Pitch steps | Differences between consecutive notes, rests removed |
| Similarity | 1 - edit distance / longer length |

## Phase 1 results

| | Edit distance | CNN | Gap (95% interval) |
| --- | --- | --- | --- |
| Full test set | 96.96% | 83.26% | 13.70 (11.95 to 15.44) |
| Without 999 training matches | 97.35% | 84.47% | 12.88 (11.16 to 14.72) |
| Version E | 89.48% | 83.26% | 6.22 (4.85 to 7.59) |

- The lead is not explained by scoring bugs, ties, scoring precision, fine timing, rests or training duplicates.
- CNN by pool size, seeded top-1: 10 = 99.84%, 100 = 98.88%, 1,000 = 93.94%, all = 83.31%. Averaged over ties, all = 83.26%; the smaller pools were only scored seeded. Pair accuracy is 99.68%.
- By edit, edit distance vs CNN: remove 98.61 / 76.95, reverse 98.64 / 83.94, switch 98.95 / 88.51, transfer 91.48 / 83.50.

Right song, added in Phase 2 (`results/phase2/right_song/`): full test set 98.36% (edit distance) and 94.41% (CNN), gap 3.96 (3.06 to 4.98). On clean version 2: 99.58% and 96.69%, gap 2.88 (2.30 to 3.50).

Say "edit distance beats our trained CNN on light synthetic edits". Do not say it beats CNNs in general or works on real plagiarism cases. Neither has been tested.

## Known problems

- **Duplicates:** the same music appears under different song IDs. 999 of 5,112 test windows match training. Phase 2 step 0 removes the ones its rule detects. 122 clean test windows (17 songs) still share a tune with a training song, and that is a low count.
- **Repeated-note windows:** Some windows repeat one or two notes and may not be real melodies.
- **`transfer` ignores k.** It always swaps two whole bars.
- **`reverse` with k=1 acts like k=2.** This is intentional.
- **Silent fallbacks:** when `switch`, `reverse` or `transfer` is impossible, the code removes one element but keeps the old label. This affected 12 test copies. New edit code must raise an error instead.
- **Deleting an element shifts everything after it** to the left in the picture.
- **Scoring precision:** score the CNN in fp32 with TF32 off. bf16 scoring created false ties.
- **Odd meters:** one odd-meter song matched only 35.8% of its notes. The likely cause is overflowing odd-meter bars.
- **Model 2 differs from 1b in its copies and its non-copies.** Both use harder edits, so the gap is not only about the copies.
- **Not yet tested:** other training seeds, full-precision training, and model 2 without key changes.

## Untested ideas about why the CNN loses

Treat these as hypotheses: it reads pixels instead of notes, its non-copies were too easy, it was never trained to rank, or duplicates in training put wrong labels in its data. Phase 2 steps 0, 1 and 5 test them.

So far: step 0 found that duplicates do not explain the gap. Step 1 found that most CNN mistakes are lookalikes from the same song (77.89%, about the same share as edit distance's mistakes). It does not show the cause. Step 5 found that lookalike non-copies from other songs made no real difference on the main comparisons, and that training on harder copies gave large gains on most of the edits it contained. Step 5b found no measurable gain on unseen edits, and a large loss on the time stretch. The picture input was not tested.
