# Phase 1 Validation Roadmap: Verifying the MPD-S Replication Results

Dec 7, 2026 · @VISHAL BHARTI

Phase 1 confirms that every reported number comes from correct code and fair comparisons before any new experiment runs. It needs no CNN retraining, runs almost entirely on CPU, and takes about 11–14 hours of hands-on time between December 7 and 13.

## Ground rules

These rules keep Phase 1 from quietly changing the thing it is checking.

- **Freeze the code.** Record the current commit hash and environment (`pip freeze`) before any change. Every result in Phase 1 names the commit it came from.
- **One source of truth for timing.** Baselines and the CNN must import the same quantization function from `render.py`. No module rounds times on its own.
- **Write interpretations first.** The rules in "Interpretation rules" below are fixed before any check runs.
- **Fixed seeds, shared pools.** Pool sampling for sizes 10, 100 and 1,000 uses one seeded list of candidate IDs, shared by every method.
- **Independent cross-checks.** Key numbers are recomputed by a second, separately written script, not by rerunning the same code.
- **Check AI-written code independently.** The pipeline code was AI-generated, so tests written from that same code can share its blind spots. Write the inflation checks (V3.1–V3.6, V3.9, V4.1, V5.1, V5.7) yourself, or in a fresh AI session that sees only this roadmap, not the existing code.
- **Review the four inflation-prone modules yourself:** split construction, negative sampling, ranking evaluation, and baseline inputs. A second AI session can also review them adversarially for leakage.
- **Log AI use** for each task (code, analysis, drafting), for the paper's disclosure section.

## Step 0: Reproduce the reported numbers

Before changing anything, regenerate the current report's numbers from the frozen code and saved outputs. If they don't match exactly, stop and find out why: every later check assumes this baseline is stable.

| ID | Number to reproduce | Reported value | Pass criterion |
| --- | --- | --- | --- |
| V0.1 | Edit distance, full pool | 97.10% | Exact match |
| V0.2 | Sum common / Tversky / Ukkonen, full pool | 95.81% / 95.99% / 96.46% | Exact match |
| V0.3 | CNN top-1, pools 10 / 100 / 1,000 / full | 99.84% / 98.83% / 94.15% / 83.12% | Exact match for full pool; small pools within the reported draw procedure |
| V0.4 | CNN pair accuracy and ROC-AUC | 99.68% / 0.9999 | Exact match |
| V0.5 | Window and split counts | 51,448 windows; 41,132 / 5,204 / 5,112 | Exact match |

Also record what each evaluation saved: a full query-by-candidate score matrix, per-query ranks, or only summary numbers. That decides whether V7 needs a GPU run.

**Run from a clean state.** Restart the notebook kernel and run all cells top to bottom. Confirm every parameter (seeds, pool sizes, timing grid) comes from `config.yaml`, not from notebook cells, and save outputs to files tagged with the commit hash. A mismatch with the report means some number came from stale state.

## Evaluation harness checks

The ranking code is shared by every method, so a bug here distorts every comparison. Tie-breaking is the highest-priority check: edit distance and n-gram scores are often exact integers or simple fractions, so ties are common.

| ID | Check | How | Pass criterion | If it fails |
| --- | --- | --- | --- | --- |
| V3.1 | Exactly one true original per query | Assert for every query and every pool size | Passes for all queries | Fix pool construction, rerun all methods |
| V3.2 | Query never in its own pool | Assert the query ID (and its copy) is absent | Passes for all queries | Fix, rerun |
| V3.3 | Tie-breaking can't favor the truth | Count queries where the true original ties for top score; check where the true original sits in candidate order | Ties broken randomly or pessimistically; true original not at a fixed position | Re-score with expected rank under ties; report tie rate per method |
| V3.4 | Identical pools across methods | Compare candidate ID lists for each pool size | Same lists for every method | Regenerate shared pools |
| V3.5 | Oracle scorer | Score = 1 for the true original, 0 otherwise | 100% | Ranking code is wrong |
| V3.6 | Shuffle check | Randomly reassign queries to originals | Accuracy near 1/pool size (about 0.02% on the full pool) | Leakage or a hidden shortcut |
| V3.7 | Hand-computed metrics | A 3 × 3 toy score matrix with known top-1 answers | Matches the hand calculation | Metric code is wrong |
| V3.8 | Score direction | Confirm each method ranks the right way (higher similarity or lower distance first) | Correct for all four baselines and the CNN | Flip and rerun |
| V3.9 | Hand-computed real queries | Work out edit distances and the top-1 answer for 3 real test queries by hand or in a spreadsheet, against a small pool | Matches the pipeline exactly | Find the discrepancy before trusting any baseline |

**Why V3.3 matters most:** a common silent bug is taking `argmax` over candidates ordered so that the true original appears first, or at the same index as the query. With ties, `argmax` returns the first index, so ties are quietly counted as correct. This can inflate baselines substantially without any visible error.

## Data and split checks

These checks confirm the song-level split is truly song-level, and measure how many near-duplicate songs Lakh MIDI introduces.

| ID | Check | How | Pass criterion | If it fails |
| --- | --- | --- | --- | --- |
| V4.1 | No song in two splits | Map every window to its song ID; intersect the three splits | Empty intersections | Fix the split; E1 results need retraining (Phase 2 decision) |
| V4.2 | Original and copy share a split | Check every copy's split against its original's | All pairs match | Fix, re-evaluate |
| V4.3 | Exact duplicate files | Compare MD5 hashes in `manifest.csv` | No duplicates | Count and report; remove in Phase 2 |
| V4.4 | Near-duplicate songs | Compare whole-song melodies across songs, for example Jaccard overlap of interval 5-grams; flag pairs above 0.9 and inspect a sample by eye | Count reported; zero crossing train/test is ideal | Report how many cross the split; decide on CNN retraining in Phase 2 |
| V4.5 | Duplicates inside the test pool | Count near-duplicate originals within the 5,112 test originals | Count reported | These make ranking harder, so they deflate, not inflate, accuracy; report them |

Lakh MIDI is known to contain many near-duplicate versions of the same song (see the 2025 paper "On the de-duplication of the Lakh MIDI dataset"). V4.4 matters mainly for the CNN, since duplicates crossing the split could inflate its song-level results.

## Generator checks

These confirm every plagiarized copy actually differs from its original, by about the intended amount. Two generators can silently produce identical copies: `reverse` on a span of repeated notes, and `transfer` when the two swapped bars are the same.

| ID | Check | How | Pass criterion | If it fails |
| --- | --- | --- | --- | --- |
| V5.1 | No identical copies | Count copies equal to their originals, per generator | Zero | Regenerate those copies; rerun all methods |
| V5.2 | Edit size per generator | Distribution of edit distance between copy and original | `remove`: equals k; `switch`: 2 pitch changes; `reverse`: at most k; `transfer`: can be larger (two bars) | Inspect outliers; fix the generator |
| V5.3 | Generator balance | Count copies per generator | About 25% each | Fix sampling |
| V5.4 | Valid output | Pitches within 0–127; total duration within the window | All copies valid | Fix the generator |
| V5.5 | Visual spot check | Print or plot 10 original–copy pairs per generator | Changes look like the intended edit | Investigate |
| V5.6 | Determinism | Regenerate with the same seed | Identical output | Fix seeding |
| V5.7 | k reaches every generator | Actual edit distance per copy at each severity level (1, 2–4, 5–8, 9–12), by generator | Median edits rise with k for every generator | If `switch` or `transfer` ignore k, the severity sweep (E5) is mislabeled: fix the generators and rerun E5 |
| V5.8 | Ranking margin | For each baseline query: distance to the true original versus the closest wrong candidate, per severity level | Margin distribution reported | Narrow margins mean results are fragile to small changes |

V5.2 also gives a useful number for the paper: the average fraction of each window that the edits change. With 1–4 edits in about 40 notes, expect roughly 2–10%.

## Baseline input parity (C1)

The baselines currently round durations to 0.01, while the CNN sees a 0.1-beat grid. These runs give both the same timing information, then remove timing altogether to measure how much it drives the results.

| ID | Run | How | Pass / record |
| --- | --- | --- | --- |
| V6.1 | Parity check | Assert baseline tokens are built from the same quantized timeline as the piano-roll images, using the shared function from `render.py` | Assertion passes on all windows |
| V6.2 | All four baselines on the 0.1-beat grid | Rerun at pools 10 / 100 / 1,000 / 1,769 / full, and across edit strengths k = 1 to 12 | Record all accuracies |
| V6.3 | Pitch-only tokens | Same runs with durations removed | Record all accuracies |
| V6.4 | Transposition check | Edit distance on the E7 transposed copies, absolute pitch | Should collapse toward chance; if not, investigate |

Pool 1,769 is the closest match to the paper's test set size; average it over 20 seeded random draws (see Statistical checks). All runs are CPU only, about 1–3 hours of background compute in total.

## CNN evaluation checks

The CNN stays frozen: no retraining in Phase 1. If its evaluation saved the full score matrix, all checks below run on CPU. If not, one evaluation pass on any GPU (about 10–30 minutes on an A100) regenerates it, saving float32 logits.

| ID | Check | How | Pass criterion |
| --- | --- | --- | --- |
| V7.1 | Float32 logits used for ranking | Confirm the saved scores are pre-sigmoid float32 values | No sigmoid, no bf16 in ranking |
| V7.2 | Tie rate | Count queries with tied top scores | Near zero; report the count |
| V7.3 | Independent top-1 | Recompute top-1 for all pools from the matrix with a separately written script | Matches V0.3 exactly |
| V7.4 | Shuffle check | Same as V3.6, on the CNN matrix | Near 1/pool size |
| V7.5 | Same pools as baselines | Confirm the CNN used the shared candidate lists | Identical lists |
| V7.6 | Train-mode leakage | Confirm evaluation ran with `model.eval()` and frozen BatchNorm statistics | Confirmed in code |

V7.6 matters because BatchNorm in training mode lets each batch's statistics influence the scores, which can quietly change rankings.

## Statistical checks

These put error bars on every number, so differences can be judged against chance.

| ID | Check | How | Output |
| --- | --- | --- | --- |
| V8.1 | Bootstrap intervals | Resample test queries with replacement 1,000 times; recompute accuracy | 95% interval for every reported accuracy |
| V8.2 | Repeated pool draws | For pools 10, 100, 1,000 and 1,769, draw candidates 20 times with fixed seeds | Mean and spread per pool size |
| V8.3 | Paired comparison | For CNN versus edit distance, count queries where only one method is right (McNemar's test) | Whether the gap is statistically reliable |
| V8.4 | Leakage gap interval | Bootstrap the E2 minus E1 difference on the full pool | Interval for the +9.09 pp gap |

These intervals reflect test-set sampling only. Variation from retraining with different seeds is not covered, and must be stated as a limitation.

## Interpretation rules

Fixed before any check runs. Each outcome maps to a decision, so results can't be read selectively afterwards.

| Outcome | Interpretation | Action |
| --- | --- | --- |
| Any V3 or V5 check fails | Evaluation or generator bug | Fix, rerun all methods, then reassess everything below |
| Ties (V3.3) changed baseline accuracy by more than 1 pp | Tie-breaking inflated baselines | Report expected-rank accuracy as the main number |
| Edit distance stays at or above 90% on the 0.1-beat grid (V6.2) | Reversal is robust to timing precision | Keep "edit distance beats the CNN" as a headline candidate |
| Edit distance between 83% and 90% | Gap shrinks; CNN and baseline are close | Report as a sensitivity result, not a reversal |
| Edit distance below 83% | Reversal was mainly a precision artifact | Change the headline; report the precision effect |
| Pitch-only drops more than 10 pp below the 0.1-beat grid | Timing acts as a fingerprint | Report in the protocol-sensitivity table |
| Edit distance doesn't collapse on transposed copies (V6.4) | Possible bug | Investigate before trusting any baseline number |
| Near-duplicates cross the train/test split (V4.4) | CNN results may be inflated | Decide on retraining E1 in Phase 2 |
| CNN versus edit distance gap not significant (V8.3) | No reliable winner | Report as a tie |

The thresholds 83% and 90% come from the CNN's full-pool result (83.12%) and a margin large enough to exceed likely bootstrap intervals.

## Schedule

About 11–14 hours of hands-on time, with long runs left going in the background. Harness and generator checks come first, because a bug there invalidates every later number.

| Day | Tasks | Your time | Status |
| --- | --- | --- | --- |
| Mon Dec 7 | Freeze code; Step 0 (V0.1–V0.5); send MPD-S email | 1.5 h | Not started |
| Tue Dec 8 | Harness checks V3.1–V3.9, tie-breaking first; hand-compute 3 queries | 2 h | Not started |
| Wed Dec 9 | Generator checks V5.1–V5.8; split checks V4.1–V4.3 | 2 h | Not started |
| Thu Dec 10 | Near-duplicate check V4.4–V4.5; start C1 runs V6.1–V6.4 overnight | 1.5 h | Not started |
| Fri Dec 11 | CNN checks V7.1–V7.6 (GPU only if no saved matrix) | 1.5 h | Not started |
| Sat Dec 12 | Statistical checks V8.1–V8.4; independent cross-check script | 2 h | Not started |
| Sun Dec 13 | Apply interpretation rules; write the validation summary; freeze results | 1.5 h | Not started |

If a harness or generator check fails, fix it before moving on: later checks would only measure a broken pipeline.

## Exit criteria and deliverables

Phase 2 starts only when every item below is checked off.

- [ ] Step 0 numbers reproduced exactly from a clean kernel, or every difference explained
- [ ] Inflation checks written independently of the pipeline code; 3 real queries verified by hand
- [ ] All harness checks (V3) pass, with tie rates reported per method
- [ ] All generator checks (V5) pass, with zero identical copies and edits growing with k
- [ ] Splits confirmed song-disjoint; near-duplicate count reported
- [ ] Baselines rerun on the 0.1-beat grid and pitch-only; results recorded
- [ ] CNN numbers recomputed independently from saved float32 scores
- [ ] Bootstrap intervals and repeated pool draws for every reported number
- [ ] Interpretation rules applied; headline decided

**Deliverables:**

1. `tests/` with every V-check as an automated test, so they rerun on any future change.
2. `results/phase1/` with all outputs, each tagged with the code commit.
3. A one-page validation summary: what passed, what failed and was fixed, and the updated numbers with intervals.
4. An updated decision log, including the baselines' timing precision as a documented choice.
