This is a thorough replication. You ran every planned experiment, the calibration is transparent, and you caught a real numerical bug. All the arithmetic checks out: I recomputed every delta, total, and percentage in the report and found no errors.

The main problem is the framing. One result reverses the paper's central claim, and the report doesn't present it that way. Fix that before you call this final.

## What's strong

- **The bf16 diagnosis is correct and worth highlighting.** In bf16, the representable value just below 1.0 is 2⁻⁸ away, so any logit above about 6.24 rounds to exactly 1.0. That matches your threshold. Ranking on float32 logits is the right fix, and since it needed no retraining, the result is clean.
- **E2 shows why pool size matters.** Pair accuracy barely moves (99.68% → 99.70%), but full-pool ranking jumps 9.09 pp. That's a strong demonstration that easy metrics hide leakage.
- **E7 directly tests the abstract's transposition claim**, and the answer is clear: 6.71% full-pool ranking.

## Issues to fix, in order of importance

1. **The paper's core comparative claim did not replicate; it reversed.** The paper says MPD-S beats the best text baseline by 22.67 pp. In your data, edit distance (97.10%) beats MPD-S (83.12%) by about 14 pp on the same full pool. That is arguably the replication's main finding, but Insight 1 opens with "Paper Claim Replicated." Lead with both results: the absolute accuracy matched at small pools, and the advantage over baselines did not.

2. **The baseline comparison isn't fair yet.** The CNN sees time quantized to 0.1 of a beat, while the baselines use `round(dur, 2)`, which is 10× finer. Your own explanation says that finer timing acts as a fingerprint. Rerun E6 on the same 0.1-beat grid as the images before drawing conclusions. Also report the baselines at pool = 100: if they're near 100% there, the "replicated at pool ≤ 100" claim needs the same caveat.

3. **"Table 4 ordering verified" isn't quite true.** In the paper, Ukkonen (46.07%) scores below Tversky (46.58%). In yours, Ukkonen (96.46%) scores above Tversky (95.99%). The two ends of the ranking match and the middle pair swaps. Given how small those gaps are, say "partially reproduced."

4. **Every result comes from a single seed.** The spec called for 3 seeds. The +0.13 pp match, the +9.09 pp leakage gap, and the per-generator ranking all need error bars. At minimum, rerun E1 and E2 with two more seeds and bootstrap confidence intervals over test queries. Also state how many random distractor draws you used for pool = 10 and pool = 100. E2's −0.11 pp at pool = 10 looks like noise, which is exactly what CIs would show.

5. **Matching at pool = 100 could look like cherry-picking.** The paper never reports its pool size. Your closest paper-scale equivalent is about 1,769 test originals, its whole test set, not 100. Report accuracy at a pool of 1,769 as well. Then say plainly that the pool = 100 match is a coincidence of pool size, not evidence of which pool the paper used.

6. **Your dataset differs a lot from the paper's.** You have 2.91× more windows, and you kept 72% after filtering versus the paper's ~47%. Exact-float deduplication (D6) is a likely cause. Deduplicating on the quantized 0.1-beat grid would remove more near-duplicate repeats such as choruses, bring your counts closer to the paper's, and probably make the baselines' job harder too. That single change addresses issues 2 and 6 together.

7. **E5 isn't a like-for-like comparison.** The CNN has no k = 9..12 result, so the severity table compares the methods only up to k = 5..8. Also say whether the CNN was retrained at each severity or the E1 model was re-tested. The near-identical k = 1 and k = 2..4 scores suggest re-testing.

## Wording changes

- **E7:** change "proving MPD-S is not transposition-invariant" to "consistent with." The absolute-pitch rows plus a flattened fully connected layer is a well-supported explanation, but E7 shows the effect, not the cause. A transposition-augmented run would test the cause.
- **E2:** "memorize song-specific textures" is an interpretation. Also note that E1 and E2 use different test sets, so the 9.09 pp gap mixes leakage with differences in test composition.
- **Paper's bar count:** 166,445 is the sum of the five time signatures the paper lists. Label it a lower bound, since other time signatures may have been left out.
- **Internal references:** remove "Cell 37" and similar notebook references from a document others will read.

## Suggested headline

> Under song-level splits, MPD-S matches the reported 98.7% only at small candidate pools (98.83% at pool = 100) and falls to 83.12% on the full test set. A simple edit-distance baseline outperforms it on the same data, reversing the paper's central comparison, though baseline inputs need re-quantization before this is conclusive. The model is not transposition-invariant (6.71%), and paper-style random splitting inflates full-pool accuracy by 9.09 pp.

If I were prioritizing your remaining compute, I'd do the re-quantized baselines and deduplication first, since they're cheap and on CPU. Then I'd run two more seeds of E1 and E2. Would you like help turning the report into a structured replication write-up, with the standard sections a journal or course would expect?