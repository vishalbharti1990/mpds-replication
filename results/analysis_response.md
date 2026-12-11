# Evaluation of `report_analysis.md`: Feasibility, Run Counts, and Scientific Value

This document evaluates every critique in [`report_analysis.md`](file:///Users/vishalbharti/Documents/Research/music-plagiarism-siamese-cnn/MPD-S/results/report_analysis.md), separates **zero-cost framing/code checks** from **GPU retraining runs**, and estimates exact run counts, compute cost, and scientific payoff.

---

## 1. Assessment of `report_analysis.md`

Every point in `report_analysis.md` is technically sound and catches genuine weaknesses in how the current report is framed:

* **Valid & high-impact critiques:**
  1. **Reversal of the paper's core claim (Issue #1):** Leading with *"Paper Claim Replicated"* buries the fact that on the full 5,112-window pool, `edit_distance` (`97.10%`) beats `E1` (`83.12%`) by `13.98 pp`, reversing the paper's reported `+22.67 pp` advantage. Both findings (small-pool match vs. full-pool reversal) belong in the headline.
  2. **0.1-beat quantization mismatch in `E6` (Issue #2):** The CNN sees time quantized to `0.1` quarter notes (`width = 320` for 32 beats), whereas `src/baselines.py` uses `round(duration, 2)` (`0.01`-beat resolution). Checking `E6` at `0.1`-beat resolution (plus reading `E6` at `pool = 100` from `eval_e6_baselines.json`) is essential before claiming baselines fairly outperform the CNN.
  3. **Pool `1,769` & CIs (Issues #4 & #5):** Reporting `pool = 1,769` matches the paper's exact test size (`3,538 / 2`), and bootstrap confidence intervals over test queries quantify uncertainty without retraining.
  4. **Precision of claims (Issue #3 & Wording):** Changing *"Table 4 ordering verified"* to *"partially reproduced"* (since `ukkonen` and `tversky_equal` swap), softening `E7` from *"proving"* to *"consistent with"* lack of shift invariance, noting `E1` and `E2` evaluate on different test splits, labeling `166,445` bars as a lower bound, and removing notebook cell numbers are all clean improvements.

* **Where full compliance is unnecessary for a single replication paper:**
  * Running **3 full seeds** of both `E1` and `E2` (`4` additional 100-epoch training runs ≈ 7 hours on A100) and **retraining with transposition** (`1` additional 100-epoch run) have low marginal insight relative to their GPU cost, given that your main effects (`+9.09 pp` leakage in `E2`, `-76.41 pp` drop in `E7`, `+13.30 pp` `bf16` fix) are far larger than typical seed-to-seed variance.

---

## 2. Run-by-Run Breakdown: Cost, Feasibility & Insight

| Item in `report_analysis.md` | What Needs to Run | Runs Needed | Est. Time & Hardware | Feasible? | Scientific Insight |
|---|---|---:|---|---|---|
| **Issues #1, #3, Wording** (headline, Table 4 wording, E7/E2/bar wording, remove `Cell 37`) | Edit report text only | **0 runs** | 5 min (local) | **Trivial** | **High** — fixes overclaiming and peer-review objections immediately |
| **Issue #2b** (`E6` at `pool = 100`) | Read already-saved `eval_e6_baselines.json` on Drive | **0 runs** | 10 sec (local/Drive) | **Trivial** | **High** — tests whether baselines also score ~99–100% at `pool = 100` |
| **Issue #2a** (Re-run `E6` baselines on `0.1`-beat quantized durations) | `evaluate_baselines` (`round(dur, 1)` or `0.1` grid) | **1 CPU run** | **~10 sec** (CPU) | **Very Easy** | **Very High** — settles whether baseline dominance is an artifact of `0.01`-beat MIDI fingerprinting |
| **Issue #6a** (Test `M3` dedup on `0.1`-beat grid — count check only) | Re-run `segment_elements_df` on `extracted_elements.parquet` | **1 CPU run** | **~30 sec** (CPU) | **Very Easy** | **High** — shows whether `0.1`-beat dedup closes the `72.2%` vs. `~47%` gap |
| **Issue #4b & #5** (`pool = 1,769` + query bootstrap CIs + multiple distractor draws) | 1 eval pass saving `(5112, 5112)` `f32` logit matrix + NumPy bootstrap | **1 eval pass** | **~2–3 min** (A100) or **~10–15 min** (T4) | **Easy** | **High** — removes "pool=100 cherry-picking" critique and adds error bars without retraining |
| **Issue #7** (`E5` CNN at `k = 9..12` on saved `E1` `best.pt`) | 1 eval pass (`evaluate_model_ranking`) | **1 eval pass** | **~2–3 min** (A100) or **~10 min** (T4) | **Easy** | **Medium-High** — completes the `E5` vs. `E6` severity table through `k=9..12` |
| **Issue #6b** (Retrain `E1` & `E2` on smaller `0.1`-beat deduped `M3` dataset) | `E1` (100 ep) + `E2` (100 ep) + `E5/E7` | **2 train + 4 eval** | **~1.5–2 hr** (A100, if ~20–25k windows) | **Moderate** (needs A100) | **Medium** — only worthwhile if `M3` count check (#6a) drops near `17,695` |
| **Issue #4a** (3 seeds for `E1` & `E2`: seeds `43, 44` each) | 4 × 100-epoch training + eval | **4 train runs** | **~7 hrs** (A100) / **~28 hrs** (L4) | **Low** (expensive & slow) | **Low** — adds ±std error bars; unlikely to change any qualitative conclusion |
| **Wording Note** (Train `E1` with `enable_transpose=true` to test cause) | 1 × 100-epoch training + eval | **1 train run** | **~1 hr 45 min** (A100) | **Moderate** | **Low-Medium** — confirms transposition augmentation fixes `E7`, but wording fix already resolves the critique |

---

## 3. Direct Answers to Your Questions

### How many more runs are needed, and are they feasible?
* **To address all major scientific critiques without retraining (`Tier 1`):**
  Only **2 quick CPU scripts (< 1 minute total)** and **2 eval-only GPU passes (~5 minutes on A100, or ~20 minutes on free T4)** — **0 training runs needed.** This is completely feasible right away.
* **To also add full multi-seed error bars (`Tier 3`) and retrain on a quantized-deduped dataset (`Tier 2`):**
  That would add **4 to 6 full 100-epoch GPU training runs (~7 to 9 hours on A100)**, which is **not practically worthwhile** given Colab A100 availability limits and compute-unit cost.

### "It's just one paper, or do these runs give useful insights?"
Some of these follow-up runs genuinely add **high-value insights**, while others have **diminishing returns**:

* **High-insight runs (worth doing):**
  1. **Re-quantized `E6` baselines (`0.1`-beat grid, ~10s CPU):** Directly tests whether `edit_distance` (`97.10%`) still beats the CNN (`83.12%`) when stripped of its unfair `0.01`-beat micro-timing fingerprint. If `E6` drops sharply at `0.1`-beat resolution, that *restores* the paper's narrative cleanly; if `E6` still wins, it proves symbolic matching truly outperforms the Siamese CNN at `k = 1..4`!
  2. **`M3` `0.1`-beat dedup count check (~30s CPU):** Tells you in 30 seconds why you got `72.2%` retention instead of `~47%` — no retraining needed just to measure the window count.
  3. **`pool = 1,769` + query bootstrap CIs + `E5 k=9..12` (~5 min A100 / ~20 min T4):** Gives exact paper-scale pool comparison, statistical CIs, and a complete `E5` vs. `E6` severity curve using your already-trained `E1` weights.
* **Low-insight runs (skip for a single paper):**
  * **Seeds `43, 44` for `E1` and `E2` (~7 hrs A100):** Main effects (`+9.09 pp` leakage, `-76.41 pp` transposition drop, `+13.30 pp` `bf16` fix) are already large enough that 2 more seeds are unlikely to overturn any conclusion.
  * **Transposition-augmented retraining (~1.75 hrs A100):** Simply changing *"proving"* to *"consistent with"* in the report resolves the causal wording critique accurately for $0.

---

## 4. Recommended Action Plan

1. **Do now (0 compute cost):** Apply all framing and wording updates from `report_analysis.md` to [`replication_report.html`](file:///Users/vishalbharti/Documents/Research/music-plagiarism-siamese-cnn/MPD-S/results/replication_report.html), and read `E6`'s `pool = 100` score from `eval_e6_baselines.json`.
2. **Do on CPU (~1 min):** Run the `0.1`-beat quantized `E6` baseline check and the `M3` quantized-dedup count check.
3. **Do once on T4 or A100 (~5–20 min, eval-only):** Compute `E1`/`E2` at `pool = 1,769` with query-level bootstrap CIs, plus `E5` at `k = 9..12`.
4. **Skip:** The 4 extra seed runs (`E1`/`E2` seeds `43, 44`) and transposition retraining.
