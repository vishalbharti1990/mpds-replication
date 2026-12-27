# Phase 1 Summary — MPD-S Replication Validation

- **Generated:** 2026-12-26 22:08:47 UTC
- **Saved CNN score matrix:** `(5112, 5112)`, `float32`, aligned CSV (`results/phase1/e1_fp32_scores.npy`, `e1_fp32_rows.csv`)
- **Test set:** `5112` windows / `327` unique songs (song-level split)
- **Train set (for duplicate audit):** `41132` original windows
- **Headline metric convention:** Every main, per-edit, token-version, and clean-pool table reports **expected top-1 (averaged uniformly over exact ties)** as the headline so every gap equals the exact difference of the two displayed scores. Single-draw **seeded top-1** is shown in a separate, labelled column.

---

## 1. Settings & Rules Fixed in Advance

| Setting | Value | Source File |
|---|---|---|
| CNN `eval_precision` | `fp32` | `results/phase1/eval_ranking_fp32.json` |
| CNN TF32 during eval | `{'matmul_allow_tf32': False, 'cudnn_allow_tf32': False}` | `results/phase1/eval_ranking_fp32.json` |
| CNN eval GPU / train precision | `NVIDIA A100-SXM4-40GB` / `bf16` | `results/phase1/eval_ranking_fp32.json` |
| CNN checkpoint | `/content/drive/MyDrive/mpds/checkpoints/e1_seed42/best.pt` | `results/phase1/eval_ranking_fp32.json` |
| Eval seed | `42` | `results/phase1/eval_ranking_fp32.json` |
| Bootstrap seed / resamples / cluster | `42` / `2000` / `song_id` | `results/phase1/baseline_timing_parity.json` |
| Duplicate cutoffs (`exact` / `near_min` / `min_notes_for_interval`) | `1.0` / `0.9` / `8` | `results/phase1/cross_split_duplicates.json` |
| Version-B rule fixed in advance (`B_round_01.edit_distance.top1_all`) | `the lead doesn't depend on fine timing` (expected `96.65%`, seeded `96.73%`) | `results/phase1/baseline_timing_parity.json` |

---

## 2. Main Result — Full Test Pool

| Method / Metric | Expected Top-1 (avg over ties) | Seeded Top-1 (one draw) | 95% CI (Expected, Song Bootstrap) | Tie Rate | Source File |
|---|---:|---:|---:|---:|---|
| **Siamese CNN (E1 `fp32`, pool=all)** | **83.26%** (0.832579) | 83.31% (0.833138) | [81.31%, 85.18%] | 4.38% | `e1_fp32_scores.npy` / `eval_ranking_fp32.json` |
| **Edit Distance (Version A `0.01q`, pool=all)** | **96.96%** (0.969555) | 97.10% (0.971049) | [96.00%, 97.80%] | 3.19% | `baseline_timing_parity.json` |
| **Gap (`ED-A − CNN fp32`, expected)** | **+13.70 pp** (+0.136976) | — | [+11.95, +15.44] pp | — | `baseline_timing_parity.json` |
| CNN Pair Accuracy / ROC-AUC | 99.68% / 0.999896 | — | — | — | `eval_ranking_fp32.json` |
| CNN Eval Runtime (`fp32`) | 1411.281 s | — | — | — | `eval_ranking_fp32.json` |

### CNN Pool-Size Breakdown (`eval_ranking_fp32.json` vs `eval_ranking_amp_repro.json`)

| Pool Size | CNN `fp32` (Seeded) | CNN `fp32` (Expected) | CNN `amp` Repro (Seeded) | Source File |
|---|---:|---:|---:|---|
| `10` | 99.84% | — | 99.84% | `eval_ranking_fp32.json` / `eval_ranking_amp_repro.json` |
| `100` | 98.88% | — | 98.83% | `eval_ranking_fp32.json` / `eval_ranking_amp_repro.json` |
| `1000` | 93.94% | — | 94.15% | `eval_ranking_fp32.json` / `eval_ranking_amp_repro.json` |
| `all` | 83.31% | 83.26% | 83.12% | `eval_ranking_fp32.json` / `eval_ranking_amp_repro.json` / `e1_fp32_scores.npy` |

`amp` repro tie rate: 6.24% | runtime: 165.244 s (`results/phase1/eval_ranking_amp_repro.json`).

### 500-Query Precision Check (`results/phase1/precision_check_500.json`)

Sample: `500` queries ranked against all `5112` test originals (`seed=42`, GPU=`NVIDIA A100-SXM4-40GB`, `split_by=song`, `cross_split_song_overlap=0`).

| Mode | Expected Top-1 | Strict Unique Top-1 | Tie Rate (Tied Queries) | Max / Mean Tie | Feat Dtype | TF32 | Runtime (feat / head) |
|---|---:|---:|---:|---:|---|---|---:|
| `amp` | 79.77% | 76.60% | 8.00% (40/500) | 4 / 2.12 | `torch.bfloat16` | `{'matmul_allow_tf32': True, 'cudnn_allow_tf32': True}` | 17.05 s (0.92 / 16.12) |
| `fp32` | 79.97% | 78.20% | 4.40% (22/500) | 4 / 2.23 | `torch.float32` | `{'matmul_allow_tf32': False, 'cudnn_allow_tf32': False}` | 138.62 s (0.94 / 137.69) |

- **Strict unique top-1 flips (`amp -> fp32`):** `8` wrong→right, `0` right→wrong, `383` both right, `109` both wrong (net `+8` queries).
- **`|fp32 − amp|` score difference:** mean `0.018077`, median `0.016724`, p99 `0.060467`, max `0.264935`.
- **Estimated full `fp32` runtime:** `1409.4 s` (~`23.49 min`) [feat `1.7 s` + head `1407.7 s`]; actual full `fp32` runtime: `1411.3 s`.

### Identical `128×320` Image & Tie Check (`results/phase1/image_duplicate_and_tie_check.json`)

- Unique rendered images: `4978` / `5112`; identical-image pairs: `160` total (`76` same-song + `84` different-song).
- 500-query `fp32` tied queries: `22` — `22` all-identical-image, `0` partial, `0` unexplained (tied identical-image pairs: `18` same-song, `16` different-song).

### Per-Edit Top-1 (Full Pool — Expected Computed From Saved Scores)

| Edit Method | `n` | CNN Expected Top-1 | CNN Seeded Top-1 | ED-A Expected Top-1 | ED-A Seeded Top-1 | Gap (`ED-A − CNN`, Expected) | Source Files |
|---|---:|---:|---:|---:|---:|---:|---|
| `remove` | 1259 | **76.95%** (0.769526) | 76.97% | **98.61%** (0.986100) | 98.65% | **+21.66 pp** | `e1_fp32_scores.npy` / `eval_ranking_fp32.json` / `baseline_timing_parity.json` |
| `reverse` | 1319 | **83.94%** (0.839399) | 83.93% | **98.64%** (0.986353) | 98.94% | **+14.70 pp** | `e1_fp32_scores.npy` / `eval_ranking_fp32.json` / `baseline_timing_parity.json` |
| `switch` | 1283 | **88.51%** (0.885081) | 88.54% | **98.95%** (0.989478) | 99.30% | **+10.44 pp** | `e1_fp32_scores.npy` / `eval_ranking_fp32.json` / `baseline_timing_parity.json` |
| `transfer` | 1251 | **83.50%** (0.834999) | 83.69% | **91.48%** (0.914762) | 91.37% | **+7.98 pp** | `e1_fp32_scores.npy` / `eval_ranking_fp32.json` / `baseline_timing_parity.json` |

---

## 3. Robustness Checks — Token Versions A–E (Expected Headline, Seeded Separate)

| Token Version | `sum_common` (exp / seeded) | `ukkonen` (exp / seeded) | `tversky_equal` (exp / seeded) | `ED` Expected | `ED` Seeded | `ED` 95% CI (exp) | Gap (`ED − CNN`, Expected) [95% CI] | `ED` Tie | Source File |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A_round_001` | 95.39% / 95.81% | 96.39% / 96.46% | 95.83% / 95.99% | **96.96%** | 97.10% | [96.00%, 97.80%] | **+13.70 pp** [+11.95, +15.44] pp | 3.19% | `baseline_timing_parity.json` |
| `B_round_01` | 95.00% / 95.50% | 96.06% / 96.32% | 95.53% / 95.48% | **96.65%** | 96.73% | [95.65%, 97.52%] | **+13.39 pp** [+11.68, +15.13] pp | 3.72% | `baseline_timing_parity.json` |
| `C_cnn_grid_01` | 93.23% / 93.06% | 94.16% / 94.56% | 93.77% / 93.60% | **96.05%** | 96.19% | [94.99%, 97.00%] | **+12.79 pp** [+11.12, +14.46] pp | 4.03% | `baseline_timing_parity.json` |
| `D_pitch_only` | 85.33% / 84.98% | 91.91% / 91.86% | 86.55% / 86.58% | **93.18%** | 93.35% | [91.62%, 94.50%] | **+9.92 pp** [+8.36, +11.49] pp | 7.51% | `baseline_timing_parity.json` |
| `E_pitch_only_no_rests` | 72.02% / 71.65% | 85.63% / 85.80% | 80.71% / 81.16% | **89.48%** | 89.40% | [87.71%, 91.04%] | **+6.22 pp** [+4.85, +7.59] pp | 12.52% | `rest_check_version_e.json` |

Version E collapse stats (`results/phase1/rest_check_version_e.json`): `empty_orig=0`, `empty_plag=0`, `unique_orig=4835`, `unique_plag=5090`, `dup_orig_groups=244`, `identical_orig_pairs=354` (`229` same-song / `125` diff-song), `orig_eq_plag_after_rest_removal=1182`.

---

## 4. Robustness Checks — Cross-Split Train↔Test Duplicates & Union Clean Pool

| Pool | Kept Win | Removed | Kept Songs | ED-A Expected | CNN Expected | Gap (`ED-A − CNN`, Expected) | Gap 95% CI | ED-A / CNN Tie | Source File |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Full pool (reference) | 5112 | 0 | 327 | **96.96%** (0.969555) | **83.26%** (0.832579) | **+13.70 pp** (+0.136976) | [+11.95, +15.44] pp | 3.19% / 4.38% | `cross_split_duplicates.json` |
| Version B clean pool | 4267 | 845 | 283 | **97.42%** (0.974201) | **84.54%** (0.845358) | **+12.88 pp** (+0.128843) | [+11.11, +14.78] pp | 2.04% / 3.54% | `cross_split_duplicates.json` |
| Pitch-interval clean pool | 4147 | 965 | 296 | **97.26%** (0.972599) | **84.38%** (0.843777) | **+12.88 pp** (+0.128822) | [+11.05, +14.76] pp | 2.27% / 3.67% | `cross_split_duplicates.json` |
| **Union clean pool** | 4113 | 999 | 278 | **97.35%** (0.973478) | **84.47%** (0.844674) | **+12.88 pp** (+0.128805) | [+11.16, +14.72] pp | 2.14% / 3.65% | `cross_split_duplicates.json` |

### Cross-Split Match Stratification (`results/phase1/cross_split_duplicates.json`)

| Measure | Group | Windows | Unique Songs | CNN Expected Top-1 | ED-A Expected Top-1 | Gap (`ED-A − CNN`) |
|---|---|---:|---:|---:|---:|---:|
| Version B (`0.1q`) | `exact` | 777 | 49 | 77.93% | 94.34% | +16.41 pp |
| Version B (`0.1q`) | `near` | 68 | 7 | 85.29% | 97.79% | +12.50 pp |
| Version B (`0.1q`) | `neither` | 4267 | 283 | 84.20% | 97.42% | +13.22 pp |
| Version B (`0.1q`) | `excluded_lt8` | 0 | 0 | n/a | n/a | n/a |
| Pitch Intervals (`>=8` notes) | `exact` | 905 | 68 | 79.12% | 95.41% | +16.30 pp |
| Pitch Intervals (`>=8` notes) | `near` | 60 | 15 | 86.67% | 99.17% | +12.50 pp |
| Pitch Intervals (`>=8` notes) | `neither` | 3920 | 271 | 85.40% | 97.71% | +12.31 pp |
| Pitch Intervals (`>=8` notes) | `excluded_lt8` | 227 | 130 | 61.89% | 89.52% | +27.62 pp |

---

## 5. Edit-Label Mismatch Audit (`src/data/plagiarize.py`)

Checks whether each test copy in `plagiarized_windows.parquet` actually satisfies the structural invariants of its recorded `method` label (without modifying any data). **Silent fallback code paths** in `src/data/plagiarize.py`:

- `gen_switch` (lines `176–177`): when a window has `< 2` distinct non-rest pitches (`not distinct_pairs`), it calls `gen_remove(out, rng, 1)`.
- `gen_reverse` (lines `142–144`): when no span reversal changes pitch or duration (`not valid_starts`), it calls `gen_remove(out, rng, 1)`.
- `gen_transfer` (lines `222–223`): when all 8 bars are identical (`not diff_bar_pairs`), it calls `gen_remove(elements, rng, 1)`.
- Because those three generators return the `gen_remove(1)` output **directly** to `apply_plagiarism_method` (lines `296–303`), `_elements_equal(edited, elements)` is already `False`, so `used_method` is **never updated** to `remove`.
- Separately, `apply_plagiarism_method` (lines `307–311`) silently drops any element whose `onset >= 32.0` quarters.
- Note (not a `remove` fallback): `reverse` with `k=1` intentionally uses `span_len=2` (documented D9 rule; `356` test windows).

| Edit Label | Total `n` | Mismatched (`%`) | Breakdown by Cause | Sample `window_id`s |
|---|---:|---:|---|---|
| `remove` | 1259 | **0 (0.00%)** | none | — |
| `reverse` | 1319 | **0 (0.00%)** | none | — |
| `switch` | 1283 | **10 (0.78%)** | `fallback_gen_remove_1`: 10 | `fallback_gen_remove_1`: [793, 4943, 18517, 18519, 20998, 22427, 22445, 29268, 29283, 29567] |
| `transfer` | 1251 | **2 (0.16%)** | `fallback_gen_remove_1`: 2 | `fallback_gen_remove_1`: [9070, 29272] |
| **Total** | **5112** | **12 (0.23%)** | — | — |

### Impact of Mismatched Copies on Top-1 (Expected Headline, Seeded Separate)

| Evaluation Subset | `n` | CNN Expected | CNN Seeded | ED-A Expected | ED-A Seeded | Gap (`ED-A − CNN`, Expected) |
|---|---:|---:|---:|---:|---:|---:|
| Full pool (all test windows) | 5112 | **83.26%** | 83.31% | **96.96%** | 97.10% | **+13.70 pp** |
| Clean queries only (all `5112` candidates) | 5100 | **83.26%** | — | **96.95%** | — | **+13.69 pp** |
| Clean subpool (rows & cols removed) | 5100 | **83.26%** | 83.25% | **96.95%** | 97.10% | **+13.69 pp** |
| Mismatched queries only (all `5112` candidates) | 12 | **83.33%** | — | **100.00%** | — | **+16.67 pp** |

---

## 6. Known Limits

1. **One CNN training seed:** All E1 CNN numbers reflect a single training run/seed (`seed=42`); confidence intervals capture test-song sampling variance only, not multi-seed retraining variance.
2. **CNN trained in `bf16`:** Although evaluation was fixed to exact `fp32` with TF32 disabled (`eval_ranking_fp32.json`), the model weights themselves were trained under `bf16` mixed precision.
3. **`transfer` ignores the edit level `k`:** Phase 0 Step 6 (`V5.7`) showed `transfer` swaps two bars regardless of `k`, producing flat median edit distances across `k1 / k2_4 / k5_8 / k9_12` rather than scaling with severity.
4. **Cross-split overlap (~1 in 5 test windows):** `999` / `5112` (19.54%) test windows have an `exact` (`1.0`) or `near` (`>= 0.9`) match in the training split under Version B tokens or pitch intervals (`cross_split_duplicates.json`).
5. **Odd-meter extraction loss:** One odd-meter song identified in Phase 0 (`d5238983e5...`) matched only `35.8%` (`44/123`) of its notes during `music21` extraction (`docs/phase0_notes.md`).
6. **Silent edit-label mismatches (`src/data/plagiarize.py`):** `12` / `5112` (0.23%) test copies do not match their recorded edit label (`remove`: 0/1259, `reverse`: 0/1319, `switch`: 10/1283, `transfer`: 2/1251), primarily because `gen_switch` (L176–177), `gen_reverse` (L142–144), and `gen_transfer` (L222–223) fall back internally to `gen_remove(out, rng, 1)` without updating `used_method` in `apply_plagiarism_method`.

---

## 7. Manual Checks (Completed Dec 26, 2026)

- **10 distinct flagged duplicate songs** (`Cell P1-M`, `flagged_10_distinct_songs.json`): 8 of 10 are clearly the same music, 2 are unsure (pairs #2 and #6 are too short), and 0 are different. This was AI-assisted: roughly the first 10 items of each pair were spot-checked by eye, and the code compared the full lists.
- **3 hand-counted short queries** (`Cell P1-N` → `Cell P1-O`): all 6 edit counts match the code. They were worked through by hand with AI help and with the answers already known, so this was not a blind count.
- Full notes are in `docs/decision_log.md`.
