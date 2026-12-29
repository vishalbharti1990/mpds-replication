# MPD-S Replication Decision & Assumption Log

## Paper Reference Defaults (from `docs/specs/mpds_replication_spec.md` Section 4)
All D1–D19 defaults are encoded in `config.yaml`.

## Module Assumptions Log

### Task 1 (Setup, Environment, & `config.yaml`)
- **MIDI drum channel indexing (D1):** MIDI Channel 10 in 1-based musical terminology corresponds to channel index `9` in 0-indexed libraries (`mido`, `pretty_midi`). Set `exclude_drum_channel: 9` in `config.yaml`.
- **Colab vs. Local Path Resolution:** When running on Google Colab, `/content/drive/MyDrive/mpds` is used for persistent artifacts (checkpoints, results, processed parquet tables) and `/content/lmd_full` for fast local disk access to raw MIDI files. When running locally outside Colab, paths fall back to the workspace `MPD-S/` directory.

### Task 2 (M7 `src/model.py` & M0 `src/bench.py`)
- **Conv2d Activation Placement (Table 2):** Table 2 lists `Conv2d-i` and `BatchNorm2d-i` rows without separate rows for activation functions. Standard CNN practice and the spec ("5 × [`Conv2d(k=3, padding=0, bias=False)` → `BatchNorm2d` → `ReLU`]") place parameter-free `ReLU(inplace=True)` immediately after each `BatchNorm2d`.
- **M0 Warmup Steps:** Before timing the 50 benchmark training steps, `run_benchmark` runs 5 untimed warmup steps followed by `torch.cuda.synchronize()` so cuDNN autotuning and CUDA allocator warmup do not skew the per-step latency measurement.
- **Estimated Steps per Epoch in M0:** Calculated as `28312 // batch_size` (`442` steps at `batch_size=64`), matching the 28,312 training split size reported in Section 0.

### Task 3 (M1 `src/data/screen_lmd.py`)
- **Multiple Vocal Candidate Tracks per MIDI:** If a MIDI file contains more than one track whose name matches `vocal|voice|vox|sing|melody`, tracks are evaluated in track index order and the first non-empty track passing the `D2` (`<= 5%` polyphony) check is selected and recorded in `manifest.csv`.
- **Polyphony Ratio Definition (`D2`):** Two notes $A$ and $B$ in a track overlap if $\max(\text{onset}_A, \text{onset}_B) < \min(\text{offset}_A, \text{offset}_B)$ in MIDI ticks (strictly less than, so back-to-back legato notes where $\text{offset}_A = \text{onset}_B$ are not counted as overlapping). Every note involved in at least one overlap or simultaneous chord is marked as overlapping, and the ratio is `num_overlapping_notes / total_notes`.
- **Corrupt MIDI Byte Clipping:** `mido.MidiFile(..., clip=True)` is used so slightly out-of-range velocity/data bytes (>127) found in some LMD files are clipped rather than crashing, while structurally unreadable files are caught and counted in `unreadable_files`.

### Task 4 (M2 `src/data/extract.py`)
- **Part Matching between `mido` and `music21`:** `music21.converter.parse(..., quantizePost=False)` only creates `Part` streams for tracks that contain notes/events, so `mido` track indices may shift relative to `score.parts`. `_select_matching_part` first matches `part.partName` against `manifest.csv`'s `track_name` (exact, then substring, case-insensitive) and falls back to `track_index`.
- **Rare Chords / Simultaneous Onsets in `music21` (`<= 5%` from D2):** If `music21` groups simultaneous notes into a `Chord`, the top (highest MIDI) pitch is recorded (`max(p.midi for p in el.pitches)`). If two elements in a measure share the exact same `onset_q` (within `1e-6`), the non-rest element with the highest pitch is kept so $R_i = O_{i+1} - O_i$ is always strictly positive.
- **Default Time Signature Fallback:** If a MIDI file starts without an explicit time signature meta message in measure 0, `4/4` is assumed until a `TimeSignature` object appears, and each subsequent measure inherits the active time signature unless a new `TimeSignature` is present.

### Task 5 (M3 `src/data/segment.py`)
- **Incomplete Pickup Bar Detection (`D4`):** The first bar of a song is treated as an incomplete pickup bar and dropped if $\max(\text{onset\_q} + R) < \text{nominal\_bar\_quarters} - 0.01$, where $\text{nominal\_bar\_quarters} = (\text{ts\_num} / \text{ts\_den}) \times 4.0$.
- **Window Bar Positioning vs. `start_bar` Metadata:** After dropping an optional pickup bar, the remaining scaled bars of a song are indexed contiguously ($0, 1, \dots, N-1$) so every 8-bar window contains 8 consecutive bars (`32.0` quarters) sliding by 4 bars (`16.0` quarters). The `start_bar` column records the original `bar_idx` of the first bar in the window.
- **Duplicate Window Signature (`D6`):** Two windows within the same song are considered identical if their sequences of `(round(onset, 4), round(duration, 4), pitch)` tuples match exactly.

### Task 6 (M4 `src/data/plagiarize.py`)
- **`reverse` with `k=1` (`D9`):** Reversing a span of 1 element is a no-op, which would violate the M4 acceptance requirement that "output always differs from input". Therefore, `gen_reverse` enforces a minimum span length of `max(2, k)` and selects uniformly from candidate start positions whose reversal alters at least one element's pitch or duration.
- **`switch` with `k` swaps:** Performs `k` swaps of non-rest note pairs with distinct pitches; if multiple swaps accidentally cancel out, a single distinct-pitch swap is applied so the output is guaranteed to differ from the input.
- **`transfer` bar swapping:** Partitions the 8-bar (`32.0`-quarter) window into 8 bars (`[4*b, 4*(b+1))`) and swaps the relative elements of two bars whose contents are non-identical.

### Task 7 (M5 `src/data/render.py`)
- **Half-Open Pixel Span (`D7`, `D8`):** Quantizing `onset = 0.0` and `onset + duration = 1.0` via `floor(t * 10 + 0.5)` produces `c_start = 0` and `c_end = 10`. Slicing `img[row, c_start:c_end] = 255` lights columns `0..9` (10 pixels = 1.0 quarter note at 0.1 resolution), matching the M5 acceptance criterion ("lights row 67, columns 0–9 and nothing else"). If a very short note (`< 0.05` quarters) rounds to `c_end <= c_start`, at least 1 pixel (`c_start:c_start+1`) is lit so the note is not lost.

### Task 8 (M6 `src/data/pairs.py`)
- **Exact 1:1 Batch Balance (`BalancedPairBatchSampler`):** Rather than relying on random DataLoader shuffling (which only balances positives and negatives in expectation), `BalancedPairBatchSampler` pairs `batch_size // 2` shuffled positive indices with `batch_size // 2` shuffled negative indices in every batch, strictly satisfying the M6 acceptance criterion ("each batch is 1:1 balanced").
- **Negative Anchor Pairing (`D10`, `D11`):** For each window $i \in \{0, \dots, N-1\}$ in a split, its negative counterpart $N + i$ pairs `orig_i` with a window $j$ sampled uniformly from all windows in the same split belonging to a different `song_id` ($\text{song}_j \neq \text{song}_i$), choosing `plag_j` with probability `0.5` and `orig_j` with probability `0.5`. Calling `resample_negatives(epoch)` at the start of each training epoch deterministically draws a fresh set of negative partners using `seed + epoch * 7919`.

### Task 9 (M8 `src/train.py`)
- **Fixed Validation Negatives for `D17` Checkpoint Selection:** While training negatives are resampled at the start of each epoch (`D11`), validation negatives are sampled once with `seed + 999` (`epoch=0`) and held fixed across all epochs so `val_loss` comparisons for `best.pt` selection (`D17`) are evaluated on a consistent validation set.
- **Deterministic Epoch Seeding for Resume:** Both `SiamesePairDataset.resample_negatives(epoch)` and `BalancedPairBatchSampler.set_epoch(epoch)` derive their per-epoch random seeds deterministically from `(seed, epoch)`, and `last.pt` stores Python, NumPy, PyTorch CPU, and CUDA RNG states (`torch.load(..., weights_only=False)`), ensuring that resuming from `last.pt` continues the exact same batch order and loss trajectory.

### Task 10 (M9 `src/eval_ranking.py`)
- **Unbiased Ranking Tie-Breaking (`D18`):** When multiple candidate originals tie for the highest similarity score against a query window (such as in degenerate or saturated outputs), `evaluate_ranking_from_score_matrix` breaks exact ties uniformly at random using a seeded per-pool RNG rather than `np.argmax`, ensuring unbiased `1 / pool_size` chance expectations.
- **Cached Half-Precision Branch Embeddings & Auto Eval Batch Size:** Test branch features (`(N, 98560)`) are cached once in hardware precision (`fp16` on T4; `bf16` on L4/A100/G4) via `extract_branch_features`, with `eval_batch_size: auto` resolved to `128` on GPUs with `<= 16.5 GB` VRAM (T4) and `256` on larger GPUs.
- **Per-Method Pair Accuracy Metric:** In addition to per-method ranking accuracy across all candidate pools in `D18`, `per_method_pair_accuracy` evaluates positive-pair classification accuracy at threshold `0.5` broken down by generator method (`remove`, `reverse`, `switch`, `transfer`), while `pair_accuracy` and `roc_auc` are computed over all `2N` balanced positive + cross-song negative pairs (`D10`).

### Task 11 (M10 `src/baselines.py`)
- **Symbolic Token Representation:** Each window element `(onset, duration, pitch)` is represented as a discrete token `(int(pitch), round(float(duration), 2))`, matching `(pitch, R)` tokens with minor floating-point timing noise rounded to 2 decimal places (`0.01` quarter-note precision). Short windows with `0 < len(tokens) < n` fall back to a single tuple n-gram.
- **Mathematical Formulations of Table 4 Measures (`ngram_n = 3`, `tversky_alpha = tversky_beta = 0.5`):**
  - **Sum Common:** $\sum_{g \in C_A \cap C_B} \min(C_A(g), C_B(g)) / N_A$ (`1.0` if both empty, `0.0` if only $N_A = 0$).
  - **Ukkonen:** Normalized $L_1$ count difference converted to similarity: $1 - \sum_g |C_A(g) - C_B(g)| / (N_A + N_B)$.
  - **Tversky-Equal:** Set similarity on unique $n$-gram sets $U_A, U_B$: $|U_A \cap U_B| / (|U_A \cap U_B| + \alpha|U_A \setminus U_B| + \beta|U_B \setminus U_A|)$.
  - **Normalized Edit Distance:** $1 - \text{Levenshtein}(A, B) / \max(|A|, |B|)$ computed on token sequences via `rapidfuzz.distance.Levenshtein.normalized_similarity`.

### Post-Spec Execution & Numerical Fixes (Nov 2026)
- **CPU Runtime Setup Guard (`notebooks/mpds_replication_and_phase1.ipynb` Cell 1):** Guarded `nvidia-smi` with `shutil.which("nvidia-smi")` so CPU-only runtimes do not raise `FileNotFoundError` when `nvidia-smi` is absent.
- **Multiprocess MIDI Extraction & Progress Logging (`M1`, `M2`):** Added periodic throughput/ETA logging to `screen_lmd.py` (`M1`) and `ProcessPoolExecutor` (`spawn`, `os.cpu_count()` workers when `num_workers: auto`) + ETA logging to `extract.py` (`M2`).
- **Vectorized / Multi-Core Baseline Matrices (`M10` `src/baselines.py`):** Replaced the `O(N^2)` Python `Counter`/`set` double loop in `compute_baseline_score_matrices` with an inverted postings index over `orig` n-grams plus multi-core RapidFuzz C++ `cdist(..., workers=-1)` over mapped non-surrogate characters, preserving identical mathematical results while cutting `5,112 x 5,112` runtime from ~30+ min to ~7.5s.
- **Pre-Sigmoid `float32` Logits for Ranking (`M9` `src/eval_ranking.py`):** Removed `torch.sigmoid` from `bfloat16`/`float16` autocast in `compute_head_similarity_matrix` and scored ranking on pre-sigmoid `float32` logits (and computed `sigmoid` in `float32` outside autocast in `evaluate_pair_classification`). In `bfloat16`, `sigmoid(logits)` saturates to exact `1.0` above `logit ~ 6.24`, creating random tie-breaking losses; scoring on raw `float32` logits preserves exact monotonic ranking (`E1` full-pool accuracy: `69.82% -> 83.12%`).

### Phase 0 & Phase 1 Governance Decisions (Dec 2026)
- **Phase 0 Exploratory Audit (`docs/roadmap/Phase 0 ...md`):** Before running any Phase 1 validation or Phase 2 retraining, inspect a fixed, seed-pinned stratified sample of **12 songs × 3 windows** (`results/phase0/sample_ids.json`: 4 random test songs, 2 in 3/4 or 2/4, 2 near the 80% rest filter, 2 with extreme note durations, and 2 suspected LMD near-duplicates) via MIDI round-trip checks, FluidSynth audio playback, aligned multi-representation feature plots, and full-dataset histograms (`notebooks/phase0_explore.ipynb`, `results/phase0/`).
- **Baseline Timing Precision & Single Source of Truth (`C1` / `V6.1–V6.4`):** Initial `E6` baselines quantized durations to `0.01` beats (`round(duration, 2)`), whereas `M5` piano-roll images quantize time to a `0.1`-beat grid (`floor(t * 10 + 0.5)`). Phase 1 standardizes timing quantization to a single shared helper imported from `src/data/render.py` and re-evaluates all four baselines on both the `0.1`-beat grid (`V6.2`) and pitch-only tokens (`V6.3`), plus a transposition sanity check (`V6.4`).
- **Commit-Frozen Validation & Independent Cross-Checks (`V0`, `V3–V5`, `V7`):** Phase 1 freezes the current commit and `pip freeze` before edits, reproduces reported `E1/E2/E6` numbers from a clean kernel (`V0.1–V0.5`), and audits four inflation-prone components independently: split disjointness & LMD near-duplicates (`V4.1–V4.5`), ranking harness & tie-breaking (`V3.1–V3.9`), generator edit counts & `k`-scaling (`V5.1–V5.8`, explicitly checking whether `switch`/`transfer` scale with `k`), and frozen CNN `model.eval()` `float32`-logit scoring (`V7.1–V7.6`).
- **Shared Candidate Pools & Statistical Uncertainty (`V8.1–V8.4`):** Pool evaluations (`10 / 100 / 1,000 / 1,769 / all`) use one seeded, shared candidate-ID list across all methods, averaged over 20 repeated draws (`V8.2`), with 1,000-resample query-level bootstrap 95% CIs (`V8.1`, `V8.4`) and McNemar's paired test between CNN and edit distance (`V8.3`). Because CNN weights remain frozen in Phase 1, intervals capture test-query sampling variance only (not multi-seed retraining variance).
- **Pre-Registered Interpretation Thresholds:** Fixed prior to running Phase 1 checks — on the `0.1`-beat grid (`V6.2`), `edit_distance >= 90%` confirms the baseline reversal is robust to timing precision; `83%–90%` is reported as protocol sensitivity; `< 83%` attributes the reversal to timing precision. Any `V3`/`V5` failure halts interpretation until fixed and rerun; `V4.4` cross-split near-duplicates inform whether `E1` is retrained in Phase 2.

### Phase 1 Evaluation Precision Fix (`eval_ranking.py`, Dec 2026)
- **What Was Wrong (3 Bugs Confirmed in Code):**
  1. `compute_head_similarity_matrix` ran `forward_head` inside `bf16` autocast on A100, casting `fc3` outputs to `float32` only afterwards.
  2. `extract_branch_features` ran `forward_branch` under autocast and cached embeddings in `bf16` (`[0.5, 1.0)` after `ReLU` → `Sigmoid`, only 128 distinct values).
  3. `evaluate_pair_classification` ran `forward_head` under the same `bf16` autocast before casting to `float32` for `torch.sigmoid`.
  4. Additionally, `resolve_device_profile` globally enabled TF32 (`matmul` and `cudnn`) on A100.
- **What Changed:**
  - Added `evaluation.eval_precision: "fp32"` (new default; `"amp"` preserves exact legacy behavior) in `config.yaml` and `src/eval_ranking.py`.
  - In `"fp32"` mode, all three functions disable autocast, cache features as `float32`, pass `float32` inputs to `forward_head`, disable TF32 (`matmul` & `cudnn`) via a `finally:`-safe context manager restoring prior flags even on error, and record `eval_precision`, `tf32_during_eval`, `tie_rate`, and `runtime_sec` in the output JSON.
  - Training precision, model weights, checkpoints, data, splits, edits, and `evaluate_ranking_from_score_matrix` were left unchanged; `E2`, `E5`, and `E7` were not rerun.
- **Pre-Run Verification (`NVIDIA A100-SXM4-40GB`, `e1_seed42/best.pt`, `seed=42`, `5,112` test windows):**
  - **Unit tests (`tests/test_eval_ranking.py`):** `8/8` passed on GPU (`6.39s`).
  - **500-query check (`results/phase1/precision_check_500.json`):** `amp` tie_rate `8.00%` (`40/500`), expected top-1 `79.77%`, strict top-1 `76.60%`, `17.05s`; `fp32` tie_rate `4.40%` (`22/500`), expected top-1 `79.97%`, strict top-1 `78.20%`, `138.62s`; strict flips: `8` wrong→right, `0` right→wrong; `|fp32 − amp|` mean `0.0181`, median `0.0167`, p99 `0.0605`, max `0.2649`.
  - **Check 2 — Identical `128×320` images (`results/phase1/image_duplicate_and_tie_check.json`):** `4,978 / 5,112` unique rendered images; `255` originals (`4.99%`) share an identical image with ≥1 other test original; `160` identical-image pairs (`76` same-song + `84` different-song). All **`22 / 22`** `fp32` ties in the 500-query check were **100% explained by identical `128×320` images** (`0` partial, `0` unexplained; `18` same-song + `16` diff-song tied identical-image pairs). Note: the `76` same-song duplicate-image pairs survived `D6` because `D6` deduplicates on `0.0001q` rounded tokens while `M5` renders onto the coarser `0.1`-beat grid.
  - **Check 1 — Full `amp` reproduction (`results/phase1/eval_ranking_amp_repro.json`):** full-pool top-1 = **`0.831182` (`83.12%`)**, matching the original E1 reference (`+0.00 pp`, within `±0.50 pp`).
- **Full E1 Old (`amp`) vs. New (`fp32`, `results/phase1/eval_ranking_fp32.json`) — No Existing Files Overwritten:**
  - `Top-1 Pool=10`: `99.84%` → `99.84%` (`+0.00 pp`)
  - `Top-1 Pool=100`: `98.83%` → `98.88%` (`+0.06 pp`)
  - `Top-1 Pool=1000`: `94.15%` → `93.94%` (`−0.22 pp`)
  - `Top-1 Pool=all (5,112)`: `83.12%` (`0.831182`) → **`83.31%` (`0.833138`)** (`+0.20 pp`)
  - `Per-edit (all)`: `remove` `77.05% → 76.97%` (`−0.08 pp`), `reverse` `83.93% → 83.93%` (`+0.00 pp`), `switch` `88.39% → 88.54%` (`+0.16 pp`), `transfer` `82.97% → 83.69%` (`+0.72 pp`)
  - `Pair Accuracy`: `99.68%` (`0.996772`) → `99.68%` (`0.996772`) (`+0.00 pp`)
  - `ROC-AUC`: `0.9999` (`0.999896`) → `0.9999` (`0.999896`) (`+0.0000`)
  - `Tie Rate (all)`: `6.24%` → **`4.38%`** (`−1.86 pp`; remaining ties attributable to identical `128×320` images)
  - `Runtime`: `165.2s` → `1,411.3s` (`+1,246.0s`, `~23.5 min`, matching the `1,409.4s` estimate within `0.13%`)
- **Conclusion:** Removing `bf16`/TF32 evaluation quantization cuts ties by `1.86 pp` (eliminating all non-duplicate ties) with a modest `+0.20 pp` full-pool top-1 gain (`83.12% → 83.31%`) and unchanged pair accuracy (`99.68%`) / ROC-AUC (`0.9999`). The `fp32` bug does **not** explain the baseline reversal against `E6` (`97.10%`); exact `fp32` is now the default for final reporting, and the `22` remaining ties on the 500-query subset are genuine `128×320` duplicate images.
- **Saved Raw Score Matrix (`e1_fp32_scores.npy` & `e1_fp32_rows.csv`):** Full `5,112 × 5,112` `float32` matrix (`99.69 MB`) and aligned row metadata (`266.2 KB`) saved to `results/phase1/` (`1,450.4s`, TF32 off). Reload verification passed all 4 checks: shape `(5112, 5112)` / `float32` / all finite, exact diagonal alignment, expected top-1 `83.26%` (`0.832579`, `-0.06 pp` vs seeded draw `83.31%`), and tie rate `4.38%` (`224/5,112`, exact match).

### Phase 1 (`V6` / C1) — Baseline Timing-Precision Parity Check (Pre-Registered, Dec 2026)
- **Goal:** Determine whether `edit_distance` (`97.10%`) beats the exact-`fp32` CNN (`83.31%` full-pool top-1) only because it sees finer (`0.01q`) note durations.
- **Token Versions Evaluated (CPU-only, `src/check_baseline_timing.py`, no changes to `src/baselines.py`, data, edits, split, or ranking code):**
  - **A (`A_round_001`):** `(pitch, round(duration, 2))` via `elements_to_tokens` — reproduction gate: must match `97.10%` or stop.
  - **B (`B_round_01`):** `(pitch, round(duration, 1))` — rounded directly to `0.1` beat.
  - **C (`C_cnn_grid_01`):** pitch + duration on the CNN's `0.1`-beat grid (`quantize_time_col(onset)` / `quantize_time_col(onset + dur)` from `src/data/render.py`); pitched notes keep `min 1 px` (`0.1q`), rests (`pitch == -1`) use raw grid span (`0.0q` for micro-rests `< 0.05q`).
  - **D (`D_pitch_only`):** `(pitch, 0.0)` — pitch only, keeping rests (`-1`).
- **Uncertainty Method:** 95% CIs via **song-level cluster bootstrap** (`2,000` resamples, `seed=42`, weighted mean over windows in sampled songs) using per-query expected top-1 under unbiased random tie-breaking; paired gap `ED − CNN` uses saved `results/phase1/e1_fp32_scores.npy`.
- **Pre-Registered Decision Rule (fixed before running, on `edit_distance` Version B full-pool top-1):**
  - `≥ 90%`: *"the lead doesn't depend on fine timing"*
  - `83.31%` up to `90%`: *"it partly depends on it"*
  - `< 83.31%`: *"it came from fine timing"*
- **Results (`results/phase1/baseline_timing_parity.json`, Colab CPU run, `5,112` test windows, `2,000` song-level bootstrap resamples, `seed=42`):**
  - **CNN (`e1_fp32_scores.npy`):** expected top-1 = **`83.26%`** (95% CI: `[81.31%, 85.18%]`), tie rate = `4.38%`
  - **Version A (`round_001` — Gate A PASSED, `diff = +0.00 pp` vs. `97.10%`):** `sum_common` = `95.81%` (tie `7.69%`) | `ukkonen` = `96.46%` (tie `5.11%`) | `tversky_equal` = `95.99%` (tie `5.16%`) | `edit_distance` = **`97.10%`** (95% CI: `[96.00%, 97.80%]`, tie `3.19%`, gap vs CNN: **`+13.70 pp [+11.95, +15.44]`**)
    - Per-edit (`remove / reverse / switch / transfer`): `98.65% / 98.94% / 99.30% / 91.37%`
  - **Version B (`round_01`):** `sum_common` = `95.50%` (tie `8.31%`) | `ukkonen` = `96.32%` (tie `5.46%`) | `tversky_equal` = `95.48%` (tie `5.59%`) | `edit_distance` = **`96.73%`** (95% CI: `[95.65%, 97.52%]`, tie `3.72%`, gap vs CNN: **`+13.39 pp [+11.68, +15.13]`**)
    - Per-edit (`remove / reverse / switch / transfer`): `98.41% / 98.64% / 98.75% / 90.97%`
  - **Version C (`cnn_grid_01`):** `sum_common` = `93.06%` (tie `10.05%`) | `ukkonen` = `94.56%` (tie `6.12%`) | `tversky_equal` = `93.60%` (tie `6.08%`) | `edit_distance` = **`96.19%`** (95% CI: `[94.99%, 97.00%]`, tie `4.03%`, gap vs CNN: **`+12.79 pp [+11.12, +14.46]`**)
    - Per-edit (`remove / reverse / switch / transfer`): `97.06% / 98.33% / 98.36% / 90.81%`
  - **Version D (`pitch_only`, keeping rests):** `sum_common` = `84.98%` (tie `18.97%`) | `ukkonen` = `91.86%` (tie `9.04%`) | `tversky_equal` = `86.58%` (tie `14.71%`) | `edit_distance` = **`93.35%`** (95% CI: `[91.62%, 94.50%]`, tie `7.51%`, gap vs CNN: **`+9.92 pp [+8.36, +11.49]`**)
    - Per-edit (`remove / reverse / switch / transfer`): `96.11% / 96.66% / 95.25% / 85.13%`
  - **Verdict (Version B rule):** `96.73% >= 90%` → **"the lead doesn't depend on fine timing"**.

### Phase 1 — Part 1: Version E Rest Check (`results/phase1/rest_check_version_e.json`, Dec 2026)
- **Token Version E (`E_pitch_only_no_rests`):** `(pitch, 0.0)` with all rests (`pitch == -1`) removed.
- **Results (Colab CPU run, `2.84s`, `5,112` test windows, `2,000` song-level bootstrap resamples, `seed=42`):**
  - Collapse stats: `empty_orig` = `0`, `empty_plag` = `0`, `unique_orig` = `4,835` (`unique_plag` = `5,090`), `dup_orig_groups` = `244`, `orig_windows_in_dup_groups` = `521` (`277` excess), `identical_orig_pairs` (same-song / diff-song) = `229 / 125` (`354` total), `orig_eq_plag_after_rest_removal` = **`1,182`** (`23.1%` of queries).
  - `sum_common` = `71.65%` (tie `34.68%`) | `ukkonen` = `85.80%` (tie `13.58%`) | `tversky_equal` = `81.16%` (tie `19.42%`) | `edit_distance` = **`89.40%`** (95% CI: `[87.71%, 91.04%]`, tie `12.52%`, gap vs CNN: **`+6.22 pp [+4.85, +7.59]`**)
  - Per-edit (`remove / reverse / switch / transfer`): `93.25% / 93.18% / 89.56% / 81.37%`

### Phase 1 — Part 2: Cross-Split Duplicates Between Training & Test (`results/phase1/cross_split_duplicates.json`, Dec 2026)
- **Question:** Does the CNN score higher on test windows that resemble its training data?
- **Fixed Cutoffs (pre-registered, do not adjust after seeing results):**
  - `exact`: normalized Levenshtein similarity `== 1.0`
  - `near`: `0.9 <= sim < 1.0`
  - `neither`: `sim < 0.9`
  - Pitch-interval match removes rests and excludes windows with `< 8` pitched notes (`excluded_lt8`).
- **Results (Colab CPU run, `5,112` test vs. `41,132` train originals, `2,000` song-level bootstrap resamples, `seed=42`):**
  - **Version B (`0.1q` tokens):** `exact` = `777` win / `49` songs (CNN `77.93%`, ED-A `94.34%`) | `near` = `68` / `7` (CNN `85.29%`, ED-A `97.79%`) | `neither` = `4,267` / `283` (CNN `84.20%`, ED-A `97.42%`)
    - Clean pool (removed `845` → `4,267` windows / `283` songs): CNN `84.54% [82.41%, 86.48%]` (tie `3.54%`) | ED-A `97.42% [96.63%, 98.06%]` (tie `2.04%`) | Gap **`+12.88 pp [+11.11, +14.78]`**
  - **Pitch Intervals (`>= 8` notes; `39,268` train eligible):** `exact` = `905` / `68` (CNN `79.12%`, ED-A `95.41%`) | `near` = `60` / `15` (CNN `86.67%`, ED-A `99.17%`) | `neither` = `3,920` / `271` (CNN `85.40%`, ED-A `97.71%`) | `excluded_lt8` = `227` / `130` (CNN `61.89%`, ED-A `89.52%`)
    - Clean pool (removed `965` → `4,147` windows / `296` songs): CNN `84.38% [82.31%, 86.31%]` (tie `3.67%`) | ED-A `97.26% [96.40%, 97.95%]` (tie `2.27%`) | Gap **`+12.88 pp [+11.05, +14.76]`**
  - **Union Clean Pool (removed `999` flagged by EITHER measure → `4,113` windows / `278` songs):** CNN `84.47% [82.46%, 86.34%]` (tie `3.65%`) | ED-A `97.35% [96.49%, 97.99%]` (tie `2.14%`) | Gap **`+12.88 pp [+11.16, +14.72]`**

### Phase 1 Closeout — Manual Verification Checks (Pending, Dec 2026)
- **Summary Artifact:** `results/phase1/phase1_summary.md` (generated programmatically from saved JSONs via `mpds_replication_and_phase1.ipynb` Cell P1-P).
- **Unrounded Clean-Pool Gap Verification (`Cell P1-M`):** Verified. Each clean pool was scored separately, and the matching `12.88 pp` gaps are a rounding coincidence:
  - Version B clean pool (`4,267` windows): `+12.884317 pp`
  - Pitch-interval clean pool (`4,147` windows): `+12.882175 pp`
  - Union clean pool (`4,113` windows): `+12.880472 pp`
- **Manual Check 1 — 10 Distinct Flagged Cross-Split Duplicate Songs (`Cell P1-M`):**
  - Reviewer verdict (how many of 10 are genuinely the same music): `8 / 10 clearly the same, 2 unsure, 0 different` (AI-assisted; I spot-checked roughly the first 10 items of each pair by eye, and the code compared the full lists)
  - Notes / false positives spotted: No clear false positives. Pair #2 (one pitch repeated 5 times) and pair #6 (6 notes) match exactly but are too short to be sure. Pair #4 also has only 6 notes, but its unusual timings match exactly. Pairs #8–#10 differ only by tiny timing changes or very short extra notes.
- **Manual Check 2 — 3 Hand-Counted Short Queries (`Cell P1-N` blind tokens → `Cell P1-O` answer key):**
  - Method: worked through by hand with AI help and with the answers already known, so this was not a blind count.
  - Query 1 (`remove`, ED right): hand count matches `Cell P1-O`? `Yes` | Notes: 3 edits to the original (0.769), 5 to the wrong song (0.500). Two of the three removed items were rests.
  - Query 2 (`switch`, ED right): hand count matches `Cell P1-O`? `Yes` | Notes: 1 edit to the original (0.909), 7 to the wrong song (0.417). Labelled `switch` but only one note was deleted (known fallback, 12 of 5,112 copies).
  - Query 3 (ED wrong): hand count matches `Cell P1-O`? `Yes` | Notes: 8 edits to the original (0.273), 4 to the wrong song (0.636). The melody was moved, and the wrong song matches only on 7 silent bars.

- **Phase 1 closed, Dec 26, 2026.**
  - Result: edit distance 96.96%, CNN 83.26%, gap 13.7 points
  - (95% interval 12.0 to 15.4), full pool of 5,112.
  - Holds across token versions A-E and with training duplicates removed.
  - Open: one CNN training seed, bf16 training. To be covered in Phase 2.
  - Manual checks: 3 queries: checked by hand with AI help; final counts match the code (3/5, 1/7, 8/4). Query 2 is labelled "switch" but only one note was deleted. In Query 3, the wrong song wins only on shared silent bars.

### Correction (Dec 26, 2026): Phase 1 gap and metric convention
- The `+13.70 pp` gap (95% CI `[+11.95, +15.44]`) is the difference between the scores averaged over ties: edit distance `96.96%` and CNN `83.26%`. It does not go with `97.10%`, which is edit distance's seeded top-1.
- The Version A entry under "Phase 1 (`V6` / C1)" above shows `97.10%` next to this gap. Read that gap with `96.96%` and `83.26%`. The original entry is left unchanged.

### Phase 2, step 0: duplicate-free dataset (rules and predictions fixed 2026-12-26, before running)
- **Match:** similarity >= 0.9 (exact 0.9 included, checked as 10 x edits <= longer length) on version B tokens OR pitch steps, 8+ notes in both windows. Exact = 1.0.
- **Duplicate songs:** >= 50% of eligible windows in the song with fewer eligible windows, AND at least 2 matching windows. Linked songs are grouped. 30% and 70% are reported only, with the same 2-window minimum.
- **Keep:** training, then validation, then test; within a split, most windows, then song ID.
- **Leftover windows:** training vs validation/test drops the validation/test window; validation vs test drops the validation window; test vs test drops the one from the song with more windows.
- **Identical test windows:** one copy kept, any length. This is a deliberate exception to the 8-note minimum.
- **Wrong labels:** counted per epoch, up to the epoch `best.pt` came from.
- **For step 5:** no model, including 1a, may use a listed match as a "not a copy" training pair.
- **Stop rule:** fewer than 200 test songs or 3,000 test windows.
- **Differences from Phase 1:** 8-note minimum on both match types; similarity of exactly 0.9 now counts (Phase 1 left it out through decimal rounding).
- **Plan:** `docs/roadmap/phase2_step0_plan.md`

| Question | My prediction | Result |
| --- | --- | --- |
| Clean test songs (from 327) | around 250 | 255 |
| Clean test windows (from 5,112) | 4500 | 3,800 |
| Clean training windows (from 41,132) | 35000 | 35,957 |
| Clean validation windows (from 5,204) | 4600 | 4,027 |
| Wrong "not a copy" training pairs up to `best.pt`, % | no prediction (first wrote "5-8% up"; withdrawn as unclear) | 0.0011% (19 of 1,686,412; epochs 0 to 40) |
| Edit distance on clean test, expected top-1 | 5 to 10 points down: about 87 to 92% | 98.16% (95% CI 97.73 to 98.57) |
| CNN on clean test, expected top-1 | 5 to 8 points up: about 88 to 91% | 86.00% (95% CI 84.06 to 87.69) |
| Gap, with 95% interval | no prediction | 12.16 points (95% CI 10.42 to 14.20) |

- **Checks:** Phase 1 rule gives 999: PASS | Full test 96.96% / 83.26%: PASS | No matches left: PASS | Copies and rows line up: PASS | Original files unchanged: PASS
- **10 example pairs checked by eye:** 10 same (6 exact, 2 different octave/key and 2 have small changes(timing/extra note)), 0 unsure, 0 different
- **Conclusion** (written after version 2): On the duplicate-free test set (version 2, 3,929 windows), edit distance still beats the CNN: 98.12% vs 85.88%, gap 12.24 points (95% CI 10.53 to 14.15). Version 1 is close (gap 12.16). Duplicates do not explain the gap. Random test sets of the same size give a gap of 13.36 (11.94 to 14.61), so the drop from 13.70 is not clearly more than chance. Wrong "not a copy" training pairs were rare in version 2 (7 of 1,686,412). The CNN was not retrained.

### Step 0 diagnostics (Dec 26, 2026, added AFTER seeing the step 0 results)
- **Why:** the largest duplicate group (109 songs) may be a chain of windows that repeat one or two notes.
- **Stricter rule, diagnostic only:** pitch-step-only matches need at least 3 different pitches in both windows. Version B matches are unchanged. The clean dataset is not changed.
- **Pool-size control:** 200 random sets of whole songs from the original 5,112 test windows, each close to the clean test size (3,800), seed 42. Report mean and range of expected top-1.


**Diagnostic results (from the notebook output, Dec 26, 2026):**
- **109-song group:** 250 of 263 links rest only on pitch-step matches where a window has fewer than 3 different pitches. The 15 sampled links all pair windows with one or two pitches.
- **Under the stricter rule (not applied):** the group becomes 8 groups of 2 or 3 songs, and 91 songs are no longer grouped. Whole dataset, songs / windows that would come back: train 80 / 1,730, validation 13 / 290, test 7 / 129.
- **Pool-size control (200 draws, mean and range):** edit distance 97.35% (96.37 to 98.32), CNN 84.02% (82.11 to 85.96), gap 13.32 points (11.95 to 14.68). Clean set: 98.16%, 86.00%, 12.16.

### Phase 2, step 0: version 2 of the clean dataset (Dec 26, 2026, rule changed AFTER seeing scores)
- **Change (only this one):** a pitch-step match now needs at least 3 different pitches in both windows. Version B matches, the 8-note minimum, the 0.9 cutoff, the 50% and 2-window rules and the priority order are unchanged.
- **Why:** false links. Windows that repeat one pitch look identical as pitch steps, and chained 109 songs into one group. The reason for the change is these links, not the scores.
- **My check:** 15 random links inside the 109-song group, 0 of 15 the same music. All were pitch-step matches involving a repeated single pitch.
- **What had already been seen when deciding:** version 1 scores, the pool-size control, and the window counts this rule would give (notebook cell 14). Version 2 scores had not been computed.
- **Final:** this is the last change to the duplicate rule. Remaining problems are listed as limits.
- **Main dataset from now on:** version 2 (`results/phase2/step0_v2/clean_v2/`). Version 1 (`results/phase2/step0/clean_v1/`) is kept as a sensitivity check.
- **Known limit:** Some windows repeat one or two notes and may not be real melodies.

| Version 2 result | Value |
| --- | --- |
| Test songs / windows | 262 / 3,929 |
| Training windows | 37,687 |
| Validation windows | 4,317 |
| Wrong "not a copy" training pairs up to `best.pt` | 7 of 1,686,412 (0.000415%) |
| Edit distance, clean test, expected top-1 (95% CI) | 98.12% (97.71 to 98.54) |
| CNN, clean test, expected top-1 (95% CI) | 85.88% (83.97 to 87.60) |
| Gap, points (95% CI) | 12.24 (10.53 to 14.15) |
| Random draws of the same size: edit distance / CNN / gap | 97.29% / 83.94% / 13.36 (means of 200 draws) |
| Queries with 1-2 different pitches: edit distance / CNN | 95.16% / 66.94% (124 windows, 54 songs; gap 28.23, 20.66 to 37.29) |
| Queries with 3 or more: edit distance / CNN | 98.22% / 86.50% (3,805 windows, 254 songs; gap 11.72, 9.97 to 13.71) |

- **Checks:** Phase 1 rule gives 999: PASS | Full test 96.96% / 83.26%: PASS | All clean-data checks: PASS (8 of 8) | Original and version 1 files unchanged: PASS
- **Ranges of the random draws:** edit distance 96.45 to 98.26, CNN 82.18 to 85.70, gap 11.94 to 14.61.
- **Limits found in version 2 (no rule change):**
  - 10 of the 12 known mislabeled copies are still in the test set (version 1: 6).
  - 14 exact matches remain in windows under 8 notes.

### Phase 2, step 1: the CNN's mistakes (definitions fixed Dec 26, 2026, before running)
- **Data:** version 2 clean test set and the saved fp32 CNN scores. Edit distance version A. CPU only, no retraining.
- **Mistake:** a wrong window scores higher than the true original (clear loss) or exactly the same (tie).
- **Top wrong pick:** the highest-scoring wrong window. Tied picks count in equal parts.
- **Shares 4 bars:** same song, start bars 4 apart, and the notes in the shared 4 bars match.
- **Similarity of a pick:** edit distance (version A) between the two originals. "Random" is the average over all wrong windows, compared within same song or different song.
- **Lookalike rank:** rank of the pick among all wrong windows by that similarity. Tied windows share the middle rank. Top 1% and top 10% mean rank / (windows - 1) at most 0.01 and 0.10.
- **Rank of the true original:** 1 + the number of windows scoring higher. Ties for first are listed on their own.
- **Correct song:** any window from the query's song counts, averaged over ties.
- **Groups:** edit type; notes in the original (1-7, 8-15, 16-30, 31-45, 46+); 1-2 or 3+ different pitches.
- **Picture overlap:** shared note cells / all note cells in either piano roll, for the copy against the true original and against the CNN's top wrong pick, on wrong and right queries.
- **Piano rolls:** 10 random CNN clear losses from 10 different songs, seed 42.
- **Predictions:** not recorded.
- **Note:** item 3 and the lookalike rank are close to circular for edit distance, whose picks are chosen by the same measure.

**Step 1 results (from the notebook output, Dec 26, 2026).** Rebuilt scores matched version 2 (98.12% and 85.88%, 3,929 windows). Earlier files unchanged: PASS.

| Result | CNN | Edit distance |
| --- | --- | --- |
| Mistakes (clear losses + ties) | 588 (520 + 68), 14.97% | 86 (61 + 25), 2.19% |
| Wrong pick from the same song (random: 0.49%) | 77.89% | 79.07% |
| Of those, sharing 4 bars | 9.24% | 21.32% |
| Similarity of pick to true original / random wrong window | 0.555 / 0.025 | 0.610 / 0.027 |
| Lookalike median rank; top 1%; top 10% | 2; 76.36%; 92.69% | 1; 84.26%; 92.82% |
| True original: tied 1st / 2nd / 3rd-5th / 6th-10th / lower | 68 / 303 / 124 / 41 / 52 | 25 / 36 / 9 / 2 / 14 |
| Right-song top-1 (95% CI) | 96.69% (96.06 to 97.30) | 99.58% (99.37 to 99.76) |
| Mistake rate: remove / reverse / switch / transfer | 20.12 / 14.89 / 9.71 / 15.26% | 0.31 / 0.00 / 0.20 / 8.46% |
| Mistake rate: 1-7 / 8-15 / 16-30 / 31-45 / 46+ notes | 40.32 / 18.59 / 11.29 / 13.79 / 19.30% | 10.22 / 4.76 / 1.45 / 1.59 / 0.54% |
| Mistake rate: 1-2 / 3+ different pitches | 33.87 / 14.35% | 4.84 / 2.10% |
| Mislabeled copies among mistakes (10 in the test set) | 2 | 0 |

- **Who gets what wrong:** both 37, only the CNN 551, only edit distance 49, neither 3,292.
- **Picture overlap on CNN mistakes:** true original 0.608, top wrong pick 0.494; the pick overlaps more in 12.41% and equally in 16.33%.
- **Picture overlap where the CNN is right:** true original 0.690, top wrong pick 0.255; more in 2.48%, equal in 0.48%.

### Second score: right song (added Dec 26, 2026, AFTER seeing step 1 results)
- **Right song:** any window from the query's song counts as correct, averaged over ties.
- **From now on** every result reports both **exact window** (as before) and **right song**. Exact window stays as it was.
- **Why it was added:** step 1 showed that 77.89% of the CNN's wrong picks are from the same song. It was chosen after seeing that, so it is not a prediction-tested score.
- **Computed** with cell 29 and saved in `results/phase2/right_song/`. The exact-window scores there matched the earlier ones on all three test sets. Earlier files unchanged: PASS.

| Right-song result | Value |
| --- | --- |
| Version 2 gap, points (95% CI) | 2.88 (2.30 to 3.50) |
| Version 1: edit distance / CNN / gap | 99.57% (99.37 to 99.76) / 96.84% (96.22 to 97.43) / 2.73 (2.14 to 3.34) |
| Original test set: edit distance / CNN / gap | 98.36% (97.42 to 99.15) / 94.41% (93.03 to 95.70) / 3.96 (3.06 to 4.98) |
| Version 2 by edit, edit distance / CNN: remove, reverse, switch, transfer | 100.00 / 93.50, 100.00 / 99.31, 100.00 / 99.09, 98.26 / 94.67 |
| Version 2 by edit, gap (95% CI): remove, reverse, switch, transfer | 6.50 (4.85 to 8.31), 0.69 (0.28 to 1.22), 0.91 (0.40 to 1.53), 3.59 (2.30 to 5.18) |

### Step 5: lookalike non-copies (decided Dec 26, 2026, before any retraining)
- Model 1b's lookalike non-copies come from **different songs only**, and never from listed matches (`results/phase2/step0_v2/matches.parquet`). Models 2 and 4 use the same rule.
- **Why:** a repeated section of the same song should not be taught as "not a copy".
- **Known before deciding:** most CNN mistakes are same-song picks (step 1), so these non-copies do not target them directly.

### Phase 2, step 2: the harder copies (definitions fixed Dec 26, 2026, before running)
- **Queries:** 1,000 windows from the version 2 clean test set, 8+ notes, seed 42, one per song in turn. Every bar must fill 4 beats (within 0.05). The 10 known mislabeled copies are left out. Fewer than 1,000: stop.
- **16 conditions:** 1 control; 2-3 key change by 2 or 5 semitones; 4-6 pitch change of 10, 25 or 50% of notes; 7-9 rhythm change of 10, 25 or 50% of notes; 10-11 time shift by 0.5 or 2 beats; 12-14 partial copy of 2, 4 or 6 bars; 15 combined; 16 the 4-bar partial copy, moved.
- **Added after step 1, before any scoring:** the time shifts (10-11). Condition 16 was added while planning step 2, also before any scoring.
- **Levels are nested.** Number of notes = rounded, at least 1.
- **Key change:** one random direction per query, the same for 2 and 5 semitones when both fit in 0-127.
- **Pitch change:** 1-4 semitones, up or down.
- **Rhythm change:** a note becomes 0.5, 1.5 or 2 times as long, by at least 0.1 beat. The next unchosen element absorbs the difference. A directly following note starts earlier or later but ends in place, and is recorded as absorbing. Chosen notes next to each other move together.
- **Time shift:** one rest added at the start, and the end cut at 8 bars.
- **Partial copy:** hosts are version 2 validation windows under the same rules, each used once, one per query. The copied bars have at least 2 notes per bar on average and stay at their original position. The host keeps notes outside them.
- **Condition 16:** the same 4 bars and host as condition 13, at a different random bar. Comparing the two shows the effect of position alone.
- **Combined:** condition 3 plus condition 5, with the same direction, notes and shifts.
- **Control exception:** existing copies are used as they are, so `remove` copies are shorter than 8 bars.
- **No fallbacks:** an impossible edit is recorded as skipped, with the reason.
- **Reported without CNN scoring:** edit distance (raw notes, version A, and pitch steps) to the original and to the closest window of a wrong song. This partly shows edit distance's step 3 result, so the conditions are not changed after seeing it.
- **Main score in step 3:** right song for the partial copies (12-14 and 16), exact window for the rest. Both are reported everywhere.
- **Predictions:** not recorded.
- **Limits:** in the time shifts, rests and notes are not re-split at the new bar lines, a best case for edit distance on raw notes. Partial copies 12-14 keep their position, a best case for the CNN. Queries with 8-11 notes can never have a 6-bar copy.
- **Checker fix (Dec 26, 2026):** the first run stopped on 8 moved partial copies. The checker rounded times to 4 decimals before comparing, which can turn a tiny floating-point difference into a mismatch. It now compares within 0.00001 beat. The copies and the definitions did not change.

**Step 2 results (from the notebook output, Dec 26, 2026).** No CNN scoring.

- **Checks:** 3 of 3 PASS. Earlier files unchanged: PASS. 29 tests passed.
- **Filters:** of 3,929 test windows, 186 have under 8 notes, 7 have a bar that does not fill 4 beats (no songs lost to this rule) and 4 are known mislabeled copies; 3,732 windows from 258 songs remain. Hosts: 4,073 windows from 269 songs.
- **Queries:** 1,000 from 258 songs. 23 have 1-2 different pitches.
- **Copies:** 15,889 built, 111 skipped (75 six-bar, 28 two- or four-bar, 8 rhythm). 921 queries have all 16.
- **Piano rolls:** 2 examples per condition, checked by eye (by me).

| Condition | Built / skipped | Raw notes: median edits to original / closest wrong song | Raw notes: % wrong song closer | Pitch steps: median edits | Pitch steps: % wrong song closer |
| --- | --- | --- | --- | --- | --- |
| 1 control | 1000 / 0 | 4 / 39 | 0.2 | 4 / 14 | 4.4 |
| 2 key 2 semitones | 1000 / 0 | 28 / 39.5 | 14.8 | 0 / 13 | 0.0 |
| 3 key 5 semitones | 1000 / 0 | 28 / 40 | 18.2 | 0 / 13 | 0.0 |
| 4 pitch 10% | 1000 / 0 | 3 / 40 | 0.0 | 5 / 15 | 0.0 |
| 5 pitch 25% | 1000 / 0 | 7 / 40 | 0.0 | 12 / 16 | 4.9 |
| 6 pitch 50% | 1000 / 0 | 14 / 40 | 0.0 | 19 / 17 | 88.5 |
| 7 rhythm 10% | 999 / 1 | 6 / 41 | 0.0 | 0 / 13 | 0.0 |
| 8 rhythm 25% | 997 / 3 | 14 / 41 | 0.0 | 0 / 13 | 0.0 |
| 9 rhythm 50% | 996 / 4 | 26 / 43 | 0.3 | 0 / 13 | 0.0 |
| 10 shift 0.5 beat | 1000 / 0 | 2 / 40 | 0.0 | 0 / 13 | 0.2 |
| 11 shift 2 beats | 1000 / 0 | 5 / 38 | 0.1 | 2 / 13 | 1.4 |
| 12 partial 2 bars | 998 / 2 | 47 / 42 | 40.1 | 21 / 15 | 94.2 |
| 13 partial 4 bars | 987 / 13 | 32 / 45 | 4.8 | 15 / 15 | 38.0 |
| 14 partial 6 bars | 925 / 75 | 16 / 44 | 0.1 | 8 / 15 | 3.5 |
| 15 combined | 1000 / 0 | 28 / 40 | 17.5 | 12 / 16 | 4.9 |
| 16 partial 4 bars, moved | 987 / 13 | 36 / 43 | 15.4 | 18 / 15 | 60.0 |

Limits found (no definition changed):
- **Rhythm changes mostly shorten notes.** In the examples, most changed notes got shorter, probably because there is rarely room after a note to lengthen it. The split has not been counted yet; count it in step 3. Conditions 7-9 mainly test shorter notes.
- **Some copies give the CNN the same picture as the original:** 51 control, 23 at rhythm 10% and 2 at rhythm 25%. No other condition has any.

### Phase 2, step 3: scoring (definitions fixed Dec 26, 2026, before scoring)
Plan: `docs/roadmap/phase2_step3_plan.md`.
- **Queries and candidates:** the 1,000 step 2 queries against all 3,929 version 2 clean test originals. Skipped copies are left out of their condition.
- **Main score (changed before scoring):** right song for all 16 conditions, exact window second everywhere. This replaces the step 2 entry, which made exact window the main score outside the partial copies.
- **Methods:** edit distance on raw notes (version A), pitch steps, and pitches only; combined (the higher of raw notes and pitch steps, no weighting); Ukkonen 3-grams on raw notes and pitch steps; best-section local alignment on notes (pitch and length, no rests) and on pitch steps (match +2, mismatch -1, gap -1, not tuned, ranked by the score itself); the CNN in fp32 with TF32 off, unchanged.
- **Added after step 2:** edit distance on pitches only (to test whether rests and lengths rescue raw notes after a key change) and the combined method. The combined method was chosen knowing it would probably do well.
- **Fewer than 2 notes:** no pitch steps, similarity 0.
- **CNN control check:** every control score within 0.001 of the saved Phase 1 logit, and both accuracies within 0.1 points. Otherwise stop before the other conditions. If only the 0.001 limit fails, the size of the differences is shown and the limit is not loosened without a new decision.
- **Marking the best:** per condition, the best method and every method whose gap to it has a 95% interval that includes zero.
- **Query sets:** all built copies; the 921 with all 16; without copies whose picture is identical to the original.
- **Predictions:** not recorded.
- **Fixed while writing the code, before scoring:** rhythm copies are grouped as shorter only, longer only or both; the identical pictures must match step 2's counts.

**Step 3 results (from the notebook output, Dec 27, 2026).**

- **Timing test:** A100, expected 56 minutes (19,818 pictures, 62,427,881 pairs).
- **Control check:** PASS. 3,929,000 scores, largest difference 0.000010. Right song 97.40% for both; exact window 88.33% against 88.28% (query 47655).
- **Identical pictures:** 51 control, 23 rhythm 10%, 2 rhythm 25%. PASS. Earlier files unchanged: PASS.
- **Rhythm notes made shorter / longer:** 2,310 / 732 at 10%, 5,772 / 1,752 at 25%, 11,504 / 3,548 at 50%.
- **Scores:** the full tables are in the [Phase 2 summary](phase2_summary.md); intervals are in `results/phase2/step3/step3_report.md`.

Right song, CNN against edit distance on raw notes:

| Condition | CNN | Edit distance, raw notes | Gap, points |
| --- | --- | --- | --- |
| 1 control | 97.40 (96.32 to 98.38) | 99.90 (99.70 to 100.00) | +2.50 (+1.52 to +3.55) |
| 2 key_2 | 30.90 (27.25 to 34.58) | 85.94 (82.21 to 89.43) | +55.04 (+50.48 to +59.80) |
| 3 key_5 | 7.10 (5.14 to 9.16) | 83.04 (78.88 to 87.01) | +75.94 (+71.52 to +80.04) |
| 4 pitch_10 | 99.80 (99.39 to 100.00) | 100.00 (100.00 to 100.00) | +0.20 (+0.00 to +0.61) |
| 5 pitch_25 | 99.80 (99.50 to 100.00) | 100.00 (100.00 to 100.00) | +0.20 (+0.00 to +0.50) |
| 6 pitch_50 | 88.60 (85.95 to 91.10) | 100.00 (100.00 to 100.00) | +11.40 (+8.90 to +14.05) |
| 7 rhythm_10 | 99.80 (99.39 to 100.00) | 100.00 (100.00 to 100.00) | +0.20 (+0.00 to +0.61) |
| 8 rhythm_25 | 99.90 (99.69 to 100.00) | 100.00 (100.00 to 100.00) | +0.10 (+0.00 to +0.31) |
| 9 rhythm_50 | 99.70 (99.31 to 100.00) | 99.72 (99.38 to 99.97) | +0.02 (-0.47 to +0.46) |
| 10 shift_0.5 | 99.20 (98.57 to 99.71) | 100.00 (100.00 to 100.00) | +0.80 (+0.29 to +1.43) |
| 11 shift_2 | 86.30 (83.73 to 88.82) | 99.90 (99.69 to 100.00) | +13.60 (+11.01 to +16.18) |
| 12 partial_2 | 5.01 (3.68 to 6.43) | 63.40 (60.17 to 66.76) | +58.39 (+54.82 to +61.84) |
| 13 partial_4 | 58.46 (55.48 to 61.51) | 95.63 (94.21 to 96.95) | +37.17 (+33.99 to +40.44) |
| 14 partial_6 | 92.54 (90.74 to 94.18) | 99.80 (99.52 to 100.00) | +7.26 (+5.62 to +9.10) |
| 15 combined | 6.70 (4.79 to 8.76) | 83.56 (79.65 to 87.43) | +76.86 (+72.49 to +80.94) |
| 16 partial_4_moved | 16.62 (14.10 to 19.21) | 93.95 (92.29 to 95.48) | +77.33 (+74.25 to +80.25) |

### Phase 2, step 4: pool size (definitions fixed Dec 27, 2026, before running)
Plan: `docs/roadmap/phase2_step4_plan.md`.
- **Data:** 3,929 version 2 clean test originals. Part A: light edits, all queries, edit distance (version A) and the CNN (saved Phase 1 scores). Part B: the 16 step 3 conditions, all 9 methods, every built copy. CPU only; the CPU methods are recomputed with the step 3 code.
- **Pools:** 10, 100, 1,000 and all, with the true original. 20 draws; per query and draw one random order of the other originals, from 42, the draw and the query. Smaller pools are prefixes of larger ones. Same pools for every method. Ties averaged exactly.
- **Intervals:** each query's score is its average over the draws; songs are resampled. Spread between draws is the standard deviation, lowest and highest of the 20 averages.
- **Clear change of winner:** A in the best group at one pool size and B at another, each beating the other there with a 95% interval excluding zero. **Weak:** no method is highest at every pool size, without that evidence. Against the CNN, per method: clear if each side is ahead somewhere with the interval excluding zero, weak if only the sign changes.
- **Formula check:** the 20-draw exact-window average against the exact average over all pools. A difference over 0.5 points anywhere is reported; the number of draws is not changed without a new decision.
- **Known before this was fixed:** the full-pool results (steps 0 and 3). No smaller pool had been scored.
- **Predictions:** not recorded.

**Step 4 results (from the notebook output, Dec 27, 2026).**

- Pool checks (true original included, nested, same for every method): PASS.
- Full pool: 98.12 / 85.88 (exact window) and 99.58 / 96.69 (right song). PASS.
- All 16 conditions matched step 3 at the full pool.
- 20 draws against the exact formula: largest difference 0.382 points (3-grams on raw notes, 5-semitone key change, pool 10), under the 0.5 limit.
- Largest standard deviation between draws: 0.26 points on the light edits, 1.21 in the 16 conditions.
- Earlier files unchanged: PASS.

Right song on the light edits:

| Pool | Edit distance (version A) | CNN | Gap, points |
| --- | --- | --- | --- |
| 10 | 99.92 (99.88 to 99.96) | 99.86 (99.79 to 99.91) | 0.07 (0.00 to 0.13) |
| 100 | 99.67 (99.51 to 99.83) | 99.12 (98.89 to 99.33) | 0.55 (0.33 to 0.79) |
| 1,000 | 99.60 (99.41 to 99.78) | 97.58 (97.10 to 98.03) | 2.02 (1.59 to 2.50) |
| all | 99.58 (99.37 to 99.76) | 96.69 (96.06 to 97.30) | 2.88 (2.30 to 3.50) |

- **Winner:** no clear change on the light edits or on right song in the 16 conditions. Exact window: clear changes on the 4-bar partial copy only. 7 clear and 19 weak changes of places with the CNN.
- **Tables:** [Phase 2 summary](phase2_summary.md); all values are in `results/phase2/step4/step4_report.md`.

### Phase 2, step 5: retraining (decided Dec 27, 2026, before any retraining)
Plan: `docs/roadmap/phase2_step5_plan.md`, approved Dec 27, 2026.
- **Budget cut:** the first draft needed about 12 to 20 A100 hours for its first stage. The new plan is forecast at 4.1 to 6.8. Stop and ask if the forecast goes above 7.5.
- **Models:** 1a (light copies, random non-copies), 1b (half lookalike non-copies) and 2 (as 1b, with harder copies mixed in). Seed 42, bf16. Compare 1b with 1a, 2 with 1b, and 1a with the current CNN. Model 1 (full precision) is dropped. More seeds are a later decision. Each model is trained, scored and saved before the next one starts.
- **Stopping and best epoch:** lowest validation loss, earliest on a tie. Stop after 25 epochs without a new lowest loss, or at epoch 100. Same rule for every model, never the test set.
- **Validation pairs:** made the same way as each model's training pairs, from clean validation songs, drawn once. Losses cannot be compared between models.
- **Lookalikes:** the 20 most similar training windows from different songs (version A), 50% of non-copies. Left out: listed matches, song pairs that share any listed match, windows with fewer than 8 notes or 3 different pitches, and pairs 80% or more similar on version A, version B or pitch steps.
- **Harder copies (model 2):** light 25%, key 15% (1-7 semitones), pitch 10% (5-60% of notes, 1-6 semitones), rhythm 10% (5-60% of notes, 0.5-2 times), time shift 10% (0.1-4 beats), partial 20% (2-6 bars, half moved), two edits 10% (key plus rhythm, time shift or partial). Hosts from training songs only. The host song of a partial copy is never its "not a copy" example.
- **Unseen test:** key change and pitch change are never used together in training, so the combined edit stays unseen as a combination.
- **Scoring:** 300 fixed step 3 queries (seed 42, from the 921 with all 16 copies), all 16 conditions, all 3,929 originals, fp32 with TF32 off. The current CNN and the step 3 methods are compared on the same 300. Right song is the main score.
- **Main comparisons:** control, key_5, partial_4_moved and combined. The other 12 conditions are secondary.
- **Checkpoints:** full checkpoints are deleted only for new, finished runs, after the best weights load and give the saved validation loss again. `checkpoints/e1_seed42/` is never touched.
- **Known before deciding:** all step 3 and 4 results. **Corrected after cell 50:** under the 25-epoch rule the current CNN would have stopped at epoch 66 with the same best epoch (41, loss 0.0080), and the item-split run (E2) would have run all 100 (best epoch 82, loss 0.0058). An earlier note here said E2 would stop at 46; it used a copy of the log with three epochs missing.
- **Limit:** one seed per model, so a gap may be run-to-run variation.
- **Predictions:** not recorded.

**Lookalike rule reopened (Dec 27, 2026, before any training).** The user saw that a lookalike was the same tune (windows 23635 and 23630 with 38510, similarity 0.78). All 10 closest pairs looked like this, and the median lookalike similarity was only 0.227.
- **Procedure, fixed before the examples were seen:** the user marks example song pairs at 45 to 80%. The cutoff is the lower edge of the lowest level with a marked same tune. Song pairs at or above it on raw notes, pitches only **or** pitch steps are left out completely.
- **How lookalikes are found:** raw notes, pitches only or picture overlap, whichever the current CNN most often takes for copies (1,000 training pairs each, plus 1,000 random). An exact tie goes to the higher median score.
- **No test scores are used.** Similar training and test songs below 90% are counted for the report only.
- **Marks:** at first the user marked no pair, looking for exact matches. Claude then asked about A5, B1 and C4 and explained that a later start or different timing still counts. The user marked A5 (75-80%) and B1 (70-75%). C4 (65-70%) was not marked.
- **Cutoff: 65%** on any of the three measures (user's decision, Dec 27, 2026, before cell 51c was run). It leaves out 22,279 song pairs, 0.81%, besides those with a listed match.
- **Why not 70%:** the rule above gives 70% (7,365 song pairs, 0.27%), which was logged first. The user lowered it by one level, because same tunes were found right down to the 70-75% level and 5 examples per level are too few to rule them out just below it.
- **Limit:** with 5 examples per level, some same tunes below 65% may remain.
- **Cell 51c, taken for copies by the current CNN (1,000 pairs each):** picture overlap 7.3% (5.78 to 8.94), pitches only 6.2% (4.76 to 7.72), raw notes 2.3% (1.41 to 3.26), random windows 0.0%.
- **Way of finding lookalikes: picture overlap,** by the rule above. It is not clearly ahead of pitches only: gap 1.1 points (-0.99 to 3.15). Both are ahead of raw notes.
- **Final lookalikes (cell 51d):** 35,228 of 37,687 training windows have 20; 46.9% of non-copies are lookalikes. No clear same tune in the 20 examples (Claude's check; the user judged the one doubtful pair, 11083 and 24438, different). The closest pairs mostly share a long held note.
- **How far the marks can be trusted:** the pictures of a pair were stacked, and the user had read them as side by side. A5 and B1 were marked after the layout was explained for them. The other example pairs rest mainly on Claude's check, which found no clear same tune at 65% and below.
- **D pairs rechecked (Dec 27, 2026, before any training):** the user judged all five pairs at 60 to 65% different, using clearer side-by-side pictures (cell 51e). The 65% cutoff stays.
- **Test run (cells 53 to 56, A100, bf16, before any real training):** all PASS. 300 queries from 252 songs. Training loss on 640 windows over 20 epochs: 1a 0.1084 to 0.0095, 1b 0.1840 to 0.0102, 2 0.5109 to 0.3098. Resuming gave the same pairs and the same losses; a damaged save was skipped. Earlier files unchanged.
- **Measured speed:** 54 s per epoch for 1b (1a assumed the same), 60 s for model 2, 43 s per save to Drive. Forecast with every model running all 100 epochs: 6.56 hours, including 0.30 already used. Limit 7.5.
- **Model 1a, fixed before training (cells 57 to 61):** compared with the current CNN on the 300 queries. Right song on control, key_5, partial_4_moved and combined is the main comparison; the other 12 conditions and exact window are secondary. Before scoring, the saved best weights must give the logged validation loss again (within 0.001), and the current CNN must repeat its step 3 scores on 20 control queries (within 0.001). Predictions: not recorded.
- **Deleting (user's OK):** after 1a is scored on all conditions, its two resume checkpoints and the whole test checkpoint folder `checkpoints/phase2_step5_test/` are deleted. Best weights, logs and scores are kept.

**Model 1a result (Dec 27, 2026, one run, seed 42).** Stopped at epoch 97, best epoch 72, validation loss 0.0083, 1.71 hours of training. Checks: best weights gave the same loss again; the current CNN repeated step 3 (largest difference 0.000014); earlier files unchanged. 300 queries, 95% intervals by song.

| Right song | Model 1a | Current CNN | Gap (1a minus current) |
| --- | --- | --- | --- |
| control (main) | 97.00 | 98.00 | -1.00 (-3.00 to +1.00) |
| key_5 (main) | 5.00 | 4.33 | +0.67 (-2.61 to +3.79) |
| partial_4_moved (main) | 14.07 | 11.67 | +2.40 (-1.84 to +6.65) |
| combined (main) | 5.33 | 4.67 | +0.67 (-2.66 to +4.07) |
| key_2 | 12.33 | 26.67 | -14.33 (-18.87 to -9.59) |
| pitch_25 | 97.67 | 99.67 | -2.00 (-3.90 to -0.33) |
| pitch_50 | 81.67 | 90.00 | -8.33 (-13.18 to -3.67) |
| shift_2 | 79.00 | 86.00 | -7.00 (-12.04 to -1.95) |
| partial_4 | 46.00 | 57.00 | -11.00 (-16.45 to -5.94) |
| partial_6 | 87.67 | 92.67 | -5.00 (-8.70 to -1.66) |

- **Main comparisons:** no clear difference on any of the four. Control, exact window: 88.50 against 88.17, gap +0.33 (-2.67 to +3.41).
- **Secondary:** 1a is clearly lower on the six other rows above. The remaining six conditions show no clear difference. All tables: `results/phase2/step5/1a_seed42/report.md`.
- **What it does not show:** why. 1a differs from the current CNN in data, early stopping and batches together, and a gap from one run each may be run-to-run variation.
- Gaps under about 15 points between single training runs won't be treated as real effects. Decided after seeing 1a, before the results of 1b and 2.
- **Clean-up:** 9 files, 16.3 GB, deleted as approved. 1a's best weights kept.
- **Hours:** 2.52 used. At most 6.96 in total if 1b and 2 both run 100 epochs. Limit 7.5.

**Model 1b, fixed before training (cells 62 to 66).** The one change from 1a: half of the non-copies are lookalikes, in training and validation. Main comparison: 1b against 1a on the same 300 queries, right song, on control, key_5, partial_4_moved and combined. The other 12 conditions and exact window are secondary. Same stopping rule and checks as 1a. The validation losses of 1a and 1b cannot be compared, because their pairs differ. Predictions: not recorded. After scoring, only 1b's resume checkpoints are deleted (user's OK).
- **Limits:** picture overlap is close to what the CNN sees, so these are hard for the CNN and do not always sound alike. They depend on notes being at the same time and pitch.

**Model 1b result (Dec 28, 2026, one run, seed 42).** Stopped at epoch 82, best epoch 57, validation loss 0.0145, 2.17 hours of training. Checks: best weights gave the same loss again; the current CNN repeated step 3 (largest difference 0.000014); earlier files unchanged. 300 queries, 95% intervals by song.

| Right song | Model 1b | Model 1a | Gap (1b minus 1a) |
| --- | --- | --- | --- |
| control (main) | 97.67 | 97.00 | +0.67 (-1.38 to +2.90) |
| key_5 (main) | 8.67 | 5.00 | +3.67 (+0.33 to +7.07) |
| partial_4_moved (main) | 11.67 | 14.07 | -2.40 (-6.65 to +1.66) |
| combined (main) | 6.00 | 5.33 | +0.67 (-2.68 to +3.99) |
| key_2 | 38.00 | 12.33 | +25.67 (+19.67 to +31.53) |
| shift_2 | 86.67 | 79.00 | +7.67 (+2.31 to +12.79) |
| partial_4 | 38.67 | 46.00 | -7.33 (-13.95 to -0.67) |

- **Main comparisons, by the 15-point rule:** no real effect on any of the four. The key_5 interval leaves out zero, but the gap is only 3.67 points.
- **Secondary:** key_2 is the only gap from 1a above 15 points (exact window +25.83, 20.03 to 31.54). shift_2 and partial_4 are under 15. The remaining nine conditions show no clear difference.
- **Caution on key_2:** 1a was 14.33 below the current CNN there, and 1b is 11.33 above it (38.00 against 26.67), under 15. So part of the gap may be 1a's run being low.
- **Against the current CNN (not the planned comparison, no intervals worked out):** partial_4 is 18.33 lower (38.67 against 57.00), the only right song gap above 15. 1b differs from the current CNN in several ways, so this does not show why.
- **Edit distance on raw notes** is ahead of 1b on all 16 conditions, right song. All tables: `results/phase2/step5/1b_seed42/report.md`.
- **Clean-up:** 4 files, 9.8 GB, deleted as approved. 1b's best weights kept.
- **Hours:** 5.15 used. Epochs 25 to 70 were mostly slow (up to 128 s instead of about 56 s), cause not known; this cost about 0.7 hours. Forecast with model 2 running all 100 epochs: 8.06 hours, above the 7.5 limit, so model 2 waits for the user's decision.
- **Exact window on the light edits (control), 1b beside 1a, from the saved results:** 89.83 (86.39 to 92.90) against 88.50 (84.87 to 91.64), gap +1.33 (-1.61 to +4.32). Not a real effect by the 15-point rule. The current CNN has 88.17.

**Limit raised to 9 hours, and model 2 fixed before training (Dec 28, 2026, cells 67 to 71).**
- **New limit: 9 A100 hours in total** (was 7.5), the user's decision. Reason: 5.15 hours are used, partly because of slow epochs in 1b. With model 2 the forecast is 8.06 at most, and model 2 is the only model trained on the harder copies. Known when deciding: the results of 1a and 1b, none of model 2's.
- **Stop at a save point:** at every save (5 epochs) the forecast is worked out again: hours used, the remaining epochs up to 100 at the average time of the last 5, the remaining saves, scoring, and 0.15 hours for checks. Above 9, training stops there and keeps everything, so it can continue later. A half-trained model is never scored.
- **Slow epochs:** normal is 60 s per epoch for model 2 (test run). Three in a row above 90 s give a warning, not a stop.
- **Before training:** the GPU's memory and use are printed, with a warning if something else seems to be running on it.
- **Model 2:** the one change from 1b is the copies: 25% light and 75% harder, in training and validation. Main comparison: 2 against 1b on the same 300 queries, right song, on control, key_5, partial_4_moved and combined. The other 12 conditions and exact window are secondary. Same early stopping, checks and 15-point rule. Its validation loss cannot be compared with that of 1a or 1b, because the pairs differ. Predictions: not recorded.
- **Deleting (user's OK):** only model 2's resume checkpoints, after it is scored on all conditions and its best weights are checked.

**Model 2 result (Dec 28, 2026, one run, seed 42).** Stopped at epoch 89, best epoch 64, validation loss 0.1084, 1.71 hours of training. Checks: best weights gave the same loss again; the current CNN repeated step 3 (largest difference 0.000014); earlier files unchanged. 300 queries, 95% intervals by song.

| Right song | Model 2 | Model 1b | Gap (2 minus 1b) | Edit distance, raw notes |
| --- | --- | --- | --- | --- |
| control (main) | 97.00 | 97.67 | -0.67 (-2.91 to +1.33) | 100.00 |
| key_5 (main) | 99.67 | 8.67 | +91.00 (+87.75 to +94.12) | 82.72 |
| partial_4_moved (main) | 72.67 | 11.67 | +61.00 (+55.08 to +66.77) | 94.00 |
| combined (main) | 98.00 | 6.00 | +92.00 (+88.78 to +95.07) | 83.06 |
| key_2 | 100.00 | 38.00 | +62.00 (+56.58 to +67.75) | 86.72 |
| pitch_50 | 98.67 | 81.00 | +17.67 (+12.87 to +22.76) | 100.00 |
| partial_2 | 81.00 | 6.00 | +75.00 (+69.93 to +79.67) | 61.83 |
| partial_4 | 91.00 | 38.67 | +52.33 (+45.95 to +58.33) | 95.94 |
| partial_6 | 96.00 | 86.00 | +10.00 (+5.63 to +14.43) | 99.72 |

- **Main comparisons, by the 15-point rule:** large gains on key_5, partial_4_moved and combined. No real change on control.
- **Secondary:** also above 15 points on key_2, pitch_50, partial_2 and partial_4. No gap on the other conditions reaches 15.
- **Exact window:** control 89.83 for both. key_5 96.88 and combined 93.88, but partial_4_moved only 23.17 (1b: 2.00). partial_6 is 8.17 lower than 1b, under 15. All tables: `results/phase2/step5/2_seed42/report.md`.
- **Against edit distance on raw notes (not the planned comparison, no intervals worked out):** model 2 is higher on key_2, key_5, combined and partial_2, equal at 100 on four conditions (pitch_10, pitch_25, rhythm_10, rhythm_25), and lower on eight, most of all partial_4_moved (-21.33) and shift_2 (-13.34).
- **What it does not show:** that the CNN copes with kinds of edits it has not seen. Model 2 trained on the same kinds as in the test; for `combined`, only the combination was new. Synthetic copies and one run only.
- **Editor disconnect:** the editor lost its connection during training, but the run went on. Cells 67 and 68 were started again in a second kernel while it was still running. Cell 68 warned about other work on the GPU and was interrupted before its first epoch; the first run finished by itself. Scoring was done in the second kernel.
- **Clean-up:** 4 files, 9.8 GB, deleted as approved. Model 2's best weights kept.
- **Hours:** 8.15 counted, limit 9. The time when both kernels were open may be counted twice.

### Phase 2, step 5b: edits model 2 never trained on (fixed Dec 28, 2026, before building or scoring)
Plan: `docs/roadmap/phase2_step5b_plan.md`. No new training.
- **Question:** does training on harder copies also help with kinds of edits that were not in training?
- **Queries and search:** the 300 queries of step 5, against all 3,929 clean test originals. Seed 42.
- **Conditions:**
  - `tempo_fast`: all times divided by 1.25. The melody ends after 25.6 beats and the rest is empty.
  - `tempo_slow`: all times multiplied by 1.25, cut at 8 bars.
  - `added_10`, `added_25`: that share of extra notes (rounded, at least 1). A random note of at least 0.2 beats is cut in half and a new note, 1 to 4 semitones away, fills the second half. Every original note keeps its start. The 10% are among the 25%.
  - `octave_25`: the notes changed in `pitch_25`, each moved 12 semitones up or down at random.
  - `partial_4_key_5`, **seen in training:** the bars, host and position of `partial_4`, with only the copied bars moved by the 5 semitones of `key_5`. It is reported apart. In step 3 no simple method did well on both key changes and partial copies; the two together were not scored.
- **Impossible edits** are skipped with the reason, never replaced. That query is then left out for every method in that condition. More than 30 of 300 skipped in a condition: stop and ask.
- **Never in training, from the code:** no edit changes the tempo of a whole melody or adds notes inside it. Partial copies do have another song's notes around the copied bars. Pitch changes stop at 6 semitones and key changes at 7, so octave jumps are not an edit; the light `switch` edit can still swap two notes an octave apart.
- **Check on the real training copies, before building:** all light copies, and every copy model 2 saw in 5 of its epochs (1, 16, 31, 46, 61). A whole-melody tempo change or added notes: stop. Octave jumps from `switch` are expected (user's decision) and do not stop anything; the share of copies with one and the average share of notes affected are reported.
- **Methods:** model 2, model 1b, the current CNN and the 8 simple methods of step 3, unchanged. CNN scoring in fp32 with TF32 off, after 20 saved control scores per CNN repeat within 0.001.
- **Report:** right song (main) and exact window, 95% intervals by song, for every method, and model 2's gap to every other method.
- **Main comparison:** model 2 against 1b, right song, on the five unseen conditions.
- **Reading the gain:** at least 15 points above 1b with an interval that leaves out zero: the training carries over to that edit. 1b above 85: no room to show a gain. Anything else: no clear gain. Model 2 at least 15 points below 1b is flagged, whatever the interval.
- **Reading model 2's own right-song score** (added by the user): 85 or more, handles it; 50 to 85, partly; below 50, fails.
- **Against the simple methods:** the same 15-point line, because model 2 is one training run.
- **A100:** about half an hour, approved. 8.15 hours are counted so far, limit 9.
- **Known before this was fixed:** all results of steps 0 to 5. None of the six new conditions had been built or scored.
- **Predictions:** not recorded.

**Added to step 5b: all light-edit queries (fixed Dec 28, 2026, before any step 5b cell was run).**
- **What:** model 2 and 1b on all 3,929 light-edit queries of the version 2 clean test set, against all 3,929 originals. Right song and exact window, overall and by edit type (`remove`, `reverse`, `switch`, `transfer`), 95% intervals by song.
- **Next to:** the current CNN (saved Phase 1 scores) and edit distance (version A, computed again). Both must give the version 2 baseline again: 85.88 and 98.12 exact window, 96.69 and 99.58 right song.
- **Check:** the new scores must repeat the 300 control queries saved in step 5 within 0.001.
- **Reading:** the 15-point rule applies here too. Smaller gaps are shown with intervals but not treated as real effects of training.
- **A100 forecast:** about 9.1 hours in total: 8.15 counted, 0.32 for the six conditions, 0.47 for the light edits, about 0.2 for setup and checks. **The limit for step 5b is now 9.5 hours** (user's decision); above that, stop and ask. The forecast is printed in cell 72, before the A100 is needed.
- **Known before this was fixed:** the 300-query control results of step 5 (right song 97.00 for model 2, 97.67 for 1b) and the baselines above. Predictions: not recorded.
- **Cells:** 78 scores the light edits. The results are now cells 79 (new conditions) and 80 (light edits).

**Step 5b, cells 72 to 76 (Dec 28, 2026, before any CNN scoring).** All PASS.
- **Never in training, confirmed:** no whole-melody tempo change and no added notes in any light copy (37,687 training, 4,317 validation) or in the 282,917 copies model 2 saw in 5 of its epochs.
- **Octave jumps by chance:** in 4.29% of the `switch` training copies (401 of 9,350), with 7.6% of the notes affected in those. Over all light training copies: 1.12%. Over the copies model 2 saw in the 5 epochs: 0.28%, with 9.0% of the notes affected in those; 49 copies had a quarter of the notes or more.
- **Key plus partial** was 3.2% of the copies model 2 saw.
- **Copies:** 300 built in every condition, except 299 for `added_10` and `added_25` (one query has too few notes long enough to cut in half). `tempo_slow` cuts off 19.5% of the notes on average. The separate checker found no problem.
- **Pictures:** the user checked the 12 examples and found them right.
- **Simple methods** are scored and saved; the results have not been looked at.
- **A100 forecast:** 9.13 hours in total, limit 9.5.

**Step 5b results (Dec 28, 2026).** Checks: each CNN repeated its saved control scores (largest difference 0.000024); the current CNN and edit distance repeated the version 2 baseline; earlier files unchanged. 95% intervals by song.

| Right song | Model 2 | Model 2 alone | Model 1b | Gap (2 minus 1b) | Against 1b |
| --- | --- | --- | --- | --- | --- |
| tempo_fast | 23.33 | fails | 84.67 | -61.33 (-67.35 to -55.15) | FLAG: 15 or more below |
| tempo_slow | 25.67 | fails | 67.33 | -41.67 (-48.08 to -34.88) | FLAG: 15 or more below |
| added_10 | 100.00 | handles it | 99.67 | +0.33 (+0.00 to +1.03) | no room to show a gain |
| added_25 | 99.00 | handles it | 99.33 | -0.33 (-1.74 to +1.04) | no room to show a gain |
| octave_25 | 96.33 | handles it | 96.67 | -0.33 (-3.31 to +2.35) | no room to show a gain |
| partial_4_key_5 (seen in training) | 90.33 | handles it | 2.00 | +88.33 (+84.51 to +91.64) | large gain (seen in training) |

- **Main answer:** no gain carried over to an unseen edit. On added notes and octave jumps 1b was already above 85, so a gain could not show. On tempo, model 2 is far below 1b and also below the current CNN (84.33 and 70.00).
- **What this adds to step 5:** the harder copies gave large gains on most of the edits they contained, and came with a large loss on tempo, which they did not contain. The cause was not tested, and it is one training run per model.
- **Simple methods, right song:** edit distance on pitch steps gets 99.83 and 94.28 on tempo, and at least 99 on added notes and octave jumps. Edit distance on raw notes fails on tempo (12.64 and 8.15), because every length changes.
- **partial_4_key_5:** model 2 (90.33) and 3-grams on pitch steps (88.50) are not clearly different: +1.83 (-3.08 to +6.73). In exact window model 2 is ahead of them, 70.00 against 53.14: +16.86 (+9.86 to +23.29).

All 3,929 light-edit queries:

| | Model 2 | Model 1b | Current CNN | Edit distance (version A) |
| --- | --- | --- | --- | --- |
| Right song | 96.05 | 97.17 | 96.69 | 99.58 |
| Exact window | 88.32 | 88.89 | 85.88 | 98.12 |

- **Light edits:** no gap between the CNNs reaches 15 points, overall or by edit type. The largest right-song gap is `remove`, model 2 minus 1b: -4.33 (-6.18 to -2.59). Edit distance is ahead of both new models on every edit type, in both scores.
- **Hours:** 9.39 counted, limit 9.5. Part of the scoring ran up to about twice as slow as expected, cause not known. Full tables: `results/phase2/step5b/report.md` and `results/phase2/step5b/light/report.md`.

### Corrections after three reviews (Dec 28, 2026)
Reviews: [A, data and copies](reviews/review_A.md), [B, scoring](reviews/review_B.md), [C, training](reviews/review_C.md). No reported score was found to be wrong. No experiment was rerun, and no result file, source code or saved condition name was changed. Older entries stay as written; where they differ from this entry, this entry is right.

| # | Correction | Why |
| --- | --- | --- |
| 1 | "Tempo" is now "time stretch": all note times stretched by 1.25 against the bar grid (`tempo_slow`), or squeezed by the same factor (`tempo_fast`). The code and files keep the old names, and so does the step 5b plan | Windows are stored in beats, so a real tempo change leaves the data identical. A tempo change was never tested |
| 2 | "Duplicate-free" is now "with detected duplicates removed" | The rule misses some shared tunes |
| 3 | Added: 122 clean test windows (17 songs) share a tune with a training song. Exact-window gap without the windows 11.97, without the songs 12.01, instead of 12.24. Right song 2.95 and 3.04, instead of 2.88 | Shows the size of what the rule missed. It is a low count: 21 of 34 known duplicates found, 414 windows too short to test |
| 4 | Model 2's non-copies also use harder edits. The step 5 entry calls the copies "the one change from 1b" | When a non-copy shows a copy of the other song, model 2 makes it with the harder recipe. The gap to 1b is not only about the copies |
| 5 | Likely reason for the time-stretch loss: model 2 learned to ignore exact pitch. Supported, not proven. The step 5b entry says the cause was not tested | Review C found no bug, and its checks fit this reason. No model was trained without key changes |
| 6 | "Rests and lengths rescue raw notes after a key change" is now "probably because of the rests" | Best section on notes keeps the lengths, drops the rests and gets 29.37% against 83.04%. Rests and lengths were not tested separately |
| 7 | 18 weak changes of places with the CNN in step 4, not 19 | Miscounted. The saved notebook output lists 18 |
| 8 | Pool of 10: "almost no difference" instead of "0.07 points" | The exact gap is 0.06 points (0.00 to 0.12). The 0.07 came from 20 random draws |
| 9 | The summary's opening now says which steps use harder edits and which score the tables show | It still described step 0 only, so a right-song score could be read as exact window |
| 10 | Status lines updated in `CLAUDE.md`, `README.md` and both roadmaps | They were out of date |
| 11 | The 15 links sampled in the 109-song group involve one **or two** repeated pitches. The version 2 entry says one | The diagnostic output says one or two |

**Limits added to the summary**
- **Data (A):** shared tunes inside the test set were not searched for; 2 of 446 song links may be accidental; the stretched copies lose 19.5% of their notes; "added notes" also halves the original note that is split.
- **Step 5 queries (A):** 7 of the 300 are among the 122 windows, and 21 come from those 17 songs. The new models were not rescored without them.
- **Scoring (B):** intervals of 100.00 to 100.00 are too narrow; two step 4 checks sound stronger than they are; git confirms the 15-point rule only as set before the model 2 results; 11 step 3 conditions and the 16 harder conditions of step 4 were not rescored with separate code.
- **Training (C):** 18 of 262 test songs have a window at least 85% similar to a training window (41 at 80% or more); 2 test windows are identical to a training window; the 300 validation windows used as hosts in the test's partial copies also helped choose the best epoch; model 2's own training pairs were not rebuilt.

**Tests added:** one for each of the 10 planted bugs that the old tests missed (review B, M1), in `tests/test_phase2_step3.py`, `test_phase2_step4.py` and `test_phase2_step5b.py`. Each passes on the real code and fails when its bug is planted in a scratch copy.

**Two failing tests in `tests/test_phase0.py` (checked Dec 28, 2026, not fixed).** Both are mistakes in the tests. The code they test is right, and no Phase 1 or Phase 2 result is affected.
- **`test_replay_song_segmentation_filters_and_duplicates`:** it compares a whole pandas column with `pytest.approx`, which gives False even when every value is close enough. The values are right (1.3333 for 4/3), and the checks after that line also hold. The code that made the real windows (`src/data/segment.py`) keeps the same windows on this example.
- **`test_generate_step5_suite_and_diff_table`:** it expects a copy moved to another key to have an edit distance of 16, one edit per note. The made-up melody is a repeating scale, so after a 3-semitone move most notes line up again a few places later, and the right distance is 11. RapidFuzz also gives 11, and agrees with the Phase 0 edit distance on 2,000 random pairs.
- **Why no result is affected:** both functions are in `src/phase0.py`, which only the Phase 0 notebook work uses. No other file in `src/` imports it.
- **Other failures on the user's Mac:** five older tests in `test_extract.py`, `test_pairs.py` and `test_screen_lmd.py` fail there because they write to Colab's `/content/drive`.

**Follow-up (Dec 28, 2026):** the two `tests/test_phase0.py` tests above were fixed in commit `bf2809b`. `src/phase0.py` was not changed.
