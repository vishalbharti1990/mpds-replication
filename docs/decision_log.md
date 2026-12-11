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
- **CPU Runtime Setup Guard (`notebooks/driver.ipynb` Cell 1):** Guarded `nvidia-smi` with `shutil.which("nvidia-smi")` so CPU-only runtimes do not raise `FileNotFoundError` when `nvidia-smi` is absent.
- **Multiprocess MIDI Extraction & Progress Logging (`M1`, `M2`):** Added periodic throughput/ETA logging to `screen_lmd.py` (`M1`) and `ProcessPoolExecutor` (`spawn`, `os.cpu_count()` workers when `num_workers: auto`) + ETA logging to `extract.py` (`M2`).
- **Vectorized / Multi-Core Baseline Matrices (`M10` `src/baselines.py`):** Replaced the `O(N^2)` Python `Counter`/`set` double loop in `compute_baseline_score_matrices` with an inverted postings index over `orig` n-grams plus multi-core RapidFuzz C++ `cdist(..., workers=-1)` over mapped non-surrogate characters, preserving identical mathematical results while cutting `5,112 x 5,112` runtime from ~30+ min to ~7.5s.
- **Pre-Sigmoid `float32` Logits for Ranking (`M9` `src/eval_ranking.py`):** Removed `torch.sigmoid` from `bfloat16`/`float16` autocast in `compute_head_similarity_matrix` and scored ranking on pre-sigmoid `float32` logits (and computed `sigmoid` in `float32` outside autocast in `evaluate_pair_classification`). In `bfloat16`, `sigmoid(logits)` saturates to exact `1.0` above `logit ~ 6.24`, creating random tie-breaking losses; scoring on raw `float32` logits preserves exact monotonic ranking (`E1` full-pool accuracy: `69.82% -> 83.12%`).

### Phase 0 & Phase 1 Governance Decisions (Dec 2026)
- **Phase 0 Exploratory Audit (`docs/roadmap/Phase 0 ...md`):** Before running any Phase 1 validation or Phase 2 retraining, inspect a fixed, seed-pinned stratified sample of **12 songs × 3 windows** (`results/phase0/sample_ids.json`: 4 random test songs, 2 in 3/4 or 2/4, 2 near the 80% rest filter, 2 with extreme note durations, and 2 suspected LMD near-duplicates) via MIDI round-trip checks, FluidSynth audio playback, aligned multi-representation feature plots, and full-dataset histograms (`notebooks/phase0_explore.ipynb`, `results/phase0/`).
- **Baseline Timing Precision & Single Source of Truth (`C1` / `V6.1–V6.4`):** Initial `E6` baselines quantized durations to `0.01` beats (`round(duration, 2)`), whereas `M5` piano-roll images quantize time to a `0.1`-beat grid (`floor(t * 10 + 0.5)`). Phase 1 standardizes timing quantization to a single shared helper imported from `src/data/render.py` and re-evaluates all four baselines on both the `0.1`-beat grid (`V6.2`) and pitch-only tokens (`V6.3`), plus a transposition sanity check (`V6.4`).
- **Commit-Frozen Validation & Independent Cross-Checks (`V0`, `V3–V5`, `V7`):** Phase 1 freezes the current commit and `pip freeze` before edits, reproduces reported `E1/E2/E6` numbers from a clean kernel (`V0.1–V0.5`), and audits four inflation-prone components independently: split disjointness & LMD near-duplicates (`V4.1–V4.5`), ranking harness & tie-breaking (`V3.1–V3.9`), generator edit counts & `k`-scaling (`V5.1–V5.8`, explicitly checking whether `switch`/`transfer` scale with `k`), and frozen CNN `model.eval()` `float32`-logit scoring (`V7.1–V7.6`).
- **Shared Candidate Pools & Statistical Uncertainty (`V8.1–V8.4`):** Pool evaluations (`10 / 100 / 1,000 / 1,769 / all`) use one seeded, shared candidate-ID list across all methods, averaged over 20 repeated draws (`V8.2`), with 1,000-resample query-level bootstrap 95% CIs (`V8.1`, `V8.4`) and McNemar's paired test between CNN and edit distance (`V8.3`). Because CNN weights remain frozen in Phase 1, intervals capture test-query sampling variance only (not multi-seed retraining variance).
- **Pre-Registered Interpretation Thresholds:** Fixed prior to running Phase 1 checks — on the `0.1`-beat grid (`V6.2`), `edit_distance >= 90%` confirms the baseline reversal is robust to timing precision; `83%–90%` is reported as protocol sensitivity; `< 83%` attributes the reversal to timing precision. Any `V3`/`V5` failure halts interpretation until fixed and rerun; `V4.4` cross-split near-duplicates inform whether `E1` is retrained in Phase 2.









