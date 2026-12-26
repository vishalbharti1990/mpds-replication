# MPD-S Replication Spec

**Paper:** Park, K., Baek, S., Jeon, J., & Jeong, Y.-S. (2022). Music Plagiarism Detection Based on Siamese CNN. *Human-centric Computing and Information Sciences, 12*, Article 38, pp. 1–10. https://doi.org/10.22967/HCIS.2022.12.038

**Purpose of this document:** a build specification to hand to a generative AI one module at a time. It turns the paper into concrete instructions, gives a default for every point the paper leaves open, and attaches an acceptance check to every module so you can verify the generated code.

**Status:** nothing in this spec has been run yet. Time, memory, and count estimates are targets to confirm, not guarantees.

---

## 0. What the paper specifies (reference facts)

Use these as ground truth. Where this spec departs from them, the decision log (section 4) says so.

**Data**
- Source: Lakh MIDI dataset; 3,299 MIDI files kept after excluding files without vocal tracks or with polyphony.
- Parsing: music21. Note vector = MIDI pitch 0–127, rest = −1. Rhythm vector R_i = O_{i+1} − O_i (Eq. 1).
- Time signatures (counted per bar): 4/4 = 152,796; 3/4 = 8,033; 2/4 = 5,542; 5/8 = 61; 7/4 = 13. Everything scaled to 4/4 (Eq. 2, printed as R_i = (y/x) × 4, where x = note value per beat and y = number of beats).
- Windows: 8 bars, sliding by 4 bars → 37,920 windows.
- Filters: drop windows where rests exceed 80% of notes, and repeated identical windows within a song → 17,695 kept (the text also says 17,965 once; only 17,695 is consistent with the totals below).

**Images**
- 128 (pitch) × 320 (time) grayscale, values 0 and 255. Width = 32 quarter-note beats at 0.1 resolution.

**Plagiarism generation**
- 17,695 plagiarized windows, one per original, using four methods: remove, reverse (on note and rhythm vectors), transfer, and switch (on note vectors). The abstract instead names transposition, note changes, swapping, and shift.

**Splits**
- 35,390 items (17,695 originals + 17,695 plagiarized) split 28,312 / 3,540 / 3,538 (train / validation / test).

**Model (Table 2)**

| Layer | Input shape | Output shape | Params |
|---|---|---|---|
| Conv2d-1 | (1, 128, 320) | (16, 63, 159) | 144 |
| BatchNorm2d-1 | (16, 63, 159) | (16, 63, 159) | 32 |
| Conv2d-2 | (16, 63, 159) | (64, 31, 79) | 9,216 |
| BatchNorm2d-2 | (64, 31, 79) | (64, 31, 79) | 128 |
| Conv2d-3 | (64, 31, 79) | (128, 15, 39) | 73,728 |
| BatchNorm2d-3 | (128, 15, 39) | (128, 15, 39) | 256 |
| Conv2d-4 | (128, 15, 39) | (128, 13, 37) | 147,456 |
| BatchNorm2d-4 | (128, 13, 37) | (128, 13, 37) | 256 |
| Conv2d-5 | (128, 13, 37) | (256, 11, 35) | 294,912 |
| BatchNorm2d-5 | (256, 11, 35) | (256, 11, 35) | 512 |
| Linear-1 | (256, 11, 35) | 4,096 | 403,701,760 |
| BatchNorm1d-1 | 4,096 | 4,096 | 8,192 |
| Linear-2 | 4,096 | 512 | 2,097,152 |
| BatchNorm1d-2 | 512 | 512 | 1,024 |
| Linear-3 | 512 | 1 | 512 |

Derived from the table: all convolutions are 3×3, no padding, no bias; strides 2, 2, 2, 1, 1; linear layers have no bias; flattened feature size = 256 × 11 × 35 = 98,560. Total = **406,335,280** parameters. Fig. 2 shows the fully connected head applied to the element-wise absolute difference of the two branches' flattened features (labelled "Flatten Layer + sigmoid"), which is how the paper implements its L1 distance.

**Training**
- Adam, learning rate 3e-4, weight decay 6e-5. Fig. 3 x-axis runs to 100 epochs. Original hardware: Intel Core i9-10800K, GeForce RTX 3090.

**Evaluation**
- "Similarity ranking": a plagiarized item is detected correctly if its original receives the highest similarity score.

**Reported results**

| Table | Setting | Accuracy (%) |
|---|---|---|
| 3 | SimpleCNN (MPD-S) | 98.70 |
| 3 | ResNet-50 | 95.65 |
| 3 | ResNeXt-50 | 93.95 |
| 3 | EfficientNet | 31.94 |
| 4 | Sum common | 39.91 |
| 4 | Ukkonen | 46.07 |
| 4 | Tversky-equal | 46.58 |
| 4 | Edit distance | 76.03 |
| 5 | POP909 (909 songs, 1,285 windows) | 94.79 |
| 5 | Musedata (439 / 615) | 99.68 |
| 5 | MTC-LC-1.0 (4,830 / 3,690) | 99.21 |
| 5 | MTC-ANN-2.01 (360 / 200) | 99.00 |
| 5 | MTC-FS-1.0 (4,120 / 2,526) | 99.05 |

The "22.67% higher" claim is 98.70 − 76.03, i.e. percentage points, not a relative improvement.

**Not specified by the paper:** how negative pairs are built, the ranking candidate pool, split unit (song vs. item), generator parameters, loss function, batch size, model-selection rule, activation in the FC head, vocal-track identification rule, and the Table 5 training protocol. Section 4 sets defaults for all of these.

---

## 1. Ground rules for using gen AI

- **One module per prompt.** Paste sections 2–3, the relevant decision-log rows, and a single module spec. Require unit tests for that module's acceptance criteria.
- **All choices live in `config.yaml`.** No module hardcodes a value that appears in the decision log.
- **No improvements.** Forbid added dropout, pooling, AdamW, schedulers, or architectural changes. This is a replication.
- **Assumption list.** Every prompt ends by asking the model to list assumptions not in the spec. Copy them into `docs/decision_log.md`.
- **Verify, don't trust.** Run the acceptance tests yourself; check numbers by hand where possible.
- **Disclose AI use** in your write-up according to your institution's policy.

---

## 2. Compute environment

### 2.1 Runtimes and what to use them for

| Task | Runtime | Reason |
|---|---|---|
| M1–M6 (screening, extraction, windows, generators, splits) | CPU-only | No GPU needed; don't spend GPU units |
| Unit tests, dry run, overfit test (E0) | T4 or L4 | Cheap debugging |
| M0 benchmark | A100 and G4 | Pick the cheaper one per epoch |
| Main training (E1, E2, E5, E7) | A100 or G4, whichever M0 shows is cheaper per epoch | Training step is memory-bandwidth bound |
| Ranking evaluation (M9) | Same GPU type as training | Large VRAM allows caching all test features |
| Baselines (M10) | CPU-only | String algorithms |
| Backbone comparison (E8) | A100 or G4 | Feasible with the larger GPUs |

GPU notes:
- **T4 (16 GB):** slowest, no fast bf16. Debugging only.
- **L4 (24 GB):** bf16 and more memory, but memory bandwidth (~300 GB/s) is similar to the T4, so only a modest speedup here.
- **A100 (40 or 80 GB):** roughly 5× the T4's bandwidth; bf16 and TF32. Check `nvidia-smi` for which size you got.
- **G4 = NVIDIA RTX PRO 6000 Blackwell (96 GB, ~1.6 TB/s):** fastest and most expensive per hour. Blackwell needs a recent PyTorch build (roughly 2.7+ with CUDA 12.8+); M0 must confirm support before use.

Why bandwidth matters: Linear-1 holds ~404M parameters. Every step Adam reads and writes weights, gradients, and two moment buffers for it (~6.5 GB of fp32 state for that layer alone), so bandwidth, not FLOPs, mostly sets step time.

### 2.2 Storage

- Raw MIDI on the local Colab disk (Drive is very slow with many small files).
- Processed tables, splits, checkpoints, metrics, and logs on Google Drive.
- A full checkpoint with optimizer state is ~5 GB. Keep only:
  - `last.pt` (weights + optimizer + scaler + RNG states), written every 5 epochs;
  - `best.pt` (weights only), written whenever validation loss improves.

### 2.3 First notebook cell (every runtime)

1. Mount Google Drive.
2. Run `nvidia-smi` (GPU runtimes).
3. `pip install music21 mido pretty_midi torchinfo pandas pyarrow rapidfuzz pyyaml`
4. `pip freeze > /content/drive/MyDrive/mpds/results/env_<runtime>.txt`
5. Print `torch.__version__`, `torch.version.cuda`, `torch.cuda.get_device_name()`, `torch.cuda.get_device_capability()`.

### 2.4 Device profile in `config.yaml`

```yaml
device_profile: auto        # t4 | l4 | a100 | g4 | auto (detect from GPU name)
precision: auto             # fp16 + GradScaler on T4; bf16 (no scaler) on L4/A100/G4
allow_tf32: true            # ignored on T4
num_workers: auto           # os.cpu_count() - 1
preload_images: auto        # render all images into RAM if system RAM > 30 GB (~1.5 GB uint8)
batch_size: 64              # replication setting (D16); do NOT scale with GPU memory
eval_batch_size: auto       # may scale with GPU memory; evaluation only
```

---

## 3. Repository layout

```
mpds/
  README.md                        # repository overview, setup, and results summary
  .gitignore
  config.yaml                      # every decision in section 4, with defaults
  docs/
    decision_log.md                # module assumptions and post-spec fixes
    specs/
      mpds_replication_spec.md     # full replication specification
    roadmap/
      roadmap.md                   # completed milestones and follow-up roadmap
  src/
    bench.py                       # M0
    data/
      screen_lmd.py                # M1
      extract.py                   # M2
      segment.py                   # M3
      plagiarize.py                # M4
      render.py                    # M5
      pairs.py                     # M6
    model.py                       # M7
    train.py                       # M8
    eval_ranking.py                # M9
    baselines.py                   # M10
  tests/                           # pytest, one file per module
  notebooks/mpds_replication_and_phase1.ipynb  # calls into src/ only; contains no logic
  results/                         # reports, analyses, metrics JSON, manifests, bench files
```

Every script accepts `--config`, `--seed`, and `--dry_run`. Dry run = about 50 songs through the whole pipeline. Get the dry run passing before touching the full dataset.

---

## 4. Decision log

Defaults for everything the paper leaves open. "Ablate" = run the alternative later as a sensitivity check.

| ID | Open question | Default | Alternative to ablate |
|---|---|---|---|
| D1 | Which track is the vocal? | Track name matches `vocal\|voice\|vox\|sing\|melody` (case-insensitive), excluding channel 10 | GM programs 52–54 (choir/voice) |
| D2 | When is a track polyphonic? | Reject the song if >5% of its notes overlap another note or are chords | Reduce chords to top note |
| D3 | How is Eq. 2 applied? | (y/x)×4 = bar length in quarter notes; rescale every bar to 4 quarters (factor 4 / bar length) | No rescaling; regroup into 4-quarter blocks |
| D4 | Pickup bars and meter changes | Scale each bar by its own time signature; drop an incomplete first bar | — |
| D5 | Rest filter | Drop window if >80% of its elements are rests (count-based) | — |
| D6 | Duplicate filter | Within a song, keep only the first of identical windows | — |
| D7 | Drawing notes | Fill pixels from onset to onset + duration; row = 127 − pitch; rests blank | Onset pixel only |
| D8 | Time quantization | column = `floor(t*10 + 0.5)`, clipped to [0, 320] | — |
| D9 | Generator settings | Each edit touches k ∈ {1..4} elements (uniform); one method per copy | Severity sweep (E5) |
| D10 | Negative pairs | Window from another song: 50% its original, 50% its plagiarized copy | Originals only |
| D11 | Negative:positive ratio | 1:1, negatives resampled each epoch | Fixed negatives |
| D12 | Split | 80/10/10 by song, seeded | Paper-style random split by item (E2) |
| D13 | Sigmoid on features | Sigmoid after flatten, as in Fig. 2 | No sigmoid |
| D14 | Activation in FC head | ReLU after each BatchNorm1d | — |
| D15 | Loss | `BCEWithLogitsLoss` on the final output | — |
| D16 | Batch size, epochs | 64, 100 epochs | 32 / 128 |
| D17 | Checkpoint evaluated | Lowest validation loss | Last epoch |
| D18 | Ranking pool | All test originals, plus fixed pool sizes {10, 100, 1000} | — |
| D19 | Hardware consistency | All seeds of an experiment on the same GPU type; GPU recorded in every metrics file | — |

Why D10 matters: if negatives are always clean originals, the model can learn "edited-looking input → plagiarism" (e.g. gaps left by `remove`) without comparing the two melodies. Mixing in edited windows from other songs removes that shortcut.

---

## 5. Module specs

### M0 — Benchmark (`bench.py`)

- **Process:** build the M7 model, run 50 training steps on synthetic inputs at batch size 64 with the configured precision.
- **Output:** `results/bench_<gpu>.json` with GPU name, compute capability, PyTorch/CUDA versions, precision, seconds per step, peak VRAM.
- **Decision rule:** cost per epoch = seconds/step × steps/epoch × Colab units/hour (read from the Colab UI and entered manually). Train on the cheaper GPU.
- **Acceptance:** runs on T4, L4, A100, G4. On an unsupported architecture it exits with a clear error message, not a silent CPU fallback.

### M1 — Screen Lakh MIDI (`screen_lmd.py`)

- **Input:** LMD-full (~178k files), downloaded and extracted on local disk.
- **Process:** shuffle file list with the seed. Read track names and notes with `mido`/`pretty_midi` (music21 is too slow for 178k files). Apply D1 and D2. Stop when 3,299 songs pass. Skip unreadable files and count them.
- **Output:** `results/manifest.csv` — `path, md5, track_index, track_name`. Include in the report appendix.
- **Acceptance:** exactly 3,299 rows; for 20 random rows, manual inspection confirms a single-line melody track.

### M2 — Feature extraction (`extract.py`)

- **Process:** parse each manifest file with music21; select the matching part. For every measure record its time signature and elements as (offset, pitch), pitch = MIDI number or −1 for rest. R_i = O_{i+1} − O_i in quarter lengths; the last element uses its own duration.
- **Output:** parquet with one row per element: `song_id, bar_idx, ts_num, ts_den, onset_q, R, pitch`.
- **Acceptance:**
  - Unit test on a hand-built MIDI (C-major scale, one rest, one 3/4 bar) produces the expected rows.
  - Log bar counts per time signature. 4/4 should dominate (paper: ~92% of bars).

### M3 — Time-signature scaling and windowing (`segment.py`)

- **Process:** apply D3/D4 so every bar is 4 quarters. Cut 8-bar windows every 4 bars (32 quarters each). Apply D5, then D6. Store each window's elements as onset, duration, pitch relative to window start; duration = R.
- **Output:** window table `window_id, song_id, start_bar, elements`.
- **Calibration targets:** ~37,920 windows before filtering, ~17,695 after. Exact match is not expected; keeping, say, 90% instead of ~47% means a filter is interpreted differently. Investigate before moving on.
- **Acceptance:** overlapping windows agree on shared bars; a 3/4 bar scales to 4.0 quarters; an all-rest window is removed.

### M4 — Plagiarism generators (`plagiarize.py`)

Each generator is a pure function `(elements, rng, k) → elements`. Each window gets exactly one plagiarized copy from one method chosen uniformly at random; store the method name.

| Method | Operation |
|---|---|
| remove | Delete k elements; later elements shift earlier |
| reverse | Reverse a span of k consecutive elements (pitch and rhythm) |
| switch | Swap the pitches of two non-rest notes; redraw if pitches are equal |
| transfer | Swap the full contents of two different bars in the window |
| transpose | **Off by default** (extension, E7): shift all pitches by ±1–5 semitones, clipped to 0–127 |

- **Acceptance:** output always differs from input; total duration stays within the window; pitches in range; seeded output reproducible; each method used for ~25% of copies.

### M5 — Rendering (`render.py`)

- **Function:** `elements → np.uint8[128, 320]`, applying D7 and D8.
- **Storage:** render on the fly in the Dataset (or preload all into RAM when `preload_images` is true). Store only element lists on disk.
- **Acceptance:** a single note (pitch 60, onset 0, duration 1.0) lights row 67, columns 0–9 and nothing else. Save a PNG grid of 16 original/plagiarized pairs and inspect visually.

### M6 — Splits and pair dataset (`pairs.py`)

- **Splits:** apply D12; a window and its plagiarized copy always share a split. Write `results/splits.json`.
- **Pairs:** positive = (original_i, plagiarized_i), label 1. Negatives per D10/D11, drawn only from other songs in the same split. Items return `(img_a, img_b, label, method)`; pixels scaled to [0, 1].
- **Acceptance:** no song ID in two splits; each batch is 1:1 balanced; no negative pair comes from one song.

### M7 — Model (`model.py`)

- **Branch (shared weights):** 5 × [`Conv2d(k=3, padding=0, bias=False)` → `BatchNorm2d` → `ReLU`] with channels 1→16→64→128→128→256 and strides 2, 2, 2, 1, 1; then flatten (98,560) and sigmoid (D13).
- **Head:** `|f_a − f_b|` → `Linear(98560, 4096, bias=False)` → `BatchNorm1d` → `ReLU` → `Linear(4096, 512, bias=False)` → `BatchNorm1d` → `ReLU` → `Linear(512, 1, bias=False)` → logit. Similarity = sigmoid(logit).
- **Acceptance:**
  - `torchinfo` reproduces every output shape in Table 2.
  - Exactly **406,335,280** trainable parameters.
  - Overfits a 64-pair subset to near-zero loss.

### M8 — Training (`train.py`)

- **Optimizer:** `torch.optim.Adam(lr=3e-4, weight_decay=6e-5)` — plain Adam, not AdamW.
- **Loop:** precision from the device profile; D15–D17; per-epoch CSV of train/validation loss, epoch time, GPU name; checkpoint scheme from 2.2; resume from `last.pt` including RNG states.
- **Acceptance:**
  - Training loss decreases similarly to Fig. 3a.
  - Killing and resuming a run continues the same loss curve.
  - Peak VRAM logged; under 15 GB at batch 64 on a T4.

### M9 — Ranking evaluation (`eval_ranking.py`)

- **Protocol:** for each test plagiarized window, score it against every original in the pool; correct if its own original ranks first. Report every pool size in D18.
- **Efficiency:** run each test image through the branch once and cache the 98,560-value feature (fp16/bf16); then score pairs through the head in batches. Full ranking at ~1,770 test originals ≈ 3M head passes.
- **Also report:** accuracy at threshold 0.5 on balanced test pairs, ROC-AUC, accuracy per generator method, mean ± std over seeds, GPU type.
- **Acceptance:** an untrained model scores ≈ 1/pool size; an oracle scorer scores 100%.

### M10 — Baselines (`baselines.py`)

- **Tokens:** each (pitch, R) element is one token; compare token sequences with the same ranking protocol as M9.
- **Measures:** Sum common (shared n-grams), Ukkonen (sum of absolute n-gram count differences, converted to similarity), Tversky with α = β, normalized edit distance = 1 − Levenshtein / max length (`rapidfuzz`). Default n = 3.
- **Expectation:** ordering matches Table 4 (edit distance highest, n-gram measures well below). Absolute values matter less than ordering, since the paper doesn't give its settings.

---

## 6. Experiments

| ID | Purpose | Setup |
|---|---|---|
| E0 | Sanity | Dry run end to end; 64-pair overfit |
| E1 | Main replication | All defaults, 3 seeds; compare with 98.70% |
| E2 | Leakage | E1 with the paper-style random item split; a large jump over E1 suggests leakage |
| E3 | Task difficulty | Accuracy vs. ranking pool size |
| E4 | Per-method | E1 results broken down by generator |
| E5 | Severity | E1 with k ∈ {1}, {2–4}, {5–8} |
| E6 | Baselines | Table 4 under the same protocol |
| E7 | Extension | E1 model tested on transposed copies never seen in training |
| E8 | Optional | Other backbones (Table 3) and datasets (Table 5) |

Run one seed of each before spending units on three. If compute is limited, E1, E2, and E6 are the core replication.

---

## 7. Build order

1. CPU runtime: M1 → M6, with tests and dry run. Save processed data to Drive.
2. T4/L4: M7 → M9 dry run; pass E0.
3. A100 and G4: M0; choose the training GPU.
4. Training GPU: one seed of E1; compare loss curve with Fig. 3 before launching more seeds.
5. CPU: M10 / E6.
6. Remaining experiments as budget allows.

Keep `docs/decision_log.md` current throughout; it becomes your methods section.

---

## 8. Prompt template (one module per prompt)

```
You are implementing one module of a research replication in Python 3 / PyTorch
for Google Colab. Follow the spec exactly; do not add features, regularization,
or architectural changes. All tunable values must come from config.yaml (schema
below). Use type hints and docstrings, seed every RNG, and write pytest tests for
each acceptance criterion. At the end, list every assumption you made that is not
stated in the spec.

The code must run unchanged on Colab T4, L4, A100, and G4 (RTX PRO 6000
Blackwell) runtimes. Read all hardware-dependent settings from the
device_profile block in config.yaml; never hardcode precision, device
names, or worker counts.

[paste: section 0 facts relevant to this module]
[paste: section 2.4 device profile]
[paste: decision-log rows relevant to this module]
[paste: config.yaml schema]
[paste: the module spec, e.g. M3]
[paste: function signatures of upstream modules it depends on]
```
