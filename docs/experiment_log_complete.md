# MPD-S Replication — Complete Experiment Log & Artifact Catalog

**Last Updated:** December 26, 2026  
**Scope:** Every executed experiment, diagnostic, and Phase 1 closeout audit across:
- **Setup & Dry Run:** `M0`, `E0`
- **Full LMD-full Replication & Ablations:** `M1–M6`, `E1`, `E2`, `E3`, `E4`, `E5`, `E6`, `E7`
- **Phase 0 Exploratory Data Audit:** Steps `0–6` (`phase0_explore.ipynb`)
- **Phase 1 Validation & Robustness Audits:** Precision fix (`P1-A..P1-F`), `V6`/C1 timing parity (`P1-G..P1-I`), Version E rest check & train↔test duplicate audit (`P1-J..P1-L`), and closeout verification (`P1-M..P1-P`)

> **Factual-grounding rule:** Every metric, count, runtime, and path in this document is copied from saved repository files and executed notebook outputs (`notebooks/mpds_replication_and_phase1.ipynb`, `notebooks/phase0_explore.ipynb`, `docs/decision_log.md`, `docs/phase0_notes.md`, `results/replication_report.html`). Unrun Phase 2 items are explicitly labeled **Not run**.

---

## 1. Environment, Storage Map & Shared Configuration

### 1.1 Storage Locations

| Tier | Path | Persistence | Contents |
|---|---|---|---|
| **Local repo (macOS workspace)** | `MPD-S/` | Git repo (`sha256` object format) | Source code (`src/`), tests (`tests/`), `config.yaml`, notebooks (`notebooks/`), docs (`docs/`), narrative reports (`results/*.md`, `results/*.html`, `results/*.pdf`) |
| **Colab Google Drive** | `/content/drive/MyDrive/mpds/` | Persistent across Colab sessions | All large datasets, checkpoints, JSON metrics, raw `float32` score matrix, Phase 0 media/plots, Phase 1 JSONs, and `code_sync/` |
| **Colab local disk** | `/content/lmd_full`, `/content/mpds`, `/content/lmd_full.tar.gz` (temp) | Ephemeral (deleted on runtime recycle) | Raw extracted Lakh MIDI files, synced copy of `src/` & `config.yaml` during execution |

### 1.2 Hardware & Software Profiles Observed

- **GPU runs (`M0`, `E1`, `E2`, `E5`, `E7`, `P1-A..P1-F`):** `NVIDIA A100-SXM4-40GB` (Compute Capability `8.0`, PyTorch `2.14.1+cu130`, CUDA `13.0`, training profile `bf16`, no `GradScaler`, `allow_tf32=True`).
- **CPU runs (`M1–M6`, `E6`, Phase 0, `P1-G..P1-P`):** Colab CPU runtime (`Python 3.13.18`, `rapidfuzz` C++ backend for fast Levenshtein distance matrices, `FluidSynth` + `FluidR3_GM.sf2` for Phase 0 audio synthesis).

### 1.3 Baseline Configuration ([`config.yaml`](../config.yaml) — Defaults `D1–D19`)

| Stage | Key Settings |
|---|---|
| **Screening (`M1`, `D1–D2`)** | `target_songs=3299`, regex `vocal\|voice\|vox\|sing\|melody`, exclude drum channel `9` (MIDI ch. 10), `max_polyphony_ratio=0.05` |
| **Extraction & Windowing (`M2–M3`, `D3–D6`)** | `target_bar_quarters=4.0`, `drop_incomplete_pickup=true`, `window_bars=8` (`32.0q`), `stride_bars=4` (`16.0q`), `max_rest_ratio=0.80` (count-based), `deduplicate_within_song=true` (exact float rounded to `0.0001q`) |
| **Plagiarism Generators (`M4`, `D9`)** | `methods=["remove", "reverse", "switch", "transfer"]`, `enable_transpose=false`, `transpose_semitones=[-5..-1, 1..5]`, `k_min=1`, `k_max=4` |
| **Image Rendering (`M5`, `D7–D8`)** | `128 × 320` binary piano roll (`row = 127 - pitch`, `col = floor(t * 10 + 0.5)` clipped to `[0, 320]`), `fill_duration=true`, `note_pixel_value=255` |
| **Splits & Pairs (`M6`, `D10–D12`)** | `split_by="song"` (`E2` overrides to `"item"`), ratios `[0.80, 0.10, 0.10]`, `negative_plag_prob=0.50`, `neg_pos_ratio=1.0`, resampled each epoch |
| **Model (`M7`, Table 2, `D13–D14`)** | `MPDSiameseCNN` (**406,335,280** trainable params): 5× [`Conv2d(k=3, pad=0, bias=False)` → `BatchNorm2d` → `ReLU`], channels `[16, 64, 128, 128, 256]`, strides `[2, 2, 2, 1, 1]`, flatten `98,560` → `Sigmoid` → `\|f_a - f_b\|` → FC `[4096, 512, 1]` (`bias=False`, `BatchNorm1d` + `ReLU`) |
| **Training (`M8`, `D15–D17`)** | `Adam(lr=3e-4, weight_decay=6e-5)`, `BCEWithLogitsLoss`, `batch_size=64`, `epochs=100`, checkpoint every `5` epochs, select `best.pt` by lowest `val_loss`, `seed=42` |
| **Evaluation (`M9`, `D18`)** | `pool_sizes=[10, 100, 1000, "all"]`, `threshold=0.5`, `eval_precision="fp32"` (changed from legacy `"amp"` in Phase 1) |
| **Symbolic Baselines (`M10`)** | `ngram_n=3`, `tversky_alpha=0.5`, `tversky_beta=0.5`, default tokens `(int(pitch), round(float(duration), 2))` |

---

## 2. Master Experiment & Run Index

| ID / Phase | Description | Hardware | Notebook Cell(s) | Status | Key Headline Result | Primary Saved Output(s) |
|---|---|---|---|---|---|---|
| **M0** | 50-step GPU benchmark & `torchinfo` check | A100 | `mpds_replication_and_phase1.ipynb` [7] | Complete | `0.04221 s/step`, `7.61 GB` VRAM, `406.34M` params | `results/bench_nvidia_a100-sxm4-40gb.json` |
| **E0** | 3-epoch end-to-end dry run (50 songs) | A100 | `mpds_replication_and_phase1.ipynb` [28] | Complete | All 9 pipeline artifacts verified; `best_val_loss=0.6954` | `results/dry_run_e0/*` |
| **M1–M6** | Full LMD-full data pipeline | CPU (8 workers) | `mpds_replication_and_phase1.ipynb` [33] | Complete | `3,299` songs → `51,448` windows (`41,132/5,204/5,112`) | `manifest.csv`, `*.parquet`, `splits.json`, `pair_grid_16.png` |
| **E1/E3/E4 (pre-fix)** | Main song-split run (`bf16` sigmoid eval) | A100 | `mpds_replication_and_phase1.ipynb` [35] | Complete | Pool `all` = `69.82%` (bugged by `bf16` sigmoid ties) | Superseded by `f32`-logit & Phase 1 `fp32` evals |
| **E1/E3/E4 (`f32` logits)** | Re-eval of `E1` `best.pt` on pre-sigmoid `f32` logits (`amp` features) | A100 | `mpds_replication_and_phase1.ipynb` [35, 40] | Complete | Pool `100`=`98.83%`, `all`=`83.12%` (`+13.30 pp`), `PairAcc`=`99.68%` | `results/eval_e1_seed42.json`, `eval_e1_agg.json`, `checkpoints/e1_seed42/*` |
| **E2** | Paper-style random `item` split leakage ablation | A100 | `mpds_replication_and_phase1.ipynb` [37, 42] | Complete | Pool `all`=`92.21%` (`+9.09 pp` vs. `E1`), `PairAcc`=`99.70%` | `results/splits_e2_item.json`, `eval_e2_seed42.json`, `checkpoints/e2_seed42/*` |
| **E6** | Symbolic baselines (`M10`) + severity sweep | CPU | `mpds_replication_and_phase1.ipynb` [39] | Complete | `edit_distance` (`k=1..4`) = `97.10%` (`all`) | `results/eval_e6_baselines.json`, `eval_e6_severity.json` |
| **E5** | CNN severity sweep on `E1` `best.pt` (`k=1, 2..4, 5..8`) | A100 | `mpds_replication_and_phase1.ipynb` [39] | Complete (`k=9..12` not run) | `82.67%` / `82.69%` / `78.66%` (`all`) | `results/eval_e5_{k1,k2_4,k5_8}.json` |
| **E7** | Zero-shot transposition test (`±1..5` semitones) | A100 | `mpds_replication_and_phase1.ipynb` [39] | Complete | Pool `all`=`6.71%`, `PairAcc`=`56.83%` | `results/eval_e7_transpose.json` |
| **Phase 0** | Stratified 12-song / 36-window EDA + Step 6 full-dataset stats | CPU | `phase0_explore.ipynb` [1–16] | Complete | 7 findings (`73.91%` C1 shift, `122` diff-song `ed=0` twins, `transfer` flat across `k`) | `results/phase0/*`, `docs/phase0_notes.md`, `docs/phase0_guide.html` |
| **P1-A..P1-C** | `fp32` precision fix, `pytest` (`8/8`), 500q AMP vs `fp32` check | A100 | `mpds_replication_and_phase1.ipynb` [44–46] | Complete | Ties `8.00% → 4.40%`, `8` wrong→right / `0` right→wrong | `results/phase1/precision_check_500.json` |
| **P1-D** | Check 2 (`128×320` dup images) & Check 1 (full `amp` repro) | A100 | `mpds_replication_and_phase1.ipynb` [48] | Complete | `22/22` `fp32` ties = identical images; `amp` repro = `83.12%` | `results/phase1/image_duplicate_and_tie_check.json`, `eval_ranking_amp_repro.json` |
| **P1-E** | Full `5,112×5,112` exact `fp32` E1 evaluation (TF32 off) | A100 | `mpds_replication_and_phase1.ipynb` [49–50] | Complete | Pool `all`=`83.31%` (`+0.20 pp`), tie=`4.38%`, `1,411.3s` | `results/phase1/eval_ranking_fp32.json` |
| **P1-F** | Save raw `5,112×5,112` exact `fp32` E1 score matrix & verify | A100 | `mpds_replication_and_phase1.ipynb` [52] | Complete | All 4 checks passed; expected top-1=`83.26%`, tie=`4.38%` | `results/phase1/e1_fp32_scores.npy` (`99.69 MB`), `e1_fp32_rows.csv` |
| **P1-G..P1-I** | `V6`/C1 baseline timing-precision parity (Versions A–D) | CPU | `mpds_replication_and_phase1.ipynb` [54–56] | Complete | `pytest` `4/4`; Version B ED=`96.73%` (`>= 90%`) | `results/phase1/baseline_timing_parity.json` |
| **P1-J..P1-L** | Version E rest check + train↔test cross-split duplicate audit | CPU | `mpds_replication_and_phase1.ipynb` [58–60] | Complete | `pytest` `5/5`; Version E ED=`89.40%`; union clean gap=`+12.88 pp` | `results/phase1/rest_check_version_e.json`, `cross_split_duplicates.json` |
| **P1-M** | Unrounded clean-pool gaps, A–E gap CIs, 10 distinct flagged songs | CPU | `mpds_replication_and_phase1.ipynb` [62] | Complete | `12.88 pp` = rounding; `8/10` same, `2` unsure, `0` diff | `results/phase1/flagged_10_distinct_songs.json` |
| **P1-N..P1-O** | 3-query hand-check tokens & separate ED answer key | CPU | `mpds_replication_and_phase1.ipynb` [63–64] | Complete | All 3 counts match (`3/5`, `1/7`, `8/4`); live `switch→remove` (`w18517`) | In-memory stdout only |
| **P1-P** | Regenerate `phase1_summary.md` (expected headline, mismatch audit) | CPU | `mpds_replication_and_phase1.ipynb` [65] | Complete | `12/5,112` (`0.23%`) mismatched; clean gap `+13.69 pp` | `results/phase1/phase1_summary.md` (`158 L`, `13,576 B`) |

---

## 3. Part A — Setup, Hardware Benchmark (`M0`) & Dry Run (`E0`)

### 3.1 `M0` — 50-Step Hardware Benchmark (`mpds_replication_and_phase1.ipynb` Cell `7`)
- **Setup:** `MPDSiameseCNN` (`406,335,280` trainable params; `1,625.34 MB` params, `35.48 MB` fwd/bwd, `1,661.47 MB` est. total), `batch_size=64`, `bf16`, `allow_tf32=true`, `seed=42`, 5 untimed warmup steps + 50 timed steps on `NVIDIA A100-SXM4-40GB`.
- **Saved file:** `/content/drive/MyDrive/mpds/results/bench_nvidia_a100-sxm4-40gb.json`
- **Results:**
  - `seconds_per_step`: **`0.04221 s`**
  - `est_steps_per_epoch` (`28,312 // 64`): `442` → `est_seconds_per_epoch`: `18.65 s` (note: actual full LMD-full dataset had `41,132` train windows → ~`642` steps, ~`62–64 s/epoch` including pair rendering/loading in `E2`)
  - `peak_vram_gb`: **`7.607 GB`** (`8,167,845,888` bytes; well below `15.0 GB` budget)

### 3.2 `E0` — End-to-End Dry Run (`mpds_replication_and_phase1.ipynb` Cell `28`)
- **Setup:** 50 synthetic/dry-run songs → 100 windows (`80 / 10 / 10` song split; `160 / 20 / 20` items), `M4` method distribution `{'remove': 34, 'reverse': 24, 'transfer': 23, 'switch': 19}`, 3 training epochs (`vram=0.49 GB`, `0.15–0.19 s/ep`), full `M9` + `M10` checks.
- **Saved directory:** `/content/drive/MyDrive/mpds/results/dry_run_e0/` (plus checkpoints under `checkpoints/`):
  `manifest.csv`, `extracted_elements.parquet`, `windows.parquet`, `plagiarized_windows.parquet`, `pair_grid_16.png`, `splits.json`, `train_log.csv`, `eval_ranking.json`, `baselines.json`.
- **Results:**
  - `best_val_loss`: `0.6954` (ep 1 `train=0.4571 / val=0.6954`, ep 2 `0.3516 / 0.7152`, ep 3 `0.3095 / 0.7405`)
  - `M9` ranking: `10=0.80`, `100=0.90`, `1000=0.80`, `all=0.70`, `PairAcc=0.5000`, `ROC-AUC=0.9500`
  - `M10` baselines (`all`): all four measures `1.0000` (small 10-window pool)

---

## 4. Part B — Full LMD-full Data Pipeline (`M1 → M6`, `mpds_replication_and_phase1.ipynb` Cell `33`)

- **Setup:** Downloaded `http://hog.ee.columbia.edu/craffel/lmd/lmd_full.tar.gz` (~`1.7 GB`) to `/content/lmd_full.tar.gz`, extracted to `/content/lmd_full`, removed temp archive. Reused existing `manifest.csv` (`3,299` songs from `53,216` examined). Ran `M2` with **8 CPU workers** (`elapsed=2,998.4 s` ≈ `50.0 min`, `0` skipped songs).
- **Saved files (all in `/content/drive/MyDrive/mpds/results/`):**
  - `manifest.csv` (`M1`)
  - `extracted_elements.parquet` (`M2` — `1,667,815` elements across `302,672` bars)
  - `windows.parquet` (`M3` — `51,448` kept 8-bar windows)
  - `plagiarized_windows.parquet` (`M4` — `51,448` plagiarized pairs)
  - `pair_grid_16.png` (`M5` — 16-pair visual inspection grid)
  - `splits.json` (`M6` — song-level `80/10/10` split)

### Calibration vs. Park et al. (2022)

| Stage | Metric | Park et al. (2022) | Our Replication | Ratio / Note |
|---|---|---:|---:|---|
| `M1` | Accepted monophonic vocal MIDIs | `3,299` | `3,299` (of `53,216`) | `1.00×` |
| `M2` | Total bars / `4/4` share | `166,445` bars* (`~91.8%` `4/4`) | `302,672` bars (`82.5%` `4/4`) | `1.82×` (*paper sum of 5 listed TS = lower bound) |
| `M3` | Raw 8-bar windows (stride 4) | `37,920` | `71,226` | `1.88×` |
| `M3` | Kept windows after `D5` & `D6` | `17,695` (`~46.7%`) | `51,448` (`72.2%`) | `2.91×` (`D5` dropped `10,900` [`15.3%`]; `D6` dropped `8,878` [`12.5%`]) |
| `M4` | Method balance | `~25%` each | `remove=12,839`, `reverse=12,943`, `switch=12,814`, `transfer=12,852` | `24.9%–25.2%` |
| `M6` | Song-level `80/10/10` windows | `14,156 / 1,770 / 1,769` | `41,132 / 5,204 / 5,112` (`82,264 / 10,408 / 10,224` items) | `2.89×` test pool (`327` test songs) |

**Top `M2` time signatures:** `4/4` (`249,601`), `3/4` (`17,425`), `2/4` (`15,357`), `6/8` (`8,333`), `2/2` (`3,620`), `12/8` (`1,996`), `1/4` (`1,441`), `3/8` (`1,276`), `6/4` (`831`), `1/8` (`701`), plus 27 rarer meters down to `9/16` (`1`).

---

## 5. Part C — Core Replication, Ablations & Stress Tests (`E1–E7`)

### 5.1 `E1 / E3 / E4` — Main Song-Split Replication & `bf16` Sigmoid Fix (`mpds_replication_and_phase1.ipynb` Cells `35`, `40`)
- **Setup:** Single seed (`seed=42`), `split_by="song"`, `100` epochs on `NVIDIA A100-SXM4-40GB` (`bf16` + TF32, `batch_size=64`, `Adam lr=3e-4, wd=6e-5`), `best_val_loss=0.0080` (per `replication_report.html`).
- **Saved files:**
  - `/content/drive/MyDrive/mpds/checkpoints/e1_seed42/best.pt` (and periodic/last checkpoints)
  - `/content/drive/MyDrive/mpds/results/train_log_e1_seed42.csv`
  - `/content/drive/MyDrive/mpds/results/eval_e1_seed42.json`, `eval_e1_agg.json`
- **Bug caught (`bf16` sigmoid saturation):** Evaluating `torch.sigmoid(logits)` inside `bf16` autocast rounds every logit `≳ 6.24` to exact `1.0`, causing coin-flip ties. Moving ranking to pre-sigmoid `float32` logits recovered **`+13.30 pp`** on `pool=all` without retraining. *(Note: Phase 1 later removed `bf16` autocast and TF32 from `forward_head` and cached branch features too — see §7.1.)*

| Metric (`E3` / `E4`, `seed=42`) | Pre-Fix (`bf16` sigmoid) | Pre-Sigmoid `f32` Logits (`amp` feats, Cell `35`) | Temp Raw-Logit Check (Cell `40`) | Gain (`Cell 35 − Pre-Fix`) |
|---|---:|---:|---:|---:|
| Pool = `10` | `99.77%` | `99.84%` (`0.998435`) | `99.84%` (`0.998435`) | `+0.07 pp` |
| Pool = `100` | `98.32%` | `98.83%` (`0.988263`) | `98.49%` (`0.984937`) | `+0.51 pp` |
| Pool = `1,000` | `88.63%` | `94.15%` (`0.941510`) | `94.09%` (`0.940923`) | `+5.52 pp` |
| **Pool = `all` (`5,112`)** | **`69.82%`** | **`83.12%`** (`0.831182`) | `83.22%` (`0.832160`) | **`+13.30 pp`** |
| Balanced Pair Accuracy (`th=0.5`) | `99.68%` | `99.68%` | — | `0.00 pp` |
| Balanced ROC-AUC | `0.9998` | `0.9999` | — | `+0.0001` |
| `E4` `switch` (`all`) | `74.36%` | `88.39%` (`0.883866`) | `88.85%` (`0.888542`) | `+14.03 pp` |
| `E4` `reverse` (`all`) | `69.52%` | `83.93%` (`0.839272`) | `84.00%` (`0.840030`) | `+14.41 pp` |
| `E4` `transfer` (`all`) | `69.46%` | `82.97%` (`0.829736`) | `83.13%` (`0.831335`) | `+13.51 pp` |
| `E4` `remove` (`all`) | `65.85%` | `77.05%` (`0.770453`) | `76.73%` (`0.767276`) | `+11.20 pp` |

### 5.2 `E2` — Paper-Style Random Item-Split Leakage Ablation (`mpds_replication_and_phase1.ipynb` Cells `37`, `42`)
- **Setup:** Same architecture & hyperparameters (`seed=42`, `100` epochs, A100 `bf16`, `~62–64 s/epoch`, `vram=7.61 GB`), overriding `pairs.split_by="item"` (random window split allowing same song across train & test). Colab disconnected after epoch 83–99 before saving final eval; **Cell `42`** recovered by loading saved `best.pt` (`val_loss=0.0058` visible at epoch `82/100` in Cell `37` log) and running evaluation on `splits_e2_item.json`.
- **Saved files:**
  - `/content/drive/MyDrive/mpds/results/splits_e2_item.json`
  - `/content/drive/MyDrive/mpds/checkpoints/e2_seed42/best.pt`
  - `/content/drive/MyDrive/mpds/results/train_log_e2_seed42.csv`
  - `/content/drive/MyDrive/mpds/results/eval_e2_seed42.json`
- **Results (vs. `E1` `amp` `f32`-logit baseline):**

| Run | Split Unit | Pool `10` | Pool `100` | Pool `1,000` | Pool `all` | Pair Acc | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| `E1` | `song` (unseen songs) | `99.84%` | `98.83%` | `94.15%` | **`83.12%`** | `99.68%` | `0.9999` |
| `E2` | `item` (shared songs) | `99.73%` (`0.997279`) | `98.89%` (`0.988921`) | `96.70%` (`0.966958`) | **`92.21%`** (`0.922060`) | `99.70%` | `0.9999` |
| **Delta (`E2 − E1`)** | — | `−0.11 pp` | `+0.06 pp` | `+2.55 pp` | **`+9.09 pp`** | `+0.02 pp` | `0.0000` |

> **Caveats:** `E1` and `E2` evaluate on different test sets, and `E2` was **not** rerun under Phase 1 exact `fp32` (TF32 off).

### 5.3 `E6` — Symbolic Baselines & Severity Sweep (`mpds_replication_and_phase1.ipynb` Cell `39`, CPU)
- **Setup:** Default `M10` tokens `(int(pitch), round(float(duration), 2))`, `ngram_n=3`, `tversky_alpha=tversky_beta=0.5`, evaluated on all `5,112` test windows (`D9`: `k=1..4`) and severity bands (`k=1, 2..4, 5..8, 9..12`).
- **Saved files:**
  - `/content/drive/MyDrive/mpds/results/eval_e6_baselines.json`
  - `/content/drive/MyDrive/mpds/results/eval_e6_severity.json`
- **Table 4 comparison (`pool=all`, `5,112` test windows):**

| Symbolic Measure | Park et al. (2022) Table 4 | Our `E6` (`all=5,112`) |
|---|---:|---:|
| `sum_common` (3-gram) | `39.91%` | `95.81%` |
| `tversky_equal` (3-gram) | `46.58%` | `95.99%` |
| `ukkonen` (3-gram) | `46.07%` | `96.46%` |
| `edit_distance` (Levenshtein) | `76.03%` | **`97.10%`** |

*(Ordering vs. Table 4 is **partially reproduced**: `edit_distance` is highest and `sum_common` is lowest, but the middle pair `ukkonen`/`tversky_equal` swaps.)*

### 5.4 `E5` — CNN Edit Severity Sweep (`mpds_replication_and_phase1.ipynb` Cell `39`, A100)
- **Setup:** Re-evaluated frozen `E1` `best.pt` (no retraining) on regenerated test edits at `k=1`, `k=2..4`, and `k=5..8`. **`k=9..12` was not run for the CNN.** Not rerun under Phase 1 exact `fp32`.
- **Saved files:**
  - `/content/drive/MyDrive/mpds/results/eval_e5_k1.json`
  - `/content/drive/MyDrive/mpds/results/eval_e5_k2_4.json`
  - `/content/drive/MyDrive/mpds/results/eval_e5_k5_8.json`
- **Results (`E5` CNN vs. `E6` baselines, `pool=all`):**

| Severity | `E5` CNN (`10` / `100` / `1000` / `all`) | `E6` `sum_common` (`all`) | `E6` `ukkonen` (`all`) | `E6` `edit_distance` (`all`) |
|---|---:|---:|---:|---:|
| `k = 1` | `99.96%` / `99.04%` / `94.23%` / **`82.67%`** (`0.826682`) | `96.75%` | `97.44%` | `97.10%` |
| `k = 2..4` | `99.78%` / `98.69%` / `94.23%` / **`82.69%`** (`0.826878`) | `95.66%` | `96.28%` | `97.71%` |
| `k = 5..8` | `99.22%` / `96.44%` / `90.32%` / **`78.66%`** (`0.786581`) | `92.37%` | `93.47%` | `96.34%` |
| `k = 9..12` | *Not run on CNN* | `86.83%` | `88.91%` | `95.13%` |

### 5.5 `E7` — Zero-Shot Transposition Stress Test (`mpds_replication_and_phase1.ipynb` Cell `39`, A100)
- **Setup:** Frozen `E1` `best.pt` (trained without transposition) evaluated on test windows shifted uniformly by `±1..5` semitones (`gen_transpose`). Not rerun under Phase 1 exact `fp32`.
- **Saved file:** `/content/drive/MyDrive/mpds/results/eval_e7_transpose.json`
- **Results:** Pool `10` = `53.15%` (`0.531495`), Pool `100` = `32.10%` (`0.321009`), Pool `1,000` = `14.05%` (`0.140454`), Pool `all` = **`6.71%`** (`0.067097`, **`−76.41 pp`** vs. `E1`), `PairAcc` = **`56.83%`** (`−42.85 pp` vs. `E1`).

### 5.6 Synthesis & Review Documents Created Locally
- [`results/replication_report.html`](../results/replication_report.html) — Living HTML summary report (light/dark toggle, inline SVG charts).
- [`results/report_analysis.md`](../results/report_analysis.md) — Critical review identifying the baseline reversal framing, `0.01q` vs `0.1q` timing mismatch, Table 4 swap, single-seed limitation, pool-`1,769` scale gap, dataset retention gap, and `E5` `k=9..12` gap.
- [`results/analysis_response.md`](../results/analysis_response.md) — Cost/feasibility breakdown separating zero-cost/CPU fixes from multi-seed GPU retraining runs.

---

## 6. Part D — Phase 0: Exploratory Data Audit (Steps `0–6`)

- **Notebook / Code / Tests:** [`notebooks/phase0_explore.ipynb`](../notebooks/phase0_explore.ipynb) · [`src/phase0.py`](../src/phase0.py) · [`tests/test_phase0.py`](../tests/test_phase0.py)
- **Docs:** [`docs/phase0_notes.md`](phase0_notes.md) · [`docs/phase0_guide.html`](phase0_guide.html) (illustrated interactive guide) · [`notebooks/phase0_explore.html`](../notebooks/phase0_explore.html)
- **Completed:** December 22, 2026 (Colab CPU; all exit checks passed)
- **Sample:** Fixed seed-pinned stratified sample of **12 songs × 3 windows = 36 windows** (`seed=42`: 4 random test songs, 2 in `3/4` or `2/4`, 2 near 80% rest filter, 2 extreme note durations, 2 suspected LMD near-duplicates).

| Step | What Was Run | Saved Output Location (`/content/drive/MyDrive/mpds/results/phase0/`) | Key Result |
|---|---|---|---|
| **0A–0B** | Setup & select stratified 12-song / 36-window sample | `sample_ids.json` | 12 songs (36 windows) frozen |
| **1A–1B** | Cache 12 raw MIDIs from `lmd_full.tar.gz`, synthesize FluidSynth audio, inspect tracks/TS/tempo | `raw_midis/*.mid` (12 files; temp archive deleted) + inline track tables/rolls/audio | Song 5 `T4 MELODY` uses GM `Fretless Bass` patch in vocal range `B2–D5` |
| **2A** | Round-trip check: raw MIDI tracks vs `extracted_elements.parquet` | Inline plots/tables (`78` outputs) | `11/12` songs matched `100.0%` (`0.0000q` shift); Song 8 (`d5238983e5…`) matched `44/123` (`35.77%`) due to 6 overflowing odd-meter bars |
| **3A** | Time-signature scaling, window maps, filter logs, overlap & duplicate audio (`D6`) | Inline plots/audio (`27` outputs) | `D6` verified bit-exact (`max abs waveform diff = 0.000000`); Song 8 bar 46 (`3/8`) scaled `2.5q` rest to `6.6667q` |
| **4A** | Aligned feature views across 36 windows (notes, `128×320` roll, C1 delta, tokens, 3-grams, pitch intervals) | Inline plots (`14` outputs) | Triplet/16th-note aliasing visible (`5eb4b8498f…` `w34631`: `75.0%` tokens changed) |
| **5A** | `4×4` severity grid (`k=1, 2–4, 5–8, 9–12`) + `E7` transpose diff rolls & audio | Inline grids/tables/audio (`29` outputs) | Even `k=9–12` sounds unmistakably similar; `transfer` swaps 2 bars regardless of `k` |
| **6A** | Full-dataset stats (`1,667,815` elements, `51,448` windows, `5,112` test originals; `13.1 s` with `rapidfuzz 4.0.1`) | `stats/01_notes_per_window.png` … `stats/08_nearest_wrong_candidate_distance.png` (8 charts) | See full JSON table below |

**Step 6 Full-Dataset Statistics (exact JSON output from `phase0_explore.ipynb` Cell `15`):**
- Songs extracted / with ≥1 window: `3,299` / `3,263` · Kept windows / test originals: `51,448` / `5,112`
- Notes/window: mean `28.69`, median `27.0`, `p10–p90 = [12.0, 46.0]` · Elements/window (incl. rests): mean `51.01`, median `47.0`
- Rest ratio: mean `0.4195`, median `0.486` · Windows/song: mean `15.77`, median `15.0`, max `109`
- Global C1 token shift (`0.01q → 0.1q`): **`1,939,501 / 2,624,111` (`73.91%`)**
- Pitch range: `0–104`; top 5: `A4` (`126,816`), `G4` (`117,006`), `C5` (`94,279`), `D5` (`88,586`), `E4` (`86,273`)
- Nearest wrong candidate ED (`5,112` test): any other window median **`16.0`** (`ed=0`: **`122`**, `<=3`: `10.25%`); different song only median **`34.0`** (`ed=0`: **`122`**, `<=3`: `3.15%`)
- `V5.7` boxplots (`512` test windows × 16 edits): `remove` medians `1/3/6/10`, `reverse` `2/2/6/8`, `switch` `2/5/10/13` (`max=22`), `transfer` flat **`12/12/12/12`** (`max=50`)

---

## 7. Part E — Phase 1: Validation, Precision Fixes & Robustness Audits

### 7.1 Evaluation Precision Bugfix (`fp32` + TF32 Off vs. Legacy `amp`) — Cells `P1-A..P1-F`
- **Code modified/added:** [`config.yaml`](../config.yaml) (`evaluation.eval_precision: "fp32"`), [`src/eval_ranking.py`](../src/eval_ranking.py), [`src/check_eval_precision.py`](../src/check_eval_precision.py), [`tests/test_eval_ranking.py`](../tests/test_eval_ranking.py).
- **Bugs confirmed & fixed:** (1) `compute_head_similarity_matrix` ran `forward_head` inside `bf16` autocast; (2) `extract_branch_features` cached embeddings in `bf16` (`[0.5, 1.0)` → ~128 distinct values); (3) `evaluate_pair_classification` ran `forward_head` under `bf16` autocast; (4) TF32 was globally enabled on A100. Fixed `"fp32"` mode disables autocast, caches `float32` features, passes `float32` inputs to `forward_head`, disables TF32 (`matmul` & `cudnn`) via a `finally:`-safe context manager, and keeps `"amp"` mode to reproduce legacy results. Training precision, weights, data, splits, and `evaluate_ranking_from_score_matrix` were untouched. `E2`, `E5`, `E7` were **not** rerun.
- **Unit tests (`Cell P1-B`, A100):** `tests/test_eval_ranking.py` → **`8 passed in 6.39s`**.
- **500-Query Check (`Cell P1-C`, `seed=42`, `e1_seed42/best.pt`, saved → `/content/drive/MyDrive/mpds/results/phase1/precision_check_500.json`):**
  - `amp`: tie rate `8.00%` (`40/500`), max/mean tie `4 / 2.125`, expected top-1 `79.77%` (`0.797667`), strict top-1 `76.60%`, `feat=torch.bfloat16`, `TF32=True/True`, runtime `17.05 s` (`feat=0.92 s`, `head=16.12 s`)
  - `fp32`: tie rate `4.40%` (`22/500`), max/mean tie `4 / 2.227`, expected top-1 `79.97%` (`0.799667`), strict top-1 `78.20%`, `feat=torch.float32`, `TF32=False/False`, runtime `138.62 s` (`feat=0.94 s`, `head=137.69 s`)
  - Strict flips (`amp → fp32`): **`8` wrong→right** (`[10579, 37122, 48791, 22025, 21706, 42480, 3954, 33039]`), **`0` right→wrong**, `383` both right, `109` both wrong
  - `|fp32 − amp|`: mean `0.018077`, median `0.016724`, p99 `0.060467`, max `0.264935`
  - Estimated full `fp32` runtime: `1,409.4 s` (`~23.49 min`)
- **Check 2 — Identical `128×320` Images (`Cell P1-D`, saved → `results/phase1/image_duplicate_and_tie_check.json`):**
  - `4,978 / 5,112` unique rendered images; `255` originals (`4.99%`) share an identical image; `160` identical-image pairs (`76` same-song + `84` different-song)
  - **`22 / 22`** `fp32` ties in the 500-query check are **100% explained by identical `128×320` images** (`0` partial, `0` unexplained; `18` same-song + `16` diff-song tied pairs)
- **Check 1 — Full `amp` Reproduction (`Cell P1-D`, saved → `results/phase1/eval_ranking_amp_repro.json`):**
  - Full-pool top-1 = **`83.12%` (`0.831182`)**, `+0.00 pp` vs. original `E1`, tie rate `6.24%`, `PairAcc=0.9968`, `ROC-AUC=0.9999`, runtime `165.24 s`
- **Full `E1` `fp32` Evaluation (`Cell P1-E`, saved → `results/phase1/eval_ranking_fp32.json`, `1,411.281 s` ≈ `23.5 min`, `TF32=False/False`):**

| Metric | Old (`amp` repro) | New (`fp32`, TF32 off) | Delta |
|---|---:|---:|---:|
| Pool = `10` (seeded) | `99.84%` | `99.84%` (`0.998435`) | `+0.00 pp` |
| Pool = `100` (seeded) | `98.83%` | `98.88%` (`0.988850`) | `+0.06 pp` |
| Pool = `1,000` (seeded) | `94.15%` | `93.94%` (`0.939358`) | `−0.22 pp` |
| **Pool = `all` (`5,112`, seeded)** | **`83.12%`** (`0.831182`) | **`83.31%`** (`0.833138`) | **`+0.20 pp`** |
| Per-edit (`all`, seeded): `remove` / `reverse` / `switch` / `transfer` | `77.05%` / `83.93%` / `88.39%` / `82.97%` | `76.97%` / `83.93%` / `88.54%` / `83.69%` | `−0.08` / `0.00` / `+0.16` / `+0.72 pp` |
| Pair Accuracy (`th=0.5`) | `99.68%` (`0.996772`) | `99.68%` (`0.996772`) | `+0.00 pp` |
| ROC-AUC | `0.9999` (`0.999896`) | `0.9999` (`0.999896`) | `0.0000` |
| Tie Rate (`all`) | `6.24%` | **`4.38%`** (`0.043818`) | **`−1.86 pp`** |
| Runtime | `165.24 s` | `1,411.28 s` | `+1,246.04 s` |

- **Raw Score Matrix Saved (`Cell P1-F`, `1,450.4 s` / `24.17 min`, `TF32=False/False`):**
  - `/content/drive/MyDrive/mpds/results/phase1/e1_fp32_scores.npy` (`99.69 MB`)
  - `/content/drive/MyDrive/mpds/results/phase1/e1_fp32_rows.csv` (`266.2 KB`)
  - Reload verification (**all 4 checks passed**): shape `(5112, 5112)`, `float32`, all finite; exact diagonal alignment across `row_idx`, `window_id`, `song_id`, `method`, `k`; expected top-1 = **`83.26%` (`0.832579`)**; tie rate = **`4.38%` (`224/5,112`)**.

### 7.2 `V6` / C1 — Baseline Timing-Precision Parity (Versions A–D) — Cells `P1-G..P1-I`
- **Code added:** [`src/check_baseline_timing.py`](../src/check_baseline_timing.py) · [`tests/test_check_baseline_timing.py`](../tests/test_check_baseline_timing.py)
- **Setup:** CPU-only, `5,112` test windows, `2,000` **song-level** cluster bootstrap resamples (`seed=42`, weighted over windows in sampled songs), paired gap `ED − CNN` against saved `e1_fp32_scores.npy`. Gate A required `A_round_001` ED to match `97.10%` within `±0.10 pp` (**PASSED: `+0.00 pp`**).
- **Unit tests (`Cell P1-H`):** `tests/test_check_baseline_timing.py` → **`4 passed in 2.31s`**.
- **Saved file:** `/content/drive/MyDrive/mpds/results/phase1/baseline_timing_parity.json`

| Token Version | Runtime | `sum_common` (seeded / tie) | `ukkonen` (seeded / tie) | `tversky_equal` (seeded / tie) | `edit_distance` (seeded / tie) | ED 95% CI (by song) | Gap vs CNN `fp32` [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CNN (`e1_fp32_scores.npy`)** | — | — | — | — | `83.26%` (exp / `4.38%` tie) | `[81.31%, 85.18%]` | — |
| `A_round_001` (`0.01q`, Gate A) | `4.82 s` | `95.81%` (`7.69%`) | `96.46%` (`5.11%`) | `95.99%` (`5.16%`) | **`97.10%`** (`3.19%`) | `[96.00%, 97.80%]` | **`+13.70 pp [+11.95, +15.44]`** |
| `B_round_01` (`0.1q` rounded) | `4.66 s` | `95.50%` (`8.31%`) | `96.32%` (`5.46%`) | `95.48%` (`5.59%`) | **`96.73%`** (`3.72%`) | `[95.65%, 97.52%]` | **`+13.39 pp [+11.68, +15.13]`** |
| `C_cnn_grid_01` (CNN `0.1`-beat grid) | `5.64 s` | `93.06%` (`10.05%`) | `94.56%` (`6.12%`) | `93.60%` (`6.08%`) | **`96.19%`** (`4.03%`) | `[94.99%, 97.00%]` | **`+12.79 pp [+11.12, +14.46]`** |
| `D_pitch_only` (keeps rests) | `4.63 s` | `84.98%` (`18.97%`) | `91.86%` (`9.04%`) | `86.58%` (`14.71%`) | **`93.35%`** (`7.51%`) | `[91.62%, 94.50%]` | **`+9.92 pp [+8.36, +11.49]`** |

- **ED per-edit (seeded, `all`):** `A`: `98.65 / 98.94 / 99.30 / 91.37%` · `B`: `98.41 / 98.64 / 98.75 / 90.97%` · `C`: `97.06 / 98.33 / 98.36 / 90.81%` · `D`: `96.11 / 96.66 / 95.25 / 85.13%` (`remove / reverse / switch / transfer`).
- **Rule fixed in advance (Version B ED):** `96.73% >= 90%` → **"the lead doesn't depend on fine timing"**.

### 7.3 Part 1 — Version E Rest Check (Pitch Only, Rests Removed) — Cells `P1-J..P1-L`
- **Code added:** [`src/check_rest_and_duplicates.py`](../src/check_rest_and_duplicates.py) · [`tests/test_check_rest_and_duplicates.py`](../tests/test_check_rest_and_duplicates.py) (`pytest`: **`5 passed in 2.22s`**).
- **Saved file:** `/content/drive/MyDrive/mpds/results/phase1/rest_check_version_e.json` (`2.84 s`, CPU).
- **Collapse stats:** `empty_orig=0`, `empty_plag=0`, `unique_orig=4,835`, `unique_plag=5,090`, `dup_orig_groups=244`, `orig_windows_in_dup_groups=521` (`277` excess), `identical_orig_pairs=354` (`229` same-song / `125` diff-song), `orig_eq_plag_after_rest_removal=1,182` (`23.1%`).
- **Scores (seeded / tie):** `sum_common` `71.65%` (`34.68%`), `ukkonen` `85.80%` (`13.58%`), `tversky_equal` `81.16%` (`19.42%`), `edit_distance` **`89.40%`** (`12.52%`, 95% CI `[87.71%, 91.04%]`, gap vs CNN **`+6.22 pp [+4.85, +7.59]`**). Per-edit ED: `93.25% / 93.18% / 89.56% / 81.37%`.

### 7.4 Part 2 — Cross-Split Train↔Test Duplicate Audit — Cells `P1-J..P1-L`
- **Setup:** CPU-only (`5,112` test vs `41,132` train originals; `rapidfuzz` `cdist`). Fixed cutoffs: `exact = 1.0`, `near >= 0.9`, `neither < 0.9`, pitch intervals exclude windows `< 8` pitched notes (`39,268` train / `4,885` test eligible). Clean pools drop flagged windows from **both** queries and candidates (`np.ix_(idx, idx)`).
- **Saved file:** `/content/drive/MyDrive/mpds/results/phase1/cross_split_duplicates.json` (`7.2 s` Version B + `1.9 s` pitch intervals + `1.59 s` Version-A ED).
- **Stratification (`expected top-1`):**
  - **Version B (`0.1q`):** `exact=777` win/`49` songs (CNN `77.93%`, ED-A `94.34%`) · `near=68`/`7` (CNN `85.29%`, ED-A `97.79%`) · `neither=4,267`/`283` (CNN `84.20%`, ED-A `97.42%`)
  - **Pitch intervals (`>=8` notes):** `exact=905`/`68` (CNN `79.12%`, ED-A `95.41%`) · `near=60`/`15` (CNN `86.67%`, ED-A `99.17%`) · `neither=3,920`/`271` (CNN `85.40%`, ED-A `97.71%`) · `excluded_lt8=227`/`130` (CNN `61.89%`, ED-A `89.52%`)
- **Top-10 preview note:** In the initial top-10 pitch-interval preview, pairs `#6–#10` all came from the same test song (`ff8bb2aa38…` vs train song `20b78c64d1…`), prompting Cell `P1-M`'s 10-distinct-songs sample.

### 7.5 Phase 1 Closeout Cells (`P1-M`, `P1-N`, `P1-O`, `P1-P`)

#### Cell `P1-M` (Completed — Manual Check Closed Dec 26, 2026)
- **Saved file:** `/content/drive/MyDrive/mpds/results/phase1/flagged_10_distinct_songs.json` (10 distinct flagged test songs, full Version-B token lists; `7.1 s`).
- **Manual Check 1 verdict (`docs/decision_log.md`):** **`8 / 10` clearly the same, `2` unsure, `0` different** (AI-assisted; spot-checked ~first 10 items of each pair by eye, code compared full lists). No clear false positives: pair `#2` (one pitch repeated 5×) and pair `#6` (6 notes) match exactly but are too short to be sure; pair `#4` (6 notes) matches on unusual timings; pairs `#8–#10` differ only by tiny timing changes or very short extra notes.
- **Unrounded clean-pool verification** (`gap_pt - (ed_pt - cnn_pt) = +0.000e+00` on all 4 pools):

| Pool | Kept Win | Removed | Kept Songs | ED-A Expected (`tie`) | CNN Expected (`tie`) | Gap Expected (unrounded) | Gap 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_pool_reference` | `5,112` | `0` | `327` | `0.9695552947` (`3.19%`) | `0.8325788062` (`4.38%`) | `+0.1369764886` (`+13.70 pp`) | `[+11.95, +15.44] pp` |
| `version_b_clean` | `4,267` | `845` | `283` | `0.9742012343` (`2.04%`) | `0.8453580635` (`3.54%`) | `+0.1288431707` (`+12.88 pp`) | `[+11.11, +14.78] pp` |
| `pitch_interval_clean` | `4,147` | `965` | `296` | `0.9725986657` (`2.27%`) | `0.8437769127` (`3.67%`) | `+0.1288217530` (`+12.88 pp`) | `[+11.05, +14.76] pp` |
| `union_clean` | `4,113` | `999` | `278` | `0.9734784018` (`2.14%`) | `0.8446736827` (`3.65%`) | `+0.1288047191` (`+12.88 pp`) | `[+11.16, +14.72] pp` |

  → Confirmed: each pool was scored independently via `np.ix_(idx_arr, idx_arr)`, and all three showing `+12.88 pp` is purely a **2-decimal rounding coincidence**.

#### Cells `P1-N` & `P1-O` (Completed — Manual Check Closed Dec 26, 2026)
Three short test copies (`10–16` tokens, Version A `0.01q`) printed in `P1-N` and scored in `P1-O`. Worked through by hand with AI help and answers already known (not a blind count); **all 3 counts match `P1-O`**:
1. **`query_window_id=25512`** (`remove`, `k=3`, song `f3bd5533…`) vs wrong `9062`: `vs orig` `dist=3 / max_len=13` (`0.769231`) vs `vs wrong` `dist=5 / max_len=10` (`0.500000`) → **margin `+0.269231` (ED RIGHT)**. Hand check: **Yes** — 2 of the 3 removed items were rests.
2. **`query_window_id=18517`** (`switch`, `k=4`, song `51af2472…`) vs wrong `46558`: `vs orig` `dist=1 / max_len=11` (`0.909091`) vs `vs wrong` `dist=7 / max_len=12` (`0.416667`) → **margin `+0.492424` (ED RIGHT)**. Hand check: **Yes**. **Live bug caught:** all pitched notes in `Orig` are pitch `67` (`< 2` distinct pitches), so `gen_switch` ([`src/data/plagiarize.py`](../src/data/plagiarize.py) lines `176–177`) silently fell back to `gen_remove(out, rng, 1)`, deleting one `(67, 4.0)` token while keeping the label `switch` (`12 / 5,112` copies total).
3. **`query_window_id=30478`** (`transfer`, `k=4`, song `40646e5a…`) vs wrong `29280`: `vs orig` `dist=8 / max_len=11` (`0.272727`) vs `vs wrong` `dist=4 / max_len=11` (`0.636364`) → **margin `−0.363636` (ED WRONG)**. Hand check: **Yes** — the melody was moved, and the wrong song wins only on 7 shared silent bars.

#### Cell `P1-P` (Completed — `exec=15`)
- **Saved file:** `/content/drive/MyDrive/mpds/results/phase1/phase1_summary.md` (`158 lines`, `13,576 bytes`; CPU only, no CNN rescoring, git check removed).
- **What it wrote:** Expected top-1 as headline across every table (seeded top-1 in a separate column, per-edit expected values computed from saved `e1_fp32_scores.npy` & `ed_a_mat`), actual `precision_check_500.json` & `image_duplicate_and_tie_check.json` results, `"fixed in advance"` wording, full edit-label mismatch audit across all `5,112` test windows, and all 6 known limits.
- **Edit-Label Mismatch Audit Results (exact Cell `P1-P` stdout):**
  - Total mismatched: **`12 / 5,112` (`0.23%`)** — `remove`: **`0 / 1,259`** (`0.00%`), `reverse`: **`0 / 1,319`** (`0.00%`), `switch`: **`10 / 1,283`** (`0.78%`), `transfer`: **`2 / 1,251`** (`0.16%`)
  - **Impact on Top-1 (expected):**
    - Full pool (`5,112`): CNN `83.26%` | ED-A `96.96%` | gap **`+13.70 pp`**
    - Clean subpool (`5,100`, rows & cols removed): CNN `83.26%` | ED-A `96.95%` | gap **`+13.69 pp`**
    - Clean queries only (`5,100`): CNN `83.26%` | ED-A `96.95%` | gap **`+13.69 pp`**
    - Mismatched only (`12`): CNN `83.33%` | ED-A `100.00%` | gap **`+16.67 pp`**

---

## 8. Part F — Complete Output File & Location Inventory

### 8.1 Google Drive (`/content/drive/MyDrive/mpds/`)

| Subdirectory | File(s) | Produced By | Notes |
|---|---|---|---|
| `checkpoints/e1_seed42/` | `best.pt` (+ periodic / `last.pt`) | `mpds_replication_and_phase1.ipynb` [35] | `E1` weights (`seed=42`, `bf16` trained) |
| `checkpoints/e2_seed42/` | `best.pt` (+ periodic / `last.pt`) | `mpds_replication_and_phase1.ipynb` [37] | `E2` item-split weights (`seed=42`) |
| `results/` | `bench_nvidia_a100-sxm4-40gb.json` | `M0` [7] | 50-step A100 benchmark |
| `results/dry_run_e0/` | `manifest.csv`, `extracted_elements.parquet`, `windows.parquet`, `plagiarized_windows.parquet`, `pair_grid_16.png`, `splits.json`, `train_log.csv`, `eval_ranking.json`, `baselines.json` | `E0` [28] | 9 dry-run artifacts |
| `results/` | `manifest.csv`, `extracted_elements.parquet`, `windows.parquet`, `plagiarized_windows.parquet`, `pair_grid_16.png`, `splits.json` | `M1–M6` [33] | Full LMD-full dataset (`51,448` windows) |
| `results/` | `train_log_e1_seed42.csv`, `eval_e1_seed42.json`, `eval_e1_agg.json` | `E1/E3/E4` [35] | Legacy `amp` `f32`-logit eval |
| `results/` | `splits_e2_item.json`, `train_log_e2_seed42.csv`, `eval_e2_seed42.json` | `E2` [37, 42] | Item-split leakage ablation |
| `results/` | `eval_e6_baselines.json`, `eval_e6_severity.json` | `E6` [39] | `0.01q` symbolic baselines & `k=1..12` |
| `results/` | `eval_e5_k1.json`, `eval_e5_k2_4.json`, `eval_e5_k5_8.json` | `E5` [39] | Frozen `E1` severity sweep |
| `results/` | `eval_e7_transpose.json` | `E7` [39] | Zero-shot `±1..5` st transposition |
| `results/phase0/` | `sample_ids.json`, `raw_midis/*.mid` (12 files) | Phase 0 [2, 4] | Fixed stratified sample & cached MIDIs |
| `results/phase0/stats/` | `01_notes_per_window.png` … `08_nearest_wrong_candidate_distance.png` (8 PNGs) | Phase 0 Step 6 [15] | Full-dataset EDA charts |
| `results/phase1/` | `precision_check_500.json` | `P1-C` [46] | 500q `amp` vs `fp32` check |
| `results/phase1/` | `image_duplicate_and_tie_check.json` | `P1-D` [48] | `128×320` dup images & `22/22` ties |
| `results/phase1/` | `eval_ranking_amp_repro.json` | `P1-D` [48] | Full `amp` repro (`83.12%`) |
| `results/phase1/` | `eval_ranking_fp32.json` | `P1-E` [49] | Full `fp32` E1 (`83.31%`, TF32 off) |
| `results/phase1/` | `e1_fp32_scores.npy` (`99.69 MB`), `e1_fp32_rows.csv` (`266.2 KB`) | `P1-F` [52] | Raw `5,112×5,112` `float32` score matrix |
| `results/phase1/` | `baseline_timing_parity.json` | `P1-I` [56] | Versions A–D, song-bootstrap CIs |
| `results/phase1/` | `rest_check_version_e.json` | `P1-L` [60] | Version E (no rests) + collapse stats |
| `results/phase1/` | `cross_split_duplicates.json` | `P1-L` [60] | Train↔test overlap & clean pools |
| `results/phase1/` | `flagged_10_distinct_songs.json` | `P1-M` [62] | 10 distinct flagged songs, full tokens |
| `results/phase1/` | `phase1_summary.md` (`158 lines`, `13,576 bytes`) | `P1-P` [65] | Complete — expected headline + edit-label audit |

### 8.2 Local Workspace Repo (`MPD-S/`)
- **Docs:** `README.md`, `docs/decision_log.md`, `docs/phase0_notes.md`, `docs/phase0_guide.html`, `docs/experiment_log_complete.md` *(this file)*, `docs/specs/mpds_replication_spec.md`, `docs/roadmap/*.md`
- **Reports:** `results/replication_report.html`, `results/report_analysis.md`, `results/analysis_response.md`, `results/MPD-S Replication & Dissertation Direction.pdf`
- **Notebooks:** `notebooks/mpds_replication_and_phase1.ipynb` (67 cells), `notebooks/phase0_explore.ipynb` (18 cells), `notebooks/phase0_explore.html`, `notebooks/sync_to_drive.ipynb`, `notebooks/embedding_benchmark_colab.ipynb`, `notebooks/embedding_benchmark_colab_midi_pedal.ipynb`
- **Source & Tests:** `src/*.py`, `src/data/*.py`, `tests/test_*.py`

---

## 9. Known Limits, Phase 1 Closeout Status & Unrun Experiments

### Known Limits (6)
1. **One CNN training seed (`seed=42`):** Confidence intervals reflect test-song sampling variance only, not multi-seed retraining variance.
2. **CNN trained in `bf16`:** Evaluation was fixed to exact `fp32` (TF32 off), but `E1` weights were trained under `bf16` mixed precision.
3. **`gen_transfer` ignores `k`:** Always swaps 1 pair of bars regardless of `k` (flat median ED `12/12/12/12` in Phase 0 `V5.7`).
4. **Cross-split overlap (~1 in 5 test windows):** `999 / 5,112` (`19.54%`) test windows have an `exact` (`1.0`) or `near` (`>= 0.9`) match in the training split under Version B or pitch intervals (removing them leaves the gap at `+12.88 pp`).
5. **Odd-meter extraction loss:** Song 8 (`d5238983e5…`) matched only `35.8%` (`44/123`) of its notes during `music21` extraction due to 6 overflowing odd-meter bars.
6. **Silent edit-label mismatches in `src/data/plagiarize.py`:** `12 / 5,112` (`0.23%`) test copies (`remove: 0/1,259`, `reverse: 0/1,319`, `switch: 10/1,283`, `transfer: 2/1,251`) do not match their recorded edit label because `gen_switch` (L176–177), `gen_reverse` (L142–144), and `gen_transfer` (L222–223) fall back internally to `gen_remove(out, rng, 1)` without updating `used_method` (confirmed live on `w18517` in `P1-N`/`P1-O`). Removing them shifts the gap by only `−0.01 pp` (`+13.70 → +13.69 pp`).

### Phase 1 Status — **CLOSED (Dec 26, 2026)**
- **Final headline (`n = 5,112`):** Edit Distance `96.96%` (expected) vs. CNN `fp32` `83.26%` (expected), gap **`+13.70 pp`** (95% CI `11.95` to `15.44 pp`); holds across token versions `A–E` and with training duplicates removed.
- **Manual checks closed:**
  - **10 distinct flagged duplicate songs (`P1-M`):** `8/10` clearly the same, `2` unsure, `0` different (AI-assisted; ~first 10 items spot-checked by eye).
  - **3 short hand-counted queries (`P1-N` → `P1-O`):** all 3 match code (`3/5`, `1/7`, `8/4`; AI-assisted with answers already known, not blind).
- **Open for Phase 2:** one CNN training seed (`seed=42`) and `bf16` training.

### Explicitly Not Run (Out of Scope / Deferred)
- Multi-seed `E1`/`E2` runs (seeds `43`, `44`)
- Exact-`fp32` reruns of `E2`, `E5`, `E7`
- `E5` CNN evaluation at `k=9..12`
- Transposition-augmented retraining (`enable_transpose=true`)
- `M3` retraining on `0.1`-beat deduplicated windows
