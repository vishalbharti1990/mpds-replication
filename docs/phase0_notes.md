# Phase 0 Findings & Notes — From MIDI Files to Features

**Completed:** December 22, 2026  
**Sample:** Fixed stratified 12 songs × 3 windows = 36 windows (`results/phase0/sample_ids.json`, `seed=42`)  
**Full dataset:** 3,299 extracted songs · 3,263 songs with ≥1 kept window · 1,667,815 extracted elements · 51,448 kept 8-bar windows · 5,112 test originals  
**Notebook:** [`notebooks/phase0_explore.ipynb`](../notebooks/phase0_explore.ipynb)  
**Source:** [`src/phase0.py`](../src/phase0.py) · Tests: [`tests/test_phase0.py`](../tests/test_phase0.py)

---

## Executive Summary

Phase 0 audited the full MPD-S preprocessing pipeline end to end — from raw MIDI files through `music21` extraction, time-signature scaling, 8-bar windowing, aligned feature representations, synthetic plagiarism generators, and full-dataset statistics. **Every exit check passed**, and Phase 0 surfaced **7 concrete, high-impact findings** that directly inform Phase 1 validation (`V0–V8`) and Phase 2 extensions.

---

## Key Findings (Tagged by Phase 1 Check)

### 1. Massive `0.01q → 0.1q` Timing Precision Gap (`73.91%`) · → Feeds **`V6` / C1**
- Across all **2,624,111** elements in `windows.parquet`, **1,939,501 (`73.91%`)** change duration when quantized from `M10`'s current `0.01q` tokens onto `M5`'s `0.1`-beat piano-roll grid.
- **Duration histogram (`03_durations_log_scale.png`):**
  - Clean peaks land on `0.5q` (~400k), `1.0q` (~175k), `2.0q`, and `4.0q`.
  - **Sixteenth notes (`0.25q`, ~155k)** sit dead between `0.2q` and `0.3q` and **alias** inconsistently by onset phase.
  - **Triplets (`0.33q`, `0.67q`)** alias visibly: in `5eb4b8498f…` (`window_id=34631`, `75.0%` tokens changed), `(72,0.33),(74,0.33),(76,0.33)` becomes `(72,0.3),(74,0.4),(76,0.3)` on the `0.1q` grid. On Song 8 (`51381–51386`), grid aliasing even *increases* unique 3-grams (`20→22`, `36→38`, `37→41`).
  - **Sub-`0.1q` mass (`0.004q–0.05q`)**: hundreds of thousands of micro-rests / MIDI-tick gaps (e.g., Song 7 bar 12 `12/8`: a 1-tick `0.002083q` REST scaled to `0.0014q`) remain distinct tokens at `0.01q` while collapsing on the `0.1q` grid.
- **Action:** Phase 1 `V6` / C1 re-evaluation on the shared `0.1`-beat grid (and pitch-only tokens) is essential.

### 2. Cross-Song Exact Duplicates Hidden by Metadata/Patch Swaps (`122` test windows!) · → Feeds **`V4`**
- **Step 0 & Step 1 (`near_duplicate` pair):** `023ed4cb81…` and `7a131ebb10…` (both `train`) are literally the **same 11-track, 117-note, `157.01s` MIDI song**, differing only in GM instrument patch (`Electric Guitar (jazz)` vs. `Synth Strings 1`). That byte difference gave them different MD5s, bypassing MD5 deduplication.
- **Step 6 (`08_nearest_wrong_candidate_distance.png`):** Across all **5,112** test originals, **`nn_any_zero_count = 122`** AND **`nn_diff_song_zero_count = 122`** (`2.39%` of test originals have an **exact `ed = 0` token twin from a *different* `song_id`** inside `test`!).
- **Action:** Phase 1 `V4` must quantify cross-split near-duplicates (`train` ↔ `test`) as well as within-test duplicates.

### 3. Why Baseline Edit Distance Hit `97.1%–97.7%` (Pool Crowding) · → Feeds **`V6`, `V8`**
- Nearest wrong candidate Levenshtein distance across all 5,112 test originals:
  - **Different song only:** median **`ed = 34.0`**, only **`3.15%`** at `ed ≤ 3`, and **> 500** windows (`> 10%`) sit at `ed ≥ 60`.
  - **Any other test window (incl. same-song overlap):** median **`ed = 16.0`**, **`10.25%`** at `ed ≤ 3`.
- Compare against `V5.7` edit distances (`1–13`): a plagiarized copy sits roughly **3×–34× closer** to its own original than to the median unrelated song in the pool.
- **Action:** Check pool sensitivity and confidence intervals carefully in Phase 1 `V8`.

### 4. `gen_transfer` Ignores `k` Completely (`V5.7` Confirmed) · → Feeds **`V5`**
- In [`src/data/plagiarize.py`](../src/data/plagiarize.py), `gen_transfer` always swaps **exactly 1 pair of bars** regardless of `k`.
- Confirmed on **512 test windows × 16 pairs = 8,192 edits** (`07_edit_distance_boxplots.png`):
  - `remove`: median `1.0 → 3.0 → 6.0 → 10.0` (cleanly scales; shifts all later notes left, penalizing pixel-space CNN vs. shift-invariant edit distance).
  - `reverse`: median `2.0 → 2.0 → 6.0 → 8.0` (`k=1` forced to `span_len >= 2`; strictly local outside reversed span).
  - `switch`: median `2.0 → 5.0 → 10.0 → 13.0` (`max=22`; harshest token edit distance because each swap edits 2 positions).
  - **`transfer`: median `12.0 → 12.0 → 12.0 → 12.0`** (mean `12.77 / 12.61 / 13.04 / 12.91`, `max=50`; completely flat across `k`!).
- **Perceptual check (Step 5 audio):** On a 44-note window (`5eb4b8498f…`, `w34631`), even `k = 9–12` edits sound unmistakably like the same song ("first one just shorter" for `remove`).

### 5. `music21` Extraction Integrity & Barline Tie-Splitting · → Feeds **`V4`, `V5`, Phase 2**
- **11 / 12 sampled songs** achieved **`100.0%` note match** with **`0.0000q` onset shift** and `0` missing notes.
- **Barline tie-splits** occur on *every* song (`extra > 0` on all 12; e.g., Songs 1–2: `117 → 149` [`+32`], Song 3: `621 → 705` [`+84`]). A single sustained note crossing a barline becomes two tokens for `M10` and `M4` while appearing mostly continuous in the `M5` image.
- **Count-based rest filter (`D5`):** Empty bars count as `1` rest element regardless of beat length. Sparse windows like `a2c56b8ffd…` Candidate `#0` (>50% silent by *time*) and `0925bdf5c5…` `w2656` / `11dac77ff5…` `w21865` (**only `2` pitched notes**, `39` / `21` lit pixels out of `40,960`) still pass `rest_ratio <= 0.80`.

### 6. Odd-Meter Bar Overflows (`Song 8`) · → Feeds **Phase 2 Preprocessing**
- Zero skipped bars and zero pickup drops across all 12 sampled songs; **11 / 12** had `overflow_bars == 0` and `max_scaled_R == 4.0000q`.
- **Exception — Song 8 (`d5238983e5…`, 33 odd-meter changes):** 6 bars labeled `7/16` (`1.75q`), `3/8` (`1.50q`), or `2/4` (`2.00q`) contained `3.0q–4.0q` of extracted content. Bar 46 (`3/8`, `scale = 2.6667×`) contained a `2.50q` rest, which `M3` scaled to **`6.6667q`** (`window_id=51385`), and those 6 overflowing bars caused Step 2's bar-timeline reconstruction to drift from `~75q` onward.

### 7. Dataset Scale Assumptions & GM Patch Quirks · → Feeds **`V5`, `V8`**
- **Notes per window < "40 notes" assumption:** pitched notes **mean `28.69`, median `27.0`** (`p10=12`, `p90=46`); elements incl. rests **mean `51.01`, median `47.0`**.
- **Long-song dominance:** median **`15.0`** windows/song (mean `15.77`), **max `109`** windows from a single song.
- **Time signatures (top 10):** `4/4` (`249,601`), `3/4` (`17,425`), `2/4` (`15,357`), `6/8` (`8,333`), `2/2` (`3,620`), `12/8` (`1,996`), `1/4` (`1,441`), `3/8` (`1,276`), `6/4` (`831`), `1/8` (`701`).
- **Pitch range:** `0–104` (top 5: `A4`, `G4`, `C5`, `D5`, `E4`).
- **GM instrument patches are unreliable** in Lakh MIDI (e.g., Song 5 `T4 MELODY`, vocal range `B2–D5`, uses `Fretless Bass` while `T2 FINGERDBAS` uses `Electric Guitar (muted)`). Since `M2` drops instrument programs, `M1` track selection was unaffected.
- **Duplicate filter (`D6`):** Verified bit-exact on `023ed4cb81…` (`#2` bar 9 vs. `#6` bar 25, **`max abs waveform diff = 0.000000`**).

---

## Exit Check Status
- [x] Melody track confirmed by ear / track table for all 12 sampled songs (Song 5 `Fretless Bass` confirmed as `B2–D5` melody patch quirk)
- [x] Round-trip extraction check completed (`11/12` at `100.0%`, `0.0000q` shift; Song 8 odd-meter overflow isolated)
- [x] Every generator visually inspected across `k=1, 2–4, 5–8, 9–12` + `E7 transpose` (`gen_transfer` flat across `k` confirmed)
- [x] Notes-per-window, C1 duration distribution, `V5.7` box plots, and nearest-candidate distance charts saved to `results/phase0/stats/`

## Next Phase
Proceed to **Phase 1: Validation Roadmap** (`docs/roadmap/Phase 1 Validation Roadmap Verifying the MPD-S Replication Results.md`) — starting with **`V0` (commit-frozen reproduction)**, **`V4` (cross-split near-duplicate audit)**, **`V5` (generator & `transfer` audit)**, and **`V6` / C1 (`0.1`-beat & pitch-only baseline parity)**.
