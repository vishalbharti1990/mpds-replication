# Phase 0 Data Exploration Roadmap: From MIDI Files to Features

Dec 9, 2026 · @VISHAL BHARTI

Phase 0 shows, side by side, each original MIDI melody and every representation derived from it, so you can see with your own eyes and ears what each method actually compares. It runs before Phase 1, on CPU only, in about 5–7 hours of hands-on time.

## Pipeline at a glance

&#91;embedded content: Phase 0 pipeline · from MIDI file to each method's input\]

Every representation branches from the same extracted note list, so an error in Steps 1–2 reaches every method. Step 4 shows the three outputs side by side for one window.

## Where to run it

Run Phase 0 on a Colab CPU runtime or locally; nothing needs a GPU.

- **Colab CPU runtime:** same package versions as the experiments, data already on Drive, and audio set up in one cell (`apt-get install fluidsynth` plus a SoundFont download).
- **Locally:** install from the saved `env.txt`, copy the processed data rather than regenerating it, and check that one window's extracted note list matches the Colab version exactly before trusting the rest.
- **Either way:** restart the kernel and run all cells before exporting.

## Sample selection

Inspect a small, deliberately varied sample rather than random files only: 12 songs, 3 windows each, fixed by seed so every later phase can reuse them.

- **4 random songs** from the test split, as typical cases.
- **2 songs in 3/4 or 2/4,** to see time-signature scaling at work.
- **2 songs with many rests** near the 80% rest filter.
- **2 songs with very short or very long notes,** to stress timing quantization.
- **2 suspected near-duplicates,** found by the near-duplicate check, to see what Lakh duplicates look like.

Save the chosen song and window IDs to `results/phase0/sample_ids.json`.

## Step 1: Load and inspect raw MIDI files

For each sampled song, show what the file contains before any processing, and confirm the chosen melody track is the right one.

| Output | What it shows | What to look for |
| --- | --- | --- |
| Track table | Every track: name, instrument, MIDI channel, note count, pitch range | The chosen track is the vocal or melody line, not bass or drums |
| Full-song piano roll, all tracks | Every track drawn in a different colour; chosen track highlighted | The highlighted line looks like a single melody |
| Audio of the chosen track alone | Rendered with a synthesizer (for example `pretty_midi` with FluidSynth) | It sounds like the song's tune |
| Time-signature and tempo list | Every change, with the bar where it happens | Matches what the song should be |

The "original data point" here is a MIDI file, not a recording. Rendering it to audio lets you listen to it, but the sound is a synthesizer's, not the song's real recording.

## Step 2: Melody extraction and a round-trip check

Show the note list that music21 extracts, then rebuild a MIDI file from it and compare it with the original track. Anything lost or changed here affects every method downstream.

| Output | What it shows | What to look for |
| --- | --- | --- |
| Extracted note table (first 30 rows) | Bar, onset, pitch (MIDI number and name), duration R, rests as −1 | Pitches and timings match the original track |
| Original track vs extracted notes, overlaid | Two piano rolls on one plot, original in one colour, extracted in another | Every note lines up; gaps show dropped notes |
| Round-trip audio | Original track and the rebuilt MIDI, rendered back to back | They sound the same |
| Round-trip report | Counts of matched, missing and extra notes; largest timing shift | Zero missing or extra notes; shifts near zero |

Pay attention to chords and overlapping notes: the polyphony filter should have removed songs with many, so any you see here are worth noting.

## Step 3: Time-signature scaling and windows

Show how each song is rescaled to 4/4 and cut into 8-bar windows, and which windows the filters drop.

| Output | What it shows | What to look for |
| --- | --- | --- |
| Before/after scaling, one 3/4 song | The same 4 bars as piano rolls, before and after rescaling to 4 quarters per bar | Notes stretch evenly; no notes lost or merged |
| Window map for one song | The song's timeline with every 8-bar window drawn as a bracket, overlapping by 4 bars | Windows start every 4 bars; the last partial window is handled sensibly |
| Filter log for one song | Each window marked kept, dropped as mostly rests, or dropped as a duplicate | Drops look justified; repeated choruses show which duplicates survive |
| Overlap view | Two neighbouring windows side by side, shared bars shaded | They share exactly 4 bars, which is why item-level splits leak |

Listen to one kept window and one dropped duplicate: an exact-repeat chorus should sound identical.

## Step 4: Feature views for each method

For one window, show every representation the methods compare, side by side with the original notes. This is where you see exactly what each method "sees."

| Representation | Used by | Show | What to look for |
| --- | --- | --- | --- |
| Original notes | Reference | Note table plus a clean piano roll | The starting point for every row below |
| 128 × 320 piano-roll image | MPD-S CNN | The image exactly as fed to the network, with pitch and beat axes labelled | Every note visible; 0.1-beat columns; nothing cut at the edges |
| Token sequence, as currently used | Edit distance, n-grams | The (pitch, duration) tokens, with durations as stored | Durations at 0.01 precision, unlike the image's 0.1-beat grid |
| Token sequence on the 0.1-beat grid | Baselines after C1 | The same tokens re-quantized | Which tokens change; this is the C1 difference made visible |
| Pitch-only tokens | C1 variant | Pitches alone | How much information is lost |
| Interval sequence | Phase 2 feature variant | Steps between notes in semitones | A transposed copy gives the identical sequence |
| 3-gram list | N-gram baselines | The window's n-grams with counts | How one changed note breaks three n-grams |

Put all rows in one figure, aligned on the same time axis where possible, and save it per window.

**Optional: the CNN's learned features.** Pass one window's image through the trained branch (`best.pt`, on CPU) and plot its 98,560-value feature vector for an original and its copy. This shows what the CNN responds to; skip it if time is short.

## Step 5: Original versus synthetic copy

For each generator and each severity level, show an original window next to its plagiarized copy, so the edits are visible and audible.

| Output | What it shows | What to look for |
| --- | --- | --- |
| Diff piano roll | Original and copy overlaid: unchanged notes grey, removed notes red, added or moved notes blue | The edit matches the generator's description |
| Diff note table | Aligned original and copy tokens with changed rows marked | Count of changed notes matches k |
| Audio pair | Original then copy, rendered back to back | Whether the copy still sounds like plagiarism |
| Severity strip | One window at k = 1, 2–4, 5–8 and 9–12 | Changes grow with k for every generator, including `switch` and `transfer` |
| Transposed copy | The E7 copy beside its original | Same shape, shifted up or down |

Cover all four generators at each level: 4 generators × 4 levels = 16 pairs per sampled window. Listening to a few at 9–12 is a direct way to judge where copying stops being plausible.

## Step 6: Dataset-level statistics

After the close-ups, summarize the whole dataset so the sample can be judged as typical or not. Each item is one chart, saved to `results/phase0/stats/`.

- **Notes per window:** histogram. Confirms the "about 40 notes" assumption behind every edit-percentage claim.
- **Pitch range and most common pitches:** histogram over all windows.
- **Durations:** histogram of R values, on a log scale, with the 0.1-beat grid marked. Shows how much the 0.01 versus 0.1 rounding actually changes.
- **Rest fraction per window:** histogram, with the 80% filter line.
- **Time signatures:** bar chart of bar counts, compared with the paper's counts.
- **Windows per song:** histogram. Long songs contribute many windows, which affects pool composition.
- **Edit size per generator and k:** box plots of the actual edit distance between copy and original. Shares its numbers with Phase 1 check V5.7.
- **Nearest wrong candidate distance:** histogram of edit distance from each test original to its closest other original. Shows how crowded the pool is.

The last chart matters most: if many unrelated windows sit within a few edits of each other, ranking is hard; if they are all far apart, it explains the baselines' high scores.

## Deliverables, checks and schedule

Phase 0 produces one exported notebook covering every sampled window, plus the dataset charts. Running it first moves Phase 1 to start around December 14, with its results freeze at about December 17.

**Deliverables:**

1. `notebooks/phase0_explore.ipynb`, calling functions from `src/` only.
2. An HTML export of the finished notebook (`jupyter nbconvert --to html`) with every figure and audio player, made after a restart-and-run-all. Keep audio clips to one window each so the file stays small.
3. The dataset charts from Step 6, saved to `results/phase0/`.
4. A short notes file listing anything surprising, each item tagged with the Phase 1 check it feeds.

**Exit checks:**

- [ ] Melody track confirmed by ear for all 12 sampled songs
- [ ] Round trip shows no missing or extra notes
- [ ] Every generator visibly changes notes at every severity level
- [ ] Notes-per-window and nearest-candidate charts saved

| Session | Tasks | Your time | Status |
| --- | --- | --- | --- |
| 1 | Setup (environment, FluidSynth, SoundFont); sample selection; Steps 1–2 | 2–2.5 h | Not started |
| 2 | Steps 3–4 | 1.5–2 h | Not started |
| 3 | Step 5 | 1–1.5 h | Not started |
| 4 | Step 6, notes and notebook export | 1–1.5 h | Not started |

Audio rendering needs a SoundFont file and FluidSynth installed in the notebook environment; install them first so Step 1 doesn't stall.
