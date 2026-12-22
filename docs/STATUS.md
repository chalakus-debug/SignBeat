# SignBeat status

Last updated: 2026-12-22 (wrap-up after Experiment 3). Read this first each session.

## Where we are

Working on `main`, pushed to origin. Research phase: how well do hand landmarks identify signs? The game itself
(`app/`) is not built yet.

## Done

- Experiment 0: how MediaPipe sees a hand (`experiments/000-*.md`).
- Experiment 1: hand-tracking rate on SHOULDER2, COLD, OLD, DOWN (`001-*.md`). Hands are missing mostly because
  clips have a lead-in and trail-out; COLD loses a hand more often because it needs two.
- Experiment 2: no-training DTW nearest match, other signers only (`002-*.md`). 90.3% (65/72) vs 25% chance.
  Takeaway: more confidence, but needs a stress test before training.
- Experiment 3: same matcher on 50 signs, with 10 ASL-LEX lookalikes (`003-*.md`, signs in `003-signs.csv`).
  60.2% at 50 signs vs 2% chance (84.5% at 4, 75.6% at 10, 69.0% at 20). Prediction was 75%. Asking "is this the expected
  sign?" rejects 47.8% of correct signs when 5% of wrong signs get through; lookalike wrong signs slip through 15.2%.
  Takeaway still pending.
- v1 sign list chosen: 20 PopSign signs with two hard pairs (`config/signs.yaml`).

## Data (all under gitignored `data/`; never commit or publish ASL Citizen clips)

- `data/raw/asl-lex2/`: ASL-LEX 2.0 (OSF). `data/metadata/asllex2_six_signs.csv`: the six signs' properties.
- `data/raw/asl-citizen/`: split CSVs, licence, and 121 clips for SHOULDER2, COLD, OLD, DOWN
  (`clips_manifest.csv`). Get more with `scripts/extract_asl_citizen_clips.py` (range requests, no 45.9 GB download).
- `data/raw/asl-citizen/clips_e003/`: 853 train+val clips for 46 more signs (Experiment 3; 498.7 MB, fetched by
  range requests; `e003_stress_test.py download` resumes after connection resets).
- `data/e001/`: per-clip landmarks and tracking metrics. `data/e002/`, `data/e003/`: DTW distances, predictions, tables.
- `data/watch/`, `data/check/`: clips and annotated frames for looking at by eye.

## Facts to remember

- ASL Citizen gloss numbers differ from ASL-LEX: SHOULDER2 = K_01_078 = ASL-LEX `shoulder_3`; filenames say
  "SHOULDER 3". Trust the ASL-LEX code, not the filename or number.
- Test split sealed. Official ASL Citizen splits share no signers. Experiments so far used train + val only.
- Experiment 3 findings to keep in mind: accuracy falls steadily as signs are added; lookalikes were not the main
  failure in "which sign is it?" (60.1% vs 58.9% for random signs) but are accepted 3x too often in "is it this
  sign?"; mistakes lean toward same-handshape signs (post hoc); the longest third of clips scores 45% vs about 67%.
- Saved landmarks are hands only (no pose), so body location (chin, shoulder) is unavailable.
- Weights & Biases is not logged in; runs are stored offline in `wandb/` (gitignored). `wandb login` then
  `wandb sync wandb/offline-run-*` to upload.

## Open questions

- Does the SHOULDER2 variant (K_01_078) show the open hand the developer wants? They saw fingers touching.
- Experiment 3 takeaway, then fill the pending cell in the last row of `results.csv` and in `003-*.md`.
- Fluent-signer review is still needed for any lyric signs; none chosen yet.

## Next ideas (none started)

- Ablate the two-hand flag in Experiment 2 to see how much COLD depends on it.
- Add pose landmarks (shoulders, chin) to get body location.
- Landmark-quality metric and sampling frames inside the sign (gaps from Experiment 1).
- Run the 20 PopSign signs through the same DTW baseline.
- Test why long clips fail (better trimming to the sign) and whether per-sign thresholds or top-3 matches make the
  accept/reject gate usable.
- Open the 50-sign test split only once, at the end, if a final number is wanted.

## Run

`.venv\Scripts\python.exe experiments\e001_track_four_signs.py`, then `experiments\e002_dtw_baseline.py`, then
`experiments\e003_stress_test.py` with `plan`, `download`, `track`, `analyze` in that order.
