# Experiment 3: Does the no-training matcher survive 50 signs, including lookalikes?

**Date:** 2026-12-22

**Question:** Experiment 2 got 90.3% on four hand-picked signs. Does the same untrained DTW matcher hold up at 10, 20 and
50 signs, and does it fail on signs that ASL-LEX says look alike?

**Change (one idea):** only the number (and kind) of signs. Processing is exactly Experiment 2's: this experiment imports
its `clip_features` and `dtw` functions unchanged.

## Prediction (recorded before running, word for word)

> "75% accurate because signs that share significant similarities has not yet been tested, my best guess says the model can not handle those extremely similar situations."

(Assistant's reading, not the developer's words: about 75% accuracy at the full 50 signs, with similar-looking signs
as the main failure.)

## The 50 signs (chosen and listed before running; also in `003-signs.csv`)

- **4 current signs:** SHOULDER2, COLD, OLD, DOWN.
- **10 lookalikes**, chosen from ASL-LEX handshape, location (minor) and movement. For each anchor, candidates must share
  at least 2 of those 3 with it (movement "NA" never matches); ranked by shared count, then same one-/two-handedness, then
  handshape+location over other pairs, then a seeded random tie-break (seed 2026). Other numbered variants of the same
  word are excluded. Quotas: SHOULDER2 3, COLD 3, OLD 2, DOWN 2.
  - SHOULDER2: CAPE (shares all 3), HARP, FINE1 (handshape + movement)
  - COLD: TOWEL, STRONG (all 3), STRETCH-CA (handshape + location)
  - OLD: HOME (all 3), OLDEST (handshape + location)
  - DOWN: WHERE, ONE (all 3; DOWN has 31 such signs, so these two are a seeded pick)
- **36 random signs** (seed 2026, from signs with ASL-LEX handshape and location, excluding the above): PINCH2, IMPROVE,
  COLOR, ELEVATOR2, RIGHT2, BUTTER, COINS, OPPORTUNITY, CLASH, TIMEPROGRESS, LOLLIPOP, TRIP2, BOXING, INVITE, BLACKBIRD,
  FOR, ROOMMATE, PHILOSOPHY, EVENT, PERFUME1, STAFF, PERMISSION, STACK2, SKATEBOARDING1, STRAW, WEAVE, PITCHER, PLOW1,
  RECORDING, APPOINTMENT, SUNRISE, SECRETARY, GIVEUP, GAY, FRINGE, ISLAND.

## Setup (fixed before running)

- **Data:** train + val clips only (925 clips: 72 already used in Experiment 2 + 853 new, 498.7 MB, under the 2 GB limit).
  Only `train.csv` and `val.csv` are read; the test split is never opened. Clips fetched with range requests, not the
  full 45.9 GB zip.
- **Processing:** identical to Experiment 2 (MediaPipe landmarks, trim to first..last hand, primary hand + two-hand flag,
  normalize once per clip, 15 Hz, DTW, 1-nearest match from other signers). Check built in: the four original signs must
  reproduce 65/72 with identical predictions, or the analysis stops.
- **Part A:** accuracy at 4, 10, 20 and 50 signs. For 4, 10 and 20: mean over 200 random subsets of the 50 signs
  (references only from the same subset, other signers only). Chance = 1 / number of signs. At 50: one run, 95% interval.
  The 10 most confused sign pairs at 50.
- **Part B (accept or reject):** the expected sign is given. A clip is accepted if its DTW distance to the nearest clip of
  that sign (other signers only) is at most a threshold. Wrong-sign trials: every clip tested against every other sign.
  For each tested signer, the threshold is set so 5% of wrong-sign trials from the *other* signers pass; the tested
  signer's clips are also never used as references when scoring those other signers' trials. Reported: how often correct
  signs are rejected at that threshold. Lookalikes shown separately: the 10 designed anchor-lookalike pairs, both
  directions; also with the threshold set on lookalike wrong signs only.
- **Mistakes and similarity:** "ASL-LEX-similar" = two signs share at least 2 of 3 of handshape, location, movement
  (also reported: all 3). Random mistakes = each mistake lands on a uniformly random other sign (exact expectation and
  20,000 simulated draws).
- Nothing is tuned on results. Weights & Biases run logged offline.

## Results

Run: `experiments/e003_stress_test.py` (plan, download, track, analyze), 2026-12-22. 925 train + val clips (853 new,
498.7 MB downloaded of the 45.9 GB zip; test never opened). One clip (`RIGHT 2`) never had a hand detected and is
excluded, so **924 clips, 50 signs, 35 signers, 15 to 23 clips per sign**. W&B run logged offline.
**Check that the pipeline matches Experiment 2:** the four original signs inside this pipeline reproduce 65/72 with
identical predictions (the script stops otherwise).

### Part A: accuracy vs number of signs (nearest match, other signers only)

| Signs | Accuracy | Spread | Chance | Times chance |
|---|---|---|---|---|
| 4 | 84.5% (mean of 200 random subsets) | 5th-95th percentile 73.6-93.2% | 25% | 3.4 |
| 10 | 75.6% (200 subsets) | 68.1-82.0% | 10% | 7.6 |
| 20 | 69.0% (200 subsets) | 62.6-74.7% | 5% | 13.8 |
| 50 | **60.2%** (556/924) | 95% interval 57.0-63.3% | 2% | 30.1 |

The four original signs on their own: 65/72 = 90.3% (above the 4-sign average of 84.5%, inside the spread).
**Against the prediction (75% accurate):** at 50 signs it was 60.2%, and the 95% interval excludes 75%. 75% is about
what random 10-sign subsets scored.

Accuracy at 50 signs by group: the 4 original signs 52/72 = 72.2% (SHOULDER2 fell from 100% to 72%, COLD from 84% to 42%);
the 10 lookalikes 116/193 = 60.1%; the 36 random signs 388/659 = 58.9%. The 4 original signs made 20 mistakes at 50
signs: 2 went to their own designed lookalike, 3 to another anchor's lookalike, 15 to other signs.

### The 10 most confused pairs at 50 signs (368 mistakes in total; these 10 pairs account for 51 of them)

| Sign A | Sign B | A matched as B | B matched as A | Mistakes | Features shared (of 3) | Designed lookalike pair |
|---|---|---|---|---|---|---|
| STRONG | BOXING | 5 | 3 | 8 | 1 | no |
| PERFUME1 | STAFF | 3 | 4 | 7 | 0 | no |
| COLOR | TIMEPROGRESS | 0 | 6 | 6 | 0 | no |
| SHOULDER2 | COLOR | 3 | 2 | 5 | 1 | no |
| COLD | OPPORTUNITY | 1 | 4 | 5 | 1 | no |
| TOWEL | LOLLIPOP | 5 | 0 | 5 | 1 | no |
| LOLLIPOP | STRAW | 2 | 2 | 4 | 2 | no |
| OPPORTUNITY | RECORDING | 1 | 3 | 4 | 1 | no |
| BUTTER | SKATEBOARDING1 | 2 | 2 | 4 | 0 | no |
| COLD | TOWEL | 0 | 3 | 3 | 3 | **yes** |

### Are the mistakes between signs ASL-LEX calls similar? (planned test)

- Share at least 2 of 3 (handshape, location, movement): **7.1%** of mistakes (26/368) vs 6.6% expected if mistakes
  landed on random signs (p = 0.40). 6.9% of all sign pairs are like that. No evidence mistakes favour similar signs.
- Share all 3: 1.6% of mistakes (6/368) vs 0.7% expected (p = 0.035). Higher than chance, but 6 mistakes.
- Average shared features: mistakes 0.59 vs 0.54 for random mistakes.

**Post hoc (added after seeing Part A, not planned; treat as hypotheses):**
- Mistakes between signs with the **same ASL-LEX handshape**: 10.1% vs 4.9% expected. Same movement: 34.2% vs 35.3%.
  Same handshape and movement: 3.8% vs 2.2%.
- Accuracy by clip length after trimming: shortest third (3-15 frames) 66.7%, middle third (16-22) 67.5%,
  **longest third (23-193 frames) 45.0%**.

### Part B: expected sign given, accept or reject

Threshold per tested signer, set so 5% of wrong-sign trials from the *other* signers pass (the tested signer is never
used for the threshold or as a reference when scoring the other signers). 924 correct-sign trials, 45,276 wrong-sign trials.

- Wrong signs accepted: 5.2% (target 5%). **Correct signs rejected: 47.8%** (442/924; 95% interval 44.6-51.1%).
- **Lookalikes separately** (the 4 anchors and 10 lookalikes; 374 wrong-sign trials that are anchor and lookalike):
  - same threshold as above: lookalike wrong signs accepted **15.2%** (57/374), about three times the 5% target;
    correct signs of these 14 signs rejected 43.4% (115/265).
  - threshold set so only 5% of lookalike wrong signs pass: correct signs of these 14 signs rejected **52.5%** (139/265).
  - the other 36 signs at the first threshold: correct signs rejected 49.6% (327/659).
- Any ASL-LEX-similar pair (share at least 2 of 3; 3,139 trials): wrong signs accepted 6.4%. Not similar: 5.1%.

### Per-sign results at 50 signs (correct / clips)

| Sign | Group | Correct / clips | Accuracy |
|---|---|---|---|
| DOWN | anchor | 16 / 18 | 89% |
| OLD | anchor | 15 / 17 | 88% |
| SHOULDER2 | anchor | 13 / 18 | 72% |
| COLD | anchor | 8 / 19 | 42% |
| HOME | lookalike | 16 / 18 | 89% |
| ONE | lookalike | 16 / 19 | 84% |
| WHERE | lookalike | 15 / 18 | 83% |
| OLDEST | lookalike | 17 / 21 | 81% |
| FINE1 | lookalike | 15 / 23 | 65% |
| CAPE | lookalike | 9 / 18 | 50% |
| HARP | lookalike | 9 / 20 | 45% |
| STRETCH-CA | lookalike | 7 / 18 | 39% |
| STRONG | lookalike | 7 / 19 | 37% |
| TOWEL | lookalike | 5 / 19 | 26% |
| BLACKBIRD | random | 18 / 18 | 100% |
| CLASH | random | 18 / 19 | 95% |
| PHILOSOPHY | random | 17 / 18 | 94% |
| FOR | random | 16 / 18 | 89% |
| GAY | random | 17 / 20 | 85% |
| LOLLIPOP | random | 16 / 19 | 84% |
| COLOR | random | 14 / 17 | 82% |
| RIGHT2 | random | 13 / 17 | 76% |
| ROOMMATE | random | 13 / 18 | 72% |
| SUNRISE | random | 13 / 18 | 72% |
| STAFF | random | 12 / 18 | 67% |
| IMPROVE | random | 12 / 19 | 63% |
| PLOW1 | random | 12 / 19 | 63% |
| SECRETARY | random | 12 / 19 | 63% |
| FRINGE | random | 13 / 21 | 62% |
| PERFUME1 | random | 11 / 18 | 61% |
| APPOINTMENT | random | 11 / 18 | 61% |
| SKATEBOARDING1 | random | 12 / 20 | 60% |
| PITCHER | random | 10 / 17 | 59% |
| STRAW | random | 11 / 19 | 58% |
| GIVEUP | random | 11 / 19 | 58% |
| WEAVE | random | 10 / 19 | 53% |
| INVITE | random | 9 / 18 | 50% |
| PERMISSION | random | 9 / 18 | 50% |
| STACK2 | random | 8 / 17 | 47% |
| ELEVATOR2 | random | 7 / 15 | 47% |
| PINCH2 | random | 8 / 18 | 44% |
| ISLAND | random | 8 / 18 | 44% |
| OPPORTUNITY | random | 8 / 19 | 42% |
| BOXING | random | 8 / 20 | 40% |
| BUTTER | random | 7 / 18 | 39% |
| TRIP2 | random | 6 / 17 | 35% |
| EVENT | random | 7 / 20 | 35% |
| RECORDING | random | 6 / 18 | 33% |
| TIMEPROGRESS | random | 3 / 18 | 17% |
| COINS | random | 2 / 17 | 12% |

Files (gitignored, under `data/e003/`): `per_sign_accuracy.csv`, `confusion_50.csv` (50 x 50), `per_clip_predictions.csv`,
`top10_confused_pairs.csv`, `part_b_summary.csv`, `dtw_distances.npy`, full printout `analysis_output.txt`.

### Limits

- ASL-LEX "similar" includes location, which this matcher cannot see (each clip is centred; no body landmarks), so
  ASL-LEX similarity is not the same as similarity to this matcher.
- 15 to 23 clips per sign and 35 signers: single-sign numbers move by 5 to 7 points per clip.
- Part B uses one global distance threshold; per-sign thresholds were not tried.
- The 36 random signs are one seeded draw (seed 2026).
- Reasons for the weak long clips are untested. The trim includes whatever the hand does between first and last detection.

## Developer's takeaway

(pending)
