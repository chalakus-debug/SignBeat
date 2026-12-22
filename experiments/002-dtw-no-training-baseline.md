# Experiment 2: Can we tell SHOULDER2, COLD, OLD and DOWN apart with no training?

**Date:** 2026-12-22

**Question:** With no learning at all (nearest match by Dynamic Time Warping, DTW), how well do MediaPipe hand
landmarks identify which of four signs a clip shows, when the match must come from a different signer?

**Change (one idea):** Classify each clip by its closest DTW match among clips from *other* signers.

## Prediction (recorded before running, word for word)

> "Old and down, since they have hands in similar placements for the gesture, and the C hand shape and pointing downward are more similar than cold with closed fists, and shoulder had an open palm on the shoulder so it's unique."

(Assistant's reading, not the developer's words: OLD and DOWN will be confused with each other; COLD and SHOULDER2 will be the most distinct.)

## Setup (fixed before running; nothing is tuned on the results)

- Data: saved landmarks from Experiment 1 (`data/e001/landmarks/`), **train + val only, 72 clips** (SHOULDER2 18, COLD 19, OLD 17, DOWN 18). Test split sealed and not read.
- Trim: keep frames from the first to the last frame with a detected hand (the Experiment 1 span).
- Gaps: frames inside the span with no hand get the primary hand linearly interpolated from its neighbours.
- Primary hand: the hand followed frame to frame by nearest wrist position; the second hand (if any) is only recorded as a present / absent flag per frame.
- Features per frame: x and y of the 21 primary-hand landmarks (z dropped: it was the least reliable axis in Experiment 0) + the second-hand flag = 43 numbers.
- Normalization, **once per clip, not per frame**: x and y converted to pixel units (clips differ in aspect ratio); subtract the clip's mean wrist position; divide by the clip's median palm size (wrist to middle-finger base). This keeps the movement path and the finger shape.
- Resample: linear interpolation in time to 15 frames per second (the lowest source rate), keeping the real duration.
- DTW: Euclidean distance between frames, standard steps, total cost divided by (length A + length B), no band.
- Classifier: 1-nearest-neighbour. Reference clips come only from **other signers** (leave-one-signer-out).
- Metrics: overall accuracy against 25% chance (majority class is 26.4%), per-sign accuracy with counts, confusion matrix, 95% interval on overall accuracy.

## Can the saved data show where the hand is relative to the body? (limitation)

No. The saved files hold only hand landmarks: x and y as positions in the image, and z as relative depth. There are no pose, face or shoulder landmarks, so "at the chin" or "on the shoulder" cannot be computed. Absolute image position is saved, but it depends on where each signer sat and how far from the camera, and this experiment removes it by centring each clip. So this baseline sees finger shape and movement path only, not body location, which ASL-LEX treats as a main property of these signs (SHOULDER2 at the shoulder, OLD at the chin, DOWN neutral space). Not added yet, as requested.

## Results

Run: `experiments/e002_dtw_baseline.py`, 2026-12-22. 72 clips, train + val only, test never read. Each clip was
matched only against clips from other signers. W&B run logged offline (not logged in).
Clip length after trim and resample: 6 to 70 frames at 15 Hz, median 17.

**Overall: 65 of 72 correct = 90.3% (95% interval 81.3 to 95.2%).**
Chance is 25%; always guessing the biggest class gives 26.4%. With labels shuffled (1,000 times, same distances,
same rule) accuracy averaged 25.2% and the 95th percentile was 37.5% (p = 0.001).
Sanity check, not part of the experiment: clip metadata alone (trimmed duration 26.4%, frame rate 26.4%,
resolution 25.0%; every clip here is 640x480) predicts the sign no better than chance.

| Sign | Correct / clips | Accuracy |
|---|---|---|
| SHOULDER2 | 18 / 18 | 100% |
| DOWN | 16 / 18 | 88.9% |
| OLD | 15 / 17 | 88.2% |
| COLD | 16 / 19 | 84.2% |

One clip is worth 5 to 6 points here, so the differences between signs are within noise.

Confusion matrix (rows = true sign, columns = predicted):

| true \ predicted | SHOULDER2 | COLD | OLD | DOWN |
|---|---|---|---|---|
| SHOULDER2 | 18 | 0 | 0 | 0 |
| COLD | 2 | 16 | 1 | 0 |
| OLD | 1 | 1 | 15 | 0 |
| DOWN | 0 | 1 | 1 | 16 |

The 7 errors are spread over 6 different cells (largest: COLD predicted as SHOULDER2, 2 clips). DOWN predicted as
OLD happened once; OLD predicted as DOWN never.

Average DTW distance between signs, different signers only (smaller = more alike):

| | SHOULDER2 | COLD | OLD | DOWN |
|---|---|---|---|---|
| SHOULDER2 | 3.67 | 4.17 | 3.78 | 5.67 |
| COLD | 4.17 | 3.75 | 3.90 | 5.64 |
| OLD | 3.78 | 3.90 | 2.78 | 4.44 |
| DOWN | 5.67 | 5.64 | 4.44 | 3.72 |

The four seed clips (signer P52) were all classified correctly. Files: `data/e002/per_clip_predictions.csv`,
`data/e002/dtw_distances.csv`.

**Against the prediction.** Predicted: OLD and DOWN most alike (confused), SHOULDER2 unique. SHOULDER2 was never
missed (18/18), which fits "unique". But OLD and DOWN were not the pair mixed up: one DOWN clip went to OLD and no OLD
clip went to DOWN, no more than other pairs. By average distance DOWN was the most distinct sign (5.6 from SHOULDER2
and COLD), and the closest pair was SHOULDER2 and OLD (3.78). Three of the 7 errors were predicted as SHOULDER2.

**Limits.** No body location (see above). The two-hand flag was added by the assistant and probably helps COLD; its
effect has not been separated. Left-handed signers would appear mirrored (handedness was not saved). 17 to 19 clips
per sign.

## Developer's takeaway (verbatim)

> "This gives me more confidence than before. But then I realized the scope of ASL signs, and even if these signs did not get mixed up and resulted in a high accuracy doesn't mean the rest will. I need to stress test this model before I begin training it."
