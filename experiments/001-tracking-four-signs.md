# Experiment 1: How well does MediaPipe track the hands in four signs?

**Date:** 2026-12-21

**Question:** On ASL Citizen clips of SHOULDER2, COLD, OLD and DOWN, how often does MediaPipe's
hand landmarker lose a hand, and which sign loses it most? (Tracking quality is the ceiling for
any sign recognizer built on landmarks.)

**Change (one idea):** Run the hand landmarker on the clips. Nothing else is varied.

## Setup

- Clips: `data/raw/asl-citizen/clips/` via `clips_manifest.csv`. **Train and val splits only. The test split is not touched.**
- Signs and ASL-LEX codes: SHOULDER2 (K_01_078, open-hand variant), COLD (C_02_068), OLD (D_01_007), DOWN (G_03_055).
- Model: MediaPipe hand landmarker (`models/hand_landmarker.task`).
- COLD is a two-handed sign (both hands are expected).

## Metrics (planned, per clip, then summarized by sign and by signer with clip counts)

1. % of frames with a missing hand **between the first and last detected hand**.
2. The same % over **the whole clip**, reported separately.
3. Clips where no hand was ever detected (listed by name). "seed" clips are flagged.

## Prediction (recorded before running)

> "Whenever the model is forced to guess the most, or any gesture that deviates the most from a general gesture in front of the screen, will perform the worst."

## Developer's answer (verbatim, recorded before running)

> the shoulder clips always have their fingers touching one another, their hand is closed when they touch thier shouldder. the easiest to track in my opinion would be the shoulder gesture, their hands face the camera and every finger is capable of being tracked, plus its not a fast movement. Then I would put cold, although a fist brings uncertainty for fingers to be tracked, this gesture is easily recognizable and incorporating two hands might reduce inaccuracy. Then I have down, the pointer fingure will be the identifier for the motion, and since its distanced from the other fingers it might not be too hard to capture, again  a fist though. Last is old, there seems to be some ambiguity to the motions from the different clips ive seens, the motion of the hand seems to be the same overall however the way the fingers are positioned seem to be slightly different in every video.

**Reading of the above (assistant's parsing, not the developer's words):**

- Predicted ranking, worst-tracked to best: OLD, DOWN, COLD, SHOULDER2.
- Reasons given: OLD varies in finger positions between signers; DOWN is partly a fist; COLD is a fist but two hands may help; SHOULDER2 faces the camera, all fingers visible, slow.
- The developer did **not** confirm an open, spread hand for SHOULDER2: they saw fingers touching and a closed hand at the shoulder. ASL-LEX codes the handshape of K_01_078 as `5` (open, spread). This mismatch is noted, not resolved; the Step 5 frames will show what the hand looks like.

## Results

Run: `experiments/e001_track_four_signs.py`, 2026-12-21. MediaPipe hand landmarker, VIDEO mode, `num_hands=2`,
default confidences. **72 clips, train + val only (test never opened).** W&B run logged **offline** (not logged in).

Definitions: a frame is "missing" if it detects fewer hands than the sign needs (1 for SHOULDER2/OLD/DOWN, 2 for COLD).
"In span" = between the first and last frame with at least one hand. "Whole clip" = all frames.
Numbers are means over clips (medians in the CSV); `nohand` = frames with zero hands.

| Sign | Clips | Never detected | Missing % in span (mean / median) | Missing % whole clip (mean / median) | Zero-hand % in span | Zero-hand % whole clip |
|---|---|---|---|---|---|---|
| SHOULDER2 | 18 | 0 | 4.3 / 0.0 | 53.9 / 56.4 | 4.3 | 53.9 |
| COLD | 19 | 0 | 26.4 / 22.7 | 66.4 / 65.5 | 7.4 | 55.5 |
| OLD | 17 | 0 | 6.9 / 2.3 | 60.2 / 62.8 | 6.9 | 60.2 |
| DOWN | 18 | 0 | 4.3 / 2.7 | 60.1 / 59.5 | 4.3 | 60.1 |

- Clips with no hand ever detected: none.
- Seed clips (one per sign, all from signer P52, all in train): OLD, COLD, DOWN, SHOULDER2 (file `seedSHOULDER 3.mp4`), flagged in `data/e001/clip_metrics.csv`.
- By signer: 20 signers appear in train + val (1-7 clips each); table in `data/e001/by_signer.csv`; per sign and signer in `data/e001/by_sign_and_signer.csv`.
- Raw per-clip numbers: `data/e001/clip_metrics.csv`. Per-frame landmarks: `data/e001/landmarks/`.
- Eyeball check: 10 frames per sign with dots drawn in `data/check/`; key in `data/e001/check_frames_key.csv`. Developer's marks: see next section.

## Developer's marks on the 40 frames (verbatim)

> for shoulder - 01 is perfect, 02 is off, hand is not on the shoulder and there is not detection at all, 03 almost perfect, prefer if the hand was on the shoulder but good, 04 perfect same as 01, 05 same as 03, 06 worst yet there is no hand in the frame, 07 perfect, 08 same as 02, 09 hand is detected but not close to shoulder, worse slightly worse then 03 and 05, 10 is perfect. For old - im assuming the perfect capture means getting a sign on fist below the chin, in which case - nvm this gesture likely needs multiple captures to understand the motion from chin the upper chest. but in any case 01 and 02 capture near the best, they work. 03 is below the chin so still not bas, 04 is lower chest so not ideal, 05 is awful no hand captured or in frame, 06 and 07 small blurry hand in bottom of frame but not detected at all so very poor, 08 09 below chin so fine, 09 has different gesture thats the ambiguity i was talking about its not a closed fist but its detected below chin nonetheless. 10 is awful no hand in frame. For down - 01 hand not in frame awful, 02 small blur of a hand nothing detected awful, 03 perfect, 04 green and yellow xray (detected two hand yet there is one?) but hand is captured in right motion, the skeleton does not clearly show pointer away from other fingers. 05 awful hand not in frame. 06 hand detected but pointer is not in right position, should be pointed downward not towards/ at camera. 07 perfect, 08 passable xray does not clearly show pointer away from other fingers though, 09 awful no hand in frame, 10 blurry hand in bottom no detection very poor. For cold - 01 awful no hand in frame, 02 perfect hand in right position, 03 04 perfect the same. 05 very poor hand in bottom of frame no detection, 06 awful no hand in frame, 07 very good (maybe not perfect because the pinical of the motion is when hand stop moving in x y plane for split second to demonstrate gesture, maybe it did not capture at pinical). 08 bad only one hand in frame and detected not in right position, 09 both detected but one hand not fully in frame, 10 only one hand in right position other not in frame.

## Explanation (developer's own words, written before the assistant's)

> the person typically wasn't making any gesture or motion at all, or was at the very beginning. The goal is to capture/detect when they perform the gesture at its peak, not before or after. I guess since the main issue is not capturing the frame where they perform the gesture at its peak, and instead maybe capturing before or after then the nature of the gesture is irrelevant. 2. Cold is being graded harshly because it had as many perfect frames as the other gestures but gets marked off simply because having two hands in the right position is needed, however this comes down to a matter of timing as well, both hands are in the right position at the right time, when you capture before or after thats when a hand can be missing. cold was the best i thought, its sign is easily recognizable and they pause for a split second when they are in the right motion as the nature of the gesture provides. I was surprised by Old, despite the ambiguity in their hand shape it captured better them shoulder, but that whole idea of how well one did vs another is up to interpretation.  4. If a hand was there and a model missed it, then its the models fault. otherwise its up to when the frame was captured.

## Assistant's explanation (written after the developer's; numbers from `data/e001/`)

1. **Why whole-clip is 54-66% for every sign.** The span from first to last detected hand covers only about half of each clip: 51-58% of frames lie outside it (SHOULDER2 51.3, COLD 50.5, OLD 57.2, DOWN 58.3). That is the lead-in and trail-out, so whole-clip missing is roughly "outside the span" plus a small in-span term (SHOULDER2: 51.3 + 0.487 x 4.3 = 53.4 vs 53.9 measured). This is a property of the clips, shared by all four signs, and it is the developer's timing point.
2. **Not all no-detection frames are the same.** Of the 40 eyeball frames, 15 had zero detections. Using the developer's marks, 8 had no hand in frame (timing) and 7 had a visible but undetected hand (a model miss by the developer's own rule; the developer described them as small, blurry hands low in the frame: OLD_06/07, DOWN_02/10, COLD_05, plus SHOULDER2_02/08). The two groups match the detector key exactly (15 of 15). 7/40 = 17.5% (n is small).
3. **The in-span metric cannot see model misses at the start or end.** Span edges are defined by the detector, so a visible hand missed before the first detection or after the last is outside the span by construction. In-span % therefore measures dropouts after the hand is acquired; whole-clip % mixes absent hands and missed hands.
4. **COLD.** In span COLD misses 26.4% but has zero hands only 7.4% of the time: about 19 points are frames with exactly one hand (one hand 18.9%, two hands 73.6%). The misses sit at the edges of the span (first third 34.9%, last third 35.1%) and much less in the middle (9.0%), which fits hands arriving and leaving one at a time. In the middle third the other signs miss 2.3% (SHOULDER2), 7.2% (OLD), 6.2% (DOWN), so COLD is still highest but the gap is small. COLD's higher number is mostly the "two hands required" definition plus timing at the edges, not worse tracking at the peak. Zero-hand view: COLD 7.4% vs 4.3-6.9% for the rest.
5. **Ranking.** Predicted worst to best: OLD, DOWN, COLD, SHOULDER2. Measured worst to best (in span): COLD, OLD, DOWN = SHOULDER2. Whole clip: COLD, OLD = DOWN, SHOULDER2. Bootstrap 95% CIs on the in-span mean: SHOULDER2 [0.9, 9.1], DOWN [2.1, 7.3], OLD [2.5, 12.1], COLD [18.3, 34.8]. Only COLD is clearly separated; the other three cannot be ranked from 17-18 clips each. SHOULDER2 best matches the prediction; COLD last does not.
6. **What the metric did not test.** The prediction was about the model being "forced to guess" (hidden or unusual finger positions). This experiment measured whether a hand was detected, not how good the 21 points were. Landmark-quality problems the developer found (DOWN_04 two hands drawn on one, DOWN_06 pointer toward camera, DOWN_08 pointer not separated, SHOULDER2_09 hand off the shoulder) are invisible to a presence metric. In span, one-handed signs show two hands in 1.5% (SHOULDER2), 0.6% (OLD), 3.1% (DOWN) of frames (real second hand or duplicate not checked).
7. **Design flaw owned by the assistant.** The eyeball frames were sampled from the middle 50% of the clip by position, not from the middle of the sign. The clips are not centred on the sign, so 8 of 40 frames show no hand at all and the sample under-represents the peak the developer cares about.

## Comparison with the assistant's explanation

**Agree.** Most no-detection is timing, not gesture: the clips spend about half their frames before or after the sign, and 8 of the 15 zero-detection eyeball frames had no hand in frame. COLD's penalty is largely about requiring two hands at the right moment, as the developer said.

**Developer's point refined.**
- "The nature of the gesture is irrelevant": true for the whole-clip level (shared by all signs, about 50 points). Not fully true in span, where COLD differs from the rest because it needs two hands. That is a sign-specific effect.
- "If a hand was there and the model missed it, it's the model's fault": the data shows both kinds in the same pile. 7 of 40 frames were model misses, 8 of 40 were absent hands. The metrics as defined cannot separate them; the developer's marks did.
- "COLD was the best" and "OLD captured better than SHOULDER2": by frame impression this is plausible, but at 10 frames per sign one frame is 10 points. The metrics do not support a ranking among SHOULDER2, OLD and DOWN, and rank COLD last mainly because of the two-hand rule.
- The prediction ("forced to guess the most" / "deviates most from a general gesture") is about landmark quality. This run measured presence. It neither supports nor refutes the prediction; it shows timing and the two-hand requirement dominate presence.

**Open items.**
- Add a metric restricted to the peak of the sign, and a landmark-quality metric (e.g. frame-to-frame jitter, finger agreement), as separate experiments.
- Sample check frames from inside the sign, not from the middle of the clip.
- The developer saw fingers touching and a closed hand in SHOULDER2 clips, while ASL-LEX codes K_01_078 as handshape `5` (open, spread). Which clips match the variant the developer wants is still unresolved.
