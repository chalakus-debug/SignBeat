# Experiment 0: How does a model "see" a hand?

**Question:** What does MediaPipe actually output for a hand, and how do those numbers
change as the hand moves? (This decides what we feed the sign recognizer later.)

**Read first (20 min):** abstract + figures of
[MediaPipe Hands: On-device Real-time Hand Tracking (Zhang et al., 2020)](https://arxiv.org/abs/2006.10214).
Focus: why find the palm first, then the 21 points, instead of one step?

**Run:** `python experiments/e000_hand_viewer.py` (press `s` to save a labeled snapshot).

**Date run:** 2026-12-20 (laptop webcam)

---

## Predictions and results

Predictions weren't written down before running this time; next experiment, write them first.

| Test | What I predicted | What actually happened |
|---|---|---|
| Slide hand left to right | (not recorded) | x changed. At first I read x as the vertical axis; corrected: **x is horizontal** (0 = left edge, 1 = right edge). |
| Move hand top to bottom | (not recorded) | y changed. **y is vertical** (0 = top, 1 = bottom). |
| Move hand closer to / farther from the camera | (not recorded) | z changed, but it felt less accurate than x and y. |
| Rotate wrist (palm → back of hand) | (not recorded) | When I faced my hand away from the camera, it still tracked it. |
| Make a fist (fingertips hidden) | (not recorded) | The model still tracks the fingers even in a fist. It's guessing finger positions based on what it learned in training. |
| Move fast | (not recorded) | Harder to break tracking with fast movement than I thought. Still a concern: users signing at song tempo inside a short time window. |
| Change lighting | (not recorded) | Tracking depends somewhat on lighting. |
| Take one hand out of view | (not tested yet) | |
| Show two hands, then cross them | (not tested yet) | |

## Explanation

How MediaPipe represents a hand, in my own words:

- Each hand is 21 points. Each point has an x (horizontal), y (vertical) and z (depth).
- The model isn't seeing hidden fingers; it's guessing their position from previously trained data.

Where my understanding changed:

- I had x and y swapped.
- z looked less accurate than x and y.
- Fast movement was less of a problem than I expected (tested on myself only).

## Ideas and open questions

- **Lighting:** add a warning in the website when a user's camera isn't clear enough.
  Possible trigger: the model's confidence score rather than image brightness.
- **Accuracy:** could a stronger multimodal model (e.g. GPT-6.3 Astra) improve accuracy?
  Trade-offs to test in week 3: latency, cost, privacy.
- **Speed (open, low priority):** check with playtesters in week 4, using real signs at song tempo.

## Quiz

1. Why does MediaPipe use a separate palm detector before the landmark model?
   *(answer in my own words)*

2. What does the z coordinate actually mean, and why is it less reliable than x and y?
   *(answer in my own words)*

3. Why would raw x, y coordinates be a bad input for recognizing signs?
   The x and y positions would not match for the same sign done in different places on the screen.
