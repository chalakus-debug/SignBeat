# Experiment 0: How does a model "see" a hand?

**Question:** What does MediaPipe actually output for a hand, and how do those numbers
change as the hand moves? (This decides what we feed the sign recognizer later.)

**Read first (20 min):** abstract + figures of
[MediaPipe Hands: On-device Real-time Hand Tracking (Zhang et al., 2020)](https://arxiv.org/abs/2006.10214).
Focus: why find the palm first, then the 21 points, instead of one step?

**Run:** `python experiments/e000_hand_viewer.py` (press `s` to save a labeled snapshot).

---

## Predictions (fill in BEFORE running)

| Test | What I predict the coordinates will do | What actually happened |
|---|---|---|
| Move hand closer to the camera | | |
| Move hand to the corner of the frame | | |
| Rotate wrist (palm → back of hand) | | |
| Partly hide fingers (fist, or behind an object) | | |
| Take one hand out of view | | |
| Show two hands, then cross them | | |

## Explanation (fill in AFTER running)

How MediaPipe represents a hand, in my own words:

Where my predictions were wrong, and why:

## Quiz (answer without help, then bring to the chat)

1. Why does MediaPipe use a separate palm detector before the landmark model?
2. What does the z coordinate actually mean, and why is it less reliable than x and y?
3. Why would raw x, y coordinates be a bad input for recognizing signs?
