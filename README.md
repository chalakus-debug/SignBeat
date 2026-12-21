# SignBeat

A browser rhythm game that teaches ASL vocabulary: signs fall on the beat of a song, and the
webcam verifies each expected sign inside a timing window. Reference signs come from Deaf and
fluent signers in the PopSign and ASL Citizen datasets.

> Status: Experiment 0 (understanding hand landmarks).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python experiments/e000_hand_viewer.py
```

The first run downloads MediaPipe's hand landmarker model into `models/`.

## Layout

| Folder | What's in it |
|---|---|
| `ml/` | Landmark processing, features, models, training |
| `eval/` | Evaluation sets and metrics (`eval/frozen/` is never trained or tuned on) |
| `app/` | The browser game |
| `experiments/` | One question per experiment: prediction sheet + code |
| `docs/decisions/` | Decision records: what we chose, why, and what would change it |
| `data/`, `models/` | Local only, not committed |

Every experiment gets a row in `results.csv`.
