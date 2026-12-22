"""Experiment 1: how often does MediaPipe lose the hand(s) in SHOULDER2, COLD, OLD, DOWN?

Run from the project root:
    .venv\\Scripts\\python.exe experiments\\e001_track_four_signs.py                 # track + metrics
    .venv\\Scripts\\python.exe experiments\\e001_track_four_signs.py --check-frames  # draw dots for eyeballing

Rules (see experiments/001-tracking-four-signs.md):
  * ONLY train and val clips are read. The test split is never opened.
  * Detector settings are MediaPipe defaults (num_hands=2, VIDEO mode, confidence 0.5),
    the same model file as Experiment 0. One new landmarker per clip so tracking state
    never leaks between clips.

Definitions
  required hands : 1 for SHOULDER2/OLD/DOWN, 2 for COLD (ASL-LEX codes a nondominant
                   handshape only for COLD).
  missing frame  : a frame where fewer hands were detected than the sign requires.
  span           : first frame with >=1 detected hand .. last frame with >=1 detected hand.
  miss_span_pct  : % of frames INSIDE the span that are missing.
  miss_whole_pct : % of ALL frames in the clip that are missing.
  nohand_*       : same two numbers but a frame only counts when zero hands were detected
                   (identical to miss_* for one-handed signs; shows COLD's one-hand frames).
"""
import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
MANIFEST = ROOT / "data" / "raw" / "asl-citizen" / "clips_manifest.csv"
CLIPS = ROOT / "data" / "raw" / "asl-citizen" / "clips"
OUT = ROOT / "data" / "e001"
LMS = OUT / "landmarks"
CHECK = ROOT / "data" / "check"

REQUIRED = {"SHOULDER2": 1, "COLD": 2, "OLD": 1, "DOWN": 1}
SPLITS_USED = {"train", "val"}  # never "test"
CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]
COLORS = [(80, 200, 255), (120, 255, 120)]  # BGR


def load_clips():
    df = pd.read_csv(MANIFEST, dtype=str)
    df = df[df.split.isin(SPLITS_USED) & df.gloss.isin(REQUIRED)].reset_index(drop=True)
    assert not (df.split == "test").any(), "test split must never be loaded"
    df["seed"] = df.filename.str.contains("seed", case=False)
    return df


def track_clip(path):
    """Return landmarks (T,2,21,3) with NaN where no hand, plus fps."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO, num_hands=2)
    frames = []
    with vision.HandLandmarker.create_from_options(options) as lm:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                      int(i * 1000 / fps))
            arr = np.full((2, 21, 3), np.nan, dtype=np.float32)
            for h, hand in enumerate(res.hand_landmarks[:2]):
                arr[h] = [[p.x, p.y, p.z] for p in hand]
            frames.append(arr)
            i += 1
    cap.release()
    return np.stack(frames), fps


def clip_metrics(n_hands, required):
    T = len(n_hands)
    seen = np.flatnonzero(n_hands >= 1)
    m = {"frames": T, "ever_detected": len(seen) > 0}
    miss, zero = n_hands < required, n_hands == 0
    m["miss_whole_pct"] = 100 * miss.mean()
    m["nohand_whole_pct"] = 100 * zero.mean()
    if len(seen):
        a, b = seen[0], seen[-1]
        m.update(first=int(a), last=int(b), span_frames=int(b - a + 1),
                 miss_span_pct=100 * miss[a:b + 1].mean(),
                 nohand_span_pct=100 * zero[a:b + 1].mean())
    else:
        m.update(first=-1, last=-1, span_frames=0, miss_span_pct=np.nan, nohand_span_pct=np.nan)
    return m


def run_tracking(use_wandb):
    OUT.mkdir(parents=True, exist_ok=True)
    LMS.mkdir(exist_ok=True)
    clips = load_clips()
    print(f"clips: {len(clips)} (train+val only) ->", clips.groupby('gloss').size().to_dict())
    recs = []
    for k, r in clips.iterrows():
        lm, fps = track_clip(CLIPS / r.filename)
        np.save(LMS / (r.filename + ".npy"), lm)
        n_hands = (~np.isnan(lm[:, :, 0, 0])).sum(1)
        recs.append({**r.to_dict(), "fps": round(fps, 2), **clip_metrics(n_hands, REQUIRED[r.gloss])})
        if (k + 1) % 20 == 0:
            print(f"  tracked {k + 1}/{len(clips)}")
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "clip_metrics.csv", index=False)

    def summarize(g):
        det = g[g.ever_detected]
        return pd.Series({
            "clips": len(g), "never_detected": int((~g.ever_detected).sum()), "seed_clips": int(g.seed.sum()),
            "miss_span_mean": det.miss_span_pct.mean(), "miss_span_median": det.miss_span_pct.median(),
            "miss_whole_mean": g.miss_whole_pct.mean(), "miss_whole_median": g.miss_whole_pct.median(),
            "nohand_span_mean": det.nohand_span_pct.mean(), "nohand_whole_mean": g.nohand_whole_pct.mean(),
            "span_frames_mean": det.span_frames.mean(), "frames_mean": g.frames.mean()})

    by_sign = df.groupby("gloss").apply(summarize, include_groups=False).loc[list(REQUIRED)]
    by_signer = (df.groupby("signer_id").apply(summarize, include_groups=False)
                 .loc[:, ["clips", "never_detected", "miss_span_mean", "miss_whole_mean"]])
    by_signer = by_signer.loc[sorted(by_signer.index, key=lambda s: int(s[1:]))]
    by_sign_signer = df.groupby(["gloss", "signer_id"]).apply(summarize, include_groups=False)
    by_sign.to_csv(OUT / "by_sign.csv"); by_signer.to_csv(OUT / "by_signer.csv")
    by_sign_signer.to_csv(OUT / "by_sign_and_signer.csv")

    pd.set_option("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.1f}".format)
    print("\n=== BY SIGN (percent of frames; mean/median over clips) ===")
    print("miss_span_* use only clips where a hand was ever detected; miss_whole_* use all clips")
    print(by_sign.to_string())
    print("\n=== BY SIGNER (all four signs pooled; clips = number of clips from that signer) ===")
    print(by_signer.to_string())
    print("\n=== CLIPS WHERE NO HAND WAS EVER DETECTED ===")
    nd = df[~df.ever_detected]
    print(nd[["filename", "gloss", "signer_id", "split", "seed", "frames"]].to_string(index=False) if len(nd) else "none")
    print("\n=== SEED CLIPS ===")
    print(df[df.seed][["filename", "gloss", "signer_id", "split", "frames", "ever_detected",
                       "miss_span_pct", "miss_whole_pct"]].to_string(index=False))
    print("\n=== WORST 8 CLIPS BY miss_whole_pct ===")
    print(df.sort_values("miss_whole_pct", ascending=False).head(8)[
        ["filename", "gloss", "signer_id", "split", "seed", "frames", "miss_span_pct", "miss_whole_pct"]].to_string(index=False))

    if use_wandb:
        try:
            import wandb
            run = wandb.init(project="signbeat", name="e001-tracking-four-signs", mode="offline",
                             config={"experiment": "001", "splits": sorted(SPLITS_USED), "model": MODEL_PATH.name,
                                     "running_mode": "VIDEO", "num_hands": 2, "mediapipe": mp.__version__,
                                     "required_hands": REQUIRED, "clips": len(df)})
            for g, row in by_sign.iterrows():
                run.summary.update({f"{g}/{c}": float(v) for c, v in row.items()})
            run.log({"by_sign": wandb.Table(dataframe=by_sign.reset_index()),
                     "clip_metrics": wandb.Table(dataframe=df.drop(columns=["seed"]).assign(seed=df.seed.astype(int)))})
            run.finish()
            print("\nW&B: logged OFFLINE (not logged in); run `wandb login` then `wandb sync wandb/offline-run-*` to upload.")
        except Exception as e:  # logging must never lose the results
            print("W&B logging failed:", repr(e))


def draw_hands(img, arr):
    h, w = img.shape[:2]
    for k in range(2):
        if np.isnan(arr[k, 0, 0]):
            continue
        pts = [(int(x * w), int(y * h)) for x, y, _ in arr[k]]
        for a, b in CONNECTIONS:
            cv2.line(img, pts[a], pts[b], COLORS[k], 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, p, 4, COLORS[k], -1, cv2.LINE_AA)


def save_check_frames(per_sign=10, seed=1):
    """10 random frames per sign from the MIDDLE 50% of random clips (train/val only).
    Picked by position in the clip, not by detector output, so failures show up as bare frames."""
    rng = random.Random(seed)
    clips = load_clips()
    key = []
    for g in REQUIRED:
        sub = clips[clips.gloss == g]
        picks = sub.sample(n=per_sign, random_state=seed)
        (CHECK / g).mkdir(parents=True, exist_ok=True)
        for old in (CHECK / g).glob("*.png"):
            old.unlink()
        for i, (_, r) in enumerate(picks.iterrows(), 1):
            lm = np.load(LMS / (r.filename + ".npy"))
            T = len(lm)
            f = rng.randrange(int(T * 0.25), max(int(T * 0.75), int(T * 0.25) + 1))
            cap = cv2.VideoCapture(str(CLIPS / r.filename))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            cap.release()
            if not ok:
                sys.exit(f"could not read frame {f} of {r.filename}")
            draw_hands(img, lm[f])
            fid = f"{g}_{i:02d}"
            cv2.imwrite(str(CHECK / g / f"{fid}.png"), img)
            key.append({"frame_id": fid, "filename": r.filename, "signer_id": r.signer_id, "split": r.split,
                        "seed": r.seed, "frame_index": f, "clip_frames": T,
                        "hands_detected_in_this_frame": int((~np.isnan(lm[f, :, 0, 0])).sum())})
    with open(OUT / "check_frames_key.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key[0])); w.writeheader(); w.writerows(key)
    print(f"saved {len(key)} frames under {CHECK}; key (spoilers: detections) at {OUT / 'check_frames_key.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-frames", action="store_true")
    ap.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args()
    save_check_frames() if a.check_frames else run_tracking(not a.no_wandb)
