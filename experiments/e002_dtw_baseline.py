"""Experiment 2: tell SHOULDER2, COLD, OLD, DOWN apart with no training (DTW nearest match).

Run from the project root (needs data/e001 from Experiment 1):
    .venv\\Scripts\\python.exe experiments\\e002_dtw_baseline.py

Design is fixed in experiments/002-dtw-no-training-baseline.md; nothing here is tuned on results.
Only train + val clips (listed in data/e001/clip_metrics.csv) are used. The test split is never read.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E1 = ROOT / "data" / "e001"
OUT = ROOT / "data" / "e002"
SIGNS = ["SHOULDER2", "COLD", "OLD", "DOWN"]
TARGET_FPS = 15.0  # lowest source frame rate in these clips


def primary_track(lm, w, h):
    """lm (T,2,21,3), NaN where no hand. Follow one hand frame to frame by nearest wrist.
    Returns primary (T,21,2) in pixel units (NaN where no hand) and second-hand flag (T,)."""
    T = len(lm)
    present = ~np.isnan(lm[:, :, 0, 0])
    scale = np.array([w, h], dtype=np.float64)
    prim = np.full((T, 21, 2), np.nan)
    prev = None
    for t in range(T):
        idx = np.flatnonzero(present[t])
        if len(idx) == 0:
            continue
        if len(idx) == 1 or prev is None:
            pick = idx[0]
        else:
            wrists = lm[t, idx, 0, :2] * scale
            pick = idx[np.argmin(np.linalg.norm(wrists - prev, axis=1))]
        prim[t] = lm[t, pick, :, :2] * scale
        prev = prim[t, 0]
    return prim, (present.sum(1) >= 2).astype(float)


def clip_features(lm, first, last, fps, w, h):
    """Trim to span, fill gaps, normalise ONCE per clip, resample to TARGET_FPS."""
    prim, flag = primary_track(lm, w, h)
    prim, flag = prim[first:last + 1], flag[first:last + 1]
    T = len(prim)
    ok = ~np.isnan(prim[:, 0, 0])
    t_idx = np.arange(T)
    flat = prim.reshape(T, 42)
    for c in range(42):  # linear interpolation over short gaps; span ends are always present
        flat[:, c] = np.interp(t_idx, t_idx[ok], flat[ok, c])
    prim = flat.reshape(T, 21, 2)
    wrist_mean = prim[:, 0, :].mean(0)                          # one translation per clip
    palm = np.median(np.linalg.norm(prim[:, 9] - prim[:, 0], axis=1))  # one scale per clip
    feats = np.concatenate([((prim - wrist_mean) / palm).reshape(T, 42), flag[:, None]], axis=1)
    dur = (T - 1) / fps
    n_new = max(2, int(round(dur * TARGET_FPS)) + 1)
    t_old, t_new = np.arange(T) / fps, np.linspace(0, dur, n_new)
    return np.stack([np.interp(t_new, t_old, feats[:, c]) for c in range(feats.shape[1])], axis=1)


def dtw(a, b):
    """Plain DTW, Euclidean frame distance, cost / (len a + len b)."""
    n, m = len(a), len(b)
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    c = np.full((n + 1, m + 1), np.inf)
    c[0, 0] = 0.0
    for i in range(1, n + 1):
        ci, cp, di = c[i], c[i - 1], d[i - 1]
        for j in range(1, m + 1):
            ci[j] = di[j - 1] + min(cp[j], ci[j - 1], cp[j - 1])
    return c[n, m] / (n + m)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def loso_predict(dist, labels, signers):
    """1-NN where references are clips from OTHER signers only."""
    n = len(labels)
    pred, nn = [], []
    for i in range(n):
        ref = np.flatnonzero(signers != signers[i])
        assert (signers[ref] != signers[i]).all() and len(ref) > 0
        j = ref[np.argmin(dist[i, ref])]
        pred.append(labels[j]); nn.append(j)
    return np.array(pred), np.array(nn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(E1 / "clip_metrics.csv")
    if not set(df.split) <= {"train", "val"}:
        sys.exit("test split present in clip list - refusing to continue")
    df = df[df.gloss.isin(SIGNS)].reset_index(drop=True)
    print(f"clips: {len(df)} (train+val)", df.groupby("gloss").size().loc[SIGNS].to_dict())

    feats = []
    for _, r in df.iterrows():
        lm = np.load(E1 / "landmarks" / f"{r.filename}.npy")
        feats.append(clip_features(lm, int(r["first"]), int(r["last"]), float(r.fps), int(r.width), int(r.height)))
    lengths = [len(f) for f in feats]
    print(f"features: {feats[0].shape[1]} numbers per frame; clip length after trim+resample (frames @ {TARGET_FPS:.0f} Hz): "
          f"min {min(lengths)}, median {int(np.median(lengths))}, max {max(lengths)}")

    n = len(df)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            dist[i, j] = dist[j, i] = dtw(feats[i], feats[j])
        if (i + 1) % 20 == 0:
            print(f"  DTW rows {i + 1}/{n}")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dist, index=df.filename, columns=df.filename).to_csv(OUT / "dtw_distances.csv")

    labels, signers = df.gloss.values, df.signer_id.values
    pred, nn = loso_predict(dist, labels, signers)
    df["pred"], df["correct"] = pred, pred == labels
    df["nn_filename"], df["nn_signer"], df["nn_distance"] = df.filename.values[nn], signers[nn], dist[np.arange(n), nn]
    df[["filename", "gloss", "signer_id", "split", "seed", "pred", "correct", "nn_filename", "nn_signer", "nn_distance"]].to_csv(
        OUT / "per_clip_predictions.csv", index=False)

    k = int(df.correct.sum())
    lo, hi = wilson(k, n)
    maj = df.gloss.value_counts().max() / n
    # how often would a random relabelling do this well? (same distances, same leave-one-signer-out rule)
    rng = np.random.default_rng(0)
    perm = np.array([(loso_predict(dist, rng.permutation(labels), signers)[0] == labels).mean() for _ in range(1000)])
    p_perm = (np.sum(perm >= k / n) + 1) / (len(perm) + 1)

    print("\n=== OVERALL ===")
    print(f"accuracy {k}/{n} = {100 * k / n:.1f}%  (95% interval {100 * lo:.1f}-{100 * hi:.1f}%)")
    print(f"chance 25.0% | always-guess-the-biggest-class {100 * maj:.1f}% | shuffled-label accuracy "
          f"mean {100 * perm.mean():.1f}%, 95th pct {100 * np.percentile(perm, 95):.1f}%, p = {p_perm:.3f}")

    print("\n=== PER SIGN (correct / clips) ===")
    per = df.groupby("gloss").agg(correct=("correct", "sum"), clips=("correct", "size")).loc[SIGNS]
    per["accuracy_pct"] = 100 * per.correct / per.clips
    print(per.round(1).to_string())

    cm = pd.crosstab(df.gloss, df.pred).reindex(index=SIGNS, columns=SIGNS, fill_value=0)
    print("\n=== CONFUSION MATRIX (rows = true sign, columns = predicted sign) ===")
    print(cm.to_string())

    print("\n=== AVERAGE DTW DISTANCE BETWEEN SIGNS (different signers only; smaller = more alike) ===")
    avg = pd.DataFrame(index=SIGNS, columns=SIGNS, dtype=float)
    for a in SIGNS:
        for b in SIGNS:
            ia, ib = np.flatnonzero(labels == a), np.flatnonzero(labels == b)
            vals = [dist[i, j] for i in ia for j in ib if i != j and signers[i] != signers[j]]
            avg.loc[a, b] = np.mean(vals)
    print(avg.round(2).to_string())

    print("\n=== SEED CLIPS (signer P52) ===")
    print(df[df.seed][["filename", "gloss", "pred", "correct"]].to_string(index=False))
    print("\n=== WRONG CLIPS ===")
    print(df[~df.correct][["filename", "gloss", "signer_id", "pred", "nn_signer"]].to_string(index=False))

    if not args.no_wandb:
        try:
            import wandb
            run = wandb.init(project="signbeat", name="e002-dtw-no-training", mode="offline",
                             config={"experiment": "002", "clips": n, "splits": ["train", "val"], "fps": TARGET_FPS,
                                     "features": "primary-hand x,y (21 landmarks) + second-hand flag",
                                     "normalisation": "once per clip: mean wrist, median palm size",
                                     "classifier": "1-NN DTW, other signers only"})
            run.summary.update({"accuracy": k / n, "chance": 0.25, "majority": maj, "perm_p": p_perm,
                                **{f"acc/{s}": float(per.loc[s, "correct"] / per.loc[s, "clips"]) for s in SIGNS}})
            run.log({"confusion": wandb.Table(dataframe=cm.reset_index())})
            run.finish()
            print("\nW&B logged OFFLINE (not logged in).")
        except Exception as e:
            print("W&B logging failed:", repr(e))


if __name__ == "__main__":
    main()
