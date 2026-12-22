"""Experiment 3: stress test the no-training DTW matcher on 50 signs.

Same processing as Experiment 2 (imports its functions unchanged); only the number of signs changes.
Subcommands, run from the project root with the project venv:
    e003_stress_test.py plan       choose the 50 signs, measure the download (stops if > 2 GB)
    e003_stress_test.py download   fetch train+val clips of the 46 new signs (range requests, no full zip)
    e003_stress_test.py track      MediaPipe landmarks for the new clips (same function as Experiment 1)
    e003_stress_test.py analyze    DTW distances, Part A (accuracy vs number of signs), Part B (accept/reject),
                                   and the "are mistakes between similar signs?" test

The test split is never opened: only train.csv and val.csv are read.
"""
import argparse
import re
import sys
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "scripts"))
import e001_track_four_signs as e1  # noqa: E402  (track_clip)
import e002_dtw_baseline as e2      # noqa: E402  (clip_features, dtw: unchanged from Experiment 2)
import extract_asl_citizen_clips as ex  # noqa: E402  (HttpRangeFile, URL)

RAW = ROOT / "data" / "raw" / "asl-citizen"
LEX = ROOT / "data" / "raw" / "asl-lex2" / "signdata.csv"
OUT = ROOT / "data" / "e003"
CLIPS_E1 = RAW / "clips"
CLIPS_E3 = RAW / "clips_e003"
LMS_E1 = ROOT / "data" / "e001" / "landmarks"
LMS_E3 = OUT / "landmarks"
SIGNS_CSV = ROOT / "experiments" / "003-signs.csv"  # committed: the 50 chosen signs
MANIFEST = OUT / "clips_manifest.csv"
TABLE = OUT / "clip_table.csv"

SEED = 2026
ANCHORS = {"SHOULDER2": 3, "COLD": 3, "OLD": 2, "DOWN": 2}  # sign -> how many lookalikes to add (10 total)
N_RANDOM = 36
FEATS = ["Handshape.2.0", "MinorLocation.2.0", "Movement.2.0"]
SIZE_LIMIT = 2 * 1024 ** 3
FAR_TARGET = 0.05
N_SUBSETS = 200


# ----------------------------------------------------------------------------- sign selection
def eq(a, b):
    return (not pd.isna(a)) and (not pd.isna(b)) and a == b


def stem(g):
    return re.sub(r"\d+$", "", g)


def load_join():
    lex = pd.read_csv(LEX, encoding="latin-1")
    tv = pd.concat([pd.read_csv(RAW / f"{s}.csv").assign(split=s) for s in ("train", "val")])  # test never read
    tv = tv.rename(columns={"Participant ID": "signer_id", "Video file": "filename", "Gloss": "gloss",
                            "ASL-LEX Code": "asl_lex_code"})
    g = tv.drop_duplicates("gloss")[["gloss", "asl_lex_code"]]
    keep = ["Code", "Handshape.2.0", "MajorLocation.2.0", "MinorLocation.2.0", "Movement.2.0", "NonDominantHandshape.2.0"]
    m = g.merge(lex[keep].drop_duplicates("Code"), left_on="asl_lex_code", right_on="Code", how="left")
    return tv, m


def select_signs(m):
    """4 anchors + 10 lookalikes (ASL-LEX handshape/location/movement) + 36 seeded-random signs."""
    rng = random.Random(SEED)
    idx = m.set_index("gloss")
    anchor_stems = {stem(a) for a in ANCHORS}
    pool = [g for g in m.gloss if g not in ANCHORS and stem(g) not in anchor_stems  # no other variants of an anchor word
            and not pd.isna(idx.loc[g, "Handshape.2.0"]) and not pd.isna(idx.loc[g, "MinorLocation.2.0"])]
    taken, rows = set(), []
    for a, quota in ANCHORS.items():
        ra, cands = idx.loc[a], []
        for g in sorted(pool):
            if g in taken:
                continue
            r = idx.loc[g]
            hs, lo, mv = (eq(r[f], ra[f]) for f in FEATS)
            n = int(hs) + int(lo) + int(mv)
            if n < 2:
                continue
            same_hands = pd.isna(r["NonDominantHandshape.2.0"]) == pd.isna(ra["NonDominantHandshape.2.0"])
            pair_priority = 2 if (hs and lo) else 1 if (hs and mv) else 0  # handshape+location outranks the rest
            cands.append((n, same_hands, pair_priority, rng.random(), g))
        cands.sort(reverse=True)
        for n, _, _, _, g in cands[:quota]:
            rows.append({"gloss": g, "role": "lookalike", "lookalike_of": a, "shared_with_anchor": n})
            taken.add(g)
    rest = sorted(g for g in pool if g not in taken)
    for g in np.random.default_rng(SEED).choice(rest, N_RANDOM, replace=False):
        rows.append({"gloss": str(g), "role": "random", "lookalike_of": "", "shared_with_anchor": ""})
    rows = [{"gloss": a, "role": "anchor", "lookalike_of": "", "shared_with_anchor": ""} for a in ANCHORS] + rows
    s = pd.DataFrame(rows)
    s = s.merge(m[["gloss", "asl_lex_code", "Handshape.2.0", "MajorLocation.2.0", "MinorLocation.2.0", "Movement.2.0",
                   "NonDominantHandshape.2.0"]], on="gloss", how="left")
    return s.rename(columns={"Handshape.2.0": "handshape", "MajorLocation.2.0": "major_location",
                             "MinorLocation.2.0": "location", "Movement.2.0": "movement",
                             "NonDominantHandshape.2.0": "nondominant_handshape"})


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    tv, m = load_join()
    signs = select_signs(m)
    clips = tv[tv.gloss.isin(signs.gloss)].merge(signs[["gloss", "role"]], on="gloss")
    signs["trainval_clips"] = signs.gloss.map(clips.groupby("gloss").size())
    signs.to_csv(SIGNS_CSV, index=False)
    clips[["filename", "gloss", "asl_lex_code", "signer_id", "split", "role"]].to_csv(MANIFEST, index=False)
    pd.set_option("display.width", 220, "display.max_columns", 20, "display.max_rows", 100)
    print(signs[["gloss", "role", "lookalike_of", "shared_with_anchor", "handshape", "location", "movement",
                 "trainval_clips"]].to_string(index=False))
    print(f"\n{len(signs)} signs, {len(clips)} train+val clips ({(clips.role == 'anchor').sum()} already downloaded)")

    new = clips[clips.role != "anchor"]
    z = ex.zipfile.ZipFile(ex.HttpRangeFile(ex.URL))
    info = {i.filename: i for i in z.infolist()}
    miss = [f for f in new.filename if "ASL_Citizen/videos/" + f not in info]
    if miss:
        sys.exit(f"{len(miss)} clips missing from the zip, e.g. {miss[:3]}")
    comp = sum(info["ASL_Citizen/videos/" + f].compress_size for f in new.filename)
    print(f"DOWNLOAD SIZE: {len(new)} clips, {comp / 1e6:.1f} MB ({comp / 1024 ** 3:.3f} GiB) of video "
          f"(limit {SIZE_LIMIT / 1024 ** 3:.0f} GiB; archive is 45.9 GB)")
    if comp > SIZE_LIMIT:
        sys.exit("OVER THE 2 GB LIMIT - stopping before any download")


# ----------------------------------------------------------------------------- download / track
def download():
    ex.HttpRangeFile.BLOCK = 256 * 1024
    man = pd.read_csv(MANIFEST)
    new = man[man.role != "anchor"]
    CLIPS_E3.mkdir(parents=True, exist_ok=True)
    fetched = requests = 0
    for attempt in range(1, 8):  # the server sometimes resets the connection; clips already on disk are skipped
        try:
            f = ex.HttpRangeFile(ex.URL)
            z = ex.zipfile.ZipFile(f)
            for k, r in enumerate(new.itertuples(), 1):
                dest = CLIPS_E3 / r.filename
                if not dest.exists():
                    dest.write_bytes(z.read("ASL_Citizen/videos/" + r.filename))  # CRC-32 checked by zipfile
                if k % 100 == 0:
                    print(f"  {k}/{len(new)}")
            fetched, requests = fetched + f.bytes_fetched, requests + f.requests
            break
        except OSError as e:  # URLError and connection resets are OSErrors
            fetched, requests = fetched + f.bytes_fetched, requests + f.requests
            print(f"  connection problem ({e!r}); retry {attempt}")
    on_disk = len(list(CLIPS_E3.glob("*.mp4")))
    print(f"on disk: {on_disk} | expected {len(new)} | network {fetched / 1e6:.1f} MB in {requests} requests")
    if on_disk != len(new):
        sys.exit("clip count mismatch")


def _track_one(args):
    path, out = args
    lm, fps = e1.track_clip(path)
    np.save(out, lm)
    cap = cv2.VideoCapture(str(path))
    w, h = int(cap.get(3)), int(cap.get(4))
    cap.release()
    seen = np.flatnonzero((~np.isnan(lm[:, :, 0, 0])).sum(1) >= 1)
    return {"filename": Path(path).name, "frames": len(lm), "fps": round(fps, 2), "width": w, "height": h,
            "first": int(seen[0]) if len(seen) else -1, "last": int(seen[-1]) if len(seen) else -1,
            "ever_detected": bool(len(seen))}


def track():
    LMS_E3.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(MANIFEST)
    old = pd.read_csv(ROOT / "data" / "e001" / "clip_metrics.csv")[
        ["filename", "frames", "fps", "width", "height", "first", "last", "ever_detected"]]
    jobs = [(CLIPS_E3 / f, LMS_E3 / (f + ".npy")) for f in man[man.role != "anchor"].filename]
    print(f"tracking {len(jobs)} new clips (the 72 anchor clips reuse Experiment 1's landmarks)")
    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex_:
        for k, r in enumerate(ex_.map(_track_one, jobs, chunksize=4), 1):
            rows.append(r)
            if k % 100 == 0:
                print(f"  {k}/{len(jobs)}")
    table = man.merge(pd.concat([old, pd.DataFrame(rows)]), on="filename", how="left")
    table["seed"] = table.filename.str.contains("seed", case=False)
    table.to_csv(TABLE, index=False)
    print(f"clip table: {len(table)} clips | no hand ever detected: {(~table.ever_detected).sum()}")


# ----------------------------------------------------------------------------- analysis helpers
def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def nn_predict(dist, sign, signer, members):
    """1-NN among `members` (index array); references = other members from OTHER signers. Returns pred index array."""
    sub = dist[np.ix_(members, members)].copy()
    sub[signer[members][:, None] == signer[members][None, :]] = np.inf
    return sign[members][np.argmin(sub, axis=1)]


def similar_matrix(signs):
    """shared[i, j] = how many of handshape / location / movement two signs share (ASL-LEX; NA never matches)."""
    A = signs[["handshape", "location", "movement"]].values
    K = len(signs)
    sh = np.zeros((K, K), dtype=int)
    for i in range(K):
        for j in range(K):
            sh[i, j] = sum(eq(A[i, f], A[j, f]) for f in range(3))
    return sh


def analyze(use_wandb):
    signs = pd.read_csv(SIGNS_CSV)
    names = signs.gloss.tolist()
    K = len(names)
    table = pd.read_csv(TABLE)
    bad = table[~table.ever_detected]
    print(f"clips: {len(table)} | never detected a hand: {len(bad)} {bad.filename.tolist()[:5]} (excluded from matching)")
    t = table[table.ever_detected].reset_index(drop=True)
    sign = t.gloss.map({g: i for i, g in enumerate(names)}).values
    signer = pd.factorize(t.signer_id)[0]
    n = len(t)
    print(f"matching on {n} clips, {len(set(sign))} signs, {len(set(signer))} signers; per sign min/median/max clips: "
          f"{np.bincount(sign).min()}/{int(np.median(np.bincount(sign)))}/{np.bincount(sign).max()}")

    feats = []
    for r in t.itertuples():
        p = (LMS_E3 / (r.filename + ".npy"))
        lm = np.load(p if p.exists() else LMS_E1 / (r.filename + ".npy"))
        feats.append(e2.clip_features(lm, int(r.first), int(r.last), float(r.fps), int(r.width), int(r.height)))
    dist_path = OUT / "dtw_distances.npy"
    if dist_path.exists() and np.load(dist_path).shape == (n, n):
        dist = np.load(dist_path)
        print("loaded cached DTW distances")
    else:
        dist = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                dist[i, j] = dist[j, i] = e2.dtw(feats[i], feats[j])
            if (i + 1) % 100 == 0:
                print(f"  DTW rows {i + 1}/{n}")
        np.save(dist_path, dist)
    t[["filename"]].to_csv(OUT / "dtw_index.csv", index=False)

    # ---- sanity: same processing as Experiment 2 -> the 4 original signs must reproduce 65/72 and the same predictions
    four = [names.index(a) for a in ANCHORS]
    mem4 = np.flatnonzero(np.isin(sign, four))
    pred4 = nn_predict(dist, sign, signer, mem4)
    e2p = pd.read_csv(ROOT / "data" / "e002" / "per_clip_predictions.csv").set_index("filename")
    ok4 = int((pred4 == sign[mem4]).sum())
    same = all(names[p] == e2p.loc[f, "pred"] for p, f in zip(pred4, t.filename.values[mem4]))
    print(f"\nSANITY (Experiment 2 reproduced inside this pipeline): {ok4}/{len(mem4)} correct; "
          f"predictions identical to Experiment 2: {same}")
    assert ok4 == 65 and same, "pipeline does not reproduce Experiment 2"

    # ---- Part A: accuracy vs number of signs
    rng = np.random.default_rng(SEED)
    print("\n=== PART A: accuracy vs number of signs (1-nearest-match, other signers only) ===")
    rowsA = []
    for k in (4, 10, 20):
        accs = []
        for _ in range(N_SUBSETS):
            sub = rng.choice(K, k, replace=False)
            mem = np.flatnonzero(np.isin(sign, sub))
            accs.append((nn_predict(dist, sign, signer, mem) == sign[mem]).mean())
        accs = np.array(accs)
        rowsA.append((k, N_SUBSETS, 100 * accs.mean(), 100 * accs.std(), 100 * np.percentile(accs, 5),
                      100 * np.percentile(accs, 95), 100 / k))
    allm = np.arange(n)
    pred = nn_predict(dist, sign, signer, allm)
    corr = pred == sign
    k_ok = int(corr.sum())
    lo, hi = wilson(k_ok, n)
    rowsA.append((50, 1, 100 * k_ok / n, np.nan, 100 * lo, 100 * hi, 100 / 50))
    A = pd.DataFrame(rowsA, columns=["signs", "subsets", "mean_acc_%", "std", "p5_or_CI_lo", "p95_or_CI_hi", "chance_%"])
    A["times_chance"] = A["mean_acc_%"] / A["chance_%"]
    print(A.round(1).to_string(index=False))
    print("(rows 4/10/20: mean over random subsets, p5/p95 = spread across subsets; row 50: all clips, 95% interval)")
    print(f"the 4 original signs on their own: 65/72 = 90.3%")

    # per-sign + groups at 50
    role = signs.role.values
    ps = pd.DataFrame({"gloss": names, "role": role,
                       "clips": np.bincount(sign, minlength=K),
                       "correct": np.bincount(sign[corr], minlength=K)})
    ps["accuracy_%"] = 100 * ps.correct / ps.clips
    ps.to_csv(OUT / "per_sign_accuracy.csv", index=False)
    print("\naccuracy at 50 signs by group (correct / clips):")
    for r_ in ("anchor", "lookalike", "random"):
        g = ps[ps.role == r_]
        print(f"  {r_:10} {int(g.correct.sum())}/{int(g.clips.sum())} = {100 * g.correct.sum() / g.clips.sum():.1f}%  ({len(g)} signs)")
    print("weakest 8 signs:", ps.sort_values("accuracy_%").head(8)[["gloss", "role", "correct", "clips"]].values.tolist())
    cm = np.zeros((K, K), dtype=int)
    np.add.at(cm, (sign, pred), 1)
    pd.DataFrame(cm, index=names, columns=names).to_csv(OUT / "confusion_50.csv")
    t.assign(pred=[names[p] for p in pred], correct=corr)[["filename", "gloss", "signer_id", "split", "seed", "pred", "correct"]] \
        .to_csv(OUT / "per_clip_predictions.csv", index=False)

    # ---- 10 most confused pairs
    sh = similar_matrix(signs)
    la_pairs = {frozenset((r.gloss, r.lookalike_of)) for r in signs.itertuples() if r.role == "lookalike"}
    pairs = []
    for i in range(K):
        for j in range(i + 1, K):
            c = cm[i, j] + cm[j, i]
            if c:
                pairs.append((names[i], names[j], int(cm[i, j]), int(cm[j, i]), int(c), int(sh[i, j]),
                              frozenset((names[i], names[j])) in la_pairs))
    P = pd.DataFrame(pairs, columns=["sign_A", "sign_B", "A_as_B", "B_as_A", "mistakes", "shared_of_3", "designed_lookalike_pair"])
    P = P.sort_values(["mistakes", "shared_of_3"], ascending=False).head(10)
    P.to_csv(OUT / "top10_confused_pairs.csv", index=False)
    print(f"\n=== 10 MOST CONFUSED PAIRS (of {int((~corr).sum())} mistakes at 50 signs) ===")
    print("A_as_B = clips of A matched to B. shared_of_3 = how many of handshape/location/movement ASL-LEX says they share")
    print(P.to_string(index=False))

    # ---- are mistakes between ASL-LEX-similar signs?
    wrong = np.flatnonzero(~corr)
    ta, pb = sign[wrong], pred[wrong]
    print("\n=== ARE MISTAKES BETWEEN ASL-LEX-SIMILAR SIGNS? ===")
    rngm = np.random.default_rng(SEED + 1)
    resB = {}
    for label, thr in (("share >= 2 of 3 (handshape, location, movement)", 2), ("share all 3", 3)):
        sim = (sh >= thr) & ~np.eye(K, dtype=bool)
        obs = sim[ta, pb].mean()
        exp = np.mean([sim[a].sum() / (K - 1) for a in ta])  # exact chance: each mistake lands on a random other sign
        draws = np.array([sim[ta, (ta + rngm.integers(1, K, len(ta))) % K].mean() for _ in range(20000)])
        pval = (np.sum(draws >= obs) + 1) / (len(draws) + 1)
        print(f"{label}: {100 * obs:.1f}% of mistakes ({int(sim[ta, pb].sum())}/{len(ta)}) vs {100 * exp:.1f}% expected "
              f"from random mistakes (p = {pval:.4f}); {100 * sim[np.triu_indices(K, 1)].mean():.1f}% of all sign pairs are like that")
        resB[thr] = (obs, exp, pval)
    off = ~np.eye(K, dtype=bool)
    print(f"average shared features (of 3): mistakes {sh[ta, pb].mean():.2f} vs random mistakes "
          f"{np.mean([sh[a][np.arange(K) != a].mean() for a in ta]):.2f}")

    # ---- EXTRA (post hoc, added after seeing Part A; not part of the plan)
    print("\n=== EXTRA, POST HOC (added after seeing Part A; not planned in advance) ===")
    idx_of = {g: i for i, g in enumerate(names)}
    anchors_i = [idx_of[a] for a in ANCHORS]
    look_of = {idx_of[r.gloss]: idx_of[r.lookalike_of] for r in signs.itertuples() if r.role == "lookalike"}
    am = [(a, p) for a, p in zip(ta, pb) if a in anchors_i]
    own = sum(1 for a, p in am if p in look_of and look_of[p] == a)
    oth = sum(1 for a, p in am if p in look_of and look_of[p] != a)
    toa = sum(1 for a, p in am if p in anchors_i)
    print(f"the 4 anchors made {len(am)} mistakes at 50 signs; matched to: own designed lookalike {own}, another anchor's "
          f"lookalike {oth}, another anchor {toa}, a random sign {len(am) - own - oth - toa}")
    hs = signs.handshape.values
    mv = signs.movement.values
    for label, same in (("same ASL-LEX handshape", lambda i, j: eq(hs[i], hs[j])),
                        ("same ASL-LEX movement", lambda i, j: eq(mv[i], mv[j])),
                        ("same handshape AND movement", lambda i, j: eq(hs[i], hs[j]) and eq(mv[i], mv[j]))):
        M = np.array([[same(i, j) and i != j for j in range(K)] for i in range(K)])
        obs = M[ta, pb].mean()
        exp = np.mean([M[a].sum() / (K - 1) for a in ta])
        print(f"  mistakes between signs with {label}: {100 * obs:.1f}% vs {100 * exp:.1f}% expected from random mistakes")
    lens = np.array([len(f) for f in feats])
    q1, q2 = np.quantile(lens, [1 / 3, 2 / 3])
    for lab, msk in (("shortest third", lens <= q1), ("middle third", (lens > q1) & (lens <= q2)), ("longest third", lens > q2)):
        print(f"  accuracy for the {lab} of clips ({int(msk.sum())} clips, {lens[msk].min()}-{lens[msk].max()} frames at 15 Hz): "
              f"{100 * corr[msk].mean():.1f}%")

    # ---- Part B: accept / reject given the expected sign
    print("\n=== PART B: expected sign given; accept if the clip is close enough to that sign (other signers only) ===")
    inf = np.inf
    signs_cols = [np.flatnonzero(sign == s) for s in range(K)]
    look_pair = np.zeros((K, K), dtype=bool)  # (expected, true) is a designed anchor-lookalike pair, either direction
    for r in signs.itertuples():
        if r.role == "lookalike":
            a, b = names.index(r.gloss), names.index(r.lookalike_of)
            look_pair[a, b] = look_pair[b, a] = True
    involved = np.zeros(K, dtype=bool)
    involved[look_pair.any(1)] = True
    involved[[names.index(a) for a in ANCHORS]] = True
    sim2 = (sh >= 2) & ~np.eye(K, dtype=bool)
    users = np.unique(signer)
    res = {k_: [] for k_ in ("pos_global", "pos_look", "neg_global", "neg_look", "neg_sim")}
    pos_rows, neg_rows = [], []
    for g in users:
        keep = (signer != g)
        S = np.full((n, K), inf)  # S[q, s] = distance from q to the nearest clip of sign s from a signer not in {g, signer(q)}
        D = dist.copy()
        D[:, ~keep] = inf                                   # signer g is never a reference
        D[signer[:, None] == signer[None, :]] = inf         # nor is the query's own signer
        for s in range(K):
            S[:, s] = D[:, signs_cols[s]].min(axis=1)
        qs_test, qs_cal = np.flatnonzero(signer == g), np.flatnonzero(signer != g)
        cal = S[qs_cal].copy()
        cal[np.arange(len(qs_cal)), sign[qs_cal]] = np.nan
        negmask = np.ones_like(cal, dtype=bool); negmask[np.arange(len(qs_cal)), sign[qs_cal]] = False
        cal_neg = cal[negmask]; cal_neg = cal_neg[np.isfinite(cal_neg)]
        thr = np.quantile(cal_neg, FAR_TARGET)              # threshold from OTHER signers only
        # threshold tuned on lookalike negatives only (also never using signer g)
        lk = look_pair[:, :][np.arange(K)[None, :], sign[qs_cal][:, None]]  # (expected s, true sign) pair flag
        lk_scores = S[qs_cal][lk]
        thr_lk = np.quantile(lk_scores[np.isfinite(lk_scores)], FAR_TARGET)
        for q in qs_test:
            for s in range(K):
                v = S[q, s]
                if s == sign[q]:
                    pos_rows.append((q, thr, thr_lk, v, involved[s]))
                else:
                    neg_rows.append((q, s, thr, thr_lk, v, look_pair[s, sign[q]], sim2[s, sign[q]]))
    pos = pd.DataFrame(pos_rows, columns=["q", "thr", "thr_lk", "score", "involved"])
    neg = pd.DataFrame(neg_rows, columns=["q", "s", "thr", "thr_lk", "score", "lookalike", "similar2"])
    rej = (pos.score > pos.thr)
    acc_neg = (neg.score <= neg.thr)
    print(f"all {len(pos)} correct-sign trials and {len(neg)} wrong-sign trials; threshold set per tested signer from the "
          f"other {len(users) - 1} signers so that 5% of their wrong-sign trials pass")
    print(f"  wrong signs accepted (target 5%): {100 * acc_neg.mean():.1f}%   ->   correct signs rejected: {100 * rej.mean():.1f}%  "
          f"({int(rej.sum())}/{len(pos)}; 95% interval {100 * wilson(int(rej.sum()), len(pos))[0]:.1f}-{100 * wilson(int(rej.sum()), len(pos))[1]:.1f}%)")
    pi = pos[pos.involved]
    print(f"\nLOOKALIKES SEPARATELY (the 4 anchors + their 10 lookalikes; {int(neg.lookalike.sum())} wrong-sign trials are anchor<->lookalike):")
    nl = neg[neg.lookalike]
    print(f"  at the same threshold as above: lookalike wrong signs accepted {100 * (nl.score <= nl.thr).mean():.1f}% "
          f"({int((nl.score <= nl.thr).sum())}/{len(nl)}); correct signs of these 14 signs rejected {100 * (pi.score > pi.thr).mean():.1f}% "
          f"({int((pi.score > pi.thr).sum())}/{len(pi)})")
    print(f"  threshold set so only 5% of LOOKALIKE wrong signs pass: accepted {100 * (nl.score <= nl.thr_lk).mean():.1f}%; "
          f"correct signs of these 14 signs rejected {100 * (pi.score > pi.thr_lk).mean():.1f}% "
          f"({int((pi.score > pi.thr_lk).sum())}/{len(pi)})")
    po = pos[~pos.involved]
    print(f"  all other signs, same threshold as the first line: correct signs rejected {100 * (po.score > po.thr).mean():.1f}% "
          f"({int((po.score > po.thr).sum())}/{len(po)})")
    ns = neg[neg.similar2]
    print(f"  any ASL-LEX-similar pair (share >= 2 of 3; {len(ns)} trials): wrong signs accepted {100 * (ns.score <= ns.thr).mean():.1f}%")
    ro = neg[~neg.similar2]
    print(f"  wrong signs that are NOT similar ({len(ro)} trials): accepted {100 * (ro.score <= ro.thr).mean():.1f}%")
    pd.DataFrame({"metric": ["wrong_accepted_pct", "correct_rejected_pct", "lookalike_wrong_accepted_pct_same_thr",
                             "lookalike_group_correct_rejected_pct_same_thr", "lookalike_group_correct_rejected_pct_lookalike_thr"],
                  "value": [100 * acc_neg.mean(), 100 * rej.mean(), 100 * (nl.score <= nl.thr).mean(),
                            100 * (pi.score > pi.thr).mean(), 100 * (pi.score > pi.thr_lk).mean()]}).to_csv(OUT / "part_b_summary.csv", index=False)

    if use_wandb:
        try:
            import wandb
            run = wandb.init(project="signbeat", name="e003-stress-test-50-signs", mode="offline",
                             config={"experiment": "003", "signs": K, "clips": n, "seed": SEED, "processing": "identical to e002"})
            run.summary.update({"acc_50": k_ok / n, **{f"acc_{int(r['signs'])}": r["mean_acc_%"] / 100 for _, r in A.iterrows()},
                                "far_actual": float(acc_neg.mean()), "frr_at_far5": float(rej.mean())})
            run.finish()
            print("\nW&B logged OFFLINE (not logged in).")
        except Exception as e:
            print("W&B logging failed:", repr(e))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "download", "track", "analyze"])
    ap.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args()
    {"plan": plan, "download": download, "track": track}.get(a.cmd, lambda: analyze(not a.no_wandb))()
