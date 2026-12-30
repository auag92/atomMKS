# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.5.5",
#     "scipy==1.18.1",
#     "scikit-learn==1.9.1",
#     "dtaidistance==2.5.1",
#     "threadpoolctl==3.6.0",
# ]
# ///
"""Queue A5, Ch4 spec §6.7 (experiment E-transport): does the kept channel profile predict methane
self-diffusion in the 4,194 Wang et al. 2026 zeolites better than summary statistics?

Pre-registration: logbook/2026-11-29_A5-e-transport.md, root commit a859cf8 (choices 1-14 there are
implemented here and referred to as "choice N").

Run from code/atomMKS (one step at a time, or `all`):
    uv run scripts/ch4/a5_linkage.py all [--out=DIR] [--procs=3]
    uv run scripts/ch4/a5_linkage.py {build,regress,knn,sensitivity,perm,summarise} [--out=DIR]
Debugging only (output must be outside data/derived/):
    --shuffle-label=SEED   permute the label before anything else (no real result is computed)
    --quick                1 repeat x 3 folds, 3 permutations
Default OUT: <workspace>/data/derived/wang_diffusion_linkage_v1 (refuses a dirty tree).

Inputs (read-only): data/derived/wang_descriptors_v1/json/*.json (atomMKS 6e18564),
data/derived/zeoscreen_diffusion_labels_v1/{labels_diffusion.csv,wang_table.csv},
data/derived/wang_tables_v1/descriptors_v1.csv (cross-check of the 32-point profile only).
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402  (git, sha256, check_tree; PKG = this checkout of code/atomMKS)

DERIVED = provenance.DERIVED
DESC_DIR = DERIVED / "wang_descriptors_v1"
LABELS = DERIVED / "zeoscreen_diffusion_labels_v1" / "labels_diffusion.csv"
WANG = DERIVED / "zeoscreen_diffusion_labels_v1" / "wang_table.csv"
B3_TABLE = DERIVED / "wang_tables_v1" / "descriptors_v1.csv"
DEFAULT_OUT = DERIVED / "wang_diffusion_linkage_v1"

PREREG_COMMIT = "a859cf8"
EXCLUDED = {"h8117607": "open channel path (A3): only channel_min is reliable, C1/C2 inputs missing"}
SENSITIVITY_ALSO_EXCLUDED = {"h8184719": "table FDSi half the true value (B1b)"}

N_PROFILE = 32
N_REPEATS, N_FOLDS, SEED0 = 5, 10, 20261129
N_PCA = 5
ALPHAS = 10.0 ** np.linspace(-3, 5, 33)
N_PERM = 200
KS = (5, 10, 20)
HIST_BIN, HIST_MAX = 0.1, 8.0
W0_COLS = ["PLD", "PLD/LCD", "Vacc", "FDSi", "ASA"]
W1_EXTRA = ["AvgA", "MaxA", "StdA", "Tort"]
STAT_KEYS = ["min", "max", "mean", "std", "tortuosity"]
SETS = {  # blocks per feature set; "H" = the distance histogram, reduced by PCA inside each fold
    "W0": ["W0"],
    "W1": ["W0", "W1x"],
    "A": ["A"],
    "B": ["A", "H"],
    "C1": ["A", "H", "S"],
    "C2": ["A", "H", "S", "P"],
    "C2+W0": ["A", "H", "S", "P", "W0"],
}
MODELS = ("ridge", "rf")
DISTANCES = ("dtw", "euclid", "hist")
PERM_BLOCKS = {1: ("P", "C2"), 2: ("S", "C1")}  # block_id -> (block permuted, feature set refitted)
PAIRS = [("C2", "C1"), ("C2", "W1"), ("C1", "B"), ("C2", "B"), ("C2+W0", "W1"), ("C2+W0", "W0"),
         ("W1", "W0"), ("B", "A"), ("C1", "W1"), ("C2+W0", "C2")]


# ----------------------------------------------------------------------------------------------
# inputs and features
# ----------------------------------------------------------------------------------------------

def rotated_profile(ch: dict) -> np.ndarray:
    """Closed-loop profile (0.1 Å arc spacing), duplicate end point dropped, rotated to its minimum."""
    p = np.asarray(ch["profile"], float)
    s = np.arange(p.size) * ch["spacing"]
    if abs(s[-1] - ch["length"]) <= 1e-6:  # length a whole multiple of the spacing: last = first
        assert p[-1] == p[0], "closed profile does not repeat its start"
        p, s = p[:-1], s[:-1]
    assert s[-1] < ch["length"] <= s[-1] + ch["spacing"] + 1e-9, "profile does not close at its length"
    return np.roll(p, -int(np.argmin(p)))


def resample32(ch: dict) -> np.ndarray:
    """Choice 3: rotate to the minimum, sample at s = k/32 * length, periodic linear interpolation."""
    p = np.asarray(ch["profile"], float)
    s = np.arange(p.size) * ch["spacing"]
    length = ch["length"]
    if abs(s[-1] - length) <= 1e-6:
        p, s = p[:-1], s[:-1]
    s0 = s[int(np.argmin(p))]
    t = (s0 + np.arange(N_PROFILE) * length / N_PROFILE) % length
    return np.interp(t, s, p, period=length)


def load_data():
    labels = {r["id"]: r for r in csv.DictReader(open(LABELS, newline=""))}
    wang = {r["Zeolites"]: r for r in csv.DictReader(open(WANG, newline=""))}
    assert len(labels) == 4194 and len(wang) == 4194
    ids_all = sorted(labels)
    ids = [i for i in ids_all if i not in EXCLUDED]
    rows = {k: [] for k in ("A", "H", "S", "P", "W0", "W1x", "pld", "y", "kind")}
    profiles = []
    checks = {"open_paths": [], "label_offset_max_abs": 0.0}
    for sid in ids_all:
        rec = json.load(open(DESC_DIR / "json" / f"{sid}.json"))
        assert rec["id"] == sid and rec["provenance"]["package_commit"].startswith("6e18564")
        ch = rec["channel"]
        if not ch["closed_loop"]:
            checks["open_paths"].append(sid)
        if sid in EXCLUDED:
            continue
        lab, w = labels[sid], wang[labels[sid]["wang_name"]]
        y = float(lab["log10_ds"])
        off = abs(y - (math.log10(float(w["Ds"])) - 8.0))
        checks["label_offset_max_abs"] = max(checks["label_offset_max_abs"], off)
        assert off < 1e-12, f"{sid}: log10_ds != log10(Ds) - 8"
        hist = rec["distance_histogram"]
        assert len(hist["fractions"]) == 100 and hist["bin_A"] == 0.2 and hist["overflow_fraction"] == 0
        assert rec["pld"] == max(rec["pld_a"], rec["pld_b"], rec["pld_c"])
        rows["A"].append([rec["pld"], rec["lcd"]])
        rows["H"].append(hist["fractions"])
        rows["S"].append([ch[k] for k in STAT_KEYS])
        rows["P"].append(resample32(ch))
        rows["W0"].append([float(w[c]) for c in W0_COLS])
        rows["W1x"].append([float(w[c]) for c in W1_EXTRA])
        rows["pld"].append(rec["pld"])
        rows["y"].append(y)
        rows["kind"].append(lab["kind"])
        profiles.append(rotated_profile(ch))
    assert checks["open_paths"] == sorted(EXCLUDED), checks["open_paths"]
    blocks = {k: np.asarray(v, float) for k, v in rows.items() if k not in ("kind",)}
    blocks["kind"] = np.asarray(rows["kind"])
    for k in ("A", "H", "S", "P", "W0", "W1x"):
        assert np.isfinite(blocks[k]).all(), f"non-finite values in block {k}"
    return ids, blocks, profiles, checks


def check_against_b3(ids, blocks):
    """The 32-point profile and the channel statistics equal B3's validated table (4-decimal rounding)."""
    b3 = {r["id"]: r for r in csv.DictReader(open(B3_TABLE, newline=""))}
    pcols = [f"channel_profile_{k:02d}" for k in range(N_PROFILE)]
    scols = ["channel_min_radius", "channel_max_radius", "channel_mean_radius", "channel_std_radius",
             "channel_tortuosity"]
    dp = max(np.abs(blocks["P"][i] - np.array([float(b3[s][c]) for c in pcols])).max() for i, s in enumerate(ids))
    ds = max(np.abs(blocks["S"][i] - np.array([float(b3[s][c]) for c in scols])).max() for i, s in enumerate(ids))
    dpld = max(abs(blocks["A"][i, 0] - float(b3[s]["pld"])) + abs(blocks["A"][i, 1] - float(b3[s]["lcd"]))
               for i, s in enumerate(ids))
    assert dp <= 5.0001e-5 and ds <= 1e-9 and dpld <= 1e-9, (dp, ds, dpld)
    return {"profile32_max_abs_diff_vs_b3": float(dp), "stats_max_abs_diff_vs_b3": float(ds),
            "pld_lcd_max_abs_diff_vs_b3": float(dpld)}


# ----------------------------------------------------------------------------------------------
# channel distances (choice 12)
# ----------------------------------------------------------------------------------------------

def dtw_matrix(profiles, threads):
    from dtaidistance import dtw
    from threadpoolctl import threadpool_limits
    fwd = [np.ascontiguousarray(p, dtype=np.double) for p in profiles]
    rev = [np.ascontiguousarray(np.r_[p[:1], p[:0:-1]], dtype=np.double) for p in fwd]
    n = len(fwd)
    with threadpool_limits(limits=threads, user_api="openmp"):  # dtaidistance's OpenMP loop
        up = np.asarray(dtw.distance_matrix_fast(fwd, inner_dist="euclidean", compact=True, parallel=True))
        cross = np.asarray(dtw.distance_matrix_fast(fwd + rev, inner_dist="euclidean", block=((0, n), (n, 2 * n)),
                                                    compact=True, parallel=True)).reshape(n, n)
    d_fwd = np.zeros((n, n))
    iu = np.triu_indices(n, 1)
    d_fwd[iu] = up
    d_fwd.T[iu] = up
    lens = np.array([len(p) for p in fwd], float)
    d = np.minimum(d_fwd, cross) / (lens[:, None] + lens[None, :])
    # check the matrix against the plain function on random pairs (choice 12)
    rng = np.random.default_rng(SEED0)
    worst = 0.0
    for i, j in rng.integers(0, n, size=(2000, 2)):
        a = dtw.distance_fast(fwd[i], fwd[j], inner_dist="euclidean", use_pruning=False)
        b = dtw.distance_fast(fwd[i], rev[j], inner_dist="euclidean", use_pruning=False)
        worst = max(worst, abs(min(a, b) / (lens[i] + lens[j]) - d[i, j]))
    assert worst < 1e-12, worst
    np.fill_diagonal(d, 0.0)
    return d, worst


def euclid_matrix(p32):
    from scipy.spatial.distance import cdist
    rev = p32[:, [0] + list(range(N_PROFILE - 1, 0, -1))]
    return np.minimum(cdist(p32, p32), cdist(p32, rev))


def hist_matrix(profiles):
    from scipy.spatial.distance import cdist
    edges = np.arange(0.0, HIST_MAX + HIST_BIN / 2, HIST_BIN)
    hs = []
    for p in profiles:
        assert p.min() >= 0 and p.max() < HIST_MAX
        h, _ = np.histogram(p, bins=edges)
        hs.append(h / h.sum())
    cdf = np.cumsum(np.asarray(hs), axis=1)
    return cdist(cdf, cdf, "cityblock") * HIST_BIN


# ----------------------------------------------------------------------------------------------
# folds, models, metrics
# ----------------------------------------------------------------------------------------------

def folds(n, n_repeats, n_folds):
    from sklearn.model_selection import KFold
    out = []
    for r in range(n_repeats):
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED0 + r)
        for f, (tr, te) in enumerate(kf.split(np.arange(n))):
            if f < n_folds:
                out.append((r, f, tr, te))
    return out


def top5(y, p):
    k = round(0.05 * len(y))
    t = np.argsort(-y, kind="stable")[:k]
    q = np.argsort(-p, kind="stable")[:k]
    return len(set(t.tolist()) & set(q.tolist())) / k


def metrics(y, p):
    from sklearn.metrics import mean_absolute_error, r2_score
    return {"r2": float(r2_score(y, p)), "mae": float(mean_absolute_error(y, p)), "top5": top5(y, p)}


def design(set_name, blocks, tr, te):
    from sklearn.decomposition import PCA
    a, b = [], []
    for blk in SETS[set_name]:
        if blk == "H":
            pca = PCA(n_components=N_PCA, svd_solver="full").fit(blocks["H"][tr])
            a.append(pca.transform(blocks["H"][tr]))
            b.append(pca.transform(blocks["H"][te]))
        else:
            a.append(blocks[blk][tr])
            b.append(blocks[blk][te])
    return np.hstack(a), np.hstack(b)


def fit_predict(model, xtr, ytr, xte, seed):
    if model == "ridge":
        from sklearn.linear_model import RidgeCV
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(xtr)
        m = RidgeCV(alphas=ALPHAS).fit(sc.transform(xtr), ytr)
        return m.predict(sc.transform(xte)), float(m.alpha_)
    from sklearn.ensemble import RandomForestRegressor
    m = RandomForestRegressor(random_state=seed, n_jobs=1).fit(xtr, ytr)
    return m.predict(xte), None


# worker state (set once per process)
_W: dict = {}


def _init(blocks, y):
    _W["blocks"], _W["y"] = blocks, y


def _regress_task(args):
    r, f, tr, te, sets = args
    blocks, y = _W["blocks"], _W["y"]
    out, preds = [], {}
    for s in sets:
        xtr, xte = design(s, blocks, tr, te)
        for m in MODELS:
            t0 = time.process_time()
            p, alpha = fit_predict(m, xtr, y[tr], xte, 1000 * r + f)
            out.append({"repeat": r, "fold": f, "set": s, "model": m, "n_train": len(tr), "n_test": len(te),
                        **metrics(y[te], p), "alpha": alpha, "cpu_s": round(time.process_time() - t0, 3)})
            preds[(s, m)] = p
    return out, (r, te, preds)


def _perm_task(args):
    block_id, model, b, fl = args
    blk, s = PERM_BLOCKS[block_id]
    blocks, y = dict(_W["blocks"]), _W["y"]
    if b >= 0:
        perm = np.random.default_rng([SEED0, block_id, b]).permutation(len(y))
        blocks[blk] = blocks[blk][perm]
    r2, t5 = [], []
    for r, f, tr, te in fl:
        xtr, xte = design(s, blocks, tr, te)
        p, _ = fit_predict(model, xtr, y[tr], xte, 1000 * r + f)
        mt = metrics(y[te], p)
        r2.append(mt["r2"])
        t5.append(mt["top5"])
    return {"block_id": block_id, "block": blk, "set": s, "model": model, "perm": b,
            "r2_mean": float(np.mean(r2)), "top5_mean": float(np.mean(t5))}


def knn_eval(dists, pld, y, fl, rows_note=""):
    out = []
    for r, f, tr, te in fl:
        ytr, yte = y[tr], y[te]
        dp_tr = np.abs(pld[tr][:, None] - pld[tr][None, :])
        m = len(tr)
        s_p = math.sqrt((dp_tr ** 2).sum() / (m * (m - 1)))
        dp_te = np.abs(pld[te][:, None] - pld[tr][None, :])
        for name in DISTANCES:
            d = dists[name]
            dtr = d[np.ix_(tr, tr)]
            s_c = math.sqrt(((dtr ** 2).sum() - (np.diag(dtr) ** 2).sum()) / (m * (m - 1)))
            dd = np.sqrt((d[np.ix_(te, tr)] / s_c) ** 2 + (dp_te / s_p) ** 2)
            order = np.argsort(dd, axis=1, kind="stable")
            for k in KS:
                p = ytr[order[:, :k]].mean(axis=1)
                out.append({"repeat": r, "fold": f, "distance": name, "k": k, "n_train": m, "n_test": len(te),
                            **metrics(yte, p), "s_channel": s_c, "s_pld": s_p})
    return out


# ----------------------------------------------------------------------------------------------
# steps
# ----------------------------------------------------------------------------------------------

def write_csv(path, rows):
    rows = list(rows)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    def conv(v):
        if v == "":
            return None
        try:
            return int(v)
        except ValueError:
            try:
                return float(v)
            except ValueError:
                return v
    return [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(open(path, newline=""))]


class Ctx:
    def __init__(self, out, procs, shuffle, quick, log):
        self.out, self.procs, self.shuffle, self.quick, self.log = out, procs, shuffle, quick, log
        self.n_repeats = 1 if quick else N_REPEATS
        self.n_folds = 3 if quick else N_FOLDS
        self.n_perm = 3 if quick else N_PERM
        self._data = None

    def data(self):
        if self._data is None:
            ids, blocks, profiles, checks = load_data()
            y = blocks["y"].copy()
            if self.shuffle is not None:
                y = np.random.default_rng(self.shuffle).permutation(y)
                self.log(f"DEBUG: label shuffled with seed {self.shuffle}; no real result is computed")
            self._data = (ids, blocks, profiles, checks, y)
        return self._data


def step_build(ctx):
    ids, blocks, profiles, checks, y = ctx.data()
    t0 = time.time()
    checks |= check_against_b3(ids, blocks)
    with open(ctx.out / "features.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "kind", "log10_ds", "pld", "lcd"] + [f"hist_{k:02d}" for k in range(100)]
                   + [f"channel_{k}" for k in STAT_KEYS] + [f"profile32_{k:02d}" for k in range(N_PROFILE)]
                   + W0_COLS + W1_EXTRA)
        for i, sid in enumerate(ids):
            w.writerow([sid, blocks["kind"][i], repr(float(y[i]))] + [repr(float(v)) for v in blocks["A"][i]]
                       + [repr(float(v)) for v in blocks["H"][i]] + [repr(float(v)) for v in blocks["S"][i]]
                       + [repr(float(v)) for v in blocks["P"][i]] + [repr(float(v)) for v in blocks["W0"][i]]
                       + [repr(float(v)) for v in blocks["W1x"][i]])
    ctx.log(f"build: features.csv ({len(ids)} rows); B3 cross-check {checks}")
    dd = ctx.out / "distances"
    dd.mkdir(exist_ok=True)
    (dd / "ids.txt").write_text("\n".join(ids) + "\n")
    t1 = time.time()
    d_dtw, worst = dtw_matrix(profiles, threads=ctx.procs)
    checks["dtw_matrix_vs_distance_fast_max_abs"] = worst
    ctx.log(f"build: DTW matrix {d_dtw.shape} in {time.time() - t1:.0f} s (max |matrix - distance_fast| {worst:.1e})")
    np.save(dd / "dtw.npy", d_dtw)
    np.save(dd / "euclid.npy", euclid_matrix(blocks["P"]))
    np.save(dd / "hist.npy", hist_matrix(profiles))
    lens = np.array([len(p) for p in profiles])
    checks["profile_points"] = {"min": int(lens.min()), "median": float(np.median(lens)), "max": int(lens.max())}
    # descriptive (no label): our PLD and LCD against the authors' Zeo++ PLD and PLD/LCD
    from scipy.stats import spearmanr
    checks["pld_ours_vs_wang"] = {
        "spearman": float(spearmanr(blocks["A"][:, 0], blocks["W0"][:, 0]).statistic),
        "median_diff_A": float(np.median(blocks["A"][:, 0] - blocks["W0"][:, 0]))}
    json.dump(checks, open(ctx.out / "build_checks.json", "w"), indent=1)
    ctx.log(f"build: done in {time.time() - t0:.0f} s")


def _regress(ctx, blocks, y, fl, tag):
    t0 = time.time()
    rows, oof = [], {}
    tasks = [(r, f, tr, te, list(SETS)) for r, f, tr, te in fl]
    with ProcessPoolExecutor(ctx.procs, initializer=_init, initargs=(blocks, y)) as ex:
        for out, (r, te, preds) in ex.map(_regress_task, tasks):
            rows += out
            for key, p in preds.items():
                oof.setdefault((r,) + key, np.full(len(y), np.nan))[te] = p
    rows.sort(key=lambda d: (d["repeat"], d["fold"], list(SETS).index(d["set"]), MODELS.index(d["model"])))
    write_csv(ctx.out / f"{tag}_folds.csv", rows)
    pooled = []
    for (r, s, m), p in sorted(oof.items()):
        if not ctx.quick:
            assert np.isfinite(p).all()
            pooled.append({"repeat": r, "set": s, "model": m, "n": len(y), **metrics(y, p)})
    if pooled:
        write_csv(ctx.out / f"{tag}_pooled_oof.csv", pooled)
    ctx.log(f"{tag}: {len(rows)} fits in {time.time() - t0:.0f} s")
    return oof


def step_regress(ctx):
    ids, blocks, profiles, checks, y = ctx.data()
    fl = folds(len(y), ctx.n_repeats, ctx.n_folds)
    with open(ctx.out / "folds.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id"] + [f"fold_r{r}" for r in range(ctx.n_repeats)])
        a = np.full((len(y), ctx.n_repeats), -1)
        for r, f, tr, te in fl:
            a[te, r] = f
        for i, sid in enumerate(ids):
            w.writerow([sid] + a[i].tolist())
    oof = _regress(ctx, blocks, y, fl, "regression")
    if not ctx.quick:
        with open(ctx.out / "regression_oof_predictions.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            keys = sorted(oof)
            w.writerow(["id", "log10_ds"] + [f"r{r}_{s}_{m}" for r, s, m in keys])
            for i, sid in enumerate(ids):
                w.writerow([sid, repr(float(y[i]))] + [repr(float(oof[k][i])) for k in keys])


def _load_dists(ctx, idx=None):
    dd = ctx.out / "distances"
    d = {n: np.load(dd / f"{n}.npy") for n in DISTANCES}
    if idx is not None:
        d = {n: v[np.ix_(idx, idx)] for n, v in d.items()}
    return d


def step_knn(ctx):
    ids, blocks, profiles, checks, y = ctx.data()
    t0 = time.time()
    fl = folds(len(y), ctx.n_repeats, ctx.n_folds)
    rows = knn_eval(_load_dists(ctx), blocks["pld"], y, fl)
    write_csv(ctx.out / "knn_folds.csv", rows)
    ctx.log(f"knn: {len(rows)} evaluations in {time.time() - t0:.0f} s")


def step_sensitivity(ctx):
    ids, blocks, profiles, checks, y = ctx.data()
    keep = np.array([blocks["kind"][i] == "pcod" and sid not in SENSITIVITY_ALSO_EXCLUDED
                     for i, sid in enumerate(ids)])
    idx = np.flatnonzero(keep)
    sub = {k: v[idx] for k, v in blocks.items()}
    ys = y[idx]
    ctx.log(f"sensitivity: hypothetical rows only, n = {len(idx)}")
    fl = folds(len(idx), ctx.n_repeats, ctx.n_folds)
    _regress(ctx, sub, ys, fl, "sensitivity_regression")
    rows = knn_eval(_load_dists(ctx, idx), sub["pld"], ys, fl)
    write_csv(ctx.out / "sensitivity_knn_folds.csv", rows)
    (ctx.out / "sensitivity_ids.txt").write_text("\n".join(ids[i] for i in idx) + "\n")


def step_perm(ctx):
    ids, blocks, profiles, checks, y = ctx.data()
    t0 = time.time()
    fl = folds(len(y), 1, ctx.n_folds)  # repeat 0 only (choice 10)
    tasks = [(bid, m, b, fl) for bid in PERM_BLOCKS for m in MODELS for b in range(-1, ctx.n_perm)]
    # longest first: RF on C2
    tasks.sort(key=lambda t: (t[1] != "rf", t[0] != 1, t[2]))
    rows = []
    done_path = ctx.out / "permutation_progress.csv"
    with ProcessPoolExecutor(ctx.procs, initializer=_init, initargs=(blocks, y)) as ex:
        for i, res in enumerate(ex.map(_perm_task, tasks, chunksize=1)):
            rows.append(res)
            if (i + 1) % 50 == 0 or i + 1 == len(tasks):
                write_csv(done_path, rows)
                ctx.log(f"perm: {i + 1}/{len(tasks)} in {time.time() - t0:.0f} s")
    rows.sort(key=lambda d: (d["block_id"], MODELS.index(d["model"]), d["perm"]))
    write_csv(ctx.out / "permutation.csv", rows)
    done_path.unlink()
    ctx.log(f"perm: {len(rows)} refits in {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------------------------
# summary: headline table and decision rules (choice 11)
# ----------------------------------------------------------------------------------------------

def _rep_stats(rows, key, metric):
    """mean of the repeat means, SD of the repeat means, per-fold SD, n folds."""
    by_rep = {}
    vals = []
    for r in rows:
        by_rep.setdefault(r["repeat"], []).append(r[metric])
        vals.append(r[metric])
    reps = [float(np.mean(v)) for _, v in sorted(by_rep.items())]
    return {"mean": float(np.mean(reps)), "sd_repeats": float(np.std(reps, ddof=1)) if len(reps) > 1 else None,
            "sd_folds": float(np.std(vals, ddof=1)), "n_folds": len(vals)}


def _paired(rows_x, rows_y, metric):
    kx = {(r["repeat"], r["fold"]): r[metric] for r in rows_x}
    ky = {(r["repeat"], r["fold"]): r[metric] for r in rows_y}
    assert kx.keys() == ky.keys()
    d = np.array([kx[k] - ky[k] for k in sorted(kx)])
    return {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "n_positive": int((d > 0).sum()),
            "n_negative": int((d < 0).sum()), "n_folds": len(d)}


def summarise_block(reg, knn):
    table, paired = [], []
    sel = lambda s, m: [r for r in reg if r["set"] == s and r["model"] == m]  # noqa: E731
    for m in MODELS:
        for s in SETS:
            rr = sel(s, m)
            row = {"row": s, "model": m}
            for met in ("r2", "mae", "top5"):
                st = _rep_stats(rr, None, met)
                row |= {f"{met}_mean": st["mean"], f"{met}_sd_repeats": st["sd_repeats"], f"{met}_sd_folds": st["sd_folds"]}
            if m == "ridge":
                al = [r["alpha"] for r in rr]
                row["alpha_median"] = float(np.median(al))
                row["alpha_at_edge"] = int(sum(a <= ALPHAS[0] * 1.0001 or a >= ALPHAS[-1] * 0.9999 for a in al))
            row["n_folds"] = len(rr)
            table.append(row)
        for x, z in PAIRS:
            for met in ("r2", "mae", "top5"):
                paired.append({"model": m, "x": x, "y": z, "metric": met, **_paired(sel(x, m), sel(z, m), met)})
    selk = lambda d, k: [r for r in knn if r["distance"] == d and r["k"] == k]  # noqa: E731
    for k in KS:
        for d in DISTANCES:
            rr = selk(d, k)
            row = {"row": f"kNN {d} + PLD", "model": f"k={k}"}
            for met in ("r2", "mae", "top5"):
                st = _rep_stats(rr, None, met)
                row |= {f"{met}_mean": st["mean"], f"{met}_sd_repeats": st["sd_repeats"], f"{met}_sd_folds": st["sd_folds"]}
            row["n_folds"] = len(rr)
            table.append(row)
        for other in ("euclid", "hist"):
            for met in ("r2", "mae", "top5"):
                paired.append({"model": f"kNN k={k}", "x": "dtw", "y": other, "metric": met,
                               **_paired(selk("dtw", k), selk(other, k), met)})
    return table, paired


def decide(paired, perm, means_only=False):
    """Choice 11. means_only (the sensitivity rows, which have no permutation tests) drops the
    permutation conditions and says so in the verdict."""
    pd_ = {(p["model"], p["x"], p["y"], p["metric"]): p for p in paired}
    rules = {}
    pvals = {}
    if perm:
        for bid, (blk, s) in PERM_BLOCKS.items():
            for m in MODELS:
                rr = [r for r in perm if r["block_id"] == bid and r["model"] == m]
                obs = [r for r in rr if r["perm"] == -1]
                null = [r for r in rr if r["perm"] >= 0]
                if len(obs) != 1 or not null:
                    continue
                for met in ("r2", "top5"):
                    o = obs[0][f"{met}_mean"]
                    nv = np.array([r[f"{met}_mean"] for r in null])
                    pvals[(bid, m, met)] = {"observed": o, "null_mean": float(nv.mean()), "null_sd": float(nv.std(ddof=1)),
                                            "null_max": float(nv.max()), "n_perm": len(nv),
                                            "n_ge_observed": int((nv >= o).sum()),
                                            "p": (1 + int((nv >= o).sum())) / (1 + len(nv))}
    for m in MODELS:
        c = {}
        for x, z in (("C2", "C1"), ("C2", "W1")):
            for met in ("r2", "top5"):
                c[f"mean({x} - {z}) {met} > 0"] = pd_[(m, x, z, met)]["mean"] > 0
        for met in ("r2", "top5"):
            pv = pvals.get((1, m, met))
            c[f"permutation p (profile block) {met} < 0.05"] = (pv["p"] < 0.05) if pv else None
        rules[f"rule1_kept_profile_helps[{m}]"] = c
        c = {}
        for met in ("r2", "top5"):
            c[f"mean(C1 - B) {met} > 0"] = pd_[(m, "C1", "B", met)]["mean"] > 0
        for met in ("r2", "top5"):
            pv = pvals.get((2, m, met))
            c[f"permutation p (statistics block) {met} < 0.05"] = (pv["p"] < 0.05) if pv else None
        rules[f"rule2_profile_statistics_help[{m}]"] = c
    c = {}
    for k in KS:
        for other in ("euclid", "hist"):
            for met in ("r2", "top5"):
                c[f"k={k}: mean(dtw - {other}) {met} > 0"] = pd_[(f"kNN k={k}", "dtw", other, met)]["mean"] > 0
    rules["rule3_similarity_meaningful"] = c
    verdict = {}
    for name, conds in rules.items():
        if means_only:
            conds = {k: v for k, v in conds.items() if not k.startswith("permutation")}
            rules[name] = conds
            verdict[name] = ("mean conditions met" if all(conds.values()) else "mean conditions not met") + \
                " (permutation conditions not tested)"
        elif any(v is None for v in conds.values()):
            verdict[name] = "pending (permutation test not run)"
        else:
            verdict[name] = "met" if all(conds.values()) else "not met (no gain shown)"
    return rules, verdict, {f"block{b}[{m}] {met}": v for (b, m, met), v in pvals.items()}


def fmt_table(table):
    def f(v, nd=3):
        return "" if v is None else f"{v:.{nd}f}"
    lines = ["| Row | Model | R² | MAE (log10) | Top-5% recovery |", "|---|---|---|---|---|"]
    for r in table:
        lines.append(f"| {r['row']} | {r['model']} | {f(r['r2_mean'])} ± {f(r['r2_sd_repeats'])} | "
                     f"{f(r['mae_mean'])} ± {f(r['mae_sd_repeats'])} | "
                     f"{100 * r['top5_mean']:.1f}% ± {100 * (r['top5_sd_repeats'] or 0):.1f} |")
    return "\n".join(lines)


def step_summarise(ctx):
    reg = read_csv(ctx.out / "regression_folds.csv")
    knn = read_csv(ctx.out / "knn_folds.csv")
    perm = read_csv(ctx.out / "permutation.csv") if (ctx.out / "permutation.csv").exists() else []
    table, paired = summarise_block(reg, knn)
    rules, verdict, pvals = decide(paired, perm)
    # the observed permutation statistic must equal repeat 0 of the main regression
    for bid, (blk, s) in PERM_BLOCKS.items():
        for m in MODELS:
            obs = [r for r in perm if r["block_id"] == bid and r["model"] == m and r["perm"] == -1]
            if obs:
                r0 = [r for r in reg if r["set"] == s and r["model"] == m and r["repeat"] == 0]
                assert abs(np.mean([r["r2"] for r in r0]) - obs[0]["r2_mean"]) < 1e-12
                assert abs(np.mean([r["top5"] for r in r0]) - obs[0]["top5_mean"]) < 1e-12
    write_csv(ctx.out / "headline.csv", table)
    write_csv(ctx.out / "paired_differences.csv", paired)
    pooled = read_csv(ctx.out / "regression_pooled_oof.csv") if (ctx.out / "regression_pooled_oof.csv").exists() else []
    pooled_s = {}
    for r in pooled:
        pooled_s.setdefault((r["set"], r["model"]), []).append(r)
    pooled_summary = [{"set": s, "model": m, "r2_mean": float(np.mean([x["r2"] for x in v])),
                       "top5_mean": float(np.mean([x["top5"] for x in v])),
                       "top5_sd": float(np.std([x["top5"] for x in v], ddof=1)) if len(v) > 1 else None}
                      for (s, m), v in pooled_s.items()]
    sens = {}
    if (ctx.out / "sensitivity_regression_folds.csv").exists():
        st, sp = summarise_block(read_csv(ctx.out / "sensitivity_regression_folds.csv"),
                                 read_csv(ctx.out / "sensitivity_knn_folds.csv"))
        write_csv(ctx.out / "sensitivity_headline.csv", st)
        write_csv(ctx.out / "sensitivity_paired_differences.csv", sp)
        srules, sverdict, _ = decide(sp, [], means_only=True)
        sens = {"table_md": fmt_table(st), "rules_without_permutation": srules, "verdict": sverdict}
    res = {"verdict": verdict, "rules": rules, "permutation": pvals, "pooled_oof_top5": pooled_summary,
           "sensitivity": {k: v for k, v in sens.items() if k != "table_md"},
           "prereg_commit": PREREG_COMMIT}
    json.dump(res, open(ctx.out / "decision_rules.json", "w"), indent=1)
    md = ["# Headline table (Ch4 spec §6.7)", "",
          "Mean over 5 repeats of 10-fold CV (each repeat = mean of its 10 folds) ± SD over the 5 repeat means.", "",
          fmt_table(table), "", "## Decision rules", ""]
    for name, v in verdict.items():
        md.append(f"- **{name}: {v}**")
        for cond, ok in rules[name].items():
            md.append(f"  - {cond}: {ok}")
    if pvals:
        n_perm = max(r["perm"] for r in perm) + 1
        md += ["", f"## Permutation tests (repeat 0, {ctx.n_folds} folds, {n_perm} permutations; one-sided)", ""]
        for k, v in pvals.items():
            md.append(f"- {k}: observed {v['observed']:.4f}, null mean {v['null_mean']:.4f} ± {v['null_sd']:.4f} "
                      f"(max {v['null_max']:.4f}), {v['n_ge_observed']}/{v['n_perm']} ≥ observed, p = {v['p']:.4f}")
    if sens:
        md += ["", "## Sensitivity: hypothetical rows only (no permutation tests)", "", sens["table_md"], ""]
        for name, v in sens["verdict"].items():
            md.append(f"- {name}: {v}")
    (ctx.out / "headline.md").write_text("\n".join(md) + "\n")
    ctx.log("summarise: " + json.dumps(verdict))
    print("\n".join(md))


# ----------------------------------------------------------------------------------------------

def inputs_record():
    jsons = sorted((DESC_DIR / "json").glob("*.json"))
    return {"labels_diffusion.csv": provenance.sha256(LABELS), "wang_table.csv": provenance.sha256(WANG),
            "wang_descriptors_v1/summary.csv": provenance.sha256(DESC_DIR / "summary.csv"),
            "wang_descriptors_v1/json/ manifest (sha256sum * | sha256sum)": provenance.manifest_sha256(jsons),
            "wang_descriptors_v1/json/ count": len(jsons),
            "wang_tables_v1/descriptors_v1.csv": provenance.sha256(B3_TABLE)}


def main(argv):
    steps = [a for a in argv if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in argv if a.startswith("--"))
    if not steps:
        sys.exit(__doc__)
    out = Path(opts.get("out", DEFAULT_OUT)).resolve()
    shuffle = int(opts["shuffle-label"]) if "shuffle-label" in opts else None
    quick = "quick" in opts
    procs = min(int(opts.get("procs", 3)), 3)
    if (shuffle is not None or quick) and out.is_relative_to(DERIVED.resolve()):
        sys.exit("--shuffle-label and --quick write only outside data/derived/")
    head, state = provenance.check_tree(out, allow_dirty=shuffle is not None or quick)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "a")

    def log(msg):
        line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    ctx = Ctx(out, procs, shuffle, quick, log)
    order = ["build", "regress", "knn", "sensitivity", "perm", "summarise"]
    todo = order if steps == ["all"] else steps
    log(f"start {todo} at {head[:12]} ({state}); procs {procs}; shuffle {shuffle}; quick {quick}")
    runp = out / "run.json"
    run = json.load(open(runp)) if runp.exists() else {}
    run.setdefault("steps", {})
    run |= {"script": f"code/atomMKS/{Path(__file__).resolve().relative_to(provenance.PKG)}",
            "atommks_commit": head, "working_tree": state, "branch": provenance.git("rev-parse", "--abbrev-ref", "HEAD"),
            "prereg_root_commit": PREREG_COMMIT, "inputs_sha256": inputs_record(),
            "versions": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "dtaidistance")}
            | {"python": sys.version.split()[0]},
            "parameters": {"excluded": EXCLUDED, "sensitivity_also_excluded": SENSITIVITY_ALSO_EXCLUDED,
                           "n_repeats": ctx.n_repeats, "n_folds": ctx.n_folds, "kfold_seeds": [SEED0 + r for r in range(ctx.n_repeats)],
                           "rf": "RandomForestRegressor() defaults, random_state = 1000*repeat + fold, n_jobs=1",
                           "ridge_alphas": [float(a) for a in ALPHAS], "pca_components": N_PCA,
                           "n_perm": ctx.n_perm, "perm_seed": f"default_rng([{SEED0}, block_id, b])",
                           "perm_folds": "repeat 0 only", "knn_k": list(KS), "hist_bin_A": HIST_BIN,
                           "hist_max_A": HIST_MAX, "sets": SETS, "w0": W0_COLS, "w1_extra": W1_EXTRA},
            "debug": {"shuffle_label": shuffle, "quick": quick}}
    for s in todo:
        t0 = time.time()
        globals()[f"step_{s}"](ctx)
        run["steps"][s] = {"date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "wall_s": round(time.time() - t0, 1), "atommks_commit": head}
        json.dump(run, open(runp, "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main(sys.argv[1:])
