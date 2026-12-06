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
"""MKS Phase 2 (notes/mks_regression_design.md, signed by Apaar 2026-12-06): do two-point statistics of
the pore space predict methane diffusion (E-mks) and adsorption (E-ads) in the 4,193 Wang zeolites better
than the traditional and one-point statistics, and than the authors' channel descriptors?

The same pins as a5_linkage.py (its environment, so E-transport's numbers reproduce). Run from code/atomMKS:
    uv run scripts/ch4/mks_linkage.py all                      # E3: reproduce, fit (main + §9), control2, summarise
    uv run scripts/ch4/mks_linkage.py ads [--targets=...]      # E4: the three adsorption targets (§10)
    uv run scripts/ch4/mks_linkage.py {reproduce,regress,sensitivity,control2,summarise} [--out=DIR]
Options: --procs=N (default 3, at most 6); --out=DIR; --variants=k5,h02,... (sensitivity subset, debugging);
--a5-ref=DIR (the a5_linkage.py run the reproduction check compares with; default its folder of record).
Debugging only (output must be outside data/derived/):
    --shuffle-label=SEED   permute the label before anything else (no real result is computed)
    --quick                1 repeat x 3 folds

THE GUARD (design §12). Without --shuffle-label the script exits unless PREREG_COMMIT names a commit that
exists at the workspace root AND every feature file's SHA-256 equals FEATURE_SHA256. Both are empty until
Gate P (step E2), so no real-label run is possible by accident.

THE MASTER SPLIT (design §3, amended by Apaar 6 Dec 2026). Every run uses one split: E-transport's 50 folds,
written once in scripts/ch4/mks_master_split.csv (id, fold_r0..fold_r4: each structure's test fold per repeat).
Before anything uses it, the script asserts it equals a5_linkage.folds(n, 5, 10) and E-transport's stored
folds.csv. A run on fewer rows restricts it to those rows (each structure keeps its fold); folds are never
regenerated. Each run asserts, by id, that every structure's test fold is the master's (`split_check.json`).

Inputs (read only): Phase 1's features data/derived/wang_twopoint_v1/ (h = 0.1 Å) and h0.2/, joined BY ID
(their ids.txt is file order; a5's rows are sorted); E-transport's blocks and label via a5_linkage.load_data();
for E-ads, Simon's methane labels via code/zeoscreen/src/zeoscreen/labels.py.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, str(Path(__file__).parent))
import a5_linkage as a5  # noqa: E402  (imported before numpy: it sets the thread limits)
import numpy as np  # noqa: E402
import provenance  # noqa: E402

WORKSPACE = provenance.WORKSPACE
DERIVED = provenance.DERIVED
TP = {"h0.1": DERIVED / "wang_twopoint_v1", "h0.2": DERIVED / "wang_twopoint_v1" / "h0.2"}
A5_OUT = DERIVED / "wang_diffusion_linkage_v1"
DEFAULT_OUT = DERIVED / "wang_mks_linkage_v1"
ZEOSCREEN_SRC = WORKSPACE / "code" / "zeoscreen" / "src"
MASTER_SPLIT = Path(__file__).resolve().parent / "mks_master_split.csv"  # design §3 (amended 6 Dec)

# ----------------------------------------------------------------------------------------------
# Gate P constants. EMPTY until step E2 (registration). Never fill them outside Gate P.
# ----------------------------------------------------------------------------------------------
PREREG_COMMIT = "36493c622c8f959748ac91bcaf1dc7f9b1f8ea2e"  # root commit of notes/mks_two_point_registration.md (Gate P, 6 Dec 2026)
FEATURE_SHA256: dict[str, str] = {
    "wang_twopoint_v1/ids.txt": "aecf8af1ab161b17e21802ae029ffe2ffe904003a8f48200c1ca575fc14f65d7",
    "wang_twopoint_v1/phi.npy": "335657c0c099e2fc87af6ef4a621af556f50425f8c41c690cb082345525cc566",
    "wang_twopoint_v1/area.npy": "1d35245837076beed711f4dff726a14f38c018c00652f5457f647f8ef24ee754",
    "wang_twopoint_v1/axial.npy": "6c388c59e8f47157e61bef17c1b00d165b8a74ce7e9bc230ea1dfe2f8cc7af1c",
    "wang_twopoint_v1/scalar_axial.npy": "2eb7f90c6bc5ef102cd6168928645faee312db737c002caca83fad246e5af117",
    "wang_twopoint_v1/radial.npy": "2775c09ee4f4314346b2590eeee6f14ddf085bdf9953c5b5555a2a092005b28f",
    "wang_twopoint_v1/h0.2/ids.txt": "aecf8af1ab161b17e21802ae029ffe2ffe904003a8f48200c1ca575fc14f65d7",
    "wang_twopoint_v1/h0.2/phi.npy": "8c2e0a4a3bcda2d198e573792640b00c0891d4d851739f11ab23f9c5b4e249a8",
    "wang_twopoint_v1/h0.2/area.npy": "28d5218f5b2547bdaa361e55af58bf148f19879a03e6b1b0a6741e22ce4d3597",
    "wang_twopoint_v1/h0.2/axial.npy": "7e5f12de085d16d6660f1b8a83c656a06107071d844d44ce2f2a2f2c93297757",
    "wang_twopoint_v1/h0.2/scalar_axial.npy": "b5db13cf73b580884d9cbb46a56624530f6f9a8f5b8ddb3c3fd0a51ccc28e66d",
    "wang_twopoint_v1/h0.2/radial.npy": "a4686a1edc1247895659517fda6be836ff3eb938699377e1b0d243f7ab0fb3c5",
}
FEATURE_NAMES = ("ids.txt", "phi.npy", "area.npy", "axial.npy", "scalar_axial.npy", "radial.npy")
FEATURE_FILES = tuple(f"{TP[h].relative_to(DERIVED)}/{n}" for h in ("h0.1", "h0.2") for n in FEATURE_NAMES)

# ----------------------------------------------------------------------------------------------
# the design (§3 to §10), fixed
# ----------------------------------------------------------------------------------------------
N_LEVELS = 17  # t = 0, 0.25, ..., 4.0 Å; level 0 = binary state
K_MAIN = 10  # principal components per two-point block (§2 row 12)
PC_BLOCKS = ("Tb", "Td", "Ts", "Tb_r", "Td_r")  # two-point blocks reduced by PCA; Tb20 = Tb with 2k components
KMAX = {"Tb": 40, "Td": 20, "Ts": 20, "Tb_r": 20, "Td_r": 20}  # fit once with the largest k any run needs
OLD_SETS = ("A", "B", "C1", "W0", "W1")  # fitted through a5_linkage.design itself
NEW_SETS = {  # block order = column order
    "Trad": ["A", "G"],
    "Base": ["A", "H", "G"],
    "Base+Tb": ["A", "H", "G", "Tb"],
    "Base+Td": ["A", "H", "G", "Td"],
    "Base+Tb+Td": ["A", "H", "G", "Tb", "Td"],
    "Base+Tb20": ["A", "H", "G", "Tb20"],
    "W0+H+G": ["W0", "H", "G"],
    "W0+MKS": ["W0", "H", "G", "Tb", "Td"],
    "W1+MKS": ["W0", "Wc", "H", "G", "Tb", "Td"],
    "MKS": ["H", "G", "Tb", "Td"],
    # secondary sets (never in a rule)
    "Base+Ts": ["A", "H", "G", "Ts"],
    "Base+Tb_r": ["A", "H", "G", "Tb_r"],
    "Base+Td_r": ["A", "H", "G", "Td_r"],
    "W0+H+G+Tb_r+Td_r": ["W0", "H", "G", "Tb_r", "Td_r"],
}
ALL_SETS = list(OLD_SETS) + list(NEW_SETS)
SECONDARY_SETS = ("Base+Ts", "Base+Tb_r", "Base+Td_r", "W0+H+G+Tb_r+Td_r")
N_COLS_MAIN = {"A": 2, "B": 7, "C1": 12, "W0": 5, "W1": 9, "Trad": 36, "Base": 41, "Base+Tb": 51, "Base+Td": 51,
               "Base+Tb+Td": 61, "Base+Tb20": 61, "W0+H+G": 44, "W0+MKS": 64, "W1+MKS": 68, "MKS": 59,
               "Base+Ts": 51, "Base+Tb_r": 51, "Base+Td_r": 51, "W0+H+G+Tb_r+Td_r": 64}  # design §5
RULES = {  # §6
    "R1": ("Base+Tb+Td", "Base"),
    "R2": ("Base+Td", "Base+Tb"),
    "R3": ("W0+MKS", "W0+H+G"),
    "R4": ("W0+MKS", "W1"),
    "R5": ("W1+MKS", "W1"),
}
RULE_MET_IF_AHEAD = ("R1", "R3", "R5")
COMPARISONS = [  # §7, reported without a verdict
    ("Base+Tb", "Base"), ("Base+Td", "Base"),
    ("Base+Tb+Td", "Base+Tb20"),
    ("Base+Tb+Td", "Base+Tb"), ("Base+Tb+Td", "Base+Td"),
    ("Base", "B"),
    ("Trad", "W0"), ("Trad", "A"),
    ("Base+Tb+Td", "W1"),
    ("W0+H+G", "W0"),
    ("W0+MKS", "W0"), ("MKS", "W0"), ("MKS", "A"),
    ("Base+Tb+Td", "C1"),
    ("Base+Ts", "Base+Tb"), ("Base+Ts", "Base+Td"),
]
MODELS = a5.MODELS  # ("ridge", "rf")
METRICS = ("r2", "mae", "top5")
T_CRIT_49 = 2.0096  # §8: 95%, 49 degrees of freedom (as written in the design)
NB_TEST_TRAIN = 1 / 9  # §8: Nadeau-Bengio correction for 10-fold CV
HOLM_ALPHA = 0.05
R4_MARGIN = 0.01  # R² (§8: "matches" only inside ±0.01)
TOP5_MARGIN = 0.05  # secondary, 5 points

# Variants: "main" and the sensitivity runs of §9 (run 6 is computed from main's out-of-fold predictions).
# group = the principal components a variant shares (one fit per block, fold and group).
VARIANTS = {
    "main": dict(group="h01", feat="h0.1", rows="all", k=K_MAIN, g="G", scaled=False,
                 what="the registered analysis"),
    "k5": dict(group="h01", feat="h0.1", rows="all", k=5, g="G", scaled=False,
               what="§9.1: 5 components per two-point block (Tb20: 10)"),
    "k20": dict(group="h01", feat="h0.1", rows="all", k=20, g="G", scaled=False,
                what="§9.1: 20 components per two-point block (Tb20: 40)"),
    "scaled": dict(group="h01s", feat="h0.1", rows="all", k=K_MAIN, g="G", scaled=True,
                   what="§9.2: block-scaled Td (each level divided by the root of its total training variance)"),
    "noarea": dict(group="h01", feat="h0.1", rows="all", k=K_MAIN, g="Gphi", scaled=False,
                   what="§9.3: baseline without surface areas (17 volume fractions in place of G)"),
    "h02": dict(group="h02", feat="h0.2", rows="all", k=K_MAIN, g="G", scaled=False,
                what="§9.4: features at h = 0.2 Å, radial node 0 dropped (Apaar, 6 Dec)"),
    "hypo": dict(group="hypo", feat="h0.1", rows="hypo", k=K_MAIN, g="G", scaled=False,
                 what="§9.5: hypothetical structures only, also without h8184719; the master split restricted"),
}
SENS_VARIANTS = ("k5", "k20", "scaled", "noarea", "h02", "hypo")
VARIANT_CHANGES = {  # blocks a variant changes; sets without them are identical to main's (same rows, folds)
    "k5": set(PC_BLOCKS) | {"Tb20"}, "k20": set(PC_BLOCKS) | {"Tb20"}, "scaled": {"Td"}, "noarea": {"G"},
    "h02": {"G"} | set(PC_BLOCKS) | {"Tb20"}, "hypo": None,  # None: every set is refitted (other rows)
}
ADS_TARGETS = {  # §10
    "log10_henry": "log10 of the Henry coefficient kh (mol/kg/Pa), Simon all_henry_patched.out",
    "uptake_1bar": "methane uptake at 1 bar (v STP/v), Simon avg_isotherms.out",
    "deliverable_capacity": "uptake at 65 bar minus at 5.8 bar (v STP/v), Simon avg_isotherms.out",
}
CONTROL2_BLOCKS = ("G", "Tb", "Td", "Ts", "Tb_r", "Td_r")
CONTROL2_TARGETS = ("Vacc", "pld")
CONTROL2_K = K_MAIN


def sets_to_fit(variant):
    if variant == "main":
        return list(ALL_SETS)
    ch = VARIANT_CHANGES[variant]
    if ch is None:
        return list(ALL_SETS)
    return [s for s in NEW_SETS if any(b in ch for b in NEW_SETS[s])]


# ----------------------------------------------------------------------------------------------
# the guard
# ----------------------------------------------------------------------------------------------

def feature_sha256():
    return {f: provenance.sha256(DERIVED / f) for f in FEATURE_FILES}


def guard_failure():
    """None if a real-label run is allowed (Gate P passed), else the reason it is not."""
    if not PREREG_COMMIT:
        return "PREREG_COMMIT is empty: the registration (Gate P, step E2) has not been made"
    ok = subprocess.run(["git", "-C", str(WORKSPACE), "cat-file", "-e", f"{PREREG_COMMIT}^{{commit}}"],
                        capture_output=True).returncode == 0
    if not ok:
        return f"PREREG_COMMIT {PREREG_COMMIT!r} is not a commit at the workspace root"
    if not FEATURE_SHA256 or set(FEATURE_SHA256) != set(FEATURE_FILES):
        return "FEATURE_SHA256 is empty or does not list exactly the feature files"
    have = feature_sha256()
    bad = [f for f in FEATURE_FILES if have[f] != FEATURE_SHA256[f]]
    if bad:
        return f"feature files differ from the registered SHA-256: {bad}"
    return None


# ----------------------------------------------------------------------------------------------
# data: E-transport's blocks, Phase 1's features joined by id
# ----------------------------------------------------------------------------------------------

def load_features(ids, h):
    """Phase 1 blocks at spacing h, reindexed to `ids` (a5's sorted rows) by id."""
    d = TP[h]
    p_ids = (d / "ids.txt").read_text().split()
    pos = {s: i for i, s in enumerate(p_ids)}
    assert len(pos) == len(p_ids) == 4194, "Phase 1 ids not unique or not 4,194"
    assert set(p_ids) - set(a5.EXCLUDED) == set(ids) and set(a5.EXCLUDED) <= set(p_ids), "id sets differ"
    idx = np.array([pos[s] for s in ids])
    assert [p_ids[i] for i in idx] == list(ids)
    n = len(ids)
    phi = np.load(d / "phi.npy")
    area = np.load(d / "area.npy")
    assert phi.shape == area.shape == (4194, N_LEVELS)
    ax = np.load(d / "axial.npy", mmap_mode="r")
    assert ax.shape == (4194, N_LEVELS, 30, 25), ax.shape
    ax = np.asarray(ax)[idx]
    sax = np.load(d / "scalar_axial.npy")
    assert sax.shape == (4194, 30, 25)
    rad = np.load(d / "radial.npy")
    assert rad.shape == (4194, N_LEVELS, 60)
    rad = rad[idx]
    drop0 = h == "h0.2"  # Apaar, 6 Dec 2026: radial node 0 dropped at h = 0.2 (design §9 item 4)
    if drop0:
        rad = rad[:, :, 1:]
    f = {
        "G": np.ascontiguousarray(np.hstack([phi[idx], area[idx]])),
        "Gphi": np.ascontiguousarray(phi[idx]),
        "Tb": np.ascontiguousarray(ax[:, 0].reshape(n, -1)),
        "Td": np.ascontiguousarray(ax[:, 1:].reshape(n, -1)),
        "Ts": np.ascontiguousarray(sax[idx].reshape(n, -1)),
        "Tb_r": np.ascontiguousarray(rad[:, 0]),
        "Td_r": np.ascontiguousarray(rad[:, 1:].reshape(n, -1)),
    }
    del ax
    for k, v in f.items():
        assert v.dtype == np.float64 and np.isfinite(v).all(), k
    rec = {"folder": str(d.relative_to(WORKSPACE)), "rows_joined": n, "radial_node0_dropped": drop0,
           "columns": {k: int(v.shape[1]) for k, v in f.items()},
           "first_ids_phase1_order": p_ids[:3], "first_ids_joined": list(ids[:3])}
    return f, rec


def hypo_rows(ids, kind):
    """§9.5: hypothetical structures only, also without h8184719 (a5's sensitivity rows)."""
    keep = [i for i, s in enumerate(ids) if kind[i] == "pcod" and s not in a5.SENSITIVITY_ALSO_EXCLUDED]
    return np.array(keep)


def ads_labels(ids, kind):
    """§10: id -> each adsorption target (nan where missing). Reads Simon's files through zeoscreen."""
    sys.path.insert(0, str(ZEOSCREEN_SRC))
    from zeoscreen import labels as zl
    table = zl.label_table()
    out = {}
    hyp = [s for i, s in enumerate(ids) if kind[i] == "pcod"]
    missing = [s for s in hyp if s not in table]
    assert not missing, f"hypothetical rows without Simon labels: {missing[:5]}"
    for t in ADS_TARGETS:
        v = np.full(len(ids), np.nan)
        for i, s in enumerate(ids):
            if kind[i] != "pcod":
                continue
            r = table[s]
            if t == "log10_henry":
                kh = r["kh_mol_kg_pa"]
                v[i] = math.log10(kh) if (math.isfinite(kh) and kh > 0) else np.nan
            else:
                v[i] = r[t]
        out[t] = v
    src = {"labels.py": provenance.sha256(ZEOSCREEN_SRC / "zeoscreen" / "labels.py")}
    for fn in ("all_henry_patched.out", "avg_isotherms.out", "pressures.txt"):
        src[f"data/raw/simon_methane/{fn}"] = provenance.sha256(zl.simon_dir() / fn)
    return out, src


# ----------------------------------------------------------------------------------------------
# principal components and design matrices
# ----------------------------------------------------------------------------------------------

def block_scale_td(x_tr, x_te):
    """§9.2: each level's 750 columns divided by the root of their total variance on the training fold."""
    n_lv = N_LEVELS - 1
    w = x_tr.shape[1] // n_lv
    assert w * n_lv == x_tr.shape[1]
    a, b, zero = x_tr.copy(), x_te.copy(), 0
    for lv in range(n_lv):
        sl = slice(lv * w, (lv + 1) * w)
        tv = float(x_tr[:, sl].var(axis=0).sum())
        if tv > 0:
            a[:, sl] /= math.sqrt(tv)
            b[:, sl] /= math.sqrt(tv)
        else:
            zero += 1
    return a, b, zero


def pc_scores(x, tr, te, k, scale=False):
    """PCA(n_components=k, svd_solver='full') on the training rows only (centred, unscaled)."""
    from sklearn.decomposition import PCA
    x_tr, x_te = x[tr], x[te]
    zero = None
    if scale:
        x_tr, x_te, zero = block_scale_td(x_tr, x_te)
    pca = PCA(n_components=k, svd_solver="full").fit(x_tr)
    return pca.transform(x_tr), pca.transform(x_te), [float(v) for v in pca.explained_variance_ratio_], zero


def pc_source(blk, k):
    return ("Tb", 2 * k) if blk == "Tb20" else (blk, k)


def design_new(set_name, v, a5b, feats, pcs, tr, te):
    a, b = [], []
    for blk in NEW_SETS[set_name]:
        if blk in ("A", "S", "W0"):
            a.append(a5b[blk][tr])
            b.append(a5b[blk][te])
        elif blk == "Wc":
            a.append(a5b["W1x"][tr])
            b.append(a5b["W1x"][te])
        elif blk == "H":
            a.append(pcs["H"][0])
            b.append(pcs["H"][1])
        elif blk == "G":
            g = feats[v["g"]]
            a.append(g[tr])
            b.append(g[te])
        else:
            src, k = pc_source(blk, v["k"])
            assert k <= KMAX[src]
            a.append(pcs[src][0][:, :k])
            b.append(pcs[src][1][:, :k])
    return np.hstack(a), np.hstack(b)


# worker state, set in the parent before the pool forks
_W: dict = {}


def _fit_task(args):
    """One fold of one PCA group: fit every set of every variant in `variants`."""
    group, variants, r, f, tr, te = args
    a5b, y = _W["a5b"], _W["y"]
    v0 = VARIANTS[variants[0]]
    feats = _W["feat"][v0["feat"]]
    t_task = time.time()
    sets_by_v = {v: sets_to_fit(v) for v in variants}
    need = set()
    for v, ss in sets_by_v.items():
        for s in ss:
            for blk in NEW_SETS.get(s, []):
                if blk in PC_BLOCKS or blk == "Tb20":
                    need.add(pc_source(blk, 1)[0])
    pcs, pca_log = {}, {}
    if any(s in NEW_SETS for ss in sets_by_v.values() for s in ss):
        t0 = time.process_time()
        hs = pc_scores(a5b["H"], tr, te, a5.N_PCA)
        pcs["H"] = hs[:2]
        pca_log["H"] = {"cpu_s": round(time.process_time() - t0, 2), "evr": hs[2]}
    for blk in sorted(need):
        t0 = time.process_time()
        s_tr, s_te, evr, zero = pc_scores(feats[blk], tr, te, KMAX[blk], scale=(blk == "Td" and v0["scaled"]))
        pcs[blk] = (s_tr, s_te)
        pca_log[blk] = {"cpu_s": round(time.process_time() - t0, 2), "evr": evr, "levels_zero_variance": zero}
    rows, preds = [], {}
    for v in variants:
        for s in sets_by_v[v]:
            if s in NEW_SETS:
                xtr, xte = design_new(s, VARIANTS[v], a5b, feats, pcs, tr, te)
            else:
                xtr, xte = a5.design(s, a5b, tr, te)
            n_const = int((xtr.std(axis=0) == 0).sum())
            for m in MODELS:
                t0 = time.process_time()
                p, alpha = a5.fit_predict(m, xtr, y[tr], xte, 1000 * r + f)
                rows.append({"variant": v, "repeat": r, "fold": f, "set": s, "model": m, "n_train": len(tr),
                             "n_test": len(te), "n_cols": xtr.shape[1], "n_const_cols": n_const,
                             **a5.metrics(y[te], p), "alpha": alpha,
                             "cpu_s": round(time.process_time() - t0, 3)})
                preds[f"{v}|{s}|{m}"] = p
    return {"group": group, "variants": variants, "repeat": r, "fold": f, "rows": rows, "pca": pca_log,
            "wall_s": round(time.time() - t_task, 1), "pid": os.getpid()}, preds, te


def _control2_task(args):
    """§12 control 2 (label-free): ridge from one new block alone to Vacc and our pld, repeat 0's folds."""
    h, blk, shuffled, f, tr, te = args
    a5b = _W["a5b"]
    x = _W["feat"][h][blk]
    if shuffled:
        x = x[np.random.default_rng(0).permutation(x.shape[0])]
    if blk == "G":
        xtr, xte = x[tr], x[te]
    else:
        s_tr, s_te, _, _ = pc_scores(x, tr, te, KMAX[blk])
        xtr, xte = s_tr[:, :CONTROL2_K], s_te[:, :CONTROL2_K]
    out = []
    targets = {"Vacc": a5b["W0"][:, a5.W0_COLS.index("Vacc")], "pld": a5b["pld"]}
    for t in CONTROL2_TARGETS:
        p, alpha = a5.fit_predict("ridge", xtr, targets[t][tr], xte, None)
        out.append({"features": h, "block": blk, "rows_shuffled": shuffled, "fold": f, "target": t,
                    "n_cols": xtr.shape[1], **a5.metrics(targets[t][te], p), "alpha": alpha})
    return out


# ----------------------------------------------------------------------------------------------
# the test (§8)
# ----------------------------------------------------------------------------------------------

def paired_stats(rows_x, rows_y, metric):
    from scipy.stats import t as tdist
    kx = {(r["repeat"], r["fold"]): r[metric] for r in rows_x}
    ky = {(r["repeat"], r["fold"]): r[metric] for r in rows_y}
    assert kx and kx.keys() == ky.keys(), "the two sets were not fitted on the same folds"
    d = np.array([kx[k] - ky[k] for k in sorted(kx)])
    n = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    se = sd * math.sqrt(1 / n + NB_TEST_TRAIN)
    tcrit = T_CRIT_49 if n == 50 else float(tdist.ppf(0.975, n - 1))
    if se > 0:
        p = float(2 * tdist.sf(abs(mean / se), n - 1))
    else:
        p = 1.0 if mean == 0 else 0.0
    return {"mean": mean, "sd": sd, "se": se, "lo": mean - tcrit * se, "hi": mean + tcrit * se,
            "n_pos": int((d > 0).sum()), "n_neg": int((d < 0).sum()), "n": n, "p": p, "t_crit": tcrit}


def holm(ps):
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def verdict(mean, p_adj):
    if p_adj < HOLM_ALPHA:
        return "ahead" if mean > 0 else "behind"
    return "not separated"


# ----------------------------------------------------------------------------------------------
# output helpers
# ----------------------------------------------------------------------------------------------

def write_csv(path, rows):
    rows = list(rows)
    keys = list(rows[0])
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


read_csv = a5.read_csv


def sort_rows(rows):
    return sorted(rows, key=lambda d: (d["repeat"], d["fold"], ALL_SETS.index(d["set"]), MODELS.index(d["model"])))


def script_sha():
    return provenance.sha256(Path(__file__).resolve())


class Ctx:
    def __init__(self, out, procs, shuffle, quick, log, a5_ref, variants):
        self.out, self.procs, self.shuffle, self.quick, self.log = out, procs, shuffle, quick, log
        self.a5_ref, self.sens_variants = a5_ref, variants
        self.n_repeats = 1 if quick else a5.N_REPEATS
        self.n_folds = 3 if quick else a5.N_FOLDS
        self._data, self._feat = None, {}
        self.records = {}

    def data(self):
        """(ids, a5 blocks, y). y is shuffled before anything else when --shuffle-label is given."""
        if self._data is None:
            ids, blocks, _profiles, _checks = a5.load_data()
            y = blocks["y"].copy()
            blocks = {k: v for k, v in blocks.items() if k != "y"}  # workers see only the (shuffled) y below
            if self.shuffle is not None:
                y = np.random.default_rng(self.shuffle).permutation(y)
                self.log(f"DEBUG: label shuffled with seed {self.shuffle}; no real result is computed")
            self._data = (ids, blocks, y)
            self.F, self.records["master_split"] = master_split(ids)
            self.log(f"master split {MASTER_SPLIT.name} (SHA-256 {self.records['master_split']['sha256'][:16]}): "
                     f"equals a5_linkage.folds(n, 5, 10) and E-transport's folds.csv")
        return self._data

    def feat(self, h):
        if h not in self._feat:
            ids, _, _ = self.data()
            t0 = time.time()
            self._feat[h], rec = load_features(ids, h)
            self.records[f"join_{h}"] = rec
            self.log(f"features {h}: joined by id, {rec['rows_joined']} rows, columns {rec['columns']} "
                     f"({time.time() - t0:.0f} s)")
        return self._feat[h]

    def split(self, idx, name, n_repeats=None):
        """The master split restricted to rows idx, checked by id and recorded under `name`."""
        ids, _, _ = self.data()
        fl = master_folds(self.F, idx, self.n_repeats if n_repeats is None else n_repeats, self.n_folds)
        rec = split_check(ids, idx, fl, complete=not self.quick)
        self.records.setdefault("split_check", {})[name] = rec
        sc = self.out / "split_check.json"
        allrec = json.load(open(sc)) if sc.exists() else {}
        allrec[name] = rec
        json.dump(allrec, open(sc, "w"), indent=1)
        self.log(f"split {name}: {rec['rows']} rows, {rec['folds']} folds, test sizes {rec['test_size_min']}-"
                 f"{rec['test_size_max']}, test/train {rec['test_train_ratio_min']:.4f}-{rec['test_train_ratio_max']:.4f}; "
                 f"every test fold equals the master's: {rec['all_equal_master']}")
        return fl


MASTER_COLS = [f"fold_r{r}" for r in range(a5.N_REPEATS)]


def read_master():
    rows = list(csv.DictReader(open(MASTER_SPLIT, newline="")))
    assert rows and list(rows[0]) == ["id"] + MASTER_COLS, "master split: wrong columns"
    m = {r["id"]: [int(r[c]) for c in MASTER_COLS] for r in rows}
    assert len(m) == len(rows), "master split: duplicate ids"
    return m


def master_split(ids):
    """§3 (amended 6 Dec): load the master split and assert it equals the regenerated a5_linkage.folds(n, 5, 10)
    and E-transport's stored folds.csv, joining by id. Returns F (n x 5, rows in `ids` order) and a record."""
    m = read_master()
    assert set(m) == set(ids) and len(m) == len(ids), "master split: ids differ from E-mks's rows"
    F = np.array([m[s] for s in ids])
    assert F.min() == 0 and F.max() == a5.N_FOLDS - 1
    regen = np.full_like(F, -1)
    for r, f, tr, te in a5.folds(len(ids), a5.N_REPEATS, a5.N_FOLDS):
        regen[te, r] = f
    assert (regen == F).all(), "master split differs from a5_linkage.folds(n, 5, 10)"
    stored = {r["id"]: [int(r[c]) for c in MASTER_COLS] for r in csv.DictReader(open(A5_OUT / "folds.csv", newline=""))}
    assert set(stored) == set(ids) and all(stored[s] == m[s] for s in ids), "master split differs from folds.csv"
    return F, {"file": str(MASTER_SPLIT.relative_to(WORKSPACE)), "sha256": provenance.sha256(MASTER_SPLIT),
               "rows": len(ids), "equal_regenerated_a5_folds": True, "equal_e_transport_folds_csv": True,
               "e_transport_folds_csv_sha256": provenance.sha256(A5_OUT / "folds.csv")}


def master_folds(F, idx, n_repeats, n_folds):
    """The master split restricted to rows idx: [(repeat, fold, train, test)], global row indices, ascending."""
    idx = np.asarray(idx)
    assert idx.ndim == 1 and (np.diff(idx) > 0).all(), "rows must be ascending and unique"
    return [(r, f, idx[F[idx, r] != f], idx[F[idx, r] == f]) for r in range(n_repeats) for f in range(n_folds)]


def split_check(ids, idx, fl, complete=True):
    """Assert, joining by id against the master file itself, that every structure's test fold in `fl` is its
    master fold, that train and test partition the run's rows, and (complete runs) that each structure is tested
    once per repeat. Raises AssertionError otherwise. Returns sizes and test-to-training ratios."""
    m = read_master()
    rows = set(int(i) for i in idx)
    seen = {}
    for r, f, tr, te in fl:
        assert set(map(int, tr)).isdisjoint(map(int, te)), "train and test overlap"
        assert set(map(int, tr)) | set(map(int, te)) == rows, "train + test is not the run's rows"
        for i in te:
            assert m[ids[i]][r] == f, f"{ids[i]}: test fold {f} in repeat {r}, master {m[ids[i]][r]}"
            assert (r, int(i)) not in seen, "tested twice in one repeat"
            seen[(r, int(i))] = f
        for i in tr:
            assert m[ids[i]][r] != f, f"{ids[i]} trains in its own master fold"
    reps = sorted({r for r, _, _, _ in fl})
    if complete:
        assert len(seen) == len(rows) * len(reps), "some structure is never tested in a repeat"
    te_sizes = [len(te) for _, _, _, te in fl]
    ratios = [len(te) / len(tr) for _, _, tr, te in fl]
    return {"rows": len(rows), "repeats": len(reps), "folds": len(fl), "test_size_min": min(te_sizes),
            "test_size_max": max(te_sizes), "test_train_ratio_min": min(ratios), "test_train_ratio_max": max(ratios),
            "test_train_ratio_mean": float(np.mean(ratios)), "nb_ratio_used": NB_TEST_TRAIN,
            "all_equal_master": True, "complete": complete, "master_sha256": provenance.sha256(MASTER_SPLIT)}


def write_folds_file(path, ids, idx, F, n_repeats):
    """The master split restricted to the run's rows, as a file (id, fold_r0, ...)."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id"] + MASTER_COLS[:n_repeats])
        for i in idx:
            w.writerow([ids[i]] + F[i, :n_repeats].tolist())


# ----------------------------------------------------------------------------------------------
# steps
# ----------------------------------------------------------------------------------------------

def step_reproduce(ctx):
    """§12: refit A, B, C1, W0, W1 and compare every row with E-transport's regression_folds.csv (1e-9).
    With --shuffle-label the reference is a5_linkage.py's own shuffled run (--a5-ref)."""
    ids, a5b, y = ctx.data()
    fl = ctx.split(np.arange(len(y)), "reproduce")
    ref_dir = ctx.a5_ref
    rows = _run_pool(ctx, y, {"a5b": a5b, "feat": {}}, [("repro", ["repro"], r, f, tr, te) for r, f, tr, te in fl],
                     task=_repro_task)
    rows = sort_rows([x for res in rows for x in res])
    write_csv(ctx.out / "reproduction_folds.csv", rows)
    res = {"master_split": ctx.records["master_split"], "n_rows": len(rows), "reference": None}
    if ref_dir is not None and (ref_dir / "regression_folds.csv").exists():
        ref = {(r["repeat"], r["fold"], r["set"], r["model"]): r for r in read_csv(ref_dir / "regression_folds.csv")}
        worst = {k: 0.0 for k in ("r2", "mae", "top5", "alpha")}
        missing = 0
        for r in rows:
            q = ref.get((r["repeat"], r["fold"], r["set"], r["model"]))
            if q is None:
                missing += 1
                continue
            assert q["n_train"] == r["n_train"] and q["n_test"] == r["n_test"]
            for k in ("r2", "mae", "top5"):
                worst[k] = max(worst[k], abs(q[k] - r[k]))
            if r["alpha"] is not None:
                worst["alpha"] = max(worst["alpha"], abs(q["alpha"] - r["alpha"]) / q["alpha"])
        ok = missing == 0 and max(worst["r2"], worst["mae"], worst["top5"]) <= 1e-9
        res["reference"] = {"dir": str(ref_dir), "rows_missing": missing, "max_abs_diff": worst,
                            "equal_within_1e-9": ok}
        ctx.log(f"reproduce: against {ref_dir}: max |diff| {worst}; missing {missing}; equal within 1e-9: {ok}")
    else:
        ok = None
        ctx.log(f"reproduce: no reference regression_folds.csv in {ref_dir}; comparison not made")
    json.dump(res, open(ctx.out / "reproduction_check.json", "w"), indent=1)
    if ok is False:
        sys.exit("reproduction check FAILED: stop (design §12)")


def _repro_task(args):
    _, _, r, f, tr, te = args
    a5b, y = _W["a5b"], _W["y"]
    out = []
    for s in OLD_SETS:
        xtr, xte = a5.design(s, a5b, tr, te)
        for m in MODELS:
            p, alpha = a5.fit_predict(m, xtr, y[tr], xte, 1000 * r + f)
            out.append({"repeat": r, "fold": f, "set": s, "model": m, "n_train": len(tr), "n_test": len(te),
                        **a5.metrics(y[te], p), "alpha": alpha})
    return out


def _run_pool(ctx, y, state, tasks, task):
    """Run tasks on ctx.procs forked workers (the arrays are inherited, not pickled)."""
    _W.clear()
    _W.update(state)
    _W["y"] = y
    out = []
    with ProcessPoolExecutor(ctx.procs, mp_context=mp.get_context("fork")) as ex:
        for res in ex.map(task, tasks):
            out.append(res)
    return out


def run_variants(ctx, variants, y, rows_all, a5b, tag_prefix="", label="diffusion"):
    """Fit every set of each variant on its folds, one task per (PCA group, repeat, fold); resumable."""
    ids, _, _ = ctx.data()
    feats = {}
    for v in variants:
        feats.setdefault(VARIANTS[v]["feat"], ctx.feat(VARIANTS[v]["feat"]))
    rows_idx = {"all": rows_all}
    if any(VARIANTS[v]["rows"] == "hypo" for v in variants):
        rows_idx["hypo"] = np.intersect1d(rows_all, hypo_rows(ids, a5b["kind"]))
    groups = {}
    for v in variants:
        groups.setdefault(VARIANTS[v]["group"], []).append(v)
    parts = ctx.out / "parts"
    parts.mkdir(exist_ok=True)
    fp = {"script_sha256": script_sha(), "shuffle": ctx.shuffle, "quick": ctx.quick, "label": label,
          "kmax": KMAX, "master_split_sha256": provenance.sha256(MASTER_SPLIT)}
    tasks, done = [], []
    fold_lists = {}
    for g, vs in groups.items():
        idx = rows_idx[VARIANTS[vs[0]]["rows"]]
        fl = ctx.split(idx, f"{tag_prefix}{label}:{g}")  # global indices, the master's folds
        fold_lists[g] = (idx, fl)
        for r, f, tr, te in fl:
            pth = parts / f"{tag_prefix}{g}_{'+'.join(vs)}_r{r}_f{f}"
            if (pth.with_suffix(".json")).exists() and (pth.with_suffix(".npz")).exists():
                rec = json.load(open(pth.with_suffix(".json")))
                if rec["fingerprint"] == fp:
                    done.append(rec)
                    continue
            tasks.append((g, vs, r, f, tr, te))
    ctx.log(f"{tag_prefix or ''}fit {label}: variants {variants}; {len(tasks)} tasks to run, {len(done)} resumed "
            f"from parts/; rows {[len(rows_idx[VARIANTS[vs[0]]['rows']]) for vs in groups.values()]}")
    t0 = time.time()
    _W.clear()
    _W.update({"a5b": a5b, "feat": feats, "y": y})
    tasks.sort(key=lambda t: (t[0] == "hypo", t[2], t[3]))
    with ProcessPoolExecutor(ctx.procs, mp_context=mp.get_context("fork")) as ex:
        futs = [ex.submit(_fit_task, t) for t in tasks]
        for i, fu in enumerate(as_completed(futs)):
            rec, preds, te = fu.result()
            pth = parts / f"{tag_prefix}{rec['group']}_{'+'.join(rec['variants'])}_r{rec['repeat']}_f{rec['fold']}"
            np.savez(str(pth) + ".tmp.npz", te=te, **{k: v for k, v in preds.items()})
            os.replace(str(pth) + ".tmp.npz", pth.with_suffix(".npz"))
            rec["fingerprint"] = fp
            json.dump(rec, open(str(pth) + ".tmp.json", "w"))
            os.replace(str(pth) + ".tmp.json", pth.with_suffix(".json"))
            done.append(rec)
            if (i + 1) % max(1, len(tasks) // 20) == 0 or i + 1 == len(tasks):
                ctx.log(f"  {i + 1}/{len(tasks)} tasks in {time.time() - t0:.0f} s (last: {rec['group']} "
                        f"r{rec['repeat']} f{rec['fold']}, {rec['wall_s']} s)")
    wall = time.time() - t0
    # the test rows each worker actually used (saved in its part) are the master's, fold by fold
    te_of = {(g, r, f): te for g, (idx, fl) in fold_lists.items() for r, f, tr, te in fl}
    for rec in done:
        z = np.load(parts / f"{tag_prefix}{rec['group']}_{'+'.join(rec['variants'])}_r{rec['repeat']}_f{rec['fold']}.npz")
        te = te_of[(rec["group"], rec["repeat"], rec["fold"])]
        assert np.array_equal(z["te"], te), "a part's test rows differ from the master split"
        assert all(x["n_test"] == len(te) for x in rec["rows"])
    # assemble per variant
    out = {}
    for v in variants:
        rows = sort_rows([x for rec in done for x in rec["rows"] if x["variant"] == v])
        n_exp = len(sets_to_fit(v)) * len(MODELS) * len(fold_lists[VARIANTS[v]["group"]][1])
        assert len(rows) == n_exp, (v, len(rows), n_exp)
        if v == "main":
            for r in rows:
                assert r["n_cols"] == N_COLS_MAIN[r["set"]], (r["set"], r["n_cols"])
        name = f"{tag_prefix}regression_folds.csv" if v == "main" else f"{tag_prefix}sensitivity_{v}_folds.csv"
        write_csv(ctx.out / name, rows)
        out[v] = rows
    pca_rows = [{"group": rec["group"], "repeat": rec["repeat"], "fold": rec["fold"], "block": b,
                 "cpu_s": pl["cpu_s"], "evr_first10": round(sum(pl["evr"][:10]), 6),
                 "evr_first_k": round(sum(pl["evr"][:VARIANTS[rec['variants'][0]]["k"]]), 6),
                 "levels_zero_variance": pl.get("levels_zero_variance")}
                for rec in done for b, pl in rec["pca"].items()]
    if pca_rows:
        write_csv(ctx.out / f"{tag_prefix}pca_log_{'_'.join(groups)}.csv", pca_rows)
    task_rows = [{"group": rec["group"], "variants": "+".join(rec["variants"]), "repeat": rec["repeat"],
                  "fold": rec["fold"], "wall_s": rec["wall_s"]} for rec in done]
    write_csv(ctx.out / f"{tag_prefix}task_times_{'_'.join(groups)}.csv", task_rows)
    # main's out-of-fold predictions (sensitivity run 6) and the hypothetical subset's ids and folds
    for g, (idx, fl) in fold_lists.items():
        vs = groups[g]
        if "main" in vs:
            keys = [(r, s, m) for r in range(ctx.n_repeats) for s in ALL_SETS for m in MODELS]
            oof = {k: np.full(len(y), np.nan) for k in keys}
            tested = np.zeros(len(y), bool)
            for r, f, tr, te in fl:
                z = np.load(parts / f"{tag_prefix}{g}_{'+'.join(vs)}_r{r}_f{f}.npz")
                assert (z["te"] == te).all(), "stored test rows differ from the master's"
                tested[te] = True
                for s in ALL_SETS:
                    for m in MODELS:
                        oof[(r, s, m)][te] = z[f"main|{s}|{m}"]
            rows_t = idx[tested[idx]]  # every row of the run, except with --quick (3 folds only)
            assert ctx.quick or len(rows_t) == len(idx)
            with open(ctx.out / f"{tag_prefix}regression_oof_predictions.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["id", "y"] + [f"r{r}_{s}_{m}" for r, s, m in keys])
                for i in rows_t:
                    w.writerow([ids[i], repr(float(y[i]))] + [repr(float(oof[k][i])) for k in keys])
            pooled = []
            for (r, s, m), p in oof.items():
                assert np.isfinite(p[rows_t]).all()
                pooled.append({"repeat": r, "set": s, "model": m, "n": len(rows_t),
                               **a5.metrics(y[rows_t], p[rows_t])})
            write_csv(ctx.out / f"{tag_prefix}regression_pooled_oof.csv", pooled)
        if g == "hypo":
            (ctx.out / f"{tag_prefix}sensitivity_hypo_ids.txt").write_text("\n".join(ids[i] for i in idx) + "\n")
            write_folds_file(ctx.out / f"{tag_prefix}sensitivity_hypo_split.csv", ids, idx, ctx.F, ctx.n_repeats)
    ctx.log(f"{tag_prefix}fit {label}: {sum(len(v) for v in out.values())} fits in {wall:.0f} s wall")
    return out, wall


def step_regress(ctx, variants=("main",)):
    ids, a5b, y = ctx.data()
    write_folds_file(ctx.out / "folds.csv", ids, np.arange(len(y)), ctx.F, ctx.n_repeats)
    out, wall = run_variants(ctx, list(variants), y, np.arange(len(y)), a5b)
    ctx.records.setdefault("fit_wall_s", {})["+".join(variants)] = round(wall, 1)
    if "main" in out and (ctx.out / "reproduction_folds.csv").exists():
        rep = {(r["repeat"], r["fold"], r["set"], r["model"]): r for r in read_csv(ctx.out / "reproduction_folds.csv")}
        worst = 0.0
        for r in out["main"]:
            q = rep.get((r["repeat"], r["fold"], r["set"], r["model"]))
            if q is not None:
                worst = max(worst, *(abs(q[k] - r[k]) for k in METRICS))
        ctx.log(f"regress: main run's A-W1 rows against the reproduction step: max |diff| {worst:.1e}")
        assert worst <= 1e-12, worst


def step_sensitivity(ctx):
    ids, a5b, y = ctx.data()
    vs = list(ctx.sens_variants)
    out, wall = run_variants(ctx, vs, y, np.arange(len(y)), a5b)
    ctx.records.setdefault("fit_wall_s", {})["+".join(vs)] = round(wall, 1)


def step_fit(ctx):
    """`all`: the main run and every sensitivity run in one pass (shared principal components)."""
    step_regress(ctx, variants=("main",) + tuple(ctx.sens_variants))


def step_control2(ctx):
    ids, a5b, y = ctx.data()
    fl = ctx.split(np.arange(len(y)), "control2", n_repeats=1)  # repeat 0's folds of the master split
    rows = []
    t0 = time.time()
    for h in ("h0.1", "h0.2"):
        feats = ctx.feat(h)
        tasks = [(h, b, sh, f, tr, te) for b in CONTROL2_BLOCKS for sh in (False, True) for r, f, tr, te in fl]
        tasks.sort(key=lambda t: t[1] != "Td")
        _W.clear()
        _W.update({"a5b": a5b, "feat": {h: feats}})
        with ProcessPoolExecutor(ctx.procs, mp_context=mp.get_context("fork")) as ex:
            for res in ex.map(_control2_task, tasks):
                rows += res
    write_csv(ctx.out / "control2_folds.csv", rows)
    summ = []
    for h in ("h0.1", "h0.2"):
        for b in CONTROL2_BLOCKS:
            row = {"features": h, "block": b}
            for t in CONTROL2_TARGETS:
                for sh in (False, True):
                    v = [r["r2"] for r in rows if r["features"] == h and r["block"] == b and r["target"] == t
                         and r["rows_shuffled"] == sh]
                    tag = f"{t}_{'shuffled' if sh else 'joined'}"
                    row[f"{tag}_r2_mean"] = float(np.mean(v))
                    row[f"{tag}_r2_min"] = float(np.min(v))
                    row[f"{tag}_r2_max"] = float(np.max(v))
            row["n_cols"] = next(r["n_cols"] for r in rows if r["features"] == h and r["block"] == b)
            row["pass_vacc_gt_0.5"] = row["Vacc_joined_r2_mean"] > 0.5
            row["pass_shuffled_le_0.05"] = row["Vacc_shuffled_r2_mean"] <= 0.05
            summ.append(row)
    write_csv(ctx.out / "control2.csv", summ)
    main = [s for s in summ if s["features"] == "h0.1"]
    ok = all(s["pass_vacc_gt_0.5"] and s["pass_shuffled_le_0.05"] for s in main)
    ctx.records["control2"] = {"pass_h0.1_as_designed": ok,
                               "pass_h0.2_extra": all(s["pass_vacc_gt_0.5"] and s["pass_shuffled_le_0.05"]
                                                      for s in summ if s["features"] == "h0.2")}
    json.dump({"pass": ok, "rows": summ}, open(ctx.out / "control2.json", "w"), indent=1)
    ctx.log(f"control2: {len(rows)} fits in {time.time() - t0:.0f} s; pass (h = 0.1, as designed): {ok}")
    for s in summ:
        ctx.log(f"  {s['features']} {s['block']:5s} Vacc R² {s['Vacc_joined_r2_mean']:.3f} "
                f"(shuffled {s['Vacc_shuffled_r2_mean']:.3f}); pld R² {s['pld_joined_r2_mean']:.3f} "
                f"(shuffled {s['pld_shuffled_r2_mean']:.3f})")
    if not ok:
        sys.exit("control 2 FAILED for a block: stop and check the join (design §12)")


# ----------------------------------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------------------------------

def headline(rows, sets):
    out = []
    for m in MODELS:
        for s in sets:
            rr = [r for r in rows if r["set"] == s and r["model"] == m]
            if not rr:
                continue
            row = {"set": s, "model": m, "n_cols": rr[0]["n_cols"] if "n_cols" in rr[0] else None}
            for met in METRICS:
                st = a5._rep_stats(rr, None, met)
                row |= {f"{met}_mean": st["mean"], f"{met}_sd_repeats": st["sd_repeats"],
                        f"{met}_sd_folds": st["sd_folds"]}
            row["n_folds"] = len(rr)
            row["n_const_cols_max"] = max(r.get("n_const_cols") or 0 for r in rr)
            out.append(row)
    return out


def compare(rows, pairs, kind):
    sel = lambda s, m: [r for r in rows if r["set"] == s and r["model"] == m]  # noqa: E731
    out = []
    for m in MODELS:
        for name, (x, z) in pairs:
            for met in METRICS:
                st = paired_stats(sel(x, m), sel(z, m), met)
                row = {"kind": kind, "name": name, "model": m, "x": x, "y": z, "metric": met, **st}
                if met == "top5":
                    row["inside_top5_margin"] = -TOP5_MARGIN < st["lo"] and st["hi"] < TOP5_MARGIN
                out.append(row)
    return out


def rule_table(rows, with_verdict=True):
    comp = compare(rows, list(RULES.items()), "rule")
    verdicts = {}
    for m in MODELS:
        r2 = [c for c in comp if c["model"] == m and c["metric"] == "r2"]
        adj = holm([c["p"] for c in r2])
        for c, a in zip(r2, adj):
            c["p_holm"] = a
            if with_verdict:
                c["verdict"] = verdict(c["mean"], a)
                if c["name"] in RULE_MET_IF_AHEAD:
                    c["rule_met"] = c["verdict"] == "ahead"
                if c["name"] == "R4":
                    c["equivalent_within_margin"] = -R4_MARGIN < c["lo"] and c["hi"] < R4_MARGIN
                verdicts[f"{c['name']}[{m}]"] = c["verdict"]
    return comp, verdicts


def merged_variant_rows(main_rows, var_rows, v):
    """A variant's own fits plus main's fits for the sets the variant does not change (same rows, folds)."""
    if VARIANTS[v]["rows"] != "all":
        return var_rows
    own = {r["set"] for r in var_rows}
    return var_rows + [r for r in main_rows if r["set"] not in own]


def pooled_comparisons(pooled):
    """Sensitivity run 6: per-repeat pooled out-of-fold metrics; paired over the repeats (no interval: §9.6
    does not define one for 5 values; reported as mean, range and positive repeats)."""
    out = []
    pairs = list(RULES.items()) + [(f"§7:{x} vs {z}", (x, z)) for x, z in COMPARISONS]
    for m in MODELS:
        for name, (x, z) in pairs:
            for met in METRICS:
                kx = {r["repeat"]: r[met] for r in pooled if r["set"] == x and r["model"] == m}
                kz = {r["repeat"]: r[met] for r in pooled if r["set"] == z and r["model"] == m}
                d = np.array([kx[k] - kz[k] for k in sorted(kx)])
                out.append({"name": name, "model": m, "x": x, "y": z, "metric": met, "mean": float(d.mean()),
                            "min": float(d.min()), "max": float(d.max()), "n_pos": int((d > 0).sum()),
                            "n_repeats": len(d)})
    return out


def f3(v, nd=3):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def md_headline(rows):
    lines = ["| Set | Model | Columns | R² | MAE | Top-5% |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['set']} | {r['model']} | {r['n_cols']} | {f3(r['r2_mean'])} ± {f3(r['r2_sd_repeats'])} | "
                     f"{f3(r['mae_mean'])} ± {f3(r['mae_sd_repeats'])} | {100 * r['top5_mean']:.1f}% ± "
                     f"{100 * (r['top5_sd_repeats'] or 0):.1f} |")
    return "\n".join(lines)


def md_compare(comp, metric, verdict_cols=False):
    head = "| Comparison | Model | Mean diff | 95% interval | Positive folds | p |"
    sep = "|---|---|---|---|---|---|"
    if metric == "top5":
        head += " Interval inside ±5 points |"
        sep += "---|"
    if verdict_cols:
        head += " Holm p | Verdict |"
        sep += "---|---|"
    lines = [head, sep]
    for c in comp:
        if c["metric"] != metric:
            continue
        nm = f"{c['name']}: {c['x']} vs {c['y']}" if not c["name"].startswith("§7") else f"{c['x']} vs {c['y']}"
        line = (f"| {nm} | {c['model']} | {c['mean']:+.4f} | [{c['lo']:+.4f}, {c['hi']:+.4f}] | "
                f"{c['n_pos']}/{c['n']} | {c['p']:.2g} |")
        if metric == "top5":
            line += f" {'yes' if c.get('inside_top5_margin') else 'no'} |"
        if verdict_cols:
            v = c.get("verdict", "")
            if c["name"] == "R4" and c.get("equivalent_within_margin"):
                v += " (equivalent within ±0.01)"
            line += f" {c['p_holm']:.2g} | **{v}** |"
        lines.append(line)
    return "\n".join(lines)


def summarise_dir(ctx, d, title, sens=True, controls=True):
    """Tables of §12 for one run folder (diffusion, or one adsorption target)."""
    main = read_csv(d / "regression_folds.csv")
    hl = headline(main, ALL_SETS)
    write_csv(d / "headline.csv", hl)
    rules, verdicts = rule_table(main)
    comps = compare(main, [(f"§7:{x} vs {z}", (x, z)) for x, z in COMPARISONS], "comparison")
    write_csv(d / "rules.csv", rules)
    write_csv(d / "comparisons.csv", comps)
    md = [f"# {title}", ""]
    debug = ctx.shuffle is not None or ctx.quick
    if debug:
        md += [f"**DEBUG RUN: label shuffled with seed {ctx.shuffle}; quick = {ctx.quick}. No real result is "
               f"computed; nothing here is a finding about the label.**", ""]
    rep = d / "reproduction_check.json"
    if rep.exists():
        rj = json.load(open(rep))
        ms = rj["master_split"]
        md += ["## 1. Reproduction check (§12)", "",
               f"- Master split `{ms['file']}` (SHA-256 `{ms['sha256']}`) equals `a5_linkage.folds(n, 5, 10)`: "
               f"{ms['equal_regenerated_a5_folds']}; equals E-transport's `folds.csv`: {ms['equal_e_transport_folds_csv']}",
               f"- Reference: {rj['reference']}", ""]
    scp = d / "split_check.json"
    if scp.exists():
        md += ["## Split check (design §3, amended 6 Dec): every run's test folds against the master split, by id", "",
               "| Run | Rows | Folds | Test size | Test/train ratio (min–max) | Equal to the master |",
               "|---|---|---|---|---|---|"]
        for k, r in json.load(open(scp)).items():
            md.append(f"| {k} | {r['rows']} | {r['folds']} | {r['test_size_min']}–{r['test_size_max']} | "
                      f"{r['test_train_ratio_min']:.4f}–{r['test_train_ratio_max']:.4f} | {r['all_equal_master']} |")
        md += ["", f"The variance correction uses 1/9 = {NB_TEST_TRAIN:.4f} throughout (§3).", ""]
    md += ["## 2. Headline table (mean over repeats of the 10-fold means ± SD over repeat means)", "",
           md_headline(hl), "", "## 3. Rules (§6; R², per model; Holm across the five rules within a model)", "",
           md_compare(rules, "r2", verdict_cols=True), "",
           "## 4. Secondary metrics for the rule pairs (no verdict, no adjustment)", "",
           "Top-5% recovery:", "", md_compare(rules, "top5"), "",
           "Mean absolute error (a positive difference means X has the larger error):", "",
           md_compare(rules, "mae"), "", "## 5. Comparisons of §7 (no verdict)", "", "R²:", "",
           md_compare(comps, "r2"), "", "Top-5%:", "", md_compare(comps, "top5"), "", "MAE:", "",
           md_compare(comps, "mae"), "", "## 6. Secondary sets (§5, sets 16 to 19)", "",
           md_headline([r for r in hl if r["set"] in SECONDARY_SETS]), ""]
    res = {"title": title, "debug": {"shuffle_label": ctx.shuffle, "quick": ctx.quick}, "verdicts": verdicts,
           "rules": rules}
    if sens:
        md += ["## 7. Sensitivity runs (§9; intervals, no verdicts)", ""]
        sens_res = {}
        for v in SENS_VARIANTS:
            p = d / f"sensitivity_{v}_folds.csv"
            if not p.exists():
                md += [f"### {v}: not run", ""]
                continue
            rows = merged_variant_rows(main, read_csv(p), v)
            shl = headline(rows, ALL_SETS)
            srules, _ = rule_table(rows, with_verdict=False)
            scomps = compare(rows, [(f"§7:{x} vs {z}", (x, z)) for x, z in COMPARISONS], "comparison")
            write_csv(d / f"sensitivity_{v}_headline.csv", shl)
            write_csv(d / f"sensitivity_{v}_comparisons.csv", srules + scomps)
            own = sorted({r["set"] for r in read_csv(p)}, key=ALL_SETS.index)
            md += [f"### {v}: {VARIANTS[v]['what']}", "",
                   f"Refitted: {', '.join(own)}. " + ("Other sets: main's fits (same rows and folds; refitting "
                                                     "them gives the same numbers)." if VARIANTS[v]["rows"] == "all"
                                                     else f"Rows: {rows[0]['n_train'] + rows[0]['n_test']}."), "",
                   md_headline([r for r in shl if r["set"] in own]), "", "Rule pairs, R² (no verdict):", "",
                   md_compare(srules, "r2"), "", "§7, R²:", "", md_compare(scomps, "r2"), "",
                   "Rule pairs, top-5%:", "", md_compare(srules, "top5"), ""]
            sens_res[v] = {"rule_pairs_r2": [{k: c[k] for k in ("name", "model", "mean", "lo", "hi", "n_pos")}
                                             for c in srules if c["metric"] == "r2"]}
        pooled_p = d / "regression_pooled_oof.csv"
        if pooled_p.exists():
            pooled = read_csv(pooled_p)
            pc = pooled_comparisons(pooled)
            write_csv(d / "sensitivity_pooled_oof_comparisons.csv", pc)
            md += ["### pooled: §9.6, top-5% on the pooled out-of-fold predictions of each repeat", "",
                   "Per-repeat differences over the 5 repeats: mean, range, positive repeats. **No interval:** §8's "
                   "interval is defined for 50 fold differences, and §9.6 does not say which to use for 5 "
                   "repeat values (open for Apaar at Gate P).", "",
                   "| Comparison | Model | Mean diff (top-5%) | Range | Positive repeats |", "|---|---|---|---|---|"]
            for c in pc:
                if c["metric"] == "top5":
                    md.append(f"| {c['name'].replace('§7:', '')}: {c['x']} vs {c['y']} | {c['model']} | "
                              f"{c['mean']:+.4f} | [{c['min']:+.4f}, {c['max']:+.4f}] | {c['n_pos']}/{c['n_repeats']} |")
            md.append("")
        res["sensitivity"] = sens_res
    if controls:
        c2 = d / "control2.csv"
        md += ["## 8. Controls", ""]
        md += ["Control 1 (shuffled label) is E1's run; its report is in the E1 logbook entry "
               "(`logbook/2026-12-06_mks-E1-build.md`).", ""]
        if c2.exists():
            md += ["Control 2 (label-free wiring; ridge on repeat 0's folds; mean R² over the folds):", "",
                   "| Features | Block | Columns | Vacc R² | Vacc R², rows shuffled | pld R² | pld R², rows shuffled |",
                   "|---|---|---|---|---|---|---|"]
            for r in read_csv(c2):
                md.append(f"| {r['features']} | {r['block']} | {r['n_cols']} | {r['Vacc_joined_r2_mean']:.3f} | "
                          f"{r['Vacc_shuffled_r2_mean']:.3f} | {r['pld_joined_r2_mean']:.3f} | "
                          f"{r['pld_shuffled_r2_mean']:.3f} |")
            md.append("")
    md += ["## Statement of the verdicts", ""]
    sent = []
    for m in MODELS:
        parts = [f"{k.split('[')[0]} {v}" for k, v in verdicts.items() if k.endswith(f"[{m}]")]
        sent.append(f"{'Ridge' if m == 'ridge' else 'Random forest'}: " + "; ".join(parts) + ".")
    md += [(" ".join(sent)) + (" (DEBUG: shuffled label; these words describe noise.)" if debug else ""), ""]
    (d / "README.md").write_text("\n".join(md) + "\n")
    json.dump(res, open(d / "decision_rules.json", "w"), indent=1)
    ctx.log(f"summarise {d.name}: verdicts {verdicts}")
    return res


def step_summarise(ctx):
    summarise_dir(ctx, ctx.out, "E-mks: two-point statistics of pore space and methane diffusion "
                               "(notes/mks_regression_design.md)")


def step_ads(ctx):
    """§10, E-ads: the three adsorption targets, each its own run under the same registration."""
    ids, a5b, _ = ctx.data()
    labels, src = ads_labels(ids, a5b["kind"])
    ctx.records["ads_label_sources_sha256"] = src
    targets = ctx.ads_targets
    for t in targets:
        yt = labels[t]
        idx = np.flatnonzero(np.isfinite(yt))
        assert all(a5b["kind"][i] == "pcod" for i in idx)
        y = np.full(len(ids), np.nan)
        y[idx] = yt[idx]
        if ctx.shuffle is not None:
            y[idx] = np.random.default_rng(ctx.shuffle).permutation(yt[idx])
            ctx.log(f"DEBUG: {t} shuffled within its {len(idx)} rows with seed {ctx.shuffle}")
        d = ctx.out / "ads" / t
        d.mkdir(parents=True, exist_ok=True)
        sub = Ctx(d, ctx.procs, ctx.shuffle, ctx.quick, ctx.log, None, ())
        sub._data, sub._feat, sub.records = ctx._data, ctx._feat, ctx.records
        n_hyp = int(sum(1 for k in a5b["kind"] if k == "pcod"))
        ctx.log(f"ads {t}: {len(idx)} rows (hypothetical rows of E-mks: {n_hyp}; non-finite target: {n_hyp - len(idx)})")
        sub.F = ctx.F
        out, wall = run_variants(sub, ["main"], y, idx, a5b, label=t)
        write_folds_file(d / "folds.csv", ids, idx, ctx.F, ctx.n_repeats)
        ctx.records.setdefault("ads", {})[t] = {"rows": int(len(idx)), "wall_s": round(wall, 1),
                                                "non_finite_dropped": n_hyp - len(idx)}
        (d / "ids.txt").write_text("\n".join(ids[i] for i in idx) + "\n")
        summarise_dir(sub, d, f"E-ads, target {t}: {ADS_TARGETS[t]} ({len(idx)} rows)", sens=False, controls=False)


# ----------------------------------------------------------------------------------------------

def main(argv):
    steps = [a for a in argv if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in argv if a.startswith("--"))
    if not steps:
        sys.exit(__doc__)
    shuffle = int(opts["shuffle-label"]) if "shuffle-label" in opts else None
    quick = "quick" in opts
    # THE GUARD: no real-label run before Gate P
    if shuffle is None:
        why = guard_failure()
        if why:
            sys.exit(f"guard: refusing a real-label run: {why}. Use --shuffle-label=SEED for debugging.")
    out = Path(opts.get("out", DEFAULT_OUT)).resolve()
    if (shuffle is not None or quick) and out.is_relative_to(DERIVED.resolve()):
        sys.exit("--shuffle-label and --quick write only outside data/derived/")
    procs = max(1, min(int(opts.get("procs", 3)), 6))  # at most 6: Apaar, 6 Dec 2026 (E3 on 6 processes)
    head, state = provenance.check_tree(out, allow_dirty=shuffle is not None or quick)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "a")

    def log(msg):
        line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    variants = tuple(opts["variants"].split(",")) if "variants" in opts else SENS_VARIANTS
    assert all(v in SENS_VARIANTS for v in variants), variants
    a5_ref = Path(opts["a5-ref"]).resolve() if "a5-ref" in opts else (A5_OUT if shuffle is None else None)
    ctx = Ctx(out, procs, shuffle, quick, log, a5_ref, variants)
    ctx.ads_targets = tuple(opts["targets"].split(",")) if "targets" in opts else tuple(ADS_TARGETS)
    assert all(t in ADS_TARGETS for t in ctx.ads_targets)
    order = ["reproduce", "fit", "control2", "summarise"]
    todo = order if steps == ["all"] else steps
    log(f"start {todo} at {head[:12]} ({state}); procs {procs}; shuffle {shuffle}; quick {quick}; "
        f"variants {variants}; prereg {PREREG_COMMIT or '(empty)'}")
    t_feat = time.time()
    fsha = feature_sha256()
    log(f"feature SHA-256 computed in {time.time() - t_feat:.0f} s")
    runp = out / "run.json"
    run = json.load(open(runp)) if runp.exists() else {}
    run.setdefault("steps", {})
    run |= {"script": f"code/atomMKS/{Path(__file__).resolve().relative_to(provenance.PKG)}",
            "script_sha256": script_sha(), "atommks_commit": head, "working_tree": state,
            "branch": provenance.git("rev-parse", "--abbrev-ref", "HEAD"),
            "prereg_root_commit": PREREG_COMMIT, "feature_sha256": fsha,
            "feature_sha256_registered": FEATURE_SHA256, "e_transport_inputs_sha256": a5.inputs_record(),
            "versions": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "threadpoolctl")}
            | {"python": sys.version.split()[0]},
            "parameters": {"excluded": a5.EXCLUDED, "n_repeats": ctx.n_repeats, "n_folds": ctx.n_folds,
                           "kfold_seeds": [a5.SEED0 + r for r in range(ctx.n_repeats)], "models": MODELS,
                           "rf": "a5_linkage.fit_predict: RandomForestRegressor() defaults, random_state = "
                                 "1000*repeat + fold, n_jobs=1",
                           "ridge_alphas": [float(a) for a in a5.ALPHAS], "h_pca": a5.N_PCA, "k_main": K_MAIN,
                           "kmax_fitted": KMAX, "sets": {s: ("a5_linkage.design", a5.SETS[s]) for s in OLD_SETS}
                           | NEW_SETS, "rules": RULES, "comparisons": COMPARISONS,
                           "variants": VARIANTS, "test": {"t_crit_49": T_CRIT_49, "nb_test_train": NB_TEST_TRAIN,
                                                          "holm_alpha": HOLM_ALPHA, "r4_margin": R4_MARGIN,
                                                          "top5_margin": TOP5_MARGIN},
                           "control2": {"blocks": CONTROL2_BLOCKS, "targets": CONTROL2_TARGETS, "k": CONTROL2_K,
                                        "row_shuffle": "np.random.default_rng(0).permutation(n)"}},
            "debug": {"shuffle_label": shuffle, "quick": quick, "a5_ref": str(a5_ref) if a5_ref else None}}
    for s in todo:
        t0 = time.time()
        {"reproduce": step_reproduce, "regress": step_regress, "sensitivity": step_sensitivity,
         "fit": step_fit, "control2": step_control2, "summarise": step_summarise, "ads": step_ads}[s](ctx)
        run["steps"][s] = {"date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "wall_s": round(time.time() - t0, 1), "atommks_commit": head, "procs": procs}
        run["records"] = run.get("records", {}) | ctx.records
        json.dump(run, open(runp, "w"), indent=1, default=str)
    log("done")


if __name__ == "__main__":
    main(sys.argv[1:])
