"""Study 4 (Judgment Pick 4 — Pure-Geometry 2D Slab Quantum & Vibrational Boundary):
922 2D Nanoporous Graphene (NPG) slabs (461 unique pure-C/H templates, 460 harmonic phDOS)
from Kretz & Loncaric (2024/2025).

Key scientific contributions:
  1. Audits and corrects Kretz's published ALIGNN split (76.8% relaxed/unrelaxed twin leakage).
  2. Evaluates pure-geometry 2D slab MKS (C-skeleton, H-edge, C×H cross-correlations, 2D pore
     & solid distance fields, bond-length relaxation strain, and m=0,2,4,6 circular harmonics)
     strictly grouped by unique template AND under leave-one-generator-family-out OOD splits.
  3. Predicts 460 harmonic phonon DOS targets (mean frequency, RMS frequency, acoustic share,
     room-temperature vibrational heat capacity C_v) where no direct ML surrogate exists yet.
  4. Maps the discrete quantum sublattice limit (AGNR W mod 3 oscillation) of continuum 2PS.

Outputs saved to data/derived/study4_npg_slab_v1/.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import sys
import time
import warnings
import zipfile
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

[os.environ.setdefault(k, "1") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")]
warnings.simplefilter("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
import numpy as np
import pandas as pd
from ase.neighborlist import neighbor_list
from scipy.spatial import cKDTree
from sklearn.metrics import r2_score

ROOT = Path("/home/ubuntu/projects/phd")
RAW = ROOT / "data" / "raw"
SPLITS_CSV = ROOT / "data" / "derived" / "nanoporous_mks_splits_v1" / "study4_npg_slab_splits.csv"
OUT_DIR = ROOT / "data" / "derived" / "study4_npg_slab_v1"

H_SLAB = 0.18
SIGMA_SLAB = 0.30
R_MAX = 16.0
DR = 0.25
NB = int(round(R_MAX / DR))


def _parse_phdos_moments() -> pd.DataFrame:
    """Extract clean vibrational spectral moments & Bose-Einstein C_v(300K) from phDOS.zip."""
    pzip = RAW / "kretz2024_npg_electronic_2026-12-29/phDOS.zip"
    rows = []
    # k_B * T at 300 K in eV
    kbt_ev = 8.617333262e-5 * 300.0
    with zipfile.ZipFile(pzip) as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith("_phDOS.dat"):
                continue
            base = os.path.basename(name).replace("_phDOS.dat", "")
            lines = zf.read(name).decode("utf-8", errors="replace").splitlines()
            data = []
            for ln in lines:
                ln = ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                parts = ln.split()
                if len(parts) >= 3:
                    data.append((float(parts[0]), float(parts[1]), float(parts[2])))
            arr = np.array(data, dtype=np.float64)
            E_ev = arr[:, 0]
            f_thz = arr[:, 1] / 1e12
            dos = np.maximum(arr[:, 2], 0.0)
            pos = E_ev > 1e-4
            E_p, f_p, d_p = E_ev[pos], f_thz[pos], dos[pos]
            w_tot = float(np.trapezoid(d_p, E_p))
            if w_tot <= 0:
                continue
            f_mean = float(np.trapezoid(f_p * d_p, E_p) / w_tot)
            f_rms = float(math.sqrt(np.trapezoid((f_p ** 2) * d_p, E_p) / w_tot))
            f_std = float(math.sqrt(max(f_rms ** 2 - f_mean ** 2, 0.0)))
            ac_mask = f_p < 15.0  # low-frequency acoustic / flexural modes (< 15 THz)
            ac_frac = float(np.trapezoid(d_p[ac_mask], E_p[ac_mask]) / w_tot) if np.any(ac_mask) else 0.0
            # Harmonic heat capacity per mode in units of k_B: integral of (x^2 e^x / (e^x - 1)^2) g(E) dE
            x = E_p / kbt_ev
            # Numerically stable Einstein weight
            ex = np.exp(np.clip(x, 0.0, 50.0))
            cv_w = np.where(x < 40.0, (x * x * ex) / ((ex - 1.0) ** 2), 0.0)
            # Multiply by 3 (3 vibrational DOF per atom)
            cv_300 = float(3.0 * np.trapezoid(cv_w * d_p, E_p) / w_tot)
            # Soft/imaginary fraction diagnostic
            neg_tot = float(np.trapezoid(dos[E_ev < -1e-4], E_ev[E_ev < -1e-4])) if np.any(E_ev < -1e-4) else 0.0
            rows.append({
                "base_template": base,
                "omega_mean_THz": f_mean,
                "omega_rms_THz": f_rms,
                "omega_std_THz": f_std,
                "acoustic_frac_lt15THz": ac_frac,
                "Cv_300K_kB_per_atom": cv_300,
                "imag_mode_frac": neg_tot / (w_tot + neg_tot + 1e-12),
            })
    return pd.DataFrame(rows)


def _extract_one_npg(poscar_path: str) -> dict:
    """Compute pure-geometry 2D slab MKS + bond-strain & edge descriptors for one NPG POSCAR."""
    a = common.read_cif_fast(poscar_path)
    cell = np.asarray(a.cell[:], dtype=np.float64)
    C = cell[:2, :2].copy()
    A_cell = float(abs(np.linalg.det(C)))
    syms = a.get_chemical_symbols()
    n_atoms = len(a)
    n_C = sum(1 for s in syms if s == "C")
    n_H = sum(1 for s in syms if s == "H")
    f2 = np.mod(a.get_scaled_positions()[:, :2], 1.0)

    # Exact C-C and C-H bond lengths & edge statistics (captures relaxation strain!)
    ii, jj, dd, vecs = neighbor_list("ijdD", a, 1.85)
    cc_dists, ch_dists = [], []
    c_deg = np.zeros(n_atoms, dtype=int)
    c_has_h = np.zeros(n_atoms, dtype=bool)
    bond_angles_xy = []
    for x, y, d, v in zip(ii, jj, dd, vecs):
        x, y, d = int(x), int(y), float(d)
        sx, sy = syms[x], syms[y]
        if sx == "C" and sy == "C" and d < 1.65:
            c_deg[x] += 1
            if x < y:
                cc_dists.append(d)
                bond_angles_xy.append(math.atan2(float(v[1]), float(v[0])) % math.pi)
        elif ((sx == "C" and sy == "H") or (sx == "H" and sy == "C")) and d < 1.25:
            if sx == "C":
                c_has_h[x] = True
            if x < y:
                ch_dists.append(d)

    cc_arr = np.array(cc_dists, dtype=np.float64) if cc_dists else np.array([1.42])
    ch_arr = np.array(ch_dists, dtype=np.float64) if ch_dists else np.array([1.09])
    # Bond-length variance & short/long bond shares (relaxed edge C=C contracts to ~1.36-1.39 A!)
    cc_mean, cc_std = float(cc_arr.mean()), float(cc_arr.std())
    cc_q05, cc_q25, cc_q50, cc_q75, cc_q95 = np.quantile(cc_arr, [0.05, 0.25, 0.50, 0.75, 0.95])
    ch_mean, ch_std = float(ch_arr.mean()), float(ch_arr.std())
    # Edge C fraction (C atoms bonded to H or degree <= 2)
    is_C = np.array([s == "C" for s in syms], dtype=bool)
    is_H = np.array([s == "H" for s in syms], dtype=bool)
    is_edge_C = is_C & (c_has_h | (c_deg <= 2))
    is_bulk_C = is_C & (~is_edge_C)
    edge_C_frac = float(is_edge_C.sum() / max(n_C, 1))
    # Pristine graphene areal C density = 0.3818 atoms/A^2 -> porosity = 1 - rho_C / 0.3818
    rho_C = n_C / A_cell
    rho_H = n_H / A_cell
    porosity_2d = max(0.0, 1.0 - rho_C / 0.3818)
    la, lb = float(np.linalg.norm(C[0])), float(np.linalg.norm(C[1]))
    # Bond orientation coherence (distinguishes armchair vs zigzag alignment!)
    ang_arr = np.array(bond_angles_xy, dtype=np.float64) if bond_angles_xy else np.array([0.0])
    bond_ori_2 = float(np.abs(np.mean(np.exp(2j * ang_arr))))
    bond_ori_6 = float(np.abs(np.mean(np.exp(6j * ang_arr))))

    # Out-of-plane buckling
    z = a.positions[:, 2]
    z_std = float(np.std(z))
    z_span = float(np.max(z) - np.min(z))

    simple_geom = np.array([
        A_cell, la, lb, max(la, lb) / max(min(la, lb), 1e-6),
        rho_C, rho_H, n_H / max(n_C, 1), porosity_2d,
    ], dtype=np.float64)

    # 2D Periodic Grid for Slab MKS
    n0 = max(24, int(math.ceil(la / H_SLAB)))
    n1 = max(24, int(math.ceil(lb / H_SLAB)))
    if n0 * n1 > 55000:
        sc = math.sqrt(55000.0 / (n0 * n1))
        n0, n1 = max(24, int(round(n0 * sc))), max(24, int(round(n1 * sc)))

    w0 = A_cell / lb
    w1 = A_cell / la
    I0 = np.arange(n0, dtype=np.float64) / n0
    I1 = np.arange(n1, dtype=np.float64) / n1
    grid_f = np.stack(np.meshgrid(I0, I1, indexing="ij"), axis=-1)

    # 2D Periodic Solid-Void Distance Field F_2D (distance to nearest C/H hard disk surface)
    r_pad = 12.0
    p0, p1 = int(math.ceil(r_pad / w0)), int(math.ceil(r_pad / w1))
    pts2, rad2 = [], []
    rad_a = np.array([1.70 if s == "C" else 1.10 for s in syms], dtype=np.float64)
    for s0 in range(-p0, p0 + 1):
        for s1 in range(-p1, p1 + 1):
            ff = f2 + np.array([s0, s1], dtype=np.float64)
            g0 = np.maximum(np.maximum(ff[:, 0] - 1.0, -ff[:, 0]), 0.0) * w0
            g1 = np.maximum(np.maximum(ff[:, 1] - 1.0, -ff[:, 1]), 0.0) * w1
            keep = (g0 <= r_pad) & (g1 <= r_pad)
            if np.any(keep):
                pts2.append(ff[keep] @ C)
                rad2.append(rad_a[keep])
    pts2_all = np.concatenate(pts2, axis=0)
    rad2_all = np.concatenate(rad2, axis=0)
    vox2 = (((grid_f + np.array([0.5 / n0, 0.5 / n1])) @ C).reshape(-1, 2))
    F2 = np.full(vox2.shape[0], 20.0, dtype=np.float64)
    for rv in np.unique(rad2_all):
        m_r = rad2_all == rv
        dd_q, _ = cKDTree(pts2_all[m_r]).query(vox2, k=1)
        np.minimum(F2, dd_q - rv, out=F2)
    F2 = F2.reshape(n0, n1)

    # Also compute distance to nearest H/edge atom inside solid (ribbon half-width distribution!)
    pts_edge = []
    f_edge = f2[is_edge_C | is_H]
    if len(f_edge) > 0:
        for s0 in range(-p0, p0 + 1):
            for s1 in range(-p1, p1 + 1):
                ff = f_edge + np.array([s0, s1], dtype=np.float64)
                g0 = np.maximum(np.maximum(ff[:, 0] - 1.0, -ff[:, 0]), 0.0) * w0
                g1 = np.maximum(np.maximum(ff[:, 1] - 1.0, -ff[:, 1]), 0.0) * w1
                keep = (g0 <= r_pad) & (g1 <= r_pad)
                if np.any(keep):
                    pts_edge.append(ff[keep] @ C)
        pts_e_all = np.concatenate(pts_edge, axis=0)
        c_pts = f2[is_C] @ C
        d_c_edge, _ = cKDTree(pts_e_all).query(c_pts, k=1)
        # Ribbon width proxy = 2 * max distance of C atoms to nearest pore edge!
        ribbon_hw_max = float(np.max(d_c_edge))
        ribbon_hw_mean = float(np.mean(d_c_edge))
        ribbon_hw_std = float(np.std(d_c_edge))
        ribbon_hw_q90 = float(np.quantile(d_c_edge, 0.90))
    else:
        ribbon_hw_max = ribbon_hw_mean = ribbon_hw_q90 = 15.0
        ribbon_hw_std = 0.0

    # Pore diameter & 2D distance field 1-point summaries
    d_pore_max = float(2.0 * max(F2.max(), 0.0))
    pore_area_frac = float((F2 > 0.0).mean())
    f2_hist, _ = np.histogram(F2.ravel(), bins=np.linspace(-1.7, 10.3, 25))
    f2_hist = f2_hist.astype(np.float64) / F2.size

    rich_1pt = np.concatenate([
        simple_geom,
        np.array([
            edge_C_frac, float(is_bulk_C.sum()) / A_cell, float(is_edge_C.sum()) / A_cell,
            cc_mean, cc_std, cc_q05, cc_q25, cc_q50, cc_q75, cc_q95,
            ch_mean, ch_std, bond_ori_2, bond_ori_6, z_std, z_span,
            d_pore_max, pore_area_frac,
            ribbon_hw_max, ribbon_hw_mean, ribbon_hw_std, ribbon_hw_q90,
        ], dtype=np.float64),
        f2_hist,
    ])

    # 2D Periodic FFT 2-Point Statistics (Exact multi-image lag binning + m=0,2,4,6 circular harmonics!)
    B = 2.0 * np.pi * np.linalg.inv(C).T
    k0 = np.fft.fftfreq(n0, d=1.0 / n0)
    k1 = np.fft.fftfreq(n1, d=1.0 / n1)
    K_vec = k0[:, None, None] * B[0] + k1[None, :, None] * B[1]
    G_filt = np.exp(-0.5 * (K_vec ** 2).sum(axis=-1) * (SIGMA_SLAB ** 2))

    M0, M1 = int(math.ceil(R_MAX / w0)) + 1, int(math.ceil(R_MAX / w1)) + 1
    lag_r_list, lag_th_list, lag_idx_list = [], [], []
    for s0 in range(-M0, M0 + 1):
        for s1 in range(-M1, M1 + 1):
            rvec = (grid_f + np.array([s0, s1], dtype=np.float64)) @ C
            rr = np.hypot(rvec[..., 0], rvec[..., 1]).ravel()
            keep = np.flatnonzero(rr < R_MAX)
            if keep.size > 0:
                lag_r_list.append(rr[keep])
                lag_th_list.append(np.arctan2(rvec[..., 1].ravel()[keep], rvec[..., 0].ravel()[keep]))
                lag_idx_list.append(keep)
    lag_r = np.concatenate(lag_r_list)
    lag_th = np.concatenate(lag_th_list)
    lag_idx = np.concatenate(lag_idx_list)
    bins = np.clip((lag_r / DR).astype(np.int64), 0, NB - 1)
    cnt_safe = np.maximum(np.bincount(bins, minlength=NB).astype(np.float64), 1.0)
    cos2, sin2 = np.cos(2.0 * lag_th), np.sin(2.0 * lag_th)
    cos4, sin4 = np.cos(4.0 * lag_th), np.sin(4.0 * lag_th)
    cos6, sin6 = np.cos(6.0 * lag_th), np.sin(6.0 * lag_th)

    e0 = np.exp(-2j * np.pi * np.outer(k0, f2[:, 0]))
    e1 = np.exp(-2j * np.pi * np.outer(k1, f2[:, 1]))

    def _fft_w(w: np.ndarray) -> np.ndarray:
        return ((e0 * w[None, :]) @ e1.T) * G_filt

    S_C = _fft_w(is_C.astype(np.float64))
    S_H = _fft_w(is_H.astype(np.float64))
    S_edge = _fft_w(is_edge_C.astype(np.float64))
    S_bulk = _fft_w(is_bulk_C.astype(np.float64))
    norm_f = (n0 * n1) / (A_cell * A_cell)

    def _rad_harm(Sa, Sb, harm=False):
        ac = (np.fft.ifft2(Sa * np.conj(Sb)).real * norm_f).ravel()[lag_idx]
        rad = np.bincount(bins, weights=ac, minlength=NB) / cnt_safe
        if not harm:
            return rad
        h2 = np.hypot(np.bincount(bins, weights=ac * cos2, minlength=NB),
                      np.bincount(bins, weights=ac * sin2, minlength=NB)) / cnt_safe
        h4 = np.hypot(np.bincount(bins, weights=ac * cos4, minlength=NB),
                      np.bincount(bins, weights=ac * sin4, minlength=NB)) / cnt_safe
        h6 = np.hypot(np.bincount(bins, weights=ac * cos6, minlength=NB),
                      np.bincount(bins, weights=ac * sin6, minlength=NB)) / cnt_safe
        return rad, np.concatenate([h2, h4, h6])

    r_CC, h_CC = _rad_harm(S_C, S_C, harm=True)
    r_ee, h_ee = _rad_harm(S_edge, S_edge, harm=True)
    tp_rad = np.concatenate([
        r_CC,
        _rad_harm(S_H, S_H),
        r_ee,
        _rad_harm(S_bulk, S_bulk),
        _rad_harm(S_C, S_H),
        _rad_harm(S_bulk, S_edge),
    ])

    # Distance-field 2PS (pore [F2>0], solid [F2<=0], continuous clipped pore field)
    df_rads, df_harms = [], []
    for arr, do_h in (
        ((F2 > 0.0).astype(np.float64), True),
        ((F2 <= 0.0).astype(np.float64), False),
        (np.clip(F2, 0.0, 8.0) / 8.0, False),
    ):
        fa = np.fft.fft2(arr)
        ac = (np.fft.ifft2(fa * np.conj(fa)).real / arr.size).ravel()[lag_idx]
        df_rads.append(np.bincount(bins, weights=ac, minlength=NB) / cnt_safe)
        if do_h:
            h2 = np.hypot(np.bincount(bins, weights=ac * cos2, minlength=NB),
                          np.bincount(bins, weights=ac * sin2, minlength=NB)) / cnt_safe
            h4 = np.hypot(np.bincount(bins, weights=ac * cos4, minlength=NB),
                          np.bincount(bins, weights=ac * sin4, minlength=NB)) / cnt_safe
            h6 = np.hypot(np.bincount(bins, weights=ac * cos6, minlength=NB),
                          np.bincount(bins, weights=ac * sin6, minlength=NB)) / cnt_safe
            df_harms.append(np.concatenate([h2, h4, h6]))

    tp_df = np.concatenate(df_rads)
    tp_harm = np.concatenate([h_CC, h_ee, *df_harms])

    return {
        "simple": simple_geom,
        "rich_1pt": rich_1pt,
        "tp_rad": tp_rad,
        "tp_df": tp_df,
        "tp_harm": tp_harm,
    }


def run_study4() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(SPLITS_CSV)
    ph = _parse_phdos_moments()
    df = sp.merge(ph, on="base_template", how="left")

    # Parse parametric ribbon width W (for AGNR W mod 3 quantum failure forensics!)
    def _parse_w(s: str):
        m = re.match(r"^(ribbon_based|ribbon_rect_pore)-geom_(\d+)_(\d+)", str(s))
        if m:
            return int(m.group(2)), int(m.group(3))
        return np.nan, np.nan

    wp = [_parse_w(x) for x in df["base_template"]]
    df["ribbon_W"] = [x[0] for x in wp]
    df["ribbon_P"] = [x[1] for x in wp]
    df["ribbon_W_mod3"] = df["ribbon_W"] % 3

    feat_npz = OUT_DIR / "npg_slab_mks_features.npz"
    if feat_npz.exists():
        Z = np.load(feat_npz, allow_pickle=True)
        X_simple, X_rich1, tp_rad, tp_df, tp_harm = (
            Z["simple"], Z["rich_1pt"], Z["tp_rad"], Z["tp_df"], Z["tp_harm"]
        )
    else:
        print(f"Extracting Study 4 2D slab MKS features for {len(df)} NPG slabs on 7 workers...")
        t0 = time.perf_counter()
        with Pool(7) as pool:
            res = pool.map(_extract_one_npg, df["cif"].tolist(), chunksize=12)
        X_simple = np.vstack([r["simple"] for r in res])
        X_rich1 = np.vstack([r["rich_1pt"] for r in res])
        tp_rad = np.vstack([r["tp_rad"] for r in res])
        tp_df = np.vstack([r["tp_df"] for r in res])
        tp_harm = np.vstack([r["tp_harm"] for r in res])
        print(f"Extracted in {time.perf_counter()-t0:.1f}s: rich1={X_rich1.shape}, tp_rad={tp_rad.shape}, tp_harm={tp_harm.shape}")
        np.savez_compressed(
            feat_npz,
            id=df["id"].values.astype(str),
            simple=X_simple,
            rich_1pt=X_rich1,
            tp_rad=tp_rad,
            tp_df=tp_df,
            tp_harm=tp_harm,
        )

    X_fam = pd.get_dummies(df["family"], dtype=float).values
    X_simple_fam = np.hstack([X_simple, X_fam])
    X_rich1_fam = np.hstack([X_rich1, X_fam])
    perm = np.random.default_rng(404).permutation(len(df))

    ladder = {
        "S0_simple_geom": [(X_simple_fam, None, 1.0)],
        "S1_rich_1pt_strain_edge": [(X_rich1_fam, None, 1.0)],
        "S2_plus_radial_2PS": [(X_rich1_fam, None, 1.0), (tp_rad, 25, 1.2), (tp_df, 15, 1.0)],
        "S3_full_slab_MKS_harmonics": [
            (X_rich1_fam, None, 1.0),
            (tp_rad, 25, 1.2),
            (tp_df, 15, 1.0),
            (tp_harm, 25, 1.2),
        ],
        "S3_shuffled_control": [
            (X_rich1_fam, None, 1.0),
            (tp_rad[perm], 25, 1.2),
            (tp_df[perm], 15, 1.0),
            (tp_harm[perm], 25, 1.2),
        ],
        "MKS_2PS_only": [(tp_rad, 25, 1.0), (tp_df, 15, 1.0), (tp_harm, 25, 1.0)],
    }

    models = {
        "ridge": ("ridge", {}),
        "svr": ("svr", {"C": 8.0, "epsilon": 0.02, "gamma": "scale"}),
        "et": ("et", {"n_estimators": 300, "max_features": 0.5, "min_samples_leaf": 2}),
        "lgbm": ("lgbm", {"n_estimators": 500, "learning_rate": 0.03, "num_leaves": 23, "min_child_samples": 10}),
        "xgb": ("xgb", {"n_estimators": 500, "learning_rate": 0.03, "max_depth": 5, "min_child_weight": 3.0}),
    }

    idx_tr = np.flatnonzero(df["split"].values == "train")
    idx_va = np.flatnonzero(df["split"].values == "val")
    idx_dev = np.flatnonzero(df["split"].values != "test")
    idx_te = np.flatnonzero(df["split"].values == "test")
    cv_dev = df.loc[idx_dev, "cv_fold"].values
    g_dev = df.loc[idx_dev, "base_template"].values
    g_te = df.loc[idx_te, "base_template"].values
    y_eg = df["eg_eV"].values

    print("\n=== Study 4A: DFT Band Gap Eg (eV) — Strict Template-Grouped Split (0% twin leakage) ===")
    eg_cv_rows, eg_te_rows = [], []
    oof_eg, te_eg = {}, {}
    for fname, blocks in ladder.items():
        blocks_dev = [(X[idx_dev], k, w) for X, k, w in blocks]
        for mk, (mn, mp) in models.items():
            p_oof = common.oof_cv_predict(blocks_dev, y_eg[idx_dev], cv_dev, mn, mp, seed=42, n_jobs=6)
            p_te = common.fit_predict_split(blocks, y_eg, idx_dev, idx_te, mn, mp, seed=42, n_jobs=6)
            mc = common.regression_metrics(y_eg[idx_dev], p_oof)
            mt = common.regression_metrics(y_eg[idx_te], p_te)
            eg_cv_rows.append({"feature_set": fname, "model": mk, **mc})
            eg_te_rows.append({"feature_set": fname, "model": mk, **mt})
            oof_eg[(fname, mk)] = p_oof
            te_eg[(fname, mk)] = p_te
        best_c = max([r for r in eg_cv_rows if r["feature_set"] == fname], key=lambda r: r["r2"])
        cor_t = [r for r in eg_te_rows if r["feature_set"] == fname and r["model"] == best_c["model"]][0]
        print(f"  {fname:28s} | CV ({best_c['model']:5s}): R²={best_c['r2']:.4f}, MAE={best_c['mae']:.4f} eV "
              f"| LOCKED TEST: R²={cor_t['r2']:.4f}, MAE={cor_t['mae']:.4f} eV, RMSE={cor_t['rmse']:.4f} eV")

    # Side-by-side comparison on Kretz's ORIGINAL leaky split (76.8% twin leakage!)
    print("\n=== Study 4B: Reproducing Kretz's Original Leaky Split (76.8% twin leakage) vs Clean Split ===")
    orig_tr = np.flatnonzero(df["kretz_orig_split"].isin(["train", "val"]).values)
    orig_te = np.flatnonzero(df["kretz_orig_split"].values == "test")
    orig_tr_only = np.flatnonzero(df["kretz_orig_split"].values == "train")
    orig_tr_bases = set(df.loc[orig_tr_only, "base_template"])
    orig_te_leaked = df.loc[orig_te, "base_template"].isin(orig_tr_bases).values
    leaky_audit = {}
    for fname in ("S0_simple_geom", "S1_rich_1pt_strain_edge", "S3_full_slab_MKS_harmonics"):
        p_o = common.fit_predict_split(ladder[fname], y_eg, orig_tr, orig_te, "svr", models["svr"][1], seed=42, n_jobs=6)
        m_all = common.regression_metrics(y_eg[orig_te], p_o)
        m_leak = common.regression_metrics(y_eg[orig_te][orig_te_leaked], p_o[orig_te_leaked])
        m_unseen = common.regression_metrics(y_eg[orig_te][~orig_te_leaked], p_o[~orig_te_leaked])
        leaky_audit[fname] = {"all": m_all, "leaked_twins": m_leak, "unseen_templates": m_unseen}
        print(f"  [Kretz orig split] {fname:28s}: ALL R²={m_all['r2']:.4f} (MAE={m_all['mae']:.4f}) | "
              f"Leaked twins (n={int(orig_te_leaked.sum())}) R²={m_leak['r2']:.4f} | "
              f"Unseen (n={int((~orig_te_leaked).sum())}) R²={m_unseen['r2']:.4f}")

    # Leave-one-generator-family-out OOD test (no family one-hot!)
    print("\n=== Study 4C: Leave-One-Generator-Family-Out OOD Evaluation ===")
    ladder_nofam = {
        "S0_simple_geom": [(X_simple, None, 1.0)],
        "S1_rich_1pt_strain_edge": [(X_rich1, None, 1.0)],
        "S3_full_slab_MKS_harmonics": [(X_rich1, None, 1.0), (tp_rad, 25, 1.2), (tp_df, 15, 1.0), (tp_harm, 25, 1.2)],
    }
    lofo_rows = []
    for fam in ("graphene_based", "ribbon_based", "ribbon_rect_pore"):
        te_f = np.flatnonzero(df["family"].values == fam)
        tr_f = np.flatnonzero(df["family"].values != fam)
        for fname, blocks in ladder_nofam.items():
            for mk in ("ridge", "svr", "et", "xgb"):
                mn, mp = models[mk]
                pf = common.fit_predict_split(blocks, y_eg, tr_f, te_f, mn, mp, seed=42, n_jobs=6)
                mf = common.regression_metrics(y_eg[te_f], pf)
                lofo_rows.append({"held_family": fam, "n": int(len(te_f)), "feature_set": fname, "model": mk, **mf})
        best_f = max([r for r in lofo_rows if r["held_family"] == fam and r["feature_set"] == "S3_full_slab_MKS_harmonics"], key=lambda r: r["r2"])
        base_f = max([r for r in lofo_rows if r["held_family"] == fam and r["feature_set"] == "S0_simple_geom"], key=lambda r: r["r2"])
        print(f"  Held family={fam:18s} (n={len(te_f):3d}): S0 best R²={base_f['r2']:.4f} ({base_f['model']}) -> S3 MKS R²={best_f['r2']:.4f} ({best_f['model']}, MAE={best_f['mae']:.4f} eV)")

    # Study 4D: Phonon DOS Spectral Moments on 460 Relaxed Unique Slabs (ZERO published ML baseline!)
    print("\n=== Study 4D: Phonon DOS Spectral Moments & C_v(300K) on 460 Unique Relaxed Slabs ===")
    rel_mask = (df["relaxed"].values) & (df["omega_mean_THz"].notna().values)
    idx_rel = np.flatnonzero(rel_mask)
    df_rel = df.iloc[idx_rel].reset_index(drop=True)
    r_dev = np.flatnonzero(df_rel["split"].values != "test")
    r_te = np.flatnonzero(df_rel["split"].values == "test")
    r_cv = df_rel.loc[r_dev, "cv_fold"].values
    r_g_te = df_rel.loc[r_te, "base_template"].values

    phdos_targets = ["omega_mean_THz", "omega_rms_THz", "acoustic_frac_lt15THz", "Cv_300K_kB_per_atom"]
    phdos_rows = []
    phdos_preds_df = df_rel[["id", "base_template", "family", "split"] + phdos_targets].copy()
    for tgt in phdos_targets:
        yt = df_rel[tgt].values
        for fname in ("S0_simple_geom", "S1_rich_1pt_strain_edge", "S3_full_slab_MKS_harmonics", "S3_shuffled_control"):
            blocks_r = [(X[idx_rel], k, w) for X, k, w in ladder[fname]]
            blocks_rd = [(X[r_dev], k, w) for X, k, w in blocks_r]
            for mk in ("ridge", "svr", "et", "lgbm", "xgb"):
                mn, mp = models[mk]
                po = common.oof_cv_predict(blocks_rd, yt[r_dev], r_cv, mn, mp, seed=42, n_jobs=6)
                pt = common.fit_predict_split(blocks_r, yt, r_dev, r_te, mn, mp, seed=42, n_jobs=6)
                mc = common.regression_metrics(yt[r_dev], po)
                mt = common.regression_metrics(yt[r_te], pt)
                phdos_rows.append({"target": tgt, "feature_set": fname, "model": mk,
                                   "cv_r2": mc["r2"], "cv_mae": mc["mae"],
                                   "test_r2": mt["r2"], "test_mae": mt["mae"], "test_rmse": mt["rmse"]})
                if fname == "S3_full_slab_MKS_harmonics" and mk == "svr":
                    arr = np.full(len(df_rel), np.nan)
                    arr[r_dev] = po; arr[r_te] = pt
                    phdos_preds_df[f"pred_{tgt}"] = arr
        sub = [r for r in phdos_rows if r["target"] == tgt]
        b0 = max([r for r in sub if r["feature_set"] == "S0_simple_geom"], key=lambda r: r["cv_r2"])
        b1 = max([r for r in sub if r["feature_set"] == "S1_rich_1pt_strain_edge"], key=lambda r: r["cv_r2"])
        b3 = max([r for r in sub if r["feature_set"] == "S3_full_slab_MKS_harmonics"], key=lambda r: r["cv_r2"])
        print(f"  {tgt:24s}: S0 CV={b0['cv_r2']:.4f}/Te={b0['test_r2']:.4f} | "
              f"S1 CV={b1['cv_r2']:.4f}/Te={b1['test_r2']:.4f} | "
              f"S3 MKS CV={b3['cv_r2']:.4f}/Te={b3['test_r2']:.4f} ({b3['model']}, MAE={b3['test_mae']:.4f})")

    # Paired bootstrap on band gap physical MAE & RMSE (eV)
    boot_rows = []
    for metric_name in ("mae", "rmse"):
        for label, fb, fn, mk, is_te in [
            ("Eg: S3_vs_S0 (SVR, CV)", "S0_simple_geom", "S3_full_slab_MKS_harmonics", "svr", False),
            ("Eg: S3_vs_S1 (SVR, CV)", "S1_rich_1pt_strain_edge", "S3_full_slab_MKS_harmonics", "svr", False),
            ("Eg: S3_vs_S0 (XGB, CV)", "S0_simple_geom", "S3_full_slab_MKS_harmonics", "xgb", False),
            ("Eg: S3_vs_Shuffled (SVR, CV)", "S3_shuffled_control", "S3_full_slab_MKS_harmonics", "svr", False),
            ("Eg: S3_vs_S1 (SVR, LOCKED TEST)", "S1_rich_1pt_strain_edge", "S3_full_slab_MKS_harmonics", "svr", True),
            ("Eg: S3_vs_S0 (SVR, LOCKED TEST)", "S0_simple_geom", "S3_full_slab_MKS_harmonics", "svr", True),
            ("Eg: S3_vs_S0 (XGB, LOCKED TEST)", "S0_simple_geom", "S3_full_slab_MKS_harmonics", "xgb", True),
        ]:
            if is_te:
                rb = common.paired_cluster_bootstrap(y_eg[idx_te], te_eg[(fb, mk)], te_eg[(fn, mk)], g_te, metric_name)
            else:
                rb = common.paired_cluster_bootstrap(y_eg[idx_dev], oof_eg[(fb, mk)], oof_eg[(fn, mk)], g_dev, metric_name)
            rb["metric"] = metric_name
            rb["comparison"] = label
            boot_rows.append(rb)
    for r, ap in zip(boot_rows, common.holm_bonferroni([r["p_two_sided"] for r in boot_rows])):
        r["p_holm"] = ap

    # Save predictions for notebook EDA & AGNR W mod 3 failure analysis
    pred_df = df[["id", "base_template", "family", "relaxed", "eg_eV", "split", "kretz_orig_split", "ribbon_W", "ribbon_P", "ribbon_W_mod3"]].copy()
    pred_df["porosity_2d"] = X_simple[:, 7]
    pred_df["d_pore_max"] = X_rich1[:, 24]
    pred_df["ribbon_hw_max"] = X_rich1[:, 26]
    pred_df["cc_mean"] = X_rich1[:, 11]
    for fname, mk in [("S0_simple_geom", "svr"), ("S1_rich_1pt_strain_edge", "svr"), ("S3_full_slab_MKS_harmonics", "svr"), ("S3_full_slab_MKS_harmonics", "et")]:
        arr = np.full(len(df), np.nan)
        arr[idx_dev] = oof_eg[(fname, mk)]
        arr[idx_te] = te_eg[(fname, mk)]
        pred_df[f"pred_{fname}_{mk}"] = arr
    pred_df.to_csv(OUT_DIR / "predictions_bandgap.csv", index=False)
    phdos_preds_df.to_csv(OUT_DIR / "predictions_phdos.csv", index=False)
    pd.DataFrame(eg_cv_rows).to_csv(OUT_DIR / "bandgap_cv_results.csv", index=False)
    pd.DataFrame(eg_te_rows).to_csv(OUT_DIR / "bandgap_test_results.csv", index=False)
    pd.DataFrame(lofo_rows).to_csv(OUT_DIR / "bandgap_lofo_results.csv", index=False)
    pd.DataFrame(phdos_rows).to_csv(OUT_DIR / "phdos_results.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(OUT_DIR / "bootstrap_tests.csv", index=False)

    summary = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "script": "code/nanoporous_mks/study4_npg_slab.py",
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "n_total": int(len(df)),
        "n_phdos": int(len(df_rel)),
        "leaky_split_audit": leaky_audit,
        "bootstrap_tests": boot_rows,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT_DIR / "README.md").write_text(f"""# Study 4: Pure-Geometry 2D Slab MKS for Nanoporous Graphene Band Gaps & Phonon DOS (`study4_npg_slab_v1`)

- **Date:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}
- **Script:** `code/nanoporous_mks/study4_npg_slab.py`
- **Dataset:** Kretz & Loncaric (2024/2025), 922 pure-C/H 2D NPG slabs (461 unique templates, 460 harmonic phDOS spectra).
- **Splits:** `data/derived/nanoporous_mks_splits_v1/study4_npg_slab_splits.csv` (strictly grouped by `base_template` -> 0% twin leakage; fixes Kretz's 76.8% twin leakage).
- **Runtime:** {summary['elapsed_s']} s on 7 cores.
""")
    print(f"\nStudy 4 complete in {summary['elapsed_s']}s! Outputs written to {OUT_DIR}")


if __name__ == "__main__":
    run_study4()
