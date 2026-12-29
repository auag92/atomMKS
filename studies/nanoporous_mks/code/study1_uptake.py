"""Study 1 (Pick 1 — Flagship Pore-Space MKS Study):
Gas uptake & separation across 1,060 experimental CoRE COFs (5 gases x 4 pressures = 20 targets),
plus lag-band mechanism decomposition, explicit 3D DREIDING/TraPPE LJ energy-grid head-to-head,
Zarghami urea boundary diagnostic, and true zero-shot OOD external tests on
ReDD-COFFEE 2D COFs and CRAFTED CURATED-COFs (Qeq & DDEC).

All models include linear Ridge, XGBoost, LightGBM, SVR, and ExtraTrees with strict train-only
PCA projection and physical-unit error metrics (MAE, RMSE, MSE, multiplicative factor error 10^MAE,
mol/kg MAE/RMSE, and Spearman rank correlation).

Outputs saved to data/derived/study1_cof_uptake_v1/.
"""

from __future__ import annotations

import glob
import io
import json
import math
import os
import re
import sys
import tarfile
import time
import warnings
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

[os.environ.setdefault(k, "1") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")]
warnings.simplefilter("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
import numpy as np
import pandas as pd
from atommks import measures, twopoint as tp
from atommks.geometry import distance_field
from sklearn.preprocessing import StandardScaler

ROOT = Path("/home/ubuntu/projects/phd")
RAW = ROOT / "data" / "raw"
TRIAGE_UNPACK = ROOT / "scratch" / "dataset_triage_2026-12-29" / "unpacked"
SPLITS_CSV = ROOT / "data" / "derived" / "nanoporous_mks_splits_v1" / "study1_core_cof_splits.csv"
OUT_DIR = ROOT / "data" / "derived" / "study1_cof_uptake_v1"

H_BASE = 0.30
MAX_VOXELS = 1_400_000
R_CUT_DF = 25.0
R_CUT_LJ = 12.0
GASES = ("CH4", "N2", "O2", "H2", "CO2")
PRESSURES = ("0.1", "1", "5", "10")

LEVELS_1PT = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0)
LEVELS_2PS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
LEVELS_AXIAL = (0.0, 1.0, 2.0)
RAD_DR = 0.25
RAD_N = 60
AX_D = 0.50
AX_N_PAR = 16
AX_N_PERP = 16
F_HIST_EDGES = np.linspace(-1.5, 16.5, 37)
ELEMS_COF = ("C", "H", "N", "O", "B", "F", "Cl", "Br", "I", "P", "S", "Si")


def _extract_atoms_features(a, probes: tuple[str, ...] = GASES, do_axial: bool = True) -> dict:
    cell = np.asarray(a.cell[:], dtype=np.float64)
    vol = float(abs(np.linalg.det(cell)))
    mass_amu = float(a.get_masses().sum())
    rho = mass_amu / max(vol, 1e-6) * 1.66053906660
    lengths = np.linalg.norm(cell, axis=1)
    short_ax = int(np.argmin(lengths))
    u_axis = cell[short_ax] / max(float(lengths[short_ax]), 1e-8)

    syms = a.get_chemical_symbols()
    n_at = max(len(syms), 1)
    el_counts = {e: 0 for e in ELEMS_COF}
    for s in syms:
        if s in el_counts:
            el_counts[s] += 1
    comp_frac = np.array([el_counts[e] / n_at for e in ELEMS_COF], dtype=np.float64)
    comp_num_dens = np.array([el_counts[e] / max(vol, 1e-6) for e in ELEMS_COF], dtype=np.float64)
    polar_frac = sum(el_counts[e] for e in ("N", "O", "F", "Cl", "Br", "I")) / n_at
    struct_meta = np.array([
        rho, 1.0 / max(rho, 1e-4), math.log10(max(rho, 1e-4)),
        vol, math.log10(max(vol, 1.0)),
        float(lengths.min()), float(lengths.max()), float(lengths.min() / max(lengths.max(), 1e-6)),
        polar_frac,
    ], dtype=np.float64)

    h = max(H_BASE, (vol / float(MAX_VOXELS)) ** (1.0 / 3.0))
    F, grid = distance_field(a, h=h, radii=common.FIXED_VDW_RADII, r_cut=R_CUT_DF, workers=1)

    phi_1, area_1 = measures.grid_measures(F, LEVELS_1PT, delta=0.2)
    f_hist, _ = np.histogram(F.ravel(), bins=F_HIST_EDGES)
    f_hist = f_hist.astype(np.float64) / F.size
    lcd_grid = float(2.0 * max(float(F.max()), 0.0))
    g_scal = np.clip(F.astype(np.float64), 0.0, 6.0) / 6.0
    g_mean = float(g_scal.mean())
    inv_rho = 1.0 / max(rho, 1e-4)
    one_pt = np.concatenate([
        struct_meta, comp_frac, comp_num_dens,
        phi_1, area_1, phi_1 * inv_rho, area_1 * inv_rho, f_hist,
        np.array([lcd_grid, g_mean, float(h), float(F.size)], dtype=np.float64),
    ])

    N = F.size
    n_g2 = len(LEVELS_2PS) + 1
    stack_g = np.empty((N, n_g2), dtype=np.float64)
    phi_2 = np.empty(len(LEVELS_2PS), dtype=np.float64)
    for ci, lv in enumerate(LEVELS_2PS):
        m = F >= lv
        p = float(m.mean())
        phi_2[ci] = p
        stack_g[:, ci] = tp.autocorrelation(m).ravel() if p > 0.0 else 0.0
    stack_g[:, -1] = tp.autocorrelation(g_scal).ravel()

    rad_nodes = tp.RadialNodes(RAD_DR, RAD_N)
    rv_g, _ = tp.lag_average_stack(stack_g, grid, rad_nodes)
    means_g = np.append(phi_2, g_mean)
    cov_g = rv_g - (means_g[:, None] ** 2)

    if do_axial:
        ax_cols = [LEVELS_2PS.index(lv) for lv in LEVELS_AXIAL] + [n_g2 - 1]
        ax_nodes = tp.AxialNodes(tuple(float(x) for x in u_axis), AX_D, AX_N_PAR, AX_N_PERP)
        av_g, _ = tp.lag_average_stack(stack_g[:, ax_cols], grid, ax_nodes)
        tp_axial = av_g.ravel()
    else:
        tp_axial = np.zeros(4 * AX_N_PAR * AX_N_PERP, dtype=np.float64)
    del stack_g

    pes_grids = common.compute_lj_pes_grids(a, F, grid, probes, ff="dreiding", r_cut=R_CUT_LJ)
    pes_1pt, pes_2ps = {}, {}
    beta = 1.0 / (common.KB_KJMOL * 298.0)
    stack_e = np.empty((N, 2 * len(probes)), dtype=np.float64)
    for pi, gname in enumerate(probes):
        U = pes_grids[gname]
        vec_1, _ = common.summarize_pes_grid(U, rho, T=298.0)
        pes_1pt[gname] = vec_1
        e_att = np.clip(-U.astype(np.float64) * beta, 0.0, 25.0) / 25.0
        b_raw = np.minimum(np.exp(np.clip(-U.astype(np.float64) * beta, -50.0, 8.0)), 500.0)
        bm = float(b_raw.mean())
        b_norm = b_raw / bm if bm > 1e-12 else b_raw
        stack_e[:, 2 * pi] = tp.autocorrelation(e_att).ravel()
        stack_e[:, 2 * pi + 1] = tp.autocorrelation(b_norm).ravel()
    rv_e, _ = tp.lag_average_stack(stack_e, grid, rad_nodes)
    for pi, gname in enumerate(probes):
        pes_2ps[gname] = np.concatenate([rv_e[2 * pi], rv_e[2 * pi + 1]])

    return {
        "ok": True, "rho": rho, "h": h, "lcd_grid": lcd_grid,
        "one_pt": one_pt,
        "tp_rad": rv_g.astype(np.float32),
        "tp_cov": cov_g.astype(np.float32),
        "tp_axial": tp_axial.astype(np.float32),
        "pes_1pt": {k: v.astype(np.float32) for k, v in pes_1pt.items()},
        "pes_2ps": {k: v.astype(np.float32) for k, v in pes_2ps.items()},
    }


def _worker_core(cif_path: str) -> dict:
    try:
        return _extract_atoms_features(common.read_cif_fast(cif_path), probes=GASES, do_axial=True)
    except Exception as e:
        return {"ok": False, "err": repr(e)[:120]}


def _worker_ood_cif(args) -> dict:
    sid, raw_text, fmt = args
    try:
        if fmt == "chk":
            a = common.read_yaff_chk_text(raw_text)
        else:
            import ase.io
            a = ase.io.read(io.StringIO(raw_text), format="cif")
            a.pbc = True
        out = _extract_atoms_features(a, probes=("CO2", "N2"), do_axial=False)
        out["id"] = sid
        out["hill_formula"] = a.symbols.formula.reduce()[0].format("hill")
        return out
    except Exception as e:
        return {"ok": False, "id": sid, "err": repr(e)[:120]}


def _load_core_targets(sp: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    xp = RAW / "aksu2025_cofspace_diffusion_2026-12-29/COFSpace/Simulated-1060CoRECOFs-GasUptakeData.xlsx"
    ids = sp["id"].astype(str).tolist()
    targets, author_kh = {}, {}
    pub_geo = pub_comp = None
    col_map = {
        "CO2": ("CO2-0.1bar (mol/kg)", "CO2-1bar (mol/kg)", "CO2-5 bar (mol/kg)", "CO2-10 bar (mol/kg)", "KCO2 (mol/kg/Pa)"),
        "CH4": ("CH4-0.1 bar (mol/kg)", "CH4-1 bar (mol/kg)", "CH4-5 bar (mol/kg)", "CH4-10 bar (mol/kg)", "KCH4 (mol/kg/Pa)"),
        "H2":  ("H2-0.1bar (mol/kg)", "H2-1bar (mol/kg)", "H2-5 bar (mol/kg)", "H2-10 bar (mol/kg)", "KH2 (mol/kg/Pa)"),
        "N2":  ("N2-0.1bar (mol/kg)", "N2-1bar (mol/kg)", "N2-5 bar (mol/kg)", "N2-10 bar (mol/kg)", "KN2 (mol/kg/Pa)"),
        "O2":  ("O2-0.1 bar (mol/kg)", "O2-1 bar (mol/kg)", "O2-5 bar (mol/kg)", "O2-10 bar (mol/kg)", "KO2 (mol/kg/Pa)"),
    }
    for gas, (c01, c1, c5, c10, ckh) in col_map.items():
        sh = pd.read_excel(xp, sheet_name=gas).rename(columns={"φ": "Porosity"})
        sh["id"] = sh["ID"].astype(str)
        sh = sh.set_index("id").loc[ids]
        for p_str, col in zip(PRESSURES, (c01, c1, c5, c10)):
            targets[f"{gas}_{p_str}bar"] = sh[col].astype(float).values
        author_kh[gas] = np.log10(np.clip(sh[ckh].astype(float).values, 1e-12, None))
        if pub_geo is None:
            pub_geo = sh[["PLD (Å)", "LCD (Å)", "Sacc (m2/g)", "Porosity"]].astype(float).values
            pub_comp = sh[["%C", "%H", "%N", "%O", "%Metalloid", "%Halogen", "%Ametal"]].astype(float).values

    zar_csv = glob.glob(str(TRIAGE_UNPACK / "zar/*/Dataset-CORE_COFs.csv"))[0]
    zar = pd.read_csv(zar_csv, encoding="cp1252")
    zar.columns = [c.strip() for c in zar.columns]
    zar["id"] = zar["Filename"].astype(str).str.replace(".cif", "", regex=False).str.replace(r"\.0$", "", regex=True).str.strip()
    zar = zar.drop_duplicates("id").set_index("id")
    zar_aligned = pd.DataFrame(index=ids)
    for col in ("Excess-urea", "Excess-water", "Excess-urea-water"):
        zar_aligned[col] = zar[col].reindex(ids).values if col in zar.columns else np.nan
    return {"targets": targets, "author_kh": author_kh, "pub_geo": pub_geo, "pub_comp": pub_comp}, zar_aligned.reset_index(drop=True)


# Shared worker globals for parallel 20-target model evaluation (read-only after fork)
_G_DATA = {}


def _eval_one_target(job: tuple[str, str]) -> dict:
    """Evaluate all feature blocks x models (Ridge, SVR, XGBoost, LightGBM, ExtraTrees) for one (gas, pressure)."""
    gas, p_str = job
    tkey = f"{gas}_{p_str}bar"
    D = _G_DATA
    N = D["N"]
    idx_dev, idx_te, cv_dev = D["idx_dev"], D["idx_te"], D["cv_dev"]
    g_dev, g_te = D["g_dev"], D["g_te"]
    unseen_in_te = D["unseen_in_te"]
    perm = D["perm"]

    X_base_pub = D["X_base_pub"]
    X_s1_strong = D["X_s1_strong"]
    X_s1_struct = D["X_s1_struct"]
    tp_rad_flat = D["tp_rad_flat"]
    tp_rad_grav = D["tp_rad_grav"]
    tp_axial = D["tp_axial"]
    X_pes1 = D["pes_1pt"][gas]
    X_pes2 = D["pes_2ps"][gas]
    X_au_kh = D["author_kh"][gas][:, None]

    y_raw = D["targets"][tkey]
    y_log = np.log10(np.clip(y_raw, 1e-4, None))

    fsets = {
        "M0_pub_geo_comp": [(X_base_pub, None, 1.0)],
        "M1_atomMKS_1pt_strong": [(X_s1_strong, None, 1.0)],
        "M2_geom_2PS_radial": [(X_s1_strong, None, 1.0), (tp_rad_flat, 35, 1.5), (tp_rad_grav, 20, 1.0)],
        "M2b_geom_2PS_rad_axial": [
            (X_s1_strong, None, 1.0), (tp_rad_flat, 35, 1.5), (tp_rad_grav, 20, 1.0), (tp_axial, 25, 1.0),
        ],
        "M2_shuffled_control": [
            (X_s1_strong, None, 1.0), (tp_rad_flat[perm], 35, 1.5), (tp_rad_grav[perm], 20, 1.0),
        ],
        "E1_LJ_PES_1pt_hist": [(X_s1_strong, None, 1.0), (X_pes1, None, 1.5)],
        "E1b_author_Widom_KH": [(X_s1_strong, None, 1.0), (X_au_kh, None, 2.0)],
        "E2_LJ_PES_plus_PES_2PS": [(X_s1_strong, None, 1.0), (X_pes1, None, 1.5), (X_pes2, 20, 1.2)],
        "M3_Full_Geom2PS_plus_PES": [
            (X_s1_strong, None, 1.0), (tp_rad_flat, 20, 1.0), (tp_rad_grav, 15, 0.8),
            (X_pes1, None, 1.5), (X_pes2, 15, 1.0),
        ],
    }

    model_specs = {
        "ridge": ("ridge", {}),
        "svr": ("svr", {"C": 5.0, "epsilon": 0.015, "gamma": "scale"}),
        "xgb": ("xgb", {"n_estimators": 300, "learning_rate": 0.045, "max_depth": 4,
                        "min_child_weight": 3.0, "subsample": 0.8, "colsample_bytree": 0.7}),
        "lgbm": ("lgbm", {"n_estimators": 300, "learning_rate": 0.045, "num_leaves": 23, "min_child_samples": 12}),
        "et": ("et", {"n_estimators": 200, "max_features": 0.5, "min_samples_leaf": 2}),
    }
    run_models = ("ridge", "svr", "xgb", "lgbm", "et") if p_str == "1" else ("ridge", "svr", "xgb", "lgbm")

    rows = []
    oof_map, te_map = {}, {}
    for fs_name, blocks in fsets.items():
        blocks_dev = [(X[idx_dev], k, w) for X, k, w in blocks]
        for mk in run_models:
            mn, mp = model_specs[mk]
            p_oof = common.oof_cv_predict(blocks_dev, y_log[idx_dev], cv_dev, mn, mp, seed=42, n_jobs=1)
            p_te = common.fit_predict_split(blocks, y_log, idx_dev, idx_te, mn, mp, seed=42, n_jobs=1)
            mc = common.regression_metrics(y_log[idx_dev], p_oof)
            mt = common.regression_metrics(y_log[idx_te], p_te)
            mu = common.regression_metrics(y_log[idx_te][unseen_in_te], p_te[unseen_in_te])
            # Physical mol/kg MAE & RMSE (with unbiased smearing correction from dev OOF residuals)
            smear = float(np.mean(10.0 ** (y_log[idx_dev] - p_oof)))
            q_oof = (10.0 ** p_oof) * smear
            q_te = (10.0 ** p_te) * smear
            mae_mol_cv = float(np.mean(np.abs(y_raw[idx_dev] - q_oof)))
            rmse_mol_cv = float(np.sqrt(np.mean((y_raw[idx_dev] - q_oof) ** 2)))
            mae_mol_te = float(np.mean(np.abs(y_raw[idx_te] - q_te)))
            rmse_mol_te = float(np.sqrt(np.mean((y_raw[idx_te] - q_te) ** 2)))
            rows.append({
                "target": tkey, "gas": gas, "pressure_bar": float(p_str),
                "feature_set": fs_name, "model": mk,
                "cv_mae_log10": mc["mae"], "cv_rmse_log10": mc["rmse"], "cv_mse_log10": mc["rmse"] ** 2,
                "cv_factor_err": float(10.0 ** mc["mae"]), "cv_spearman": mc["spearman"], "cv_r2": mc["r2"],
                "cv_mae_molkg": mae_mol_cv, "cv_rmse_molkg": rmse_mol_cv,
                "test_mae_log10": mt["mae"], "test_rmse_log10": mt["rmse"], "test_mse_log10": mt["rmse"] ** 2,
                "test_factor_err": float(10.0 ** mt["mae"]), "test_spearman": mt["spearman"], "test_r2": mt["r2"],
                "test_mae_molkg": mae_mol_te, "test_rmse_molkg": rmse_mol_te,
                "test_unseen_mae_log10": mu["mae"], "test_unseen_rmse_log10": mu["rmse"], "test_unseen_r2": mu["r2"],
            })
            oof_map[(fs_name, mk)] = p_oof
            te_map[(fs_name, mk)] = p_te

    # Paired cluster bootstrap on physical MAE & RMSE (log10 mol/kg) for headline 1-bar targets
    b_rows = []
    if p_str == "1":
        for metric_name in ("mae", "rmse"):
            for lbl, fa, fb, mk, is_t in [
                (f"{tkey}: Geom2PS vs 1pt (Ridge, CV)", "M1_atomMKS_1pt_strong", "M2_geom_2PS_radial", "ridge", False),
                (f"{tkey}: Geom2PS vs 1pt (SVR, CV)", "M1_atomMKS_1pt_strong", "M2_geom_2PS_radial", "svr", False),
                (f"{tkey}: Geom2PS vs 1pt (XGB, CV)", "M1_atomMKS_1pt_strong", "M2_geom_2PS_radial", "xgb", False),
                (f"{tkey}: LJ_PES1 vs Geom2PS (SVR, CV)", "M2_geom_2PS_radial", "E1_LJ_PES_1pt_hist", "svr", False),
                (f"{tkey}: Full_MKS_PES vs LJ_PES1 (XGB, CV)", "E1_LJ_PES_1pt_hist", "M3_Full_Geom2PS_plus_PES", "xgb", False),
                (f"{tkey}: Geom2PS vs Shuffled (SVR, CV)", "M2_shuffled_control", "M2_geom_2PS_radial", "svr", False),
                (f"{tkey}: Geom2PS vs 1pt (SVR, TEST)", "M1_atomMKS_1pt_strong", "M2_geom_2PS_radial", "svr", True),
                (f"{tkey}: Geom2PS vs 1pt (XGB, TEST)", "M1_atomMKS_1pt_strong", "M2_geom_2PS_radial", "xgb", True),
                (f"{tkey}: Full_MKS_PES vs LJ_PES1 (XGB, TEST)", "E1_LJ_PES_1pt_hist", "M3_Full_Geom2PS_plus_PES", "xgb", True),
            ]:
                if is_t:
                    rb = common.paired_cluster_bootstrap(y_log[idx_te], te_map[(fa, mk)], te_map[(fb, mk)], g_te, metric_name)
                else:
                    rb = common.paired_cluster_bootstrap(y_log[idx_dev], oof_map[(fa, mk)], oof_map[(fb, mk)], g_dev, metric_name)
                rb["metric"] = metric_name
                rb["comparison"] = lbl
                b_rows.append(rb)

    # Save select predictions for plotting
    saved_preds = {}
    if p_str == "1" or (gas in ("CO2", "CH4") and p_str in ("0.1", "10")):
        for fs_keep in ("M1_atomMKS_1pt_strong", "M2_geom_2PS_radial", "E1_LJ_PES_1pt_hist", "M3_Full_Geom2PS_plus_PES"):
            for mk in ("svr", "xgb"):
                arr = np.full(N, np.nan)
                arr[idx_dev] = oof_map[(fs_keep, mk)]
                arr[idx_te] = te_map[(fs_keep, mk)]
                saved_preds[f"pred_{tkey}_{fs_keep}_{mk}"] = arr

    return {"tkey": tkey, "rows": rows, "boot": b_rows, "preds": saved_preds, "y_log": y_log}


def _extract_ood_redd_and_crafted(core_dev_formulas: set[str]) -> tuple[dict, dict]:
    # --- A. ReDD-COFFEE 2D COFs ---
    redd_npz = OUT_DIR / "ood_redd_2d_features.npz"
    redd_meta_csv = OUT_DIR / "ood_redd_2d_labels.csv"
    if redd_npz.exists() and redd_meta_csv.exists():
        print("Loading cached ReDD-COFFEE 2D OOD features...")
        redd_pack = {"df": pd.read_csv(redd_meta_csv), "Z": np.load(redd_npz, allow_pickle=True)}
    else:
        print("\nExtracting External OOD Test A: ReDD-COFFEE 2D COFs (across 11 linkage families)...")
        res = pd.read_csv(
            RAW / "reddcoffee_co2_2d_2026-12-29/co2_hts_2024/Step2_MachineLearning/data/input/results.csv",
            sep=";",
        )
        core_map = {"28": "26", "29": "27", "30": "28", "31": "29", "32": "30", "33": "31", "34": "32", "35": "34", "36": "33"}
        term_map = {"03-12": "03-07", "12-12": "09-07"}

        def remap_name(name: str) -> str:
            toks = []
            for tok in str(name).split("_"):
                m = re.match(r"^(\d\d)-(\d\d)-(\d\d)$", tok)
                if m:
                    a_, b_, c_ = m.groups()
                    a_ = core_map.get(a_, a_)
                    bc = term_map.get(f"{b_}-{c_}", f"{b_}-{c_}")
                    toks.append(f"{a_}-{bc}")
                else:
                    toks.append(tok)
            return "_".join(toks)

        res["struct_remapped"] = [remap_name(x) for x in res["struct"]]
        wanted = set(res["struct_remapped"])
        res_by_rm = res.drop_duplicates("struct_remapped").set_index("struct_remapped")

        jobs, fam_map = [], {}
        for tpath in sorted(glob.glob(str(RAW / "reddcoffee_co2_2d_2026-12-29/structures_2d/*_2D.tar.xz"))):
            fam = os.path.basename(tpath).replace("_2D.tar.xz", "")
            with tarfile.open(tpath) as tf:
                for mem in tf.getmembers():
                    if not mem.name.endswith("_optimized.chk"):
                        continue
                    sid = os.path.basename(mem.name).replace("_optimized.chk", "")
                    if sid in wanted:
                        txt = tf.extractfile(mem).read().decode("utf-8", errors="replace")
                        jobs.append((sid, txt, "chk"))
                        fam_map[sid] = fam
        print(f"  Matched {len(jobs)} ReDD-COFFEE 2D structures across {len(set(fam_map.values()))} families")
        t0 = time.perf_counter()
        with Pool(7) as pool:
            out_list = pool.map(_worker_ood_cif, jobs, chunksize=8)
        ok_list = [r for r in out_list if r.get("ok")]
        print(f"  Extracted {len(ok_list)}/{len(jobs)} ReDD-COFFEE 2D COFs in {time.perf_counter()-t0:.1f}s")
        rows = []
        for r in ok_list:
            sid = r["id"]
            rl = res_by_rm.loc[sid]
            rows.append({
                "id": sid, "family": fam_map[sid], "hill_formula": r["hill_formula"],
                "unseen_formula": r["hill_formula"] not in core_dev_formulas, "rho": r["rho"],
                "CO2_10bar": float(rl["co2_ads [mg/g]"]) / 44.01,
                "CO2_0.1bar": float(rl["co2_des [mg/g]"]) / 44.01,
                "N2_10bar": float(rl["n2_ads [mg/g]"]) / 28.0134,
            })
        redd_df = pd.DataFrame(rows)
        redd_df.to_csv(redd_meta_csv, index=False)
        np.savez_compressed(
            redd_npz,
            id=redd_df["id"].values.astype(str),
            one_pt=np.vstack([r["one_pt"] for r in ok_list]),
            tp_rad=np.stack([r["tp_rad"] for r in ok_list], axis=0),
            pes_1pt_CO2=np.vstack([r["pes_1pt"]["CO2"] for r in ok_list]),
            pes_1pt_N2=np.vstack([r["pes_1pt"]["N2"] for r in ok_list]),
            pes_2ps_CO2=np.vstack([r["pes_2ps"]["CO2"] for r in ok_list]),
            pes_2ps_N2=np.vstack([r["pes_2ps"]["N2"] for r in ok_list]),
        )
        redd_pack = {"df": redd_df, "Z": np.load(redd_npz, allow_pickle=True)}

    # --- B. CRAFTED 2.0.1 CURATED-COFs ---
    cr_npz = OUT_DIR / "ood_crafted_cof_features.npz"
    cr_meta_csv = OUT_DIR / "ood_crafted_cof_labels.csv"
    if cr_npz.exists() and cr_meta_csv.exists():
        print("Loading cached CRAFTED COF OOD features...")
        cr_pack = {"df": pd.read_csv(cr_meta_csv), "Z": np.load(cr_npz, allow_pickle=True)}
    else:
        print("\nExtracting External OOD Test B: CRAFTED 2.0.1 CURATED-COFs (DREIDING 298 K, Qeq & DDEC)...")
        target_pa = {1e4: "0.1bar", 1e5: "1bar", 5e5: "5bar", 1e6: "10bar"}
        jobs_cr, iso_labels = [], {}
        with tarfile.open(RAW / "crafted2023_isotherms_2026-12-29/CRAFTED-2.0.1.tar.xz") as tf:
            names = tf.getnames()
            name_set = set(names)
            qeq_cifs = sorted(
                n for n in names
                if n.startswith("CRAFTED-2.0.1/CIF_FILES/Qeq/")
                and n.endswith(".cif")
                and not os.path.basename(n).startswith("._")
                and re.match(r"^\d+N[23]", os.path.basename(n)[:-4])
            )
            for cn in qeq_cifs:
                cid = os.path.basename(cn)[:-4]
                rec = {}
                for chg in ("Qeq", "DDEC"):
                    for gas in ("CO2", "N2"):
                        iso_n = f"CRAFTED-2.0.1/ISOTHERM_FILES/{chg}_{cid}_DREIDING_{gas}_298.csv"
                        if iso_n not in name_set:
                            continue
                        txt = tf.extractfile(iso_n).read().decode("utf-8", errors="replace")
                        for ln in txt.splitlines():
                            if not ln.strip() or ln.startswith("#"):
                                continue
                            ps = ln.split(",")
                            p_val = float(ps[0])
                            for tp_pa, tag in target_pa.items():
                                if abs(p_val - tp_pa) / tp_pa < 1e-3:
                                    rec[f"{chg}_{gas}_{tag}"] = float(ps[1])
                if "Qeq_CO2_1bar" in rec and "Qeq_N2_1bar" in rec:
                    jobs_cr.append((cid, tf.extractfile(cn).read().decode("utf-8", errors="replace"), "cif"))
                    iso_labels[cid] = rec
        print(f"  Matched {len(jobs_cr)} CRAFTED CURATED-COFs")
        t0 = time.perf_counter()
        with Pool(7) as pool:
            out_cr = pool.map(_worker_ood_cif, jobs_cr, chunksize=8)
        ok_cr = [r for r in out_cr if r.get("ok")]
        print(f"  Extracted {len(ok_cr)}/{len(jobs_cr)} CRAFTED COFs in {time.perf_counter()-t0:.1f}s")
        rows_cr = []
        for r in ok_cr:
            cid = r["id"]
            rec = {"id": cid, "hill_formula": r["hill_formula"], "unseen_formula": r["hill_formula"] not in core_dev_formulas, "rho": r["rho"]}
            rec.update(iso_labels[cid])
            rows_cr.append(rec)
        cr_df = pd.DataFrame(rows_cr)
        cr_df.to_csv(cr_meta_csv, index=False)
        np.savez_compressed(
            cr_npz,
            id=cr_df["id"].values.astype(str),
            one_pt=np.vstack([r["one_pt"] for r in ok_cr]),
            tp_rad=np.stack([r["tp_rad"] for r in ok_cr], axis=0),
            pes_1pt_CO2=np.vstack([r["pes_1pt"]["CO2"] for r in ok_cr]),
            pes_1pt_N2=np.vstack([r["pes_1pt"]["N2"] for r in ok_cr]),
            pes_2ps_CO2=np.vstack([r["pes_2ps"]["CO2"] for r in ok_cr]),
            pes_2ps_N2=np.vstack([r["pes_2ps"]["N2"] for r in ok_cr]),
        )
        cr_pack = {"df": cr_df, "Z": np.load(cr_npz, allow_pickle=True)}

    return redd_pack, cr_pack


def run_study1() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(SPLITS_CSV, dtype={"id": str})
    data_dict, zar_df = _load_core_targets(sp)

    feat_npz = OUT_DIR / "core_cof_mks_pes_features.npz"
    if feat_npz.exists():
        print(f"Loading cached Study 1 CoRE-COF features from {feat_npz}")
        Z = np.load(feat_npz, allow_pickle=True)
    else:
        print(f"Extracting production h={H_BASE} Å atomMKS + 5-gas DREIDING LJ PES for {len(sp)} CoRE COFs...")
        t0 = time.perf_counter()
        with Pool(7) as pool:
            res = pool.map(_worker_core, sp["cif"].tolist(), chunksize=6)
        assert all(r.get("ok") for r in res)
        save_kw = {
            "id": sp["id"].values.astype(str),
            "rho": np.array([r["rho"] for r in res], dtype=np.float64),
            "h_used": np.array([r["h"] for r in res], dtype=np.float64),
            "lcd_grid": np.array([r["lcd_grid"] for r in res], dtype=np.float64),
            "one_pt": np.vstack([r["one_pt"] for r in res]),
            "tp_rad": np.stack([r["tp_rad"] for r in res], axis=0),
            "tp_cov": np.stack([r["tp_cov"] for r in res], axis=0),
            "tp_axial": np.vstack([r["tp_axial"] for r in res]),
        }
        for g in GASES:
            save_kw[f"pes_1pt_{g}"] = np.vstack([r["pes_1pt"][g] for r in res])
            save_kw[f"pes_2ps_{g}"] = np.vstack([r["pes_2ps"][g] for r in res])
        np.savez_compressed(feat_npz, **save_kw)
        print(f"Extracted 1060/1060 in {time.perf_counter()-t0:.1f}s")
        Z = np.load(feat_npz, allow_pickle=True)

    N = len(sp)
    one_pt = Z["one_pt"].astype(np.float64)
    tp_rad_3d = Z["tp_rad"].astype(np.float64)
    tp_cov_3d = Z["tp_cov"].astype(np.float64)
    tp_rad_flat = tp_rad_3d.reshape(N, -1)
    tp_axial = Z["tp_axial"].astype(np.float64)
    rho = Z["rho"].astype(np.float64)
    tp_rad_grav = tp_rad_flat / np.maximum(rho[:, None], 1e-4)

    X_base_pub = np.column_stack([
        data_dict["pub_geo"], rho, 1.0 / np.maximum(rho, 1e-4), np.log10(np.maximum(rho, 1e-4)), data_dict["pub_comp"]
    ])
    X_s1_strong = np.hstack([X_base_pub, one_pt])

    idx_dev = np.flatnonzero(sp["split"].values != "test")
    idx_te = np.flatnonzero(sp["split"].values == "test")
    cv_dev = sp.loc[idx_dev, "cv_fold"].values
    g_dev = sp.loc[idx_dev, "strict_group"].values
    g_te = sp.loc[idx_te, "base_name"].values
    unseen_in_te = sp.loc[idx_te, "test_formula_unseen"].values
    perm = np.random.default_rng(101).permutation(N)

    # Physics check: LJ K_H vs RASPA3 Widom K_H
    kh_diag = {}
    for g in GASES:
        kh_lj = Z[f"pes_1pt_{g}"][:, 0]
        kh_au = data_dict["author_kh"][g]
        kh_diag[g] = {
            "pearson_r": float(np.corrcoef(kh_lj, kh_au)[0, 1]),
            "spearman_rho": float(pd.Series(kh_lj).corr(pd.Series(kh_au), method="spearman")),
            "mae_dex": float(np.mean(np.abs(kh_lj - kh_au))),
        }
    print("Physics Check (LJ K_H vs RASPA3 Widom K_H):", json.dumps(kh_diag, indent=2))

    # Populate fork-shared globals and run ALL 20 targets in parallel across 6 workers!
    _G_DATA.clear()
    _G_DATA.update({
        "N": N, "idx_dev": idx_dev, "idx_te": idx_te, "cv_dev": cv_dev,
        "g_dev": g_dev, "g_te": g_te, "unseen_in_te": unseen_in_te, "perm": perm,
        "X_base_pub": X_base_pub, "X_s1_strong": X_s1_strong, "X_s1_struct": one_pt,
        "tp_rad_flat": tp_rad_flat, "tp_rad_grav": tp_rad_grav, "tp_axial": tp_axial,
        "pes_1pt": {g: Z[f"pes_1pt_{g}"].astype(np.float64) for g in GASES},
        "pes_2ps": {g: Z[f"pes_2ps_{g}"].astype(np.float64) for g in GASES},
        "author_kh": data_dict["author_kh"], "targets": data_dict["targets"],
    })

    jobs = [(g, p) for g in GASES for p in PRESSURES]
    print(f"\n=== Study 1A: Running all {len(jobs)} (gas x pressure) benchmarks in parallel on 6 workers ===")
    t0 = time.perf_counter()
    with Pool(6) as pool:
        t_outs = pool.map(_eval_one_target, jobs)
    print(f"All 20 targets finished in {time.perf_counter()-t0:.1f}s!")

    all_rows, boot_rows = [], []
    pred_store = sp[["id", "cof_name", "type_dim", "topology", "base_name", "hill_formula", "split", "test_formula_unseen"]].copy()
    pred_store["rho"] = rho
    pred_store["lcd_grid"] = Z["lcd_grid"]
    for out in t_outs:
        all_rows.extend(out["rows"])
        boot_rows.extend(out["boot"])
        pred_store[f"y_{out['tkey']}"] = out["y_log"]
        for k, v in out["preds"].items():
            pred_store[k] = v
        # Print crisp physical MAE [dex] summary for XGBoost & SVR!
        for mk in ("svr", "xgb"):
            sub = {r["feature_set"]: r for r in out["rows"] if r["model"] == mk}
            if mk == "xgb":
                print(
                    f"  {out['tkey']:10s} [XGB Test MAE dex]: "
                    f"M0={sub['M0_pub_geo_comp']['test_mae_log10']:.4f} | "
                    f"1pt={sub['M1_atomMKS_1pt_strong']['test_mae_log10']:.4f} | "
                    f"Geom2PS={sub['M2_geom_2PS_radial']['test_mae_log10']:.4f} | "
                    f"LJ_PES1={sub['E1_LJ_PES_1pt_hist']['test_mae_log10']:.4f} | "
                    f"Full={sub['M3_Full_Geom2PS_plus_PES']['test_mae_log10']:.4f} "
                    f"(factor {sub['M3_Full_Geom2PS_plus_PES']['test_factor_err']:.2f}x, "
                    f"ρ={sub['M3_Full_Geom2PS_plus_PES']['test_spearman']:.3f})"
                )

    for r, ap in zip(boot_rows, common.holm_bonferroni([r["p_two_sided"] for r in boot_rows])):
        r["p_holm"] = ap

    # Checkpoint Study 1A immediately so downstream stages never lose 1A compute!
    pd.DataFrame(all_rows).to_csv(OUT_DIR / "uptake_results.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(OUT_DIR / "bootstrap_tests.csv", index=False)
    pred_store.to_csv(OUT_DIR / "predictions.csv", index=False)

    # Study 1B: Lag-band mechanism decomposition (Ridge, SVR, XGBoost)
    print("\n=== Study 1B: Physical Mechanism Lag-Band Ablations (1-bar CH4, N2, CO2) ===")
    lags = np.arange(RAD_N) * RAD_DR
    lag_bands = {
        "band_0_2A (wall/curvature)": (lags > 0.0) & (lags <= 2.0),
        "band_2_5A (pi-stack/micropore)": (lags > 2.0) & (lags <= 5.0),
        "band_5_10A (pore diameter)": (lags > 5.0) & (lags <= 10.0),
        "band_10_15A (periodic spacing)": (lags > 10.0) & (lags < 15.0),
        "all_lags_gt0_raw_A": lags > 0.0,
        "all_lags_gt0_centered_cov": lags > 0.0,
    }
    mech_rows = []
    m_specs_s = {
        "ridge": ("ridge", {}),
        "svr": ("svr", {"C": 5.0, "epsilon": 0.015, "gamma": "scale"}),
        "xgb": ("xgb", {"n_estimators": 450, "learning_rate": 0.035, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.7}),
    }
    for gas in ("CH4", "N2", "CO2"):
        y_log = np.log10(np.clip(data_dict["targets"][f"{gas}_1bar"], 1e-4, None))
        for bname, mask in lag_bands.items():
            src = tp_cov_3d if "centered_cov" in bname else tp_rad_3d
            Xb = src[:, :, mask].reshape(N, -1)
            blocks = [(X_s1_strong, None, 1.0), (Xb, min(30, Xb.shape[1]), 1.5)]
            blocks_dev = [(X[idx_dev], k, w) for X, k, w in blocks]
            for mk in ("ridge", "svr", "xgb"):
                mn, mp = m_specs_s[mk]
                po = common.oof_cv_predict(blocks_dev, y_log[idx_dev], cv_dev, mn, mp, seed=42, n_jobs=6)
                mc = common.regression_metrics(y_log[idx_dev], po)
                mech_rows.append({
                    "gas": gas, "ablation": bname, "model": mk,
                    "cv_mae_log10": mc["mae"], "cv_rmse_log10": mc["rmse"], "cv_r2": mc["r2"],
                })
        sub = [r for r in mech_rows if r["gas"] == gas and r["model"] == "svr"]
        print(f"  {gas:4s} SVR CV MAE [dex] -> " + " | ".join(f"{r['ablation'].split()[0]}={r['cv_mae_log10']:.4f}" for r in sub))

    # Study 1C: Zarghami Urea Boundary-Condition Diagnostic (Ridge, SVR, ET, LGBM, XGB)
    print("\n=== Study 1C: Zarghami (2026) Aqueous Urea/Water Insertion Energy Diagnostic (kJ/mol) ===")
    zar_rows = []
    for zcol in ("Excess-urea", "Excess-water", "Excess-urea-water"):
        valid = zar_df[zcol].notna().values
        idx_v = np.flatnonzero(valid)
        y_z = zar_df.loc[valid, zcol].values.astype(float)
        sp_v = sp.iloc[idx_v].reset_index(drop=True)
        v_dev = np.flatnonzero(sp_v["split"].values != "test")
        v_te = np.flatnonzero(sp_v["split"].values == "test")
        v_cv = sp_v.loc[v_dev, "cv_fold"].values
        X_co2_pes = Z["pes_1pt_CO2"].astype(np.float64)[idx_v]
        z_fsets = {
            "Z0_pub_geo_comp": [(X_base_pub[idx_v], None, 1.0)],
            "Z1_atomMKS_1pt": [(X_s1_strong[idx_v], None, 1.0)],
            "Z2_plus_geom2PS": [(X_s1_strong[idx_v], None, 1.0), (tp_rad_flat[idx_v], 30, 1.2)],
            "Z3_plus_LJ_PES": [(X_s1_strong[idx_v], None, 1.0), (tp_rad_flat[idx_v], 30, 1.2), (X_co2_pes, None, 1.2)],
        }
        for zn, bl in z_fsets.items():
            bl_d = [(X[v_dev], k, w) for X, k, w in bl]
            for mk, (mn, mp) in [
                ("ridge", ("ridge", {})),
                ("svr", ("svr", {"C": 5.0, "epsilon": 0.2, "gamma": "scale"})),
                ("xgb", ("xgb", {"n_estimators": 450, "learning_rate": 0.035, "max_depth": 4})),
                ("lgbm", ("lgbm", {"n_estimators": 400, "learning_rate": 0.035, "num_leaves": 23})),
                ("et", ("et", {"n_estimators": 250, "max_features": 0.5, "min_samples_leaf": 2})),
            ]:
                po = common.oof_cv_predict(bl_d, y_z[v_dev], v_cv, mn, mp, seed=42, n_jobs=6)
                pt = common.fit_predict_split(bl, y_z, v_dev, v_te, mn, mp, seed=42, n_jobs=6)
                mc = common.regression_metrics(y_z[v_dev], po)
                mt = common.regression_metrics(y_z[v_te], pt)
                zar_rows.append({
                    "target": zcol, "feature_set": zn, "model": mk,
                    "cv_mae_kjmol": mc["mae"], "cv_rmse_kjmol": mc["rmse"], "cv_r2": mc["r2"],
                    "test_mae_kjmol": mt["mae"], "test_rmse_kjmol": mt["rmse"], "test_r2": mt["r2"], "test_spearman": mt["spearman"],
                })
        sub = [r for r in zar_rows if r["target"] == zcol and r["model"] == "xgb"]
        print(f"  {zcol:18s} [XGB Test MAE kJ/mol]: " + " | ".join(f"{r['feature_set']}={r['test_mae_kjmol']:.2f} (RMSE={r['test_rmse_kjmol']:.2f})" for r in sub))

    # Study 1D: True Zero-Shot External OOD Transfer (ReDD-COFFEE 2D + CRAFTED COFs)
    core_dev_formulas = set(sp.loc[idx_dev, "hill_formula"])
    redd_pack, cr_pack = _extract_ood_redd_and_crafted(core_dev_formulas)

    print("\n=== Study 1D: True Zero-Shot External OOD Transfer (Trained ONLY on CoRE-COF dev, ZERO fine-tuning!) ===")
    ood_rows = []
    ood_models_cfg = {
        "ridge": ("ridge", {}),
        "svr": ("svr", {"C": 5.0, "epsilon": 0.015, "gamma": "scale"}),
        "xgb": ("xgb", {"n_estimators": 450, "learning_rate": 0.035, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.7}),
        "lgbm": ("lgbm", {"n_estimators": 400, "learning_rate": 0.035, "num_leaves": 23}),
    }

    def _eval_ood_target(dataset_name: str, gas: str, p_tag: str, y_ood_raw: np.ndarray, ood_Z, ood_unseen_mask: np.ndarray):
        valid = np.isfinite(y_ood_raw) & (y_ood_raw > 1e-5)
        if valid.sum() < 20:
            return
        y_core = np.log10(np.clip(data_dict["targets"][f"{gas}_{p_tag}"], 1e-4, None))
        y_ood = np.log10(np.clip(y_ood_raw[valid], 1e-4, None))

        c_one, c_rad, c_grav = one_pt, tp_rad_flat, tp_rad_grav
        c_p1 = Z[f"pes_1pt_{gas}"].astype(np.float64)
        c_p2 = Z[f"pes_2ps_{gas}"].astype(np.float64)

        o_one = ood_Z["one_pt"].astype(np.float64)[valid]
        o_rho = np.maximum(o_one[:, 0], 1e-4)
        o_rad = ood_Z["tp_rad"].astype(np.float64)[valid].reshape(valid.sum(), -1)
        o_grav = o_rad / o_rho[:, None]
        o_p1 = ood_Z[f"pes_1pt_{gas}"].astype(np.float64)[valid]
        o_p2 = ood_Z[f"pes_2ps_{gas}"].astype(np.float64)[valid]

        ood_fsets = {
            "OOD_struct_1pt": ([(c_one, None, 1.0)], [o_one]),
            "OOD_struct_geom2PS": ([(c_one, None, 1.0), (c_rad, 35, 1.5), (c_grav, 20, 1.0)], [o_one, o_rad, o_grav]),
            "OOD_struct_PES_1pt": ([(c_one, None, 1.0), (c_p1, None, 1.5)], [o_one, o_p1]),
            "OOD_struct_Full_MKS_PES": (
                [(c_one, None, 1.0), (c_rad, 20, 1.0), (c_grav, 15, 0.8), (c_p1, None, 1.5), (c_p2, 15, 1.0)],
                [o_one, o_rad, o_grav, o_p1, o_p2],
            ),
        }
        unseen_v = ood_unseen_mask[valid]
        for fs_n, (c_blocks, o_list) in ood_fsets.items():
            X_c_list = [b[0][idx_dev] for b in c_blocks]
            bt = common.BlockTransformer([b[1] for b in c_blocks], [b[2] for b in c_blocks]).fit(X_c_list)
            X_tr = bt.transform(X_c_list)
            X_ev = bt.transform(o_list)
            for mk, (mn, mp) in ood_models_cfg.items():
                if mk in ("ridge", "svr"):
                    sc = StandardScaler().fit(X_tr)
                    Xtr_m, Xev_m = sc.transform(X_tr), sc.transform(X_ev)
                else:
                    Xtr_m, Xev_m = X_tr, X_ev
                m = common.make_model(mn, mp, seed=42, n_jobs=6).fit(Xtr_m, y_core[idx_dev])
                p_ood = m.predict(Xev_m)
                ma = common.regression_metrics(y_ood, p_ood)
                mu = common.regression_metrics(y_ood[unseen_v], p_ood[unseen_v]) if unseen_v.sum() >= 20 else ma
                ood_rows.append({
                    "ood_dataset": dataset_name, "gas": gas, "pressure": p_tag,
                    "n_total": int(valid.sum()), "n_unseen_formula": int(unseen_v.sum()),
                    "feature_set": fs_n, "model": mk,
                    "mae_log10": ma["mae"], "rmse_log10": ma["rmse"], "mse_log10": ma["rmse"] ** 2,
                    "factor_err": float(10.0 ** ma["mae"]), "spearman": ma["spearman"], "r2": ma["r2"],
                    "unseen_mae_log10": mu["mae"], "unseen_rmse_log10": mu["rmse"], "unseen_spearman": mu["spearman"],
                })
        sub = [r for r in ood_rows if r["ood_dataset"] == dataset_name and r["gas"] == gas and r["pressure"] == p_tag and r["model"] == "xgb"]
        print(f"  {dataset_name:22s} {gas}_{p_tag:6s} (n={int(valid.sum()):3d}, unseen={int(unseen_v.sum()):3d}) [XGB MAE dex]: " +
              " | ".join(f"{r['feature_set'].replace('OOD_struct_','')}={r['mae_log10']:.3f}(ρ={r['spearman']:.3f})" for r in sub))

    rdf = redd_pack["df"]
    for gas, p_tag, col in [("CO2", "0.1bar", "CO2_0.1bar"), ("CO2", "10bar", "CO2_10bar"), ("N2", "10bar", "N2_10bar")]:
        _eval_ood_target("ReDD-COFFEE-2D (MM3)", gas, p_tag, rdf[col].values, redd_pack["Z"], rdf["unseen_formula"].values)

    cdf = cr_pack["df"]
    for chg in ("Qeq", "DDEC"):
        for gas in ("CO2", "N2"):
            for p_tag in ("0.1bar", "1bar", "5bar", "10bar"):
                col = f"{chg}_{gas}_{p_tag}"
                if col in cdf.columns:
                    _eval_ood_target(f"CRAFTED-COF ({chg})", gas, p_tag, cdf[col].values, cr_pack["Z"], cdf["unseen_formula"].values)

    pd.DataFrame(all_rows).to_csv(OUT_DIR / "uptake_results.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(OUT_DIR / "bootstrap_tests.csv", index=False)
    pd.DataFrame(mech_rows).to_csv(OUT_DIR / "mechanism_lag_ablations.csv", index=False)
    pd.DataFrame(zar_rows).to_csv(OUT_DIR / "zarghami_urea_diagnostic.csv", index=False)
    pd.DataFrame(ood_rows).to_csv(OUT_DIR / "ood_external_results.csv", index=False)
    pred_store.to_csv(OUT_DIR / "predictions.csv", index=False)

    summary = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "script": "code/nanoporous_mks/study1_uptake.py",
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "param_tables_sha256": common.param_tables_sha256(),
        "grid_params": {"h_base": H_BASE, "max_voxels": MAX_VOXELS, "r_cut_df": R_CUT_DF, "r_cut_lj": R_CUT_LJ},
        "kh_physics_check": kh_diag,
        "bootstrap_tests": boot_rows,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT_DIR / "README.md").write_text(f"""# Study 1: Pore-Space MKS vs. 3D LJ Energy Grids for Gas Uptake in Experimental COFs (`study1_cof_uptake_v1`)

- **Date:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}
- **Script:** `code/nanoporous_mks/study1_uptake.py`
- **Primary dataset:** Aksu & Keskin (2025) 1,060 CoRE COFs (5 gases × 4 pressures = 20 targets) + Zarghami (2026) 997 matched urea insertion energies.
- **External zero-shot OOD tests:** ReDD-COFFEE 2D COFs (`n={len(rdf)}`) and CRAFTED 2.0.1 CURATED-COFs (`n={len(cdf)}`, Qeq & DDEC DREIDING 298 K).
- **Models:** Ridge, XGBoost, LightGBM, SVR, ExtraTrees — strict train-only PCA, physical error metrics (MAE, RMSE, MSE, multiplicative factor $10^{{\\text{{MAE}}}}$, mol/kg MAE/RMSE, Spearman $\\rho$).
- **Runtime:** {summary['elapsed_s']} s on 6–7 cores.
""")
    print(f"\nStudy 1 complete in {summary['elapsed_s']}s! Outputs written to {OUT_DIR}")


if __name__ == "__main__":
    run_study1()
