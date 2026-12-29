"""Study 3 (Judgment Pick 3 — Pore-Network Transport Kinetics & Spatial-Energy Fusion):
Xenon self-diffusion (log10 D_Xe) across 4,352 experimental CoRE-MOF-2019 frameworks
(Ren & Coudert, 2024; benchmarked directly against Bliek, Xu, Hardiagon & Coudert, July 2026 3D CNN + Fusion SOTA).

Key scientific innovation:
  Combines atomMKS exact periodic winding-vector percolation (`atommks.percolation.percolation_brackets`)
  directly on the 3D UFF Xe Lennard-Jones Potential Energy Surface (PES) to extract an exact
  atomMKS-native periodic saddle percolation barrier E_perc, alongside geometric & PES two-point
  statistics — testing whether interpretable spatial statistics reproduce the 2026 3D-CNN & Fusion SOTA.

Outputs saved to data/derived/study3_mof_xe_diffusion_v1/.
"""

from __future__ import annotations

import json
import math
import os
import sys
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
from atommks import measures, percolation, twopoint as tp
from atommks.geometry import distance_field

ROOT = Path("/home/ubuntu/projects/phd")
RAW = ROOT / "data" / "raw"
SPLITS_CSV = ROOT / "data" / "derived" / "nanoporous_mks_splits_v1" / "study3_mof_xe_splits.csv"
OUT_DIR = ROOT / "data" / "derived" / "study3_mof_xe_diffusion_v1"

H_BASE = 0.32
MAX_VOXELS = 850_000
R_CUT_DF = 18.0
R_CUT_LJ = 12.0
U_CAP = 50.0
LEVELS_1PT = (0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 4.0)
LEVELS_2PS = (0.0, 1.0, 1.5, 1.75, 2.0, 2.5, 3.0)
RAD_DR = 0.25
RAD_N = 48  # 0 to 11.75 Å
F_HIST_EDGES = np.linspace(-1.5, 12.5, 29)  # 28 bins


def _extract_one_mof(cif_path: str) -> dict:
    """Compute geometric atomMKS + 3D UFF Xe PES + exact periodic winding-vector energy percolation + PES 2PS."""
    try:
        a = common.read_cif_fast(cif_path)
        vol = float(a.get_volume())
        rho = float(a.get_masses().sum()) / max(vol, 1e-6) * 1.66053906660
        h = max(H_BASE, (vol / float(MAX_VOXELS)) ** (1.0 / 3.0))
        F, grid = distance_field(a, h=h, radii=common.FIXED_VDW_RADII, r_cut=R_CUT_DF, workers=1)

        # 1. Geometric atomMKS 1-pt: volume fractions, surface areas, histogram, grid PLD/LCD
        phi_1, area_1 = measures.grid_measures(F, LEVELS_1PT, delta=0.2)
        f_hist, _ = np.histogram(F.ravel(), bins=F_HIST_EDGES)
        f_hist = f_hist.astype(np.float64) / F.size
        lcd_g = float(2.0 * max(float(F.max()), 0.0))
        plds_g = percolation.limiting_diameters(F, (True, True, True), tol=0.05)
        pld_vals = sorted([0.0 if v is None else float(v) for v in plds_g], reverse=True)
        pld_max, pld_mid, pld_min = pld_vals[0], pld_vals[1], pld_vals[2]
        n_open_axes_xe = float(sum(1 for v in pld_vals if v >= 3.2))
        g_scal = np.clip(F.astype(np.float64), 0.0, 5.0) / 5.0
        g_mean = float(g_scal.mean())

        geom_1pt = np.concatenate([
            np.array([rho, 1.0 / max(rho, 1e-4), vol, lcd_g, pld_max, pld_mid, pld_min,
                      lcd_g - pld_max, n_open_axes_xe, g_mean, h], dtype=np.float64),
            phi_1, area_1, f_hist,
        ])

        # 2. 3D UFF Xe Lennard-Jones PES grid on the exact same voxels
        U = common.compute_lj_pes_grids(a, F, grid, ("Xe",), ff="uff", r_cut=R_CUT_LJ, u_cap=U_CAP)["Xe"]
        pes_vec, pes_sc = common.summarize_pes_grid(U, rho, T=298.0)

        # 3. EXACT atomMKS periodic winding-vector percolation on the 3D Xe PES!
        # Setting G = U_CAP - U >= r  <==>  U <= U_CAP - r: percolation_brackets(G) finds exact saddle energy E_perc!
        G_pes = (U_CAP - U).astype(np.float32)
        br = percolation.percolation_brackets(G_pes, (True, True, True), tol=0.25)
        e_perc_axes = []
        for b in br:
            if b is None:
                e_perc_axes.append(U_CAP)
            else:
                e_perc_axes.append(U_CAP - 0.5 * (b[0] + b[1]))
        e_perc_sorted = sorted(e_perc_axes)
        e_perc_min, e_perc_mid, e_perc_max = e_perc_sorted[0], e_perc_sorted[1], e_perc_sorted[2]
        # Transition-state activation barrier proxies (kJ/mol): saddle energy minus Boltzmann mean / minimum!
        ea_boltz = max(0.0, e_perc_min - pes_sc["U_boltz"])
        ea_min = max(0.0, e_perc_min - pes_sc["U_min"])
        ea_mid = max(0.0, e_perc_mid - pes_sc["U_boltz"])
        ea_max = max(0.0, e_perc_max - pes_sc["U_boltz"])
        n_pes_chans = float(sum(1 for e in e_perc_axes if e < 10.0))
        # Arrhenius diffusion proxy: -ea_boltz / (R*T*ln 10)
        rt_ln10 = common.KB_KJMOL * 298.0 * math.log(10.0)
        arrhenius_proxy = -ea_boltz / rt_ln10
        pes_perc_feats = np.concatenate([
            pes_vec,
            np.array([
                e_perc_min, e_perc_mid, e_perc_max,
                ea_boltz, ea_min, ea_mid, ea_max,
                n_pes_chans, arrhenius_proxy,
                math.exp(-min(ea_boltz, 50.0) / (common.KB_KJMOL * 298.0)),
            ], dtype=np.float64),
        ])

        # 4. Combined Geometric + PES Two-Point Statistics in ONE lag enumeration pass!
        N = F.size
        beta = 1.0 / (common.KB_KJMOL * 298.0)
        n_geom = len(LEVELS_2PS) + 1  # 8
        n_pes = 4                     # U<=0, U<=-5, e_att, b_norm
        stack = np.empty((N, n_geom + n_pes), dtype=np.float64)
        for ci, lv in enumerate(LEVELS_2PS):
            m = F >= lv
            stack[:, ci] = tp.autocorrelation(m).ravel() if np.any(m) else 0.0
        stack[:, len(LEVELS_2PS)] = tp.autocorrelation(g_scal).ravel()

        m_u0 = U <= 0.0
        m_u5 = U <= -5.0
        e_att = np.clip(-U.astype(np.float64) * beta, 0.0, 20.0) / 20.0
        b_raw = np.minimum(np.exp(np.clip(-U.astype(np.float64) * beta, -50.0, 8.0)), 500.0)
        bm = float(b_raw.mean())
        b_norm = b_raw / bm if bm > 1e-12 else b_raw

        stack[:, n_geom + 0] = tp.autocorrelation(m_u0).ravel() if np.any(m_u0) else 0.0
        stack[:, n_geom + 1] = tp.autocorrelation(m_u5).ravel() if np.any(m_u5) else 0.0
        stack[:, n_geom + 2] = tp.autocorrelation(e_att).ravel()
        stack[:, n_geom + 3] = tp.autocorrelation(b_norm).ravel()

        rv, _ = tp.lag_average_stack(stack, grid, tp.RadialNodes(RAD_DR, RAD_N))
        return {
            "ok": True,
            "geom_1pt": geom_1pt.astype(np.float32),
            "pes_perc": pes_perc_feats.astype(np.float32),
            "tp_geom": rv[:n_geom].astype(np.float32),   # (8, 48)
            "tp_pes": rv[n_geom:].astype(np.float32),    # (4, 48)
            "ea_boltz": float(ea_boltz),
            "e_perc_min": float(e_perc_min),
        }
    except Exception as e:
        return {"ok": False, "err": repr(e)[:120]}


def run_study3() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(SPLITS_CSV, dtype={"id": str})

    # Merge Ren & Coudert's published 12 descriptors cleanly
    b = RAW / "ren2024_mof_xe_diffusion_2026-12-29/citable_subset/164-Ren_JPhysChemC_2024/data"
    ren_all = pd.concat([pd.read_csv(b / "train.csv", index_col=0), pd.read_csv(b / "test.csv", index_col=0)], ignore_index=True)
    ren_all["id"] = ren_all["Structures"].astype(str)
    ren_all = ren_all.drop_duplicates("id")
    df = sp.merge(ren_all, on="id", how="left")
    assert len(df) == len(sp)

    feat_npz = OUT_DIR / "mof_xe_mks_pes_features.npz"
    if feat_npz.exists():
        print(f"Loading cached Study 3 features from {feat_npz}")
        Z = np.load(feat_npz, allow_pickle=True)
    else:
        print(f"Extracting Study 3 atomMKS + 3D Xe-UFF PES + winding-vector percolation for {len(df)} MOFs on 7 cores...")
        t0 = time.perf_counter()
        with Pool(7) as pool:
            res = pool.map(_extract_one_mof, df["cif"].tolist(), chunksize=8)
        ok_mask = np.array([r.get("ok", False) for r in res], dtype=bool)
        bad = [(df.loc[i, "id"], res[i].get("err")) for i in np.flatnonzero(~ok_mask)]
        print(f"Done in {time.perf_counter()-t0:.1f}s: {ok_mask.sum()}/{len(df)} OK, {len(bad)} failed {bad[:5]}")
        # Impute any rare failed CIF cleanly with NaN -> median imputed inside training folds only
        ok_first = next(r for r in res if r.get("ok"))
        g1 = np.vstack([r["geom_1pt"] if r.get("ok") else np.full_like(ok_first["geom_1pt"], np.nan) for r in res])
        pp = np.vstack([r["pes_perc"] if r.get("ok") else np.full_like(ok_first["pes_perc"], np.nan) for r in res])
        tg = np.stack([r["tp_geom"] if r.get("ok") else np.full_like(ok_first["tp_geom"], np.nan) for r in res], axis=0)
        tp_ = np.stack([r["tp_pes"] if r.get("ok") else np.full_like(ok_first["tp_pes"], np.nan) for r in res], axis=0)
        ea_b = np.array([r["ea_boltz"] if r.get("ok") else np.nan for r in res], dtype=np.float64)
        np.savez_compressed(
            feat_npz,
            id=df["id"].values.astype(str),
            ok=ok_mask,
            geom_1pt=g1,
            pes_perc=pp,
            tp_geom=tg,
            tp_pes=tp_,
            ea_boltz=ea_b,
        )
        Z = np.load(feat_npz, allow_pickle=True)

    N = len(df)
    ok_m = Z["ok"].astype(bool)
    geom_1pt = Z["geom_1pt"].astype(np.float64)
    pes_perc = Z["pes_perc"].astype(np.float64)
    tp_geom = Z["tp_geom"].astype(np.float64).reshape(N, -1)
    tp_pes = Z["tp_pes"].astype(np.float64).reshape(N, -1)
    ea_boltz = Z["ea_boltz"].astype(np.float64)

    # Physics validation: compare our atomMKS winding-vector barrier E_a vs Ren & Coudert's GrAED barrier_kjmol!
    valid_ea = ok_m & np.isfinite(ea_boltz) & np.isfinite(df["barrier_kjmol"].values)
    ea_spearman = float(pd.Series(ea_boltz[valid_ea]).corr(pd.Series(df.loc[valid_ea, "barrier_kjmol"].values), method="spearman"))
    ea_pearson = float(np.corrcoef(ea_boltz[valid_ea], df.loc[valid_ea, "barrier_kjmol"].values)[0, 1])
    print(f"\nPhysics check — atomMKS PES winding-vector barrier vs Ren GrAED barrier_kjmol: "
          f"Spearman rho = {ea_spearman:.4f}, Pearson r = {ea_pearson:.4f} (n={int(valid_ea.sum())})")

    # Feature sets matching Ren & Coudert (2024) + Bliek & Coudert (2026) comparison matrix!
    ren_geo_cols = [
        "Framework Mass (g/mol)", "Framework Density (kg/m^3)", "ASA_m2/cm3_1.2", "PO_VF_2.0",
        "D_f_vdw_uff298", "D_if_vdw_uff298", "delta_LCD_PLD", "1D_chan", "2D_chan", "3D_chan",
    ]
    ren_en_cols = ["Adsorption_enthalpy", "barrier_kjmol"]
    X_b0 = df[ren_geo_cols].astype(float).values
    X_ren12 = df[ren_geo_cols + ren_en_cols].astype(float).values
    perm = np.random.default_rng(303).permutation(N)

    ladder = {
        "B0_porosity_only": [(X_b0, None, 1.0)],
        "M1a_atomMKS_geom_1pt": [(X_b0, None, 1.0), (geom_1pt, None, 1.0)],
        "M1b_geom_2PS_only": [(tp_geom, 30, 1.5)],
        "M1_atomMKS_geom_1pt_2PS": [(X_b0, None, 1.0), (geom_1pt, None, 1.0), (tp_geom, 30, 1.2)],
        "E1_atomMKS_PES_perc_1pt": [(X_b0, None, 1.0), (geom_1pt, None, 1.0), (pes_perc, None, 1.5)],
        "M2_PES_2PS_only": [(pes_perc, None, 1.5), (tp_pes, 30, 1.5)],
        "M3_atomMKS_Full_noGrAED": [
            (X_b0, None, 1.0), (geom_1pt, None, 1.0), (tp_geom, 30, 1.0),
            (pes_perc, None, 1.5), (tp_pes, 30, 1.5),
        ],
        "R_Ren2024_GrAED12": [(X_ren12, None, 1.0)],
        "F_Fusion_MKS_plus_GrAED": [
            (X_ren12, None, 1.5), (geom_1pt, None, 1.0), (tp_geom, 30, 1.0),
            (pes_perc, None, 1.2), (tp_pes, 30, 1.2),
        ],
        "F_shuffled_2PS_control": [
            (X_ren12, None, 1.5), (geom_1pt, None, 1.0), (tp_geom[perm], 30, 1.0),
            (pes_perc, None, 1.2), (tp_pes[perm], 30, 1.2),
        ],
    }

    # Include Ren & Coudert's exact XGBoost hyperparameters alongside SVR, ExtraTrees, LightGBM, Ridge!
    models = {
        "ridge": ("ridge", {}),
        "svr": ("svr", {"C": 5.0, "epsilon": 0.05, "gamma": "scale"}),
        "et": ("et", {"n_estimators": 300, "max_features": 0.5, "min_samples_leaf": 2}),
        "lgbm": ("lgbm", {"n_estimators": 800, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 15}),
        "xgb": ("xgb", {
            "n_estimators": 1200, "learning_rate": 0.035, "max_depth": 4,
            "subsample": 0.75, "colsample_bytree": 0.75, "reg_alpha": 0.6, "reg_lambda": 1.0,
        }),
    }

    idx_dev = np.flatnonzero(df["split"].values != "test")
    idx_te = np.flatnonzero(df["split"].values == "test")
    cv_dev = df.loc[idx_dev, "cv_fold"].values
    g_dev = df.loc[idx_dev, "group"].values
    g_te = df.loc[idx_te, "group"].values
    y = df["y_log10_D"].values

    print("\n=== Study 3: CoRE-MOF-2019 Xe Diffusion (5-fold grouped CV + Official Ren & Coudert Test n=869) ===")
    cv_rows, te_rows = [], []
    oof_map, te_map = {}, {}
    for fname, blocks in ladder.items():
        blocks_dev = [(X[idx_dev], k, w) for X, k, w in blocks]
        for mk, (mn, mp) in models.items():
            po = common.oof_cv_predict(blocks_dev, y[idx_dev], cv_dev, mn, mp, seed=42, n_jobs=6)
            pt = common.fit_predict_split(blocks, y, idx_dev, idx_te, mn, mp, seed=42, n_jobs=6)
            mc = common.regression_metrics(y[idx_dev], po)
            mt = common.regression_metrics(y[idx_te], pt)
            cv_rows.append({"feature_set": fname, "model": mk, **mc})
            te_rows.append({"feature_set": fname, "model": mk, **mt})
            oof_map[(fname, mk)] = po
            te_map[(fname, mk)] = pt
        best_c = max([r for r in cv_rows if r["feature_set"] == fname], key=lambda r: r["r2"])
        cor_t = [r for r in te_rows if r["feature_set"] == fname and r["model"] == best_c["model"]][0]
        print(f"  {fname:26s} | CV ({best_c['model']:5s}): R²={best_c['r2']:.4f}, RMSE={best_c['rmse']:.4f}, MAE={best_c['mae']:.4f} "
              f"| TEST: R²={cor_t['r2']:.4f}, RMSE={cor_t['rmse']:.4f}, MAE={cor_t['mae']:.4f}")

    # Clean fixed-weight ensemble (XGB + LGBM + SVR) on key sets
    for fname in ("B0_porosity_only", "M1_atomMKS_geom_1pt_2PS", "M3_atomMKS_Full_noGrAED", "R_Ren2024_GrAED12", "F_Fusion_MKS_plus_GrAED"):
        po_e = 0.40 * oof_map[(fname, "xgb")] + 0.40 * oof_map[(fname, "lgbm")] + 0.20 * oof_map[(fname, "svr")]
        pt_e = 0.40 * te_map[(fname, "xgb")] + 0.40 * te_map[(fname, "lgbm")] + 0.20 * te_map[(fname, "svr")]
        mc = common.regression_metrics(y[idx_dev], po_e)
        mt = common.regression_metrics(y[idx_te], pt_e)
        cv_rows.append({"feature_set": fname, "model": "ensemble_gbdt_svr", **mc})
        te_rows.append({"feature_set": fname, "model": "ensemble_gbdt_svr", **mt})
        oof_map[(fname, "ensemble_gbdt_svr")] = po_e
        te_map[(fname, "ensemble_gbdt_svr")] = pt_e
        print(f"  [ENS] {fname:22s} | CV: R²={mc['r2']:.4f}, RMSE={mc['rmse']:.4f} | TEST: R²={mt['r2']:.4f}, RMSE={mt['rmse']:.4f}, MAE={mt['mae']:.4f}")

    # Paired cluster bootstrap tests on physical RMSE and MAE (log10 cm²/s)
    boot_rows = []
    for metric_name in ("rmse", "mae"):
        for lbl, fa, fb, mk, is_t in [
            ("M1_geom2PS vs M1a_1pt (Ridge, CV)", "M1a_atomMKS_geom_1pt", "M1_atomMKS_geom_1pt_2PS", "ridge", False),
            ("M1_geom2PS vs M1a_1pt (XGB, CV)", "M1a_atomMKS_geom_1pt", "M1_atomMKS_geom_1pt_2PS", "xgb", False),
            ("M1_geom2PS vs B0_porosity (XGB, CV)", "B0_porosity_only", "M1_atomMKS_geom_1pt_2PS", "xgb", False),
            ("M3_atomMKS_Full vs B0_porosity (XGB, CV)", "B0_porosity_only", "M3_atomMKS_Full_noGrAED", "xgb", False),
            ("M3_atomMKS_Full vs Ren2024_GrAED (XGB, CV)", "R_Ren2024_GrAED12", "M3_atomMKS_Full_noGrAED", "xgb", False),
            ("Fusion vs Ren2024_GrAED (XGB, CV)", "R_Ren2024_GrAED12", "F_Fusion_MKS_plus_GrAED", "xgb", False),
            ("Fusion vs Ren2024_GrAED (ENS, TEST)", "R_Ren2024_GrAED12", "F_Fusion_MKS_plus_GrAED", "ensemble_gbdt_svr", True),
            ("Fusion vs Shuffled2PS (XGB, TEST)", "F_shuffled_2PS_control", "F_Fusion_MKS_plus_GrAED", "xgb", True),
            ("M3_atomMKS_Full vs B0_porosity (ENS, TEST)", "B0_porosity_only", "M3_atomMKS_Full_noGrAED", "ensemble_gbdt_svr", True),
        ]:
            if is_t:
                rb = common.paired_cluster_bootstrap(y[idx_te], te_map[(fa, mk)], te_map[(fb, mk)], g_te, metric_name)
            else:
                rb = common.paired_cluster_bootstrap(y[idx_dev], oof_map[(fa, mk)], oof_map[(fb, mk)], g_dev, metric_name)
            rb["metric"] = metric_name
            rb["comparison"] = lbl
            boot_rows.append(rb)
    for r, ap in zip(boot_rows, common.holm_bonferroni([r["p_two_sided"] for r in boot_rows])):
        r["p_holm"] = ap
        print(f"  [{r['metric'].upper():4s}] {r['comparison']:45s}: {r['base']:.4f} -> {r['new']:.4f} delta={r['delta']:+.4f} [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] p_holm={ap:.4g}")

    # Save predictions table (including PLD > 6 Å regime analysis!)
    pred_df = df[["id", "group", "split", "y_log10_D", "D_f_vdw_uff298", "D_if_vdw_uff298", "barrier_kjmol", "Adsorption_enthalpy", "PO_VF_2.0"]].copy()
    pred_df["ea_boltz_atomMKS"] = ea_boltz
    pred_df["pld_grid_atomMKS"] = geom_1pt[:, 4]
    for fn, mk in [
        ("B0_porosity_only", "xgb"),
        ("M1_atomMKS_geom_1pt_2PS", "xgb"),
        ("M3_atomMKS_Full_noGrAED", "ensemble_gbdt_svr"),
        ("R_Ren2024_GrAED12", "xgb"),
        ("F_Fusion_MKS_plus_GrAED", "ensemble_gbdt_svr"),
    ]:
        arr = np.full(N, np.nan)
        arr[idx_dev] = oof_map[(fn, mk)]
        arr[idx_te] = te_map[(fn, mk)]
        pred_df[f"pred_{fn}_{mk}"] = arr
    pred_df.to_csv(OUT_DIR / "predictions.csv", index=False)
    pd.DataFrame(cv_rows).to_csv(OUT_DIR / "cv_results.csv", index=False)
    pd.DataFrame(te_rows).to_csv(OUT_DIR / "test_results.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(OUT_DIR / "bootstrap_tests.csv", index=False)

    summary = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "script": "code/nanoporous_mks/study3_xe_diffusion.py",
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "n_total": int(N),
        "n_ok": int(ok_m.sum()),
        "ea_atomMKS_vs_GrAED": {"spearman_rho": ea_spearman, "pearson_r": ea_pearson},
        "bootstrap_tests": boot_rows,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT_DIR / "README.md").write_text(f"""# Study 3: CoRE-MOF-2019 Xe Self-Diffusion — atomMKS Geometry, PES Winding-Vector Percolation & Spatial-Energy Fusion (`study3_mof_xe_diffusion_v1`)

- **Date:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}
- **Script:** `code/nanoporous_mks/study3_xe_diffusion.py`
- **Dataset:** Ren & Coudert (2024), 4,352 matched CoRE-MOF-2019 frameworks (official `unique_chemcomp`-grouped split: 2,612 train / 871 val / 869 official test).
- **Grid parameters:** `h={H_BASE} Å` (max {MAX_VOXELS:,} voxels), UFF Xe LJ PES (`r_cut={R_CUT_LJ} Å`), exact periodic winding-vector percolation (`atommks.percolation.percolation_brackets`).
- **Runtime:** {summary['elapsed_s']} s on 7 cores.
""")
    print(f"\nStudy 3 complete in {summary['elapsed_s']}s! Outputs written to {OUT_DIR}")


if __name__ == "__main__":
    run_study3()
