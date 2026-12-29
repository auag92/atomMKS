"""Finish Study 1B (lag-band ablations), Study 1C (Zarghami urea diagnostic),
and Study 1D (Zero-shot OOD validation on ReDD-COFFEE 2D + CRAFTED CURATED-COFs)
using cached Study 1A features & results (zero re-run of 1A).
"""

from __future__ import annotations

import glob
import io
import json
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
import study1_uptake as s1
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path("/home/ubuntu/projects/phd")
RAW = ROOT / "data" / "raw"
SPLITS_CSV = ROOT / "data" / "derived" / "nanoporous_mks_splits_v1" / "study1_core_cof_splits.csv"
OUT_DIR = ROOT / "data" / "derived" / "study1_cof_uptake_v1"

# Override voxel cap & distance-field cutoff for OOD giant mesoporous cells so resolution stays <= 0.50 A
# while completing in ~90s on 7 cores (using exact O(N_vox) cell-list LJ in common.py).
s1.MAX_VOXELS = 450_000
s1.R_CUT_DF = 18.0
REDD_MAX_VOL = 80_000.0
REDD_MAX_ATOMS = 2_400


def _worker_ood(args) -> dict:
    sid, raw_text, fmt = args
    try:
        if fmt == "chk":
            a = common.read_yaff_chk_text(raw_text)
        else:
            import ase.io
            a = ase.io.read(io.StringIO(raw_text), format="cif")
            a.pbc = True
        out = s1._extract_atoms_features(a, probes=("CO2", "N2"), do_axial=False)
        out["id"] = sid
        out["hill_formula"] = a.symbols.formula.reduce()[0].format("hill")
        return out
    except Exception as e:
        return {"ok": False, "id": sid, "err": repr(e)[:120]}


def _extract_ood_fast(core_dev_formulas: set[str]) -> tuple[dict, dict]:
    # --- A. ReDD-COFFEE 2D COFs (all eligible cells <= 80,000 A^3 so grid h <= 0.56 A) ---
    redd_npz = OUT_DIR / "ood_redd_2d_features.npz"
    redd_meta_csv = OUT_DIR / "ood_redd_2d_labels.csv"
    if redd_npz.exists() and redd_meta_csv.exists():
        print("Loading cached ReDD-COFFEE 2D OOD features...")
        redd_pack = {"df": pd.read_csv(redd_meta_csv), "Z": np.load(redd_npz, allow_pickle=True)}
    else:
        print("\nExtracting External OOD Test A: ReDD-COFFEE 2D COFs (streaming archives, vol <= 80,000 A^3)...")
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
        n_total_matched = 0
        for tpath in sorted(glob.glob(str(RAW / "reddcoffee_co2_2d_2026-12-29/structures_2d/*_2D.tar.xz"))):
            fam = os.path.basename(tpath).replace("_2D.tar.xz", "")
            with tarfile.open(tpath, "r:xz") as tf:
                for mem in tf:
                    if not mem.isfile() or not mem.name.endswith("_optimized.chk"):
                        continue
                    sid = os.path.basename(mem.name).replace("_optimized.chk", "")
                    if sid not in wanted:
                        continue
                    n_total_matched += 1
                    txt = tf.extractfile(mem).read().decode("utf-8", errors="replace")
                    a = common.read_yaff_chk_text(txt)
                    vol = float(abs(np.linalg.det(a.cell[:])))
                    if vol <= REDD_MAX_VOL and len(a) <= REDD_MAX_ATOMS:
                        jobs.append((sid, txt, "chk"))
                        fam_map[sid] = fam
        print(f"  Selected {len(jobs)}/{n_total_matched} ReDD-COFFEE 2D COFs across {len(set(fam_map.values()))} families (vol <= {REDD_MAX_VOL:.0f} A^3)")
        t0 = time.perf_counter()
        with Pool(7) as pool:
            out_list = pool.map(_worker_ood, jobs, chunksize=6)
        ok_list = [r for r in out_list if r.get("ok")]
        print(f"  Extracted {len(ok_list)}/{len(jobs)} ReDD-COFFEE 2D COFs in {time.perf_counter()-t0:.1f}s")
        rows = []
        for r in ok_list:
            sid = r["id"]
            rl = res_by_rm.loc[sid]
            rows.append({
                "id": sid, "family": fam_map[sid], "hill_formula": r["hill_formula"],
                "unseen_formula": r["hill_formula"] not in core_dev_formulas, "rho": r["rho"], "h_used": r["h"],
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

    # --- B. CRAFTED 2.0.1 CURATED-COFs (SINGLE-PASS streaming tarfile!) ---
    cr_npz = OUT_DIR / "ood_crafted_cof_features.npz"
    cr_meta_csv = OUT_DIR / "ood_crafted_cof_labels.csv"
    if cr_npz.exists() and cr_meta_csv.exists():
        print("Loading cached CRAFTED COF OOD features...")
        cr_pack = {"df": pd.read_csv(cr_meta_csv), "Z": np.load(cr_npz, allow_pickle=True)}
    else:
        print("\nExtracting External OOD Test B: CRAFTED 2.0.1 CURATED-COFs (single-pass stream, DREIDING 298 K)...")
        t_arc = time.perf_counter()
        target_pa = {1e4: "0.1bar", 1e5: "1bar", 5e5: "5bar", 1e6: "10bar"}
        cof_id_re = re.compile(r"^\d+N[23]")
        iso_re = re.compile(r"^(Qeq|DDEC)_([^_]+(?:_[^_]+)*)_DREIDING_(CO2|N2)_298\.csv$")
        cif_texts: dict[str, str] = {}
        iso_labels: dict[str, dict[str, float]] = {}
        with tarfile.open(RAW / "crafted2023_isotherms_2026-12-29/CRAFTED-2.0.1.tar.xz", "r|xz") as tf:
            for mem in tf:
                if not mem.isfile():
                    continue
                base = os.path.basename(mem.name)
                if base.startswith("._"):
                    continue
                if mem.name.startswith("CRAFTED-2.0.1/CIF_FILES/Qeq/") and base.endswith(".cif"):
                    cid = base[:-4]
                    if cof_id_re.match(cid):
                        cif_texts[cid] = tf.extractfile(mem).read().decode("utf-8", errors="replace")
                elif mem.name.startswith("CRAFTED-2.0.1/ISOTHERM_FILES/") and base.endswith("_298.csv"):
                    m = iso_re.match(base)
                    if m:
                        chg, cid, gas = m.groups()
                        if cof_id_re.match(cid):
                            txt = tf.extractfile(mem).read().decode("utf-8", errors="replace")
                            rec = iso_labels.setdefault(cid, {})
                            for ln in txt.splitlines():
                                if not ln.strip() or ln.startswith("#"):
                                    continue
                                ps = ln.split(",")
                                p_val = float(ps[0])
                                for tp_pa, tag in target_pa.items():
                                    if abs(p_val - tp_pa) / tp_pa < 1e-3:
                                        rec[f"{chg}_{gas}_{tag}"] = float(ps[1])
        jobs_cr = [
            (cid, cif_texts[cid], "cif")
            for cid in sorted(cif_texts)
            if cid in iso_labels and "Qeq_CO2_1bar" in iso_labels[cid] and "Qeq_N2_1bar" in iso_labels[cid]
        ]
        print(f"  Streamed CRAFTED archive in {time.perf_counter()-t_arc:.1f}s -> matched {len(jobs_cr)} CURATED-COFs")
        t0 = time.perf_counter()
        with Pool(7) as pool:
            out_cr = pool.map(_worker_ood, jobs_cr, chunksize=6)
        ok_cr = [r for r in out_cr if r.get("ok")]
        print(f"  Extracted {len(ok_cr)}/{len(jobs_cr)} CRAFTED COFs in {time.perf_counter()-t0:.1f}s")
        rows_cr = []
        for r in ok_cr:
            cid = r["id"]
            rec = {
                "id": cid, "hill_formula": r["hill_formula"],
                "unseen_formula": r["hill_formula"] not in core_dev_formulas,
                "rho": r["rho"], "h_used": r["h"],
            }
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


def main() -> None:
    t_start = time.perf_counter()
    sp = pd.read_csv(SPLITS_CSV, dtype={"id": str})
    data_dict, zar_df = s1._load_core_targets(sp)
    Z = np.load(OUT_DIR / "core_cof_mks_pes_features.npz", allow_pickle=True)

    N = len(sp)
    one_pt = Z["one_pt"].astype(np.float64)
    tp_rad_3d = Z["tp_rad"].astype(np.float64)
    tp_cov_3d = Z["tp_cov"].astype(np.float64)
    tp_rad_flat = tp_rad_3d.reshape(N, -1)
    rho = Z["rho"].astype(np.float64)
    tp_rad_grav = tp_rad_flat / np.maximum(rho[:, None], 1e-4)

    X_base_pub = np.column_stack([
        data_dict["pub_geo"], rho, 1.0 / np.maximum(rho, 1e-4), np.log10(np.maximum(rho, 1e-4)), data_dict["pub_comp"]
    ])
    X_s1_strong = np.hstack([X_base_pub, one_pt])

    idx_dev = np.flatnonzero(sp["split"].values != "test")
    cv_dev = sp.loc[idx_dev, "cv_fold"].values

    kh_diag = {}
    for g in s1.GASES:
        kh_lj = Z[f"pes_1pt_{g}"][:, 0]
        kh_au = data_dict["author_kh"][g]
        kh_diag[g] = {
            "pearson_r": float(np.corrcoef(kh_lj, kh_au)[0, 1]),
            "spearman_rho": float(pd.Series(kh_lj).corr(pd.Series(kh_au), method="spearman")),
            "mae_dex": float(np.mean(np.abs(kh_lj - kh_au))),
        }

    # --- Study 1B: Lag-band mechanism decomposition ---
    print("=== Study 1B: Lag-Band Mechanism Ablations (Ridge, SVR, XGBoost) ===")
    lags = np.arange(s1.RAD_N) * s1.RAD_DR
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
        "xgb": ("xgb", {"n_estimators": 350, "learning_rate": 0.04, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.7}),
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
                    "cv_mae_log10": mc["mae"], "cv_rmse_log10": mc["rmse"], "cv_mse_log10": mc["rmse"] ** 2,
                    "cv_spearman": mc["spearman"], "cv_r2": mc["r2"],
                })
        sub = [r for r in mech_rows if r["gas"] == gas and r["model"] == "ridge"]
        print(f"  {gas:4s} Ridge CV MAE [dex] -> " + " | ".join(f"{r['ablation'].split()[0]}={r['cv_mae_log10']:.4f}" for r in sub))
    pd.DataFrame(mech_rows).to_csv(OUT_DIR / "mechanism_lag_ablations.csv", index=False)

    # --- Study 1C: Zarghami Urea Boundary-Condition Diagnostic ---
    print("\n=== Study 1C: Zarghami (2026) Aqueous Urea/Water Insertion Energy (kJ/mol) ===")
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
                ("xgb", ("xgb", {"n_estimators": 350, "learning_rate": 0.04, "max_depth": 4})),
                ("lgbm", ("lgbm", {"n_estimators": 350, "learning_rate": 0.04, "num_leaves": 23})),
                ("et", ("et", {"n_estimators": 200, "max_features": 0.5, "min_samples_leaf": 2})),
            ]:
                po = common.oof_cv_predict(bl_d, y_z[v_dev], v_cv, mn, mp, seed=42, n_jobs=6)
                pt = common.fit_predict_split(bl, y_z, v_dev, v_te, mn, mp, seed=42, n_jobs=6)
                mc = common.regression_metrics(y_z[v_dev], po)
                mt = common.regression_metrics(y_z[v_te], pt)
                zar_rows.append({
                    "target": zcol, "n_total": int(valid.sum()), "n_test": int(len(v_te)),
                    "feature_set": zn, "model": mk,
                    "cv_mae_kjmol": mc["mae"], "cv_rmse_kjmol": mc["rmse"], "cv_r2": mc["r2"],
                    "test_mae_kjmol": mt["mae"], "test_rmse_kjmol": mt["rmse"],
                    "test_mse_kjmol2": mt["rmse"] ** 2, "test_spearman": mt["spearman"], "test_r2": mt["r2"],
                })
        sub = [r for r in zar_rows if r["target"] == zcol and r["model"] == "xgb"]
        print(f"  {zcol:18s} [XGB Test MAE kJ/mol]: " + " | ".join(f"{r['feature_set']}={r['test_mae_kjmol']:.2f} (RMSE={r['test_rmse_kjmol']:.2f})" for r in sub))
    pd.DataFrame(zar_rows).to_csv(OUT_DIR / "zarghami_urea_diagnostic.csv", index=False)

    # --- Study 1D: True Zero-Shot External OOD Transfer ---
    core_dev_formulas = set(sp.loc[idx_dev, "hill_formula"])
    redd_pack, cr_pack = _extract_ood_fast(core_dev_formulas)

    print("\n=== Study 1D: True Zero-Shot External OOD Transfer (Trained ONLY on CoRE-COF dev, ZERO fine-tuning!) ===")
    ood_rows = []
    ood_models_cfg = {
        "ridge": ("ridge", {}),
        "svr": ("svr", {"C": 5.0, "epsilon": 0.015, "gamma": "scale"}),
        "xgb": ("xgb", {"n_estimators": 350, "learning_rate": 0.04, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.7}),
        "lgbm": ("lgbm", {"n_estimators": 350, "learning_rate": 0.04, "num_leaves": 23}),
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
        for mk_show in ("ridge", "xgb"):
            sub = [r for r in ood_rows if r["ood_dataset"] == dataset_name and r["gas"] == gas and r["pressure"] == p_tag and r["model"] == mk_show]
            print(f"  {dataset_name:22s} {gas}_{p_tag:6s} (n={int(valid.sum()):3d}, unseen={int(unseen_v.sum()):3d}) [{mk_show.upper():5s} MAE dex]: " +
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

    pd.DataFrame(ood_rows).to_csv(OUT_DIR / "ood_external_results.csv", index=False)

    boot_rows = pd.read_csv(OUT_DIR / "bootstrap_tests.csv").to_dict("records")
    summary = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "script": "code/nanoporous_mks/study1_uptake.py + study1_finish_ood.py",
        "elapsed_1bcd_s": round(time.perf_counter() - t_start, 1),
        "param_tables_sha256": common.param_tables_sha256(),
        "grid_params_core": {"h_base": s1.H_BASE, "max_voxels": 1_400_000, "r_cut_df": 25.0, "r_cut_lj": s1.R_CUT_LJ},
        "grid_params_ood": {"h_base": s1.H_BASE, "max_voxels": s1.MAX_VOXELS, "r_cut_df": s1.R_CUT_DF, "redd_max_vol": REDD_MAX_VOL},
        "ood_counts": {"redd_coffee_2d": int(len(rdf)), "crafted_curated_cofs": int(len(cdf))},
        "kh_physics_check": kh_diag,
        "bootstrap_tests": boot_rows,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT_DIR / "README.md").write_text(f"""# Study 1: Pore-Space MKS vs. 3D LJ Energy Grids for Gas Uptake in Experimental COFs (`study1_cof_uptake_v1`)

- **Date:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}
- **Scripts:** `code/nanoporous_mks/study1_uptake.py` (Study 1A) + `code/nanoporous_mks/study1_finish_ood.py` (Studies 1B/1C/1D).
- **Primary dataset:** Aksu & Keskin (2025) 1,060 CoRE COFs (5 gases × 4 pressures = 20 targets) + Zarghami (2026) 936 matched aqueous urea/water insertion energies.
- **External zero-shot OOD tests:** ReDD-COFFEE 2D COFs (`n={len(rdf)}`, vol <= {REDD_MAX_VOL:.0f} Å³ across 11 linkage families) and CRAFTED 2.0.1 CURATED-COFs (`n={len(cdf)}`, Qeq & DDEC DREIDING 298 K).
- **Models:** Linear Ridge, XGBoost, LightGBM, SVR, ExtraTrees — strict train-only PCA on all 2-point features, leading with physical-unit metrics (MAE, RMSE, MSE in dex & mol/kg, factor error $10^{{\\text{{MAE}}}}$, Spearman $\\rho$).
""")
    print(f"\nStudy 1B/1C/1D complete in {summary['elapsed_1bcd_s']}s! All Study 1 outputs finalized in {OUT_DIR}")


if __name__ == "__main__":
    main()
