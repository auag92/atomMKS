"""Study 5: Multi-Framework Attribution Analysis — Decomposing Local Physics vs. Two-Point MKS
Across All Four Nanoporous Studies (8,805 Structures).

Implements four complementary, mathematically rigorous attribution frameworks on locked grouped
test sets with strict train-only PCA inside every coalition:

  Pillar 1 — Exact Coalition Refit Shapley Values (all 2^K coalitions, zero MC noise) on locked-test
             physical MAE reduction and MSE reduction (exact variance explained), for Ridge & XGBoost.
  Pillar 2 — Unique / Redundant / Synergistic (URS) Communality Decomposition separating irreplaceable
             unique contribution (leave-one-block-out), shared/collinear overlap, and super-additive synergy.
  Pillar 3 — Orthogonalized Residual Projection (X_T ⊥ X_L -> residual of L, and reverse) + physical
             lag-space spectral back-projection through train-only PCA loadings into Ångström lag r.
  Pillar 4 — Instance-Level Exact TreeSHAP (XGBoost C++ pred_contribs=True) & Closed-Form Linear SHAP
             (Ridge), enabling single-model vs. coalition comparison and physical-regime attribution curves
             (pressure scaling 0.1->10 bar, tight/mid/large MOF pores, low/high-k COFs, NPG phDOS vs Eg).

Outputs saved to data/derived/study5_attribution_v1/.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

[os.environ.setdefault(k, "1") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")]
warnings.simplefilter("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

ROOT = common.data_root()
RAW = ROOT / "data" / "raw"
D_SPLIT = ROOT / "data" / "derived" / "nanoporous_mks_splits_v1"
OUT_DIR = ROOT / "data" / "derived" / "study5_attribution_v1"


# ---------------------------------------------------------------------------
# Core Attribution Primitives (Strict Train-Only PCA on Every Coalition!)
# ---------------------------------------------------------------------------

def _fit_transform_blocks(
    blocks: list[tuple[np.ndarray, int | None, float]],
    idx_tr: np.ndarray,
    idx_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[slice], common.BlockTransformer]:
    """Fit train-only BlockTransformer and return (X_tr, X_te, block_slices, transformer)."""
    bt = common.BlockTransformer([b[1] for b in blocks], [b[2] for b in blocks])
    bt.fit([b[0][idx_tr] for b in blocks])
    X_tr = bt.transform([b[0][idx_tr] for b in blocks])
    X_te = bt.transform([b[0][idx_te] for b in blocks])
    slices: list[slice] = []
    pos = 0
    for bi, (X_b, _, _) in enumerate(blocks):
        pca = bt.pcas_[bi]
        d = int(pca.n_components_) if pca is not None else X_b.shape[1]
        slices.append(slice(pos, pos + d))
        pos += d
    assert pos == X_tr.shape[1]
    return X_tr, X_te, slices, bt


def _fit_predict_and_shap(
    block_list: list[tuple[str, list[tuple[np.ndarray, int | None, float]]]],
    y: np.ndarray,
    idx_tr: np.ndarray,
    idx_te: np.ndarray,
    model_name: str,
    model_params: dict,
    return_instance_shap: bool = False,
    y_transform: str = "identity",
) -> dict:
    """Fit model on concatenated blocks (train-only PCA) and return test MAE, MSE, preds, and optional exact block SHAP."""
    flat_blocks: list[tuple[np.ndarray, int | None, float]] = []
    b_group_map: list[tuple[str, int, int]] = []  # (block_name, start_subblock, end_subblock)
    for bname, sub_blocks in block_list:
        s0 = len(flat_blocks)
        flat_blocks.extend(sub_blocks)
        b_group_map.append((bname, s0, len(flat_blocks)))

    X_tr, X_te, sub_slices, bt = _fit_transform_blocks(flat_blocks, idx_tr, idx_te)
    # Merge sub-block slices into named-block slices
    named_slices: dict[str, slice] = {}
    for bname, s0, s1 in b_group_map:
        named_slices[bname] = slice(sub_slices[s0].start, sub_slices[s1 - 1].stop)

    y_tr, y_te = y[idx_tr], y[idx_te]
    if model_name in ("ridge", "svr"):
        sc = StandardScaler().fit(X_tr)
        Xtr_m, Xte_m = sc.transform(X_tr), sc.transform(X_te)
    else:
        sc = None
        Xtr_m, Xte_m = X_tr, X_te

    m = common.make_model(model_name, model_params, seed=42, n_jobs=6)
    m.fit(Xtr_m, y_tr)
    p_te = m.predict(Xte_m)

    if y_transform == "exp_k":
        # Study 2: model fit on ln_k; evaluate physical k = exp(ln_k) with smearing factor from train residuals
        p_tr = m.predict(Xtr_m)
        smear = float(np.mean(np.exp(y_tr - p_tr)))
        y_eval = np.exp(y_te)
        p_eval = np.exp(p_te) * smear
    else:
        y_eval, p_eval = y_te, p_te

    mae = float(mean_absolute_error(y_eval, p_eval))
    mse = float(mean_squared_error(y_eval, p_eval))
    out = {"mae": mae, "mse": mse, "rmse": math.sqrt(mse), "pred": p_eval, "pred_raw": p_te}

    if return_instance_shap:
        if model_name == "xgb":
            # Exact native C++ TreeSHAP (Lundberg et al., 2020)
            dm = xgb.DMatrix(Xte_m)
            contribs = m.get_booster().predict(dm, pred_contribs=True)  # (n_te, p + 1)
            feat_shap = contribs[:, :-1]
            base_val = contribs[:, -1]
            err_add = float(np.max(np.abs(feat_shap.sum(axis=1) + base_val - p_te)))
            assert err_add < 1e-3, f"TreeSHAP additivity error {err_add}"
        elif model_name == "ridge":
            # Exact closed-form interventional linear SHAP: phi_ij = w_j * (x_ij - mean_tr_j)
            # Since Xte_m is standardized with train mean 0, phi_ij = coef_j * Xte_m_ij!
            w = np.asarray(m.coef_, dtype=np.float64)
            feat_shap = Xte_m * w[None, :]
            base_val = np.full(len(idx_te), float(m.intercept_), dtype=np.float64)
            err_add = float(np.max(np.abs(feat_shap.sum(axis=1) + base_val - p_te)))
            assert err_add < 1e-9, f"Linear SHAP additivity error {err_add}"
        else:
            feat_shap = None

        if feat_shap is not None:
            block_shap = {bname: feat_shap[:, sl].sum(axis=1) for bname, sl in named_slices.items()}
            out["block_shap"] = block_shap
            out["base_val"] = base_val
    return out


def run_exact_coalition_shapley(
    study: str,
    target: str,
    unit: str,
    named_blocks: list[tuple[str, str, list[tuple[np.ndarray, int | None, float]]]],
    # Each entry: (block_name, super_role in {"Local_Physics", "TwoPoint_MKS"}, sub_blocks)
    y: np.ndarray,
    idx_tr: np.ndarray,
    idx_te: np.ndarray,
    model_name: str,
    model_params: dict,
    y_transform: str = "identity",
) -> tuple[list[dict], dict, dict]:
    """Evaluate all 2^K exact coalitions on locked test set -> exact Shapley values (MAE & MSE) + instance SHAP."""
    K = len(named_blocks)
    bnames = [b[0] for b in named_blocks]
    roles = {b[0]: b[1] for b in named_blocks}

    # Empty coalition: optimal constant predictor on train (median for MAE baseline, mean for MSE baseline)
    y_tr, y_te = y[idx_tr], y[idx_te]
    if y_transform == "exp_k":
        y_tr_ev, y_te_ev = np.exp(y_tr), np.exp(y_te)
    else:
        y_tr_ev, y_te_ev = y_tr, y_te
    base_mae = float(mean_absolute_error(y_te_ev, np.full_like(y_te_ev, float(np.median(y_tr_ev)))))
    base_mse = float(mean_squared_error(y_te_ev, np.full_like(y_te_ev, float(np.mean(y_tr_ev)))))

    v_mae: dict[frozenset[int], float] = {frozenset(): 0.0}
    v_mse: dict[frozenset[int], float] = {frozenset(): 0.0}
    err_mae: dict[frozenset[int], float] = {frozenset(): base_mae}
    err_mse: dict[frozenset[int], float] = {frozenset(): base_mse}

    full_out = None
    for r in range(1, K + 1):
        for comb in itertools.combinations(range(K), r):
            S = frozenset(comb)
            is_full = (r == K)
            bl = [(named_blocks[i][0], named_blocks[i][2]) for i in comb]
            res = _fit_predict_and_shap(
                bl, y, idx_tr, idx_te, model_name, model_params,
                return_instance_shap=is_full, y_transform=y_transform,
            )
            err_mae[S] = res["mae"]
            err_mse[S] = res["mse"]
            v_mae[S] = base_mae - res["mae"]
            v_mse[S] = base_mse - res["mse"]
            if is_full:
                full_out = res

    full_S = frozenset(range(K))
    tot_v_mae = v_mae[full_S]
    tot_v_mse = v_mse[full_S]

    # Exact Shapley formula: phi_i = sum_{S subseteq N\{i}} |S|!(K-|S|-1)!/K! * [v(S u {i}) - v(S)]
    fact = [math.factorial(j) for j in range(K + 1)]
    shap_rows = []
    for i in range(K):
        phi_mae = 0.0
        phi_mse = 0.0
        others = [j for j in range(K) if j != i]
        for r in range(K):
            w = fact[r] * fact[K - r - 1] / fact[K]
            for comb in itertools.combinations(others, r):
                S = frozenset(comb)
                Si = S | {i}
                phi_mae += w * (v_mae[Si] - v_mae[S])
                phi_mse += w * (v_mse[Si] - v_mse[S])
        solo_mae = v_mae[frozenset({i})]
        solo_mse = v_mse[frozenset({i})]
        uniq_mae = tot_v_mae - v_mae[full_S - {i}]   # leave-one-block-out unique gain
        uniq_mse = tot_v_mse - v_mse[full_S - {i}]

        inst_share = np.nan
        if full_out is not None and "block_shap" in full_out:
            bsh = full_out["block_shap"]
            mean_abs = {bn: float(np.mean(np.abs(arr))) for bn, arr in bsh.items()}
            denom = sum(mean_abs.values())
            inst_share = 100.0 * mean_abs[bnames[i]] / denom if denom > 0 else np.nan

        shap_rows.append({
            "study": study, "target": target, "unit": unit, "model": model_name,
            "block": bnames[i], "role": roles[bnames[i]],
            "base_mae": base_mae, "full_mae": err_mae[full_S], "total_mae_gain": tot_v_mae,
            "shapley_mae": phi_mae,
            "shapley_mae_pct": 100.0 * phi_mae / tot_v_mae if abs(tot_v_mae) > 1e-12 else np.nan,
            "unique_mae_gain": uniq_mae,
            "unique_mae_pct": 100.0 * uniq_mae / tot_v_mae if abs(tot_v_mae) > 1e-12 else np.nan,
            "solo_mae_gain": solo_mae,
            "base_mse": base_mse, "full_mse": err_mse[full_S], "total_mse_gain": tot_v_mse,
            "shapley_mse": phi_mse,
            "shapley_mse_pct": 100.0 * phi_mse / tot_v_mse if abs(tot_v_mse) > 1e-12 else np.nan,
            "unique_mse_gain": uniq_mse,
            "unique_mse_pct": 100.0 * uniq_mse / tot_v_mse if abs(tot_v_mse) > 1e-12 else np.nan,
            "solo_mse_gain": solo_mse,
            "instance_shap_pct": inst_share,
        })

    # Assert exact Shapley efficiency to machine precision!
    assert abs(sum(r["shapley_mae"] for r in shap_rows) - tot_v_mae) < 1e-10
    assert abs(sum(r["shapley_mse"] for r in shap_rows) - tot_v_mse) < 1e-10

    # Pillar 2: Exact 2-way URS (Unique / Redundant / Synergistic) for Local_Physics (L) vs TwoPoint_MKS (T)
    S_L = frozenset(i for i in range(K) if roles[bnames[i]] == "Local_Physics")
    S_T = frozenset(i for i in range(K) if roles[bnames[i]] == "TwoPoint_MKS")
    urs = {}
    if S_L and S_T and (S_L | S_T) == full_S:
        for metric, vm, em in [("mae", v_mae, err_mae), ("mse", v_mse, err_mse)]:
            vL, vT, vLT = vm[S_L], vm[S_T], vm[full_S]
            uL = vLT - vT
            uT = vLT - vL
            inter = vL + vT - vLT  # >0 = redundant overlap; <0 = super-additive synergy!
            shL = uL + 0.5 * inter
            shT = uT + 0.5 * inter
            urs[metric] = {
                "study": study, "target": target, "unit": unit, "model": model_name, "metric": metric,
                "err_empty": em[frozenset()], "err_L": em[S_L], "err_T": em[S_T], "err_LT": em[full_S],
                "v_L": vL, "v_T": vT, "v_LT": vLT,
                "unique_L": uL, "unique_T": uT, "interaction_I": inter,
                "unique_L_pct": 100.0 * uL / vLT if abs(vLT) > 1e-12 else np.nan,
                "unique_T_pct": 100.0 * uT / vLT if abs(vLT) > 1e-12 else np.nan,
                "redundant_pct": 100.0 * inter / vLT if abs(vLT) > 1e-12 else np.nan,
                "shapley_L_pct": 100.0 * shL / vLT if abs(vLT) > 1e-12 else np.nan,
                "shapley_T_pct": 100.0 * shT / vLT if abs(vLT) > 1e-12 else np.nan,
                "regime": "Synergy" if inter < -1e-6 else "Redundancy",
            }
    return shap_rows, urs, full_out


def run_orthogonal_residual_projection(
    study: str,
    target: str,
    unit: str,
    blocks_L: list[tuple[np.ndarray, int | None, float]],
    blocks_T: list[tuple[np.ndarray, int | None, float]],
    y: np.ndarray,
    idx_tr: np.ndarray,
    idx_te: np.ndarray,
    xgb_params: dict,
    y_transform: str = "identity",
    backproject_spec: dict | None = None,
) -> tuple[dict, np.ndarray | None]:
    """Pillar 3: Train-only orthogonalization X_T⊥L -> predict residual r_L = y - y_hat_L (and reverse!).

    Optionally back-projects Ridge weights of X_T⊥L through train-only PCA loadings into lag space r.
    """
    XL_tr, XL_te, _, bt_L = _fit_transform_blocks(blocks_L, idx_tr, idx_te)
    XT_tr, XT_te, sl_T, bt_T = _fit_transform_blocks(blocks_T, idx_tr, idx_te)

    # Standardize both subspaces strictly on train
    scL = StandardScaler().fit(XL_tr)
    scT = StandardScaler().fit(XT_tr)
    ZL_tr, ZL_te = scL.transform(XL_tr), scL.transform(XL_te)
    ZT_tr, ZT_te = scT.transform(XT_tr), scT.transform(XT_te)

    # Train-only multi-output Ridge projection: ZT_perp_L = ZT - Ridge(ZL -> ZT)
    proj_L2T = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(ZL_tr, ZT_tr)
    ZT_perp_tr = ZT_tr - proj_L2T.predict(ZL_tr)
    ZT_perp_te = ZT_te - proj_L2T.predict(ZL_te)
    # Fraction of T variance linearly orthogonal to L on test
    orth_var_T = float(np.sum(np.var(ZT_perp_te, axis=0)) / max(np.sum(np.var(ZT_te, axis=0)), 1e-12))

    # Reverse: ZL_perp_T = ZL - Ridge(ZT -> ZL)
    proj_T2L = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(ZT_tr, ZL_tr)
    ZL_perp_tr = ZL_tr - proj_T2L.predict(ZT_tr)
    ZL_perp_te = ZL_te - proj_T2L.predict(ZT_te)
    orth_var_L = float(np.sum(np.var(ZL_perp_te, axis=0)) / max(np.sum(np.var(ZL_te, axis=0)), 1e-12))

    y_tr, y_te = y[idx_tr], y[idx_te]
    rec = {
        "study": study, "target": target, "unit": unit,
        "orth_var_frac_T_given_L": orth_var_T,
        "orth_var_frac_L_given_T": orth_var_L,
    }
    lag_spectrum = None

    for mk in ("ridge", "xgb"):
        # Fit base L model & base T model
        if mk == "ridge":
            mL = RidgeCV(alphas=np.logspace(-3, 4, 30)).fit(ZL_tr, y_tr)
            mT = RidgeCV(alphas=np.logspace(-3, 4, 30)).fit(ZT_tr, y_tr)
            pL_tr, pL_te = mL.predict(ZL_tr), mL.predict(ZL_te)
            pT_tr, pT_te = mT.predict(ZT_tr), mT.predict(ZT_te)
        else:
            mL = common.make_model("xgb", xgb_params, seed=42, n_jobs=6).fit(XL_tr, y_tr)
            mT = common.make_model("xgb", xgb_params, seed=42, n_jobs=6).fit(XT_tr, y_tr)
            pL_tr, pL_te = mL.predict(XL_tr), mL.predict(XL_te)
            pT_tr, pT_te = mT.predict(XT_tr), mT.predict(XT_te)

        rL_tr, rL_te = y_tr - pL_tr, y_te - pL_te
        rT_tr, rT_te = y_tr - pT_tr, y_te - pT_te

        # Predict r_L using strictly orthogonal ZT_perp_L
        if mk == "ridge":
            m_rL = RidgeCV(alphas=np.logspace(-2, 5, 35)).fit(ZT_perp_tr, rL_tr)
            drL_te = m_rL.predict(ZT_perp_te)
            m_rT = RidgeCV(alphas=np.logspace(-2, 5, 35)).fit(ZL_perp_tr, rT_tr)
            drT_te = m_rT.predict(ZL_perp_te)

            # Back-project orthogonal Ridge weights into physical lag space r!
            if backproject_spec is not None:
                bi = backproject_spec["subblock_idx"]
                n_ch = backproject_spec["n_channels"]
                n_lag = backproject_spec["n_lags"]
                sl = sl_T[bi]
                w_pc = m_rL.coef_[sl] / np.maximum(scT.scale_[sl], 1e-12)
                pca = bt_T.pcas_[bi]
                sc_raw = bt_T.scalers_[bi]
                wt = float(bt_T.weights[bi])
                # Undo block weight and PC1 normalization, then back-project through PCA components
                if pca is not None:
                    s0 = max(float(np.sqrt(pca.explained_variance_[0])), 1e-8)
                    w_scaled = pca.components_.T @ (w_pc * (wt / s0))
                else:
                    w_scaled = w_pc * wt
                # Standardized response per raw lag feature (x_raw / sc_raw.scale_ -> already unit-variance!)
                w_imp = np.abs(w_scaled).reshape(n_ch, n_lag)
                lag_spectrum = w_imp.sum(axis=0)
                lag_spectrum = lag_spectrum / max(float(lag_spectrum.sum()), 1e-12)
        else:
            p_res = dict(xgb_params)
            p_res["n_estimators"] = min(250, p_res.get("n_estimators", 250))
            p_res["max_depth"] = min(3, p_res.get("max_depth", 3))
            m_rL = common.make_model("xgb", p_res, seed=42, n_jobs=6).fit(ZT_perp_tr, rL_tr)
            drL_te = m_rL.predict(ZT_perp_te)
            m_rT = common.make_model("xgb", p_res, seed=42, n_jobs=6).fit(ZL_perp_tr, rT_tr)
            drT_te = m_rT.predict(ZL_perp_te)

        # Evaluate physical-unit residual reduction on locked test!
        if y_transform == "exp_k":
            smL = float(np.mean(np.exp(rL_tr)))
            smT = float(np.mean(np.exp(rT_tr)))
            y_ev = np.exp(y_te)
            mae_L = float(mean_absolute_error(y_ev, np.exp(pL_te) * smL))
            mae_L_plus = float(mean_absolute_error(y_ev, np.exp(pL_te + drL_te) * smL))
            mse_L = float(mean_squared_error(y_ev, np.exp(pL_te) * smL))
            mse_L_plus = float(mean_squared_error(y_ev, np.exp(pL_te + drL_te) * smL))
            mae_T = float(mean_absolute_error(y_ev, np.exp(pT_te) * smT))
            mae_T_plus = float(mean_absolute_error(y_ev, np.exp(pT_te + drT_te) * smT))
            mse_T = float(mean_squared_error(y_ev, np.exp(pT_te) * smT))
            mse_T_plus = float(mean_squared_error(y_ev, np.exp(pT_te + drT_te) * smT))
        else:
            mae_L = float(mean_absolute_error(y_te, pL_te))
            mae_L_plus = float(mean_absolute_error(y_te, pL_te + drL_te))
            mse_L = float(mean_squared_error(y_te, pL_te))
            mse_L_plus = float(mean_squared_error(y_te, pL_te + drL_te))
            mae_T = float(mean_absolute_error(y_te, pT_te))
            mae_T_plus = float(mean_absolute_error(y_te, pT_te + drT_te))
            mse_T = float(mean_squared_error(y_te, pT_te))
            mse_T_plus = float(mean_squared_error(y_te, pT_te + drT_te))

        rec[f"{mk}_mae_L"] = mae_L
        rec[f"{mk}_mae_L_plus_Tperp"] = mae_L_plus
        rec[f"{mk}_Tperp_resid_r2"] = float(1.0 - mse_L_plus / max(mse_L, 1e-12))
        rec[f"{mk}_Tperp_mae_drop_pct"] = 100.0 * (mae_L - mae_L_plus) / max(mae_L, 1e-12)
        rec[f"{mk}_mae_T"] = mae_T
        rec[f"{mk}_mae_T_plus_Lperp"] = mae_T_plus
        rec[f"{mk}_Lperp_resid_r2"] = float(1.0 - mse_T_plus / max(mse_T, 1e-12))
        rec[f"{mk}_Lperp_mae_drop_pct"] = 100.0 * (mae_T - mae_T_plus) / max(mae_T, 1e-12)

    return rec, lag_spectrum


def _regime_shap_rows(
    study: str, target: str, model_name: str, regime_col: str,
    regimes: np.ndarray, block_shap: dict[str, np.ndarray], roles: dict[str, str],
) -> list[dict]:
    """Summarize exact instance-level block SHAP % shares stratified by physical regime."""
    rows = []
    for reg in pd.unique(regimes):
        if pd.isna(reg):
            continue
        m = (regimes == reg)
        if int(m.sum()) < 5:
            continue
        abs_means = {bn: float(np.mean(np.abs(arr[m]))) for bn, arr in block_shap.items()}
        tot = sum(abs_means.values())
        for bn, val in abs_means.items():
            rows.append({
                "study": study, "target": target, "model": model_name,
                "regime_axis": regime_col, "regime": str(reg), "n": int(m.sum()),
                "block": bn, "role": roles[bn],
                "mean_abs_shap": val,
                "shap_share_pct": 100.0 * val / tot if tot > 0 else np.nan,
            })
    return rows


# ---------------------------------------------------------------------------
# Main Four-Study Attribution Runner
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_shapley: list[dict] = []
    all_urs: list[dict] = []
    all_orth: list[dict] = []
    all_regime: list[dict] = []
    lag_spectra: dict[str, np.ndarray] = {}

    # =========================================================================
    # STUDY 1 — CoRE-COF Gas Uptake (Pressure Ladder 0.1->10 bar CH4 & CO2 + N2, H2)
    # =========================================================================
    print("=== Study 1: CoRE-COF Gas Uptake Attribution (CH4 & CO2 Pressure Scaling + N2/H2) ===")
    import study1_uptake as s1
    sp1 = pd.read_csv(D_SPLIT / "study1_core_cof_splits.csv", dtype={"id": str})
    data1, _ = s1._load_core_targets(sp1)
    Z1 = np.load(ROOT / "data/derived/study1_cof_uptake_v1/core_cof_mks_pes_features.npz", allow_pickle=True)
    N1 = len(sp1)
    one1 = Z1["one_pt"].astype(np.float64)
    rho1 = Z1["rho"].astype(np.float64)
    tp1_rad = Z1["tp_rad"].astype(np.float64).reshape(N1, -1)
    tp1_grav = tp1_rad / np.maximum(rho1[:, None], 1e-4)
    X1_pub = np.column_stack([data1["pub_geo"], rho1, 1.0 / np.maximum(rho1, 1e-4), np.log10(np.maximum(rho1, 1e-4)), data1["pub_comp"]])
    X1_geom1 = np.hstack([X1_pub, one1])
    pld1 = data1["pub_geo"][:, 0]
    idx1_dev = np.flatnonzero(sp1["split"].values != "test")
    idx1_te = np.flatnonzero(sp1["split"].values == "test")
    xgb1_p = {"n_estimators": 300, "learning_rate": 0.045, "max_depth": 4, "min_child_weight": 3.0, "subsample": 0.8, "colsample_bytree": 0.7}

    # First: Pure-Geometry 2-way attribution (Geom_1pt vs Geom_2PS) on CH4 1bar & CO2 1bar (no energy field!)
    for gas in ("CH4", "CO2"):
        y_g = np.log10(np.clip(data1["targets"][f"{gas}_1bar"], 1e-4, None))
        nb_pg = [
            ("Geom_1pt", "Local_Physics", [(X1_geom1, None, 1.0)]),
            ("Geom_2PS", "TwoPoint_MKS", [(tp1_rad, 35, 1.5), (tp1_grav, 20, 1.0)]),
        ]
        for mk, mp in [("ridge", {}), ("xgb", xgb1_p)]:
            sr, urs, _ = run_exact_coalition_shapley("Study1_PureGeom", f"{gas}_1bar_noPES", "dex", nb_pg, y_g, idx1_dev, idx1_te, mk, mp)
            all_shapley.extend(sr)
            all_urs.extend(urs.values())
        orth_rec, spec = run_orthogonal_residual_projection(
            "Study1_PureGeom", f"{gas}_1bar_noPES", "dex",
            [(X1_geom1, None, 1.0)], [(tp1_rad, 35, 1.5), (tp1_grav, 20, 1.0)],
            y_g, idx1_dev, idx1_te, xgb1_p,
            backproject_spec={"subblock_idx": 0, "n_channels": 10, "n_lags": 60},
        )
        all_orth.append(orth_rec)
        if spec is not None:
            lag_spectra[f"study1_puregeom_{gas}_1bar"] = spec
        print(f"  [PureGeom {gas}_1bar] Ridge T⊥L resid R²={orth_rec['ridge_Tperp_resid_r2']:.3f} (MAE drop {orth_rec['ridge_Tperp_mae_drop_pct']:+.1f}%) | "
              f"XGB T⊥L resid R²={orth_rec['xgb_Tperp_resid_r2']:.3f}")

    # Full 4-block attribution across pressure ladder (CH4 0.1/1/5/10, CO2 0.1/1/5/10, N2 1bar, H2 1bar)
    s1_targets = [
        ("CH4", "0.1"), ("CH4", "1"), ("CH4", "5"), ("CH4", "10"),
        ("CO2", "0.1"), ("CO2", "1"), ("CO2", "5"), ("CO2", "10"),
        ("N2", "1"), ("H2", "1"),
    ]
    pld1_te_reg = np.asarray(pd.cut(pld1[idx1_te], bins=[-1, 8.0, 15.0, 1000], labels=["Micro (<8 Å)", "Mid (8–15 Å)", "Meso (>15 Å)"]).astype(str))
    for gas, p_s in s1_targets:
        tkey = f"{gas}_{p_s}bar"
        y_t = np.log10(np.clip(data1["targets"][tkey], 1e-4, None))
        X_pes1 = Z1[f"pes_1pt_{gas}"].astype(np.float64)
        X_pes2 = Z1[f"pes_2ps_{gas}"].astype(np.float64)
        nb4 = [
            ("Geom_1pt", "Local_Physics", [(X1_geom1, None, 1.0)]),
            ("Geom_2PS", "TwoPoint_MKS", [(tp1_rad, 20, 1.0), (tp1_grav, 15, 0.8)]),
            ("PES_1pt", "Local_Physics", [(X_pes1, None, 1.5)]),
            ("PES_2PS", "TwoPoint_MKS", [(X_pes2, 15, 1.0)]),
        ]
        roles1 = {b[0]: b[1] for b in nb4}
        for mk, mp in [("ridge", {}), ("xgb", xgb1_p)]:
            sr, urs, fout = run_exact_coalition_shapley("Study1_Uptake", tkey, "dex", nb4, y_t, idx1_dev, idx1_te, mk, mp)
            all_shapley.extend(sr)
            all_urs.extend(urs.values())
            if p_s in ("1", "10") and fout is not None and "block_shap" in fout:
                all_regime.extend(_regime_shap_rows("Study1_Uptake", tkey, mk, "pore_size", pld1_te_reg, fout["block_shap"], roles1))
            if mk == "ridge" and p_s in ("0.1", "1", "10"):
                sh_str = " | ".join(f"{r['block']}={r['shapley_mae_pct']:.1f}% (U={r['unique_mae_pct']:+.1f}%)" for r in sr)
                print(f"  [{tkey:10s} RIDGE] MAE={sr[0]['full_mae']:.4f} | {sh_str}")
        if tkey in ("CH4_1bar", "CH4_10bar", "CO2_1bar", "CO2_10bar"):
            bp_spec = {"subblock_idx": 0, "n_channels": 2, "n_lags": 60} if gas == "CH4" else {"subblock_idx": 1, "n_channels": 10, "n_lags": 60}
            # Put PES_2PS first in blocks_T for CH4 so backprojection captures Boltzmann energy-field lags!
            blocks_T = [(X_pes2, 15, 1.0), (tp1_rad, 20, 1.0), (tp1_grav, 15, 0.8)]
            orth_rec, spec = run_orthogonal_residual_projection(
                "Study1_Uptake", tkey, "dex",
                [(X1_geom1, None, 1.0), (X_pes1, None, 1.5)], blocks_T,
                y_t, idx1_dev, idx1_te, xgb1_p, backproject_spec=bp_spec,
            )
            all_orth.append(orth_rec)
            if spec is not None:
                lag_spectra[f"study1_full_{tkey}"] = spec

    # =========================================================================
    # STUDY 2 — 2D COF Thermal Conductivity (2,471 COFs, Locked Test n=446)
    # =========================================================================
    print("\n=== Study 2: 2D COF Thermal Conductivity Attribution (W/(m·K)) ===")
    sp2 = pd.read_csv(D_SPLIT / "study2_cof_thermal_splits.csv")
    tc = pd.read_csv(RAW / "thakolkaran2025_cof_thermal_2026-12-29/repo/data/TC-data.csv", index_col=0).reset_index(drop=True)
    tc.columns = ["id", "k", "kx", "ky", "rho", "lcd", "vf", "gsa", "dmr"]
    df2 = sp2.merge(tc[["id", "rho", "lcd", "vf", "gsa", "dmr"]], on="id", how="left")
    Z2 = np.load(ROOT / "data/derived/study2_cof_thermal_v1/thermal_solid_mks_features.npz", allow_pickle=True)
    one2 = Z2["one_topo"].astype(np.float64)
    tp2_atom = Z2["tp_atom"].astype(np.float64)
    tp2_bond = Z2["tp_bond"].astype(np.float64)
    tp2_harm = Z2["tp_harm"].astype(np.float64)
    tp2_df2 = Z2["tp_df2"].astype(np.float64)
    X2_pore = df2[["rho", "lcd", "vf", "gsa"]].values.astype(np.float64)
    X2_pore_log = np.column_stack([X2_pore, np.log(np.clip(X2_pore[:, 0], 1e-4, None)), 1.0 / np.clip(X2_pore[:, 1], 0.1, None)])
    X2_dmr = np.where(np.isfinite(df2["dmr"].values), df2["dmr"].values, one2[:, 6])[:, None]
    X2_net = pd.get_dummies(df2["net"], dtype=float).values
    idx2_dev = np.flatnonzero(df2["split"].values != "test")
    idx2_te = np.flatnonzero(df2["split"].values == "test")
    y2_lnk = df2["ln_k"].values.astype(np.float64)
    xgb2_p = {"n_estimators": 600, "learning_rate": 0.03, "max_depth": 5, "subsample": 0.8, "colsample_bytree": 0.7}

    nb2 = [
        ("Pore_DMR", "Local_Physics", [(np.hstack([X2_pore_log, X2_dmr]), None, 1.0)]),
        ("Solid_1pt_Graph", "Local_Physics", [(np.hstack([X2_net, one2]), None, 1.0)]),
        ("Solid_2PS_Iso", "TwoPoint_MKS", [(tp2_atom, 30, 1.2), (tp2_bond, 30, 1.5), (tp2_df2, 15, 1.0)]),
        ("Harmonics_2PS", "TwoPoint_MKS", [(tp2_harm, 25, 1.2)]),
    ]
    roles2 = {b[0]: b[1] for b in nb2}
    k_te_reg = np.asarray(pd.cut(df2.loc[idx2_te, "k"].values, bins=[-1, 0.35, 0.85, 100], labels=["Low-κ (<0.35)", "Mid-κ (0.35–0.85)", "High-κ (>0.85)"]).astype(str))
    for mk, mp in [("ridge", {}), ("xgb", xgb2_p)]:
        sr, urs, fout = run_exact_coalition_shapley("Study2_Thermal", "k_avg_WmK", "W/(m·K)", nb2, y2_lnk, idx2_dev, idx2_te, mk, mp, y_transform="exp_k")
        all_shapley.extend(sr)
        all_urs.extend(urs.values())
        if fout is not None and "block_shap" in fout:
            all_regime.extend(_regime_shap_rows("Study2_Thermal", "k_avg_WmK", mk, "k_regime", k_te_reg, fout["block_shap"], roles2))
        sh_str = " | ".join(f"{r['block']}={r['shapley_mae_pct']:.1f}% (U={r['unique_mae_pct']:+.1f}%)" for r in sr)
        print(f"  [k_avg {mk.upper():5s}] MAE={sr[0]['full_mae']:.4f} W/(m·K) | {sh_str}")

    orth2, _ = run_orthogonal_residual_projection(
        "Study2_Thermal", "k_avg_WmK", "W/(m·K)",
        [(np.hstack([X2_pore_log, X2_dmr, X2_net, one2]), None, 1.0)],
        [(tp2_atom, 30, 1.2), (tp2_bond, 30, 1.5), (tp2_df2, 15, 1.0), (tp2_harm, 25, 1.2)],
        y2_lnk, idx2_dev, idx2_te, xgb2_p, y_transform="exp_k",
    )
    all_orth.append(orth2)
    print(f"  [Thermal Orth] Ridge T⊥L resid R²={orth2['ridge_Tperp_resid_r2']:.3f} (MAE drop {orth2['ridge_Tperp_mae_drop_pct']:+.1f}%) | "
          f"XGB T⊥L resid R²={orth2['xgb_Tperp_resid_r2']:.3f}")

    # =========================================================================
    # STUDY 3 — CoRE-MOF-2019 Xe Diffusion (4,352 MOFs, Official Test n=869)
    # =========================================================================
    print("\n=== Study 3: CoRE-MOF-2019 Xe Diffusion Attribution (4-Block Standalone & 5-Block SOTA Fusion) ===")
    sp3 = pd.read_csv(D_SPLIT / "study3_mof_xe_splits.csv", dtype={"id": str})
    b3 = RAW / "ren2024_mof_xe_diffusion_2026-12-29/citable_subset/164-Ren_JPhysChemC_2024/data"
    ren3 = pd.concat([pd.read_csv(b3 / "train.csv", index_col=0), pd.read_csv(b3 / "test.csv", index_col=0)], ignore_index=True)
    ren3["id"] = ren3["Structures"].astype(str)
    df3 = sp3.merge(ren3.drop_duplicates("id"), on="id", how="left")
    Z3 = np.load(ROOT / "data/derived/study3_mof_xe_diffusion_v1/mof_xe_mks_pes_features.npz", allow_pickle=True)
    N3 = len(df3)
    ren_geo_cols = [
        "Framework Mass (g/mol)", "Framework Density (kg/m^3)", "ASA_m2/cm3_1.2", "PO_VF_2.0",
        "D_f_vdw_uff298", "D_if_vdw_uff298", "delta_LCD_PLD", "1D_chan", "2D_chan", "3D_chan",
    ]
    X3_b0 = df3[ren_geo_cols].astype(float).values
    X3_graed = df3[["Adsorption_enthalpy", "barrier_kjmol"]].astype(float).values
    X3_g1 = Z3["geom_1pt"].astype(np.float64)
    X3_pp = Z3["pes_perc"].astype(np.float64)
    X3_tpg = Z3["tp_geom"].astype(np.float64).reshape(N3, -1)
    X3_tpp = Z3["tp_pes"].astype(np.float64).reshape(N3, -1)
    idx3_dev = np.flatnonzero(df3["split"].values != "test")
    idx3_te = np.flatnonzero(df3["split"].values == "test")
    y3 = df3["y_log10_D"].values.astype(np.float64)
    xgb3_p = {
        "n_estimators": 800, "learning_rate": 0.04, "max_depth": 4,
        "subsample": 0.75, "colsample_bytree": 0.75, "reg_alpha": 0.6, "reg_lambda": 1.0,
    }
    pld3_te_reg = np.asarray(pd.cut(df3.loc[idx3_te, "D_f_vdw_uff298"].values, bins=[-1, 4.5, 6.0, 100],
                         labels=["Tight (≤4.5 Å)", "Mid (4.5–6 Å)", "Large (>6 Å)"]).astype(str))

    # Game 3A: 4-Block Standalone atomMKS (ZERO GrAED)
    nb3_a = [
        ("Geom_1pt", "Local_Physics", [(X3_b0, None, 1.0), (X3_g1, None, 1.0)]),
        ("Geom_2PS", "TwoPoint_MKS", [(X3_tpg, 30, 1.0)]),
        ("PES_Perc_1pt", "Local_Physics", [(X3_pp, None, 1.5)]),
        ("PES_2PS", "TwoPoint_MKS", [(X3_tpp, 30, 1.5)]),
    ]
    for mk, mp in [("ridge", {}), ("xgb", xgb3_p)]:
        sr, urs, _ = run_exact_coalition_shapley("Study3_XeDiff_NoGrAED", "log10_D_Xe_standalone", "dex", nb3_a, y3, idx3_dev, idx3_te, mk, mp)
        all_shapley.extend(sr)
        all_urs.extend(urs.values())
        sh_str = " | ".join(f"{r['block']}={r['shapley_mse_pct']:.1f}% (U={r['unique_mse_pct']:+.1f}%)" for r in sr)
        print(f"  [3A Standalone {mk.upper():5s}] RMSE={math.sqrt(sr[0]['full_mse']):.4f} | MSE shares: {sh_str}")

    # Game 3B: 5-Block SOTA Fusion (2^5 = 32 exact coalitions!)
    nb3_b = [
        ("Geom_1pt", "Local_Physics", [(X3_b0, None, 1.0), (X3_g1, None, 1.0)]),
        ("Geom_2PS", "TwoPoint_MKS", [(X3_tpg, 30, 1.0)]),
        ("atomMKS_PES_Perc", "Local_Physics", [(X3_pp, None, 1.2)]),
        ("PES_2PS", "TwoPoint_MKS", [(X3_tpp, 30, 1.2)]),
        ("Ren_GrAED", "Local_Physics", [(X3_graed, None, 1.5)]),
    ]
    roles3b = {b[0]: b[1] for b in nb3_b}
    for mk, mp in [("ridge", {}), ("xgb", xgb3_p)]:
        sr, urs, fout = run_exact_coalition_shapley("Study3_XeDiff_Fusion", "log10_D_Xe_fusion", "dex", nb3_b, y3, idx3_dev, idx3_te, mk, mp)
        all_shapley.extend(sr)
        all_urs.extend(urs.values())
        if fout is not None and "block_shap" in fout:
            all_regime.extend(_regime_shap_rows("Study3_XeDiff_Fusion", "log10_D_Xe_fusion", mk, "pld_regime", pld3_te_reg, fout["block_shap"], roles3b))
        sh_str = " | ".join(f"{r['block']}={r['shapley_mse_pct']:.1f}% (U={r['unique_mse_pct']:+.1f}%)" for r in sr)
        print(f"  [3B Fusion     {mk.upper():5s}] RMSE={math.sqrt(sr[0]['full_mse']):.4f} | MSE shares: {sh_str}")

    orth3, spec3 = run_orthogonal_residual_projection(
        "Study3_XeDiff_Fusion", "log10_D_Xe_fusion", "dex",
        [(X3_b0, None, 1.0), (X3_g1, None, 1.0), (X3_pp, None, 1.2), (X3_graed, None, 1.5)],
        [(X3_tpp, 30, 1.2), (X3_tpg, 30, 1.0)],
        y3, idx3_dev, idx3_te, xgb3_p,
        backproject_spec={"subblock_idx": 0, "n_channels": 4, "n_lags": 48},
    )
    all_orth.append(orth3)
    if spec3 is not None:
        lag_spectra["study3_mof_xe_pes2ps"] = spec3
    print(f"  [Xe Fusion Orth] XGB T⊥L resid R²={orth3['xgb_Tperp_resid_r2']:.3f} (MAE drop {orth3['xgb_Tperp_mae_drop_pct']:+.1f}%) | "
          f"Ridge T⊥L resid R²={orth3['ridge_Tperp_resid_r2']:.3f}")

    # =========================================================================
    # STUDY 4 — 2D NPG Slabs: Band Gap Eg vs Phonon Cv(300K) & omega_rms
    # =========================================================================
    print("\n=== Study 4: 2D NPG Slabs Attribution (Band Gap Eg vs. Phonon Cv_300K & omega_rms) ===")
    import study4_npg_slab as s4
    sp4 = pd.read_csv(D_SPLIT / "study4_npg_slab_splits.csv")
    Z4 = np.load(ROOT / "data/derived/study4_npg_slab_v1/npg_slab_mks_features.npz", allow_pickle=True)
    X4_fam = pd.get_dummies(sp4["family"], dtype=float).values
    X4_s0 = np.hstack([Z4["simple"].astype(np.float64), X4_fam])
    X4_s1 = Z4["rich_1pt"].astype(np.float64)
    X4_rad = Z4["tp_rad"].astype(np.float64)
    X4_df = Z4["tp_df"].astype(np.float64)
    X4_harm = Z4["tp_harm"].astype(np.float64)
    xgb4_p = {"n_estimators": 500, "learning_rate": 0.03, "max_depth": 5, "min_child_weight": 3.0}
    svr4_p = {"C": 8.0, "epsilon": 0.02, "gamma": "scale"}

    # 4A: DFT Band Gap Eg (all 922 slabs, locked test n=206)
    idx4_dev = np.flatnonzero(sp4["split"].values != "test")
    idx4_te = np.flatnonzero(sp4["split"].values == "test")
    nb4_eg = [
        ("Geom_0", "Local_Physics", [(X4_s0, None, 1.0)]),
        ("Strain_Edge_1pt", "Local_Physics", [(X4_s1, None, 1.0)]),
        ("Slab_2PS_Rad", "TwoPoint_MKS", [(X4_rad, 25, 1.2), (X4_df, 15, 1.0)]),
        ("Slab_2PS_Harm", "TwoPoint_MKS", [(X4_harm, 25, 1.2)]),
    ]
    roles4 = {b[0]: b[1] for b in nb4_eg}
    fam4_te = sp4.loc[idx4_te, "family"].values
    for mk, mp in [("ridge", {}), ("xgb", xgb4_p), ("svr", svr4_p)]:
        sr, urs, fout = run_exact_coalition_shapley("Study4_NPG_Eg", "bandgap_Eg_eV", "eV", nb4_eg, sp4["eg_eV"].values, idx4_dev, idx4_te, mk, mp)
        all_shapley.extend(sr)
        all_urs.extend(urs.values())
        if fout is not None and "block_shap" in fout:
            all_regime.extend(_regime_shap_rows("Study4_NPG_Eg", "bandgap_Eg_eV", mk, "family", fam4_te, fout["block_shap"], roles4))
        sh_str = " | ".join(f"{r['block']}={r['shapley_mae_pct']:.1f}% (U={r['unique_mae_pct']:+.1f}%)" for r in sr)
        print(f"  [NPG Eg   {mk.upper():5s}] MAE={sr[0]['full_mae']:.4f} eV | {sh_str}")

    orth4_eg, _ = run_orthogonal_residual_projection(
        "Study4_NPG_Eg", "bandgap_Eg_eV", "eV",
        [(X4_s0, None, 1.0), (X4_s1, None, 1.0)], [(X4_rad, 25, 1.2), (X4_df, 15, 1.0), (X4_harm, 25, 1.2)],
        sp4["eg_eV"].values, idx4_dev, idx4_te, xgb4_p,
    )
    all_orth.append(orth4_eg)

    # 4B: Phonon DOS Cv_300K & omega_rms (460 unique relaxed slabs, locked test n=103)
    ph_df = s4._parse_phdos_moments()
    rel_idx = np.flatnonzero(sp4["relaxed"].values)
    sp4_rel = sp4.iloc[rel_idx].reset_index(drop=True)
    sp4_rel = sp4_rel.merge(ph_df, on="base_template", how="inner")
    # Map rows cleanly back to Z4 via id
    id_to_row = {sid: i for i, sid in enumerate(sp4["id"].values)}
    ph_rows = np.array([id_to_row[sid] for sid in sp4_rel["id"].values], dtype=int)
    ph_dev = np.flatnonzero(sp4_rel["split"].values != "test")
    ph_te = np.flatnonzero(sp4_rel["split"].values == "test")
    nb4_ph = [
        ("Geom_0", "Local_Physics", [(X4_s0[ph_rows], None, 1.0)]),
        ("Strain_Edge_1pt", "Local_Physics", [(X4_s1[ph_rows], None, 1.0)]),
        ("Slab_2PS_Rad", "TwoPoint_MKS", [(X4_rad[ph_rows], 25, 1.2), (X4_df[ph_rows], 15, 1.0)]),
        ("Slab_2PS_Harm", "TwoPoint_MKS", [(X4_harm[ph_rows], 25, 1.2)]),
    ]
    fam4_ph_te = sp4_rel.loc[ph_te, "family"].values
    for tgt, unit in [("Cv_300K_kB_per_atom", "kB/atom"), ("omega_rms_THz", "THz")]:
        y_ph = sp4_rel[tgt].values.astype(np.float64)
        for mk, mp in [("ridge", {}), ("xgb", xgb4_p)]:
            sr, urs, fout = run_exact_coalition_shapley("Study4_NPG_phDOS", tgt, unit, nb4_ph, y_ph, ph_dev, ph_te, mk, mp)
            all_shapley.extend(sr)
            all_urs.extend(urs.values())
            if fout is not None and "block_shap" in fout:
                all_regime.extend(_regime_shap_rows("Study4_NPG_phDOS", tgt, mk, "family", fam4_ph_te, fout["block_shap"], roles4))
            sh_str = " | ".join(f"{r['block']}={r['shapley_mae_pct']:.1f}% (U={r['unique_mae_pct']:+.1f}%)" for r in sr)
            print(f"  [phDOS {tgt[:8]:8s} {mk.upper():5s}] MAE={sr[0]['full_mae']:.5f} {unit} | {sh_str}")
        orth4_ph, _ = run_orthogonal_residual_projection(
            "Study4_NPG_phDOS", tgt, unit,
            [(X4_s0[ph_rows], None, 1.0), (X4_s1[ph_rows], None, 1.0)],
            [(X4_rad[ph_rows], 25, 1.2), (X4_df[ph_rows], 15, 1.0), (X4_harm[ph_rows], 25, 1.2)],
            y_ph, ph_dev, ph_te, xgb4_p,
        )
        all_orth.append(orth4_ph)

    # Save all derived attribution artifacts
    df_sh = pd.DataFrame(all_shapley)
    df_urs = pd.DataFrame(all_urs)
    df_orth = pd.DataFrame(all_orth)
    df_reg = pd.DataFrame(all_regime)

    df_sh.to_csv(OUT_DIR / "coalition_shapley.csv", index=False)
    df_urs.to_csv(OUT_DIR / "urs_decomposition.csv", index=False)
    df_orth.to_csv(OUT_DIR / "orthogonal_residual.csv", index=False)
    df_reg.to_csv(OUT_DIR / "regime_attribution.csv", index=False)
    np.savez_compressed(OUT_DIR / "lag_attribution_spectra.npz", **lag_spectra)

    # Headline summary table: Local Physics vs Two-Point MKS shares across all best models
    summary = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "script": "code/nanoporous_mks/study5_attribution.py",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "n_coalition_rows": len(df_sh),
        "n_urs_rows": len(df_urs),
        "n_orth_rows": len(df_orth),
        "n_regime_rows": len(df_reg),
        "lag_spectra_keys": list(lag_spectra.keys()),
    }
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT_DIR / "README.md").write_text(f"""# Study 5: Multi-Framework Attribution Analysis (`study5_attribution_v1`)

- **Date:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}
- **Script:** `code/nanoporous_mks/study5_attribution.py`
- **Frameworks:**
  1. `coalition_shapley.csv`: Exact $2^K$ coalition refit Shapley values on locked-test physical MAE & MSE reduction (zero MC error; strict train-only PCA per coalition), alongside exact instance-level TreeSHAP (XGBoost) & Linear SHAP (Ridge).
  2. `urs_decomposition.csv`: Exact 2-way Unique / Redundant / Synergistic (URS) decomposition for Local Physics ($L$) vs. Two-Point MKS ($T$).
  3. `orthogonal_residual.csv` + `lag_attribution_spectra.npz`: Train-only orthogonalized residual projection ($X_T \\perp X_L \\to r_L$ and reverse) with physical Ångström lag-space back-projection through train-only PCA loadings.
  4. `regime_attribution.csv`: Instance-level exact SHAP block shares stratified by physical regime (pressure, pore confinement, $\\kappa$ regime, NPG family).
- **Runtime:** {summary['elapsed_s']} s.
""")
    print(f"\nStudy 5 attribution complete in {summary['elapsed_s']}s! Outputs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
