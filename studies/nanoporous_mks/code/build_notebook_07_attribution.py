"""Build Notebook 07: Multi-Framework Attribution Analysis — Decomposing Local Physics vs. Two-Point MKS."""

from pathlib import Path
import nbformat as nbf

NB_PATH = Path("/home/ubuntu/projects/phd/notebooks/07_mks_attribution_shapley.ipynb")


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


cells = [
    md(r"""
# 07 · Multi-Framework Attribution Analysis: Local Physics vs. Two-Point MKS Across All Four Studies

**Research Question.** Across our four nanoporous structure–property studies (`8,805` COFs, MOFs, and 2D NPG slabs), the strongest models pair **local physics-informed descriptors** ($L$: 1-point geometry, 3D Lennard-Jones Boltzmann $K_H$, winding-vector PES percolation barriers, solid-graph bond stiffness) with **two-point spatial statistics** ($T$: geometric 2PS, Boltzmann energy-field PES-2PS, solid/buckling 2PS, circular harmonics). What is the **exact quantitative share** of each block — and how much of two-point MKS's share is **irreplaceably unique** vs. **shared/collinear** with local physics?

Because naive single-model SHAP distorts attributions when descriptor blocks are correlated (e.g., 2PS PC1 correlates with porosity), we introduce a **four-pillar attribution framework** evaluated strictly on locked grouped test sets with train-only PCA inside every coalition:
1. **Pillar 1 — Exact $2^K$ Coalition Refit Shapley Values** (all 16 or 32 coalitions, zero Monte Carlo error) on physical locked-test **MAE reduction** and **MSE reduction** (exact variance explained), for both **Linear Ridge** and **XGBoost** (plus SVR on NPG $E_g$).
2. **Pillar 2 — Exact Unique / Redundant / Synergistic (URS) Communality Decomposition** separating each block's leave-one-block-out **Unique (Irreplaceable)** contribution ($U_L, U_T$) from **Shared/Redundant** overlap ($R$) and **Super-Additive Synergy** ($S$).
3. **Pillar 3 — Orthogonalized Residual Projection ($X_T^{\perp L} \to r_L$) & Lag-Space Spectral Back-Projection** stripping 100% of linear overlap with local physics via train-only Ridge projection, measuring how much unexplained physics residual variance orthogonal 2PS captures, and back-projecting weights through train-only PCA loadings directly into physical lag distance $r\ [\text{Å}]$.
4. **Pillar 4 — Instance-Level Exact TreeSHAP (XGBoost C++ `pred_contribs`) & Closed-Form Linear SHAP (Ridge)** exposing how single-model SHAP diverges from coalition Shapley under collinearity, and tracking how 2PS attribution shifts across **pressure (`0.1 → 10 bar`), pore size (`Tight / Mid / Large`), $\kappa$ regime, and NPG families**.

**Plain-Words Answer — Five Core Attribution Discoveries.**

1. **Exact Coalition Shapley Split (Local Physics vs. Two-Point MKS across winning models):**
   - **Study 1 Pure Geometry (no PES, Ridge):** **`Geom_2PS` = `60.7%`** ($\text{CH}_4$ 1 bar) and **`56.6%`** ($\text{CO}_2$ 1 bar) — with **3.3× larger irreplaceable unique share** (`+30.7%` vs. `+9.4%` for `Geom_1pt`); orthogonal $X_T^{\perp L}$ recovers **`47.8%`** ($\text{CH}_4$) and **`51.7%`** ($\text{CO}_2$) of 1-pt residual variance!
   - **Study 1 Full Physics + MKS (Ridge pressure ladder):** On $\text{CH}_4$, as pressure rises **`0.1 → 1 → 10 bar`**, `PES_1pt` drops monotonically from **`52.7% → 48.8% → 41.5%`**, while **Two-Point MKS (`Geom_2PS + PES_2PS`) climbs `34.5% → 36.9% → 40.8%`** and `PES_2PS`'s **unique irreplaceable share jumps 12$\times$** (`+0.3% → +3.6%`, cutting remaining MAE by `−27.2%`, orthogonal $R^2_{\text{resid}} = 0.311$)! On quadrupolar $\text{CO}_2$, 2PS carries **`42.3%–45.7%`** across all pressures.
   - **Study 2 2D COF Thermal Conductivity $\kappa$ — The Linear-vs-Nonlinear Basis Expansion Discovery:** Both Ridge and XGBoost assign **~43–45% Coalition Shapley share** to solid 2PS (`29.5% Iso + 13.3% Harmonics` on Ridge). Yet URS & Pillar 3 expose a dramatic split: on **Linear Ridge**, solid 2PS carries **`+10.6%` unique irreplaceable MAE gain** and predicts **`34.0%` of 1-pt residual variance** (`+16.1%` MAE drop); on **XGBoost**, redundancy hits **`93.3%`** and orthogonal residual $R^2$ drops to **`0.019`**. *Conclusion:* Solid 2PS acts as an explicit linear basis for nonlinear spatial interactions among backbone graph invariants — indispensable for linear models, largely reconstructible by trees once `F1` is engineered.
   - **Study 3 CoRE-MOF-2019 Xe Diffusion (5-Block SOTA Fusion XGB):** Exact 32-coalition MSE Shapley splits **`Local Physics & Percolation = 70.1%`** (`Geom_1pt 25.0%` + `atomMKS_PES_Perc 24.5%` + `Ren_GrAED 20.6%` — note `atomMKS` percolation outranks GrAED!) vs. **`Two-Point MKS = 29.9%`** (`PES_2PS 16.4%` + `Geom_2PS 13.5%`). Exact TreeSHAP across pore sizes reveals that **2PS share more than doubles as pores open** (`6.5%` in Tight `≤ 4.5 Å` bottlenecks $\to$ **`13.6%`** in Mid `4.5–6 Å` and **`11.0%`** in Large `> 6 Å` cages).
   - **Study 4 2D NPG Slabs (Exact Same Structures — Continuum Phonons vs. Quantum $E_g$):** On **Phonon $C_V(300\text{ K})$** (Ridge), **`Two-Point MKS` wins outright at `54.9%`** (`30.3% Rad + 24.6% Harm`) with **2.4× larger unique irreplaceable share** (`+9.7%` vs. `+4.1%`); on **$\omega_{\text{rms}}$**, orthogonal 2PS captures **`75.4%` of 1-pt residual variance** (`+46.1%` MAE drop!). On **Band Gap $E_g$**, SVR gives 2PS **`64.7%`** (`+26.2%` unique), whereas XGBoost gives `Local Physics` **`57.3%`** (`+8.1%` unique from ribbon width) and penalizes 2PS (`−9.3%` dilution across discrete $W \bmod 3$ splits).
2. **Physical Lag-Space Back-Projection:** Projecting orthogonal Ridge weights of $X_T^{\perp L}$ back through train-only PCA loadings into Ångström lag $r$ pinpoints sharp physical peaks at **`2.5–4.75 Å`** (`41.2%` of orthogonal spectral mass on $\text{CH}_4$ 1 bar) and **`3.25–4.0 Å`** ($\pi$-stacking interlayer spacing on $\text{CO}_2$ 10 bar).
3. **Methodological Warning:** Single-model TreeSHAP / Linear SHAP can differ by **20–30 percentage points** from true coalition Shapley under block collinearity (e.g., on Study 3 Fusion XGB, single-model TreeSHAP assigns `51.5%` to `Geom_1pt` and `9.9%` to `2PS`, whereas exact 32-coalition Shapley assigns `25.0%` and `29.9%`). Always pair single-model SHAP with coalition Shapley + URS!

---
*Provenance:* Script [`code/nanoporous_mks/study5_attribution.py`](../code/nanoporous_mks/study5_attribution.py); outputs [`data/derived/study5_attribution_v1/`](../data/derived/study5_attribution_v1/).
"""),
    code(r"""
import json, os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")
ROOT = Path(os.environ.get("NANOPOROUS_MKS_DATA_ROOT", "/home/ubuntu/projects/phd")).expanduser().resolve()
D_ATTR = ROOT / "data" / "derived" / "study5_attribution_v1"

plt.rcParams.update({
    "figure.dpi": 135, "savefig.dpi": 200, "font.size": 10.0,
    "axes.titlesize": 11.0, "axes.titleweight": "bold", "axes.labelsize": 10.0,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
PAL = {
    "blue": "#0072B2", "cyan": "#56B4E9", "orange": "#D55E00", "yellow": "#E69F00",
    "green": "#009E73", "purple": "#CC79A7", "gray": "#888888", "dark": "#333333",
}

sh = pd.read_csv(D_ATTR / "coalition_shapley.csv")
urs = pd.read_csv(D_ATTR / "urs_decomposition.csv")
orth = pd.read_csv(D_ATTR / "orthogonal_residual.csv")
reg = pd.read_csv(D_ATTR / "regime_attribution.csv")
ls = np.load(D_ATTR / "lag_attribution_spectra.npz")

print(f"Loaded Study 5 Attribution: {len(sh)} coalition Shapley rows | {len(urs)} URS rows | "
      f"{len(orth)} orthogonal residual rows | {len(reg)} physical-regime rows | {len(ls.files)} lag spectra.")
"""),
    md(r"""
## 1. Master Cross-Study Attribution: Exact $2^K$ Coalition Shapley & URS Communality Decomposition

We compare **exact coalition-refit Shapley % shares** (Local Physics blocks vs. Two-Point MKS blocks, summing to 100% of locked-test MAE/MSE error reduction) alongside **exact 2-way Unique / Redundant / Synergistic (URS) decomposition** across all four studies and both Linear Ridge and Nonlinear XGBoost.
"""),
    code(r"""
# Master executive table: Winning / Representative models across all 5 target classes
picks = [
    ("Study1_PureGeom", "CH4_1bar_noPES", "ridge", "S1: CH4 1b (PureGeom, Ridge)"),
    ("Study1_PureGeom", "CO2_1bar_noPES", "ridge", "S1: CO2 1b (PureGeom, Ridge)"),
    ("Study1_Uptake", "CH4_0.1bar", "ridge", "S1: CH4 0.1 bar (Ridge)"),
    ("Study1_Uptake", "CH4_1bar", "ridge", "S1: CH4 1 bar (Ridge)"),
    ("Study1_Uptake", "CH4_10bar", "ridge", "S1: CH4 10 bar (Ridge)"),
    ("Study1_Uptake", "CO2_1bar", "ridge", "S1: CO2 1 bar (Ridge)"),
    ("Study1_Uptake", "CO2_10bar", "ridge", "S1: CO2 10 bar (Ridge)"),
    ("Study2_Thermal", "k_avg_WmK", "ridge", "S2: 2D COF κ (Ridge)"),
    ("Study2_Thermal", "k_avg_WmK", "xgb", "S2: 2D COF κ (XGB)"),
    ("Study3_XeDiff_NoGrAED", "log10_D_Xe_standalone", "xgb", "S3: MOF Xe Standalone (XGB)"),
    ("Study3_XeDiff_Fusion", "log10_D_Xe_fusion", "xgb", "S3: MOF Xe SOTA Fusion (XGB)"),
    ("Study4_NPG_phDOS", "Cv_300K_kB_per_atom", "ridge", "S4: NPG Phonon Cv (Ridge)"),
    ("Study4_NPG_Eg", "bandgap_Eg_eV", "svr", "S4: NPG Band Gap Eg (SVR)"),
    ("Study4_NPG_Eg", "bandgap_Eg_eV", "xgb", "S4: NPG Band Gap Eg (XGB)"),
]

rows = []
for st, tgt, mk, lbl in picks:
    sub_sh = sh[(sh["study"] == st) & (sh["target"] == tgt) & (sh["model"] == mk)]
    sub_u = urs[(urs["study"] == st) & (urs["target"] == tgt) & (urs["model"] == mk) & (urs["metric"] == "mae")].iloc[0]
    loc_sh = sub_sh[sub_sh["role"] == "Local_Physics"]["shapley_mae_pct"].sum()
    mks_sh = sub_sh[sub_sh["role"] == "TwoPoint_MKS"]["shapley_mae_pct"].sum()
    loc_ms = sub_sh[sub_sh["role"] == "Local_Physics"]["shapley_mse_pct"].sum()
    mks_ms = sub_sh[sub_sh["role"] == "TwoPoint_MKS"]["shapley_mse_pct"].sum()
    rows.append({
        "Study & Model": lbl,
        "Full MAE": round(sub_u["err_LT"], 4),
        "Local Phys Shapley (MAE%)": round(loc_sh, 1),
        "2PS MKS Shapley (MAE%)": round(mks_sh, 1),
        "2PS MKS Shapley (MSE%)": round(mks_ms, 1),
        "Unique Local (%)": round(sub_u["unique_L_pct"], 1),
        "Shared Overlap (%)": round(sub_u["redundant_pct"], 1),
        "Unique 2PS (%)": round(sub_u["unique_T_pct"], 1),
    })
master_df = pd.DataFrame(rows)
print("=== Master Cross-Study Attribution Table (Exact 2^K Coalition Shapley & 2-Way URS on Locked Test) ===")
display(master_df)

# Figure 1: Master 2-Panel Horizontal Stacked Bar — Exact Shapley vs Exact URS Decomposition
fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.2), sharey=True)
y_pos = np.arange(len(master_df))[::-1]
labels = master_df["Study & Model"].tolist()

# (a) Exact Coalition Shapley Split (Local Physics vs Two-Point MKS)
loc_v = master_df["Local Phys Shapley (MAE%)"].values
mks_v = master_df["2PS MKS Shapley (MAE%)"].values
axes[0].barh(y_pos, loc_v, color=PAL["blue"], alpha=0.88, height=0.68, label="Local Physics (1-pt / PES / Percolation / Graph)")
axes[0].barh(y_pos, mks_v, left=loc_v, color=PAL["orange"], alpha=0.88, height=0.68, label="Two-Point MKS (Geom 2PS / PES 2PS / Harmonics)")
axes[0].axvline(50, color="k", ls="--", lw=0.9, alpha=0.6)
for y_, lv, mv in zip(y_pos, loc_v, mks_v):
    axes[0].text(lv / 2, y_, f"{lv:.0f}%", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
    axes[0].text(lv + mv / 2, y_, f"{mv:.0f}%", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
axes[0].set_yticks(y_pos); axes[0].set_yticklabels(labels, fontsize=8.8)
axes[0].set_xlim(0, 100); axes[0].set_xlabel("Exact Coalition Shapley Share of MAE Reduction [%]")
axes[0].set_title("(a) Exact Coalition Shapley: Local Physics vs. 2PS MKS")
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=8.4)

# (b) Exact URS Decomposition: Unique Local vs Shared Redundant vs Unique 2PS
uL = master_df["Unique Local (%)"].values
uR = master_df["Shared Overlap (%)"].values
uT = master_df["Unique 2PS (%)"].values
# Plot positive unique & shared neatly; mark negative unique dilution cleanly
uL_pos = np.maximum(uL, 0.0)
uT_pos = np.maximum(uT, 0.0)
axes[1].barh(y_pos, uL_pos, color=PAL["blue"], alpha=0.90, height=0.68, label="Unique Local Physics (irreplaceable)")
axes[1].barh(y_pos, uR, left=uL_pos, color="#CCCCCC", alpha=0.95, height=0.68, label="Shared / Collinear Overlap")
axes[1].barh(y_pos, uT_pos, left=uL_pos + uR, color=PAL["orange"], alpha=0.92, height=0.68, label="Unique Two-Point MKS (irreplaceable)")
for y_, ul, ur, ut in zip(y_pos, uL, uR, uT):
    if ut >= 3.0:
        axes[1].text(min(max(ul,0) + ur + ut + 1.5, 104), y_, f"+{ut:.1f}%", ha="left", va="center", color=PAL["orange"], fontsize=8.2, fontweight="bold")
    elif ut <= -1.5:
        axes[1].text(min(max(ul,0) + ur + 1.5, 104), y_, f"{ut:.1f}%", ha="left", va="center", color=PAL["purple"], fontsize=8.0, fontweight="bold")
axes[1].set_xlim(0, 118); axes[1].set_xlabel("URS Decomposition of Total MAE Gain [%]")
axes[1].set_title("(b) Exact URS: Unique Irreplaceable vs. Shared Signal")
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=8.4)

plt.suptitle(r"Cross-Study Attribution: Exact $2^K$ Coalition Shapley & Unique/Redundant Decomposition", fontsize=12.2, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.06, 1, 0.95])
plt.show()
"""),
    md(r"""
## 2. Study 1 Statistical-Mechanics Pressure Scaling & Orthogonal Lag-Space Back-Projection

As pressure increases from **`0.1 → 1 → 5 → 10 bar`**, grand-canonical adsorption shifts from the dilute Henry limit (single-molecule Boltzmann energy $K_H$) into finite-loading cooperative pore filling. Below we track exact 4-block Coalition Shapley shares across pressure for $\text{CH}_4$ and $\text{CO}_2$, and project our **strictly orthogonal MKS subspace ($X_T^{\perp L}$)** back through the train-only PCA loadings directly into Ångström lag distance $r$.
"""),
    code(r"""
# Figure 2: 3-Panel Pressure Evolution + Orthogonal Lag-Space Spectral Back-Projection
fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6))
ps = [0.1, 1.0, 5.0, 10.0]
ptags = ["0.1bar", "1bar", "5bar", "10bar"]
b_cols = [("PES_1pt", PAL["blue"], "o-"), ("Geom_2PS", PAL["orange"], "s-"),
          ("PES_2PS", PAL["green"], "^-"), ("Geom_1pt", PAL["purple"], "D--")]

# (a) CH4 pressure evolution (Linear Ridge exact coalition Shapley MAE %)
for bn, col, mk in b_cols:
    vals = [sh[(sh["study"]=="Study1_Uptake") & (sh["target"]==f"CH4_{pt}") & (sh["model"]=="ridge") & (sh["block"]==bn)]["shapley_mae_pct"].iloc[0] for pt in ptags]
    axes[0].plot(ps, vals, mk, color=col, lw=2.2, ms=6.5, label=bn)
axes[0].set_xscale("log"); axes[0].set_xticks(ps); axes[0].set_xticklabels(["0.1", "1", "5", "10"])
axes[0].set_xlabel("Pressure [bar]"); axes[0].set_ylabel("Exact Coalition Shapley Share [%]")
axes[0].set_ylim(8, 58); axes[0].set_title("(a) CH4 (Ridge): 2PS Rises with Pressure")
axes[0].legend(fontsize=8.0, loc="center right"); axes[0].grid(alpha=0.25)

# (b) CO2 pressure evolution (Linear Ridge exact coalition Shapley MAE %)
for bn, col, mk in b_cols:
    vals = [sh[(sh["study"]=="Study1_Uptake") & (sh["target"]==f"CO2_{pt}") & (sh["model"]=="ridge") & (sh["block"]==bn)]["shapley_mae_pct"].iloc[0] for pt in ptags]
    axes[1].plot(ps, vals, mk, color=col, lw=2.2, ms=6.5, label=bn)
axes[1].set_xscale("log"); axes[1].set_xticks(ps); axes[1].set_xticklabels(["0.1", "1", "5", "10"])
axes[1].set_xlabel("Pressure [bar]"); axes[1].set_ylabel("Exact Coalition Shapley Share [%]")
axes[1].set_ylim(8, 42); axes[1].set_title("(b) CO2 (Ridge): 2PS + Polar 1-pt Balance")
axes[1].legend(fontsize=8.0, loc="lower right"); axes[1].grid(alpha=0.25)

# (c) Orthogonal Lag-Space Spectral Back-Projection (X_T ⊥ X_L projected back to Ångström lag r!)
lags60 = np.arange(60) * 0.25
lags48 = np.arange(48) * 0.25
axes[2].axvspan(2.0, 5.0, color=PAL["yellow"], alpha=0.22, label="2–5 Å π-stack / pocket band")
axes[2].plot(lags60[1:], ls["study1_full_CH4_1bar"][1:] * 100, color=PAL["orange"], lw=2.1, label="CH4 1b PES-2PS ⊥ L (41% in 2–5 Å)")
axes[2].plot(lags60[1:], ls["study1_full_CO2_10bar"][1:] * 100, color=PAL["purple"], lw=1.9, ls="--", label="CO2 10b Geom-2PS ⊥ L (peak 3.75 Å)")
axes[2].plot(lags48[1:], ls["study3_mof_xe_pes2ps"][1:] * 100, color=PAL["green"], lw=1.9, ls="-.", label="MOF Xe PES-2PS ⊥ L (0.5–2 Å + 5–8 Å)")
axes[2].set_xlabel(r"Physical Lag Distance $r$ [$\mathrm{\AA}$]")
axes[2].set_ylabel("Orthogonal Weight Density [% per 0.25 Å bin]")
axes[2].set_title("(c) Where Orthogonal 2PS Signal Lives in Lag r")
axes[2].legend(fontsize=7.3, loc="upper right"); axes[2].grid(alpha=0.25)

plt.tight_layout()
plt.show()
"""),
    md(r"""
## 3. Pillar 3 — Orthogonalized Residual Projection ($X_T^{\perp L} \to r_L$): The Linear-vs-Nonlinear Basis Expansion Discovery

We strip 100% of linear overlap between Two-Point MKS ($X_T$) and Local Physics ($X_L$) strictly inside the training set, then measure how much of Local Physics's **unexplained locked-test residual** $r_L = y - \hat{y}_L$ is recovered by $X_T^{\perp L}$ alone — comparing **Linear Ridge** directly against **XGBoost**.
"""),
    code(r"""
print("=== Pillar 3: Orthogonalized Residual Projection Summary (X_T ⊥ X_L -> Residual of Local Physics) ===")
display(orth[[
    "study", "target", "orth_var_frac_T_given_L",
    "ridge_Tperp_resid_r2", "ridge_Tperp_mae_drop_pct",
    "xgb_Tperp_resid_r2", "xgb_Tperp_mae_drop_pct",
    "ridge_Lperp_resid_r2", "xgb_Lperp_resid_r2",
]].round(3))

# Figure 3: Ridge vs XGBoost Orthogonal Residual Variance Recovered & % MAE Drop
fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), sharey=True)
lbl_map = {
    ("Study1_PureGeom", "CH4_1bar_noPES"): "S1: CH4 1b (PureGeom)",
    ("Study1_PureGeom", "CO2_1bar_noPES"): "S1: CO2 1b (PureGeom)",
    ("Study1_Uptake", "CH4_1bar"): "S1: CH4 1b (+LJ PES)",
    ("Study1_Uptake", "CH4_10bar"): "S1: CH4 10b (+LJ PES)",
    ("Study1_Uptake", "CO2_1bar"): "S1: CO2 1b (+LJ PES)",
    ("Study2_Thermal", "k_avg_WmK"): "S2: 2D COF Thermal κ",
    ("Study3_XeDiff_Fusion", "log10_D_Xe_fusion"): "S3: MOF Xe Fusion",
    ("Study4_NPG_Eg", "bandgap_Eg_eV"): "S4: NPG Band Gap Eg",
    ("Study4_NPG_phDOS", "Cv_300K_kB_per_atom"): "S4: NPG Phonon Cv",
    ("Study4_NPG_phDOS", "omega_rms_THz"): "S4: NPG Phonon ω_rms",
}
o_sub = orth[orth.apply(lambda r: (r["study"], r["target"]) in lbl_map, axis=1)].copy()
o_sub["lbl"] = [lbl_map[(r["study"], r["target"])] for _, r in o_sub.iterrows()]
o_sub = o_sub.sort_values("ridge_Tperp_resid_r2", ascending=True)
y_p = np.arange(len(o_sub)); h = 0.36

# (a) Residual R^2 recovered by X_T ⊥ X_L
r_r2 = np.clip(o_sub["ridge_Tperp_resid_r2"].values * 100, -10, 100)
x_r2 = np.clip(o_sub["xgb_Tperp_resid_r2"].values * 100, -10, 100)
axes[0].barh(y_p + h/2, r_r2, height=h, color=PAL["blue"], alpha=0.88, label="Linear Ridge (X_T ⊥ X_L → r_L)")
axes[0].barh(y_p - h/2, x_r2, height=h, color=PAL["orange"], alpha=0.88, label="XGBoost (X_T ⊥ X_L → r_L)")
axes[0].axvline(0, color="k", lw=0.9)
for yp_, rv, xv in zip(y_p, r_r2, x_r2):
    if rv > 2:
        axes[0].text(rv + 1.2, yp_ + h/2, f"{rv:.1f}%", va="center", fontsize=8.0, color=PAL["blue"], fontweight="bold")
    if xv > 1:
        axes[0].text(xv + 1.2, yp_ - h/2, f"{xv:.1f}%", va="center", fontsize=8.0, color=PAL["orange"], fontweight="bold")
axes[0].set_yticks(y_p); axes[0].set_yticklabels(o_sub["lbl"], fontsize=9.0)
axes[0].set_xlim(-12, 90); axes[0].set_xlabel("Unexplained Local-Physics Residual Variance Recovered [%]")
axes[0].set_title("(a) Orthogonal 2PS Residual R²: Huge for Ridge, Small for Trees")
axes[0].legend(fontsize=8.2, loc="lower right"); axes[0].grid(axis="x", alpha=0.25)

# (b) Physical MAE Drop (%) from adding strictly orthogonal X_T ⊥ X_L
r_md = o_sub["ridge_Tperp_mae_drop_pct"].values
x_md = o_sub["xgb_Tperp_mae_drop_pct"].values
axes[1].barh(y_p + h/2, r_md, height=h, color=PAL["blue"], alpha=0.88, label="Linear Ridge")
axes[1].barh(y_p - h/2, x_md, height=h, color=PAL["orange"], alpha=0.88, label="XGBoost")
axes[1].axvline(0, color="k", lw=0.9)
for yp_, rv, xv in zip(y_p, r_md, x_md):
    if rv > 2:
        axes[1].text(rv + 0.8, yp_ + h/2, f"+{rv:.1f}%", va="center", fontsize=8.0, color=PAL["blue"], fontweight="bold")
    if xv > 1:
        axes[1].text(xv + 0.8, yp_ - h/2, f"+{xv:.1f}%", va="center", fontsize=8.0, color=PAL["orange"], fontweight="bold")
axes[1].set_xlim(-6, 56); axes[1].set_xlabel("Locked-Test Physical MAE Reduction from X_T ⊥ X_L [%]")
axes[1].set_title("(b) Physical MAE Gain Beyond Local Physics")
axes[1].grid(axis="x", alpha=0.25)

plt.tight_layout()
plt.show()
"""),
    md(r"""
## 4. Pillar 4 — Physical-Regime Attribution Shifts & Single-Model SHAP vs. Coalition Shapley Collinearity Audit

Using exact C++ TreeSHAP (XGBoost) and exact closed-form Linear SHAP (Ridge) across every locked-test material, we inspect:
1. How the 2PS attribution share shifts across **physical transport & confinement regimes** (MOF pore sizes `Tight / Mid / Large`, COF `Micro / Mid / Meso` pores, and NPG same-structure `Phonon Cv` vs. `Band Gap Eg`).
2. Why **single-model instance SHAP diverges sharply from exact $2^K$ Coalition Shapley** when blocks are collinear — proving that single-model SHAP alone is unsafe for claiming feature-family importance in materials informatics.
"""),
    code(r"""
# Figure 4: 3-Panel Physical-Regime Attribution Shifts + Methodological Collinearity Divergence
fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7))

# (a) Study 3 MOF Xe Fusion (XGB exact TreeSHAP) across Tight / Mid / Large pores!
s3_reg = reg[(reg["study"]=="Study3_XeDiff_Fusion") & (reg["model"]=="xgb")].pivot(index="regime", columns="block", values="shap_share_pct")
s3_ord = ["Tight (≤4.5 Å)", "Mid (4.5–6 Å)", "Large (>6 Å)"]
s3_reg = s3_reg.reindex(s3_ord)
x3 = np.arange(len(s3_ord))
bot = np.zeros(len(s3_ord))
for bn, col, lbl in [
    ("Geom_1pt", PAL["blue"], "Geom_1pt"),
    ("atomMKS_PES_Perc", PAL["cyan"], "atomMKS PES Perc"),
    ("Ren_GrAED", PAL["purple"], "Ren GrAED"),
    ("PES_2PS", PAL["orange"], "PES_2PS"),
    ("Geom_2PS", PAL["yellow"], "Geom_2PS"),
]:
    v = s3_reg[bn].values
    axes[0].bar(x3, v, bottom=bot, color=col, alpha=0.90, width=0.58, label=lbl)
    bot += v
# Annotate total 2PS % at top!
tot2_s3 = s3_reg["PES_2PS"].values + s3_reg["Geom_2PS"].values
for i, t2 in enumerate(tot2_s3):
    axes[0].text(i, 101.5, f"2PS={t2:.1f}%", ha="center", va="bottom", fontsize=8.4, color=PAL["orange"], fontweight="bold")
axes[0].set_xticks(x3); axes[0].set_xticklabels(s3_ord, fontsize=8.8)
axes[0].set_ylim(0, 114); axes[0].set_ylabel("Exact TreeSHAP Share [%]")
axes[0].set_title("(a) Study 3 MOF Xe: 2PS Doubles in Open Pores")
axes[0].legend(fontsize=7.3, loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2)

# (b) Study 1 CH4 10 bar (Ridge exact Linear SHAP) across Micro / Mid / Meso COF pores!
s1_reg = reg[(reg["study"]=="Study1_Uptake") & (reg["target"]=="CH4_10bar") & (reg["model"]=="ridge")].pivot(index="regime", columns="block", values="shap_share_pct")
s1_ord = ["Micro (<8 Å)", "Mid (8–15 Å)", "Meso (>15 Å)"]
s1_reg = s1_reg.reindex(s1_ord)
x1 = np.arange(len(s1_ord))
bot1 = np.zeros(len(s1_ord))
for bn, col in [("PES_1pt", PAL["blue"]), ("Geom_1pt", PAL["cyan"]), ("PES_2PS", PAL["orange"]), ("Geom_2PS", PAL["yellow"])]:
    v = s1_reg[bn].values
    axes[1].bar(x1, v, bottom=bot1, color=col, alpha=0.90, width=0.58, label=bn)
    bot1 += v
for i, v_p2 in enumerate(s1_reg["PES_2PS"].values):
    axes[1].text(i, 101.5, f"PES-2PS={v_p2:.1f}%", ha="center", va="bottom", fontsize=8.2, color=PAL["orange"], fontweight="bold")
axes[1].set_xticks(x1); axes[1].set_xticklabels(s1_ord, fontsize=8.8)
axes[1].set_ylim(0, 114); axes[1].set_ylabel("Exact Linear SHAP Share [%]")
axes[1].set_title("(b) Study 1 CH4 10b: PES-2PS Surges in Micropores")
axes[1].legend(fontsize=7.8, loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=2)

# (c) Methodological Warning: Single-Model Instance SHAP vs Exact Coalition Shapley (Total 2PS MKS Share %)
comp_targets = [
    ("Study1_PureGeom", "CH4_1bar_noPES", "ridge", "S1 PureGeom\n(Ridge)"),
    ("Study1_Uptake", "CH4_10bar", "ridge", "S1 CH4 10b\n(Ridge)"),
    ("Study1_Uptake", "CO2_10bar", "xgb", "S1 CO2 10b\n(XGB)"),
    ("Study2_Thermal", "k_avg_WmK", "ridge", "S2 COF κ\n(Ridge)"),
    ("Study2_Thermal", "k_avg_WmK", "xgb", "S2 COF κ\n(XGB)"),
    ("Study3_XeDiff_Fusion", "log10_D_Xe_fusion", "xgb", "S3 Xe Fus.\n(XGB)"),
    ("Study4_NPG_phDOS", "Cv_300K_kB_per_atom", "ridge", "S4 NPG Cv\n(Ridge)"),
    ("Study4_NPG_Eg", "bandgap_Eg_eV", "xgb", "S4 NPG Eg\n(XGB)"),
]
c_sh, c_inst, c_lbl = [], [], []
for st, tgt, mk, lbl in comp_targets:
    sub = sh[(sh["study"]==st) & (sh["target"]==tgt) & (sh["model"]==mk) & (sh["role"]=="TwoPoint_MKS")]
    c_sh.append(sub["shapley_mae_pct"].sum())
    c_inst.append(sub["instance_shap_pct"].sum())
    c_lbl.append(lbl)
xc = np.arange(len(c_lbl)); wc = 0.36
axes[2].bar(xc - wc/2, c_sh, width=wc, color=PAL["orange"], alpha=0.9, label="Exact Coalition Shapley")
axes[2].bar(xc + wc/2, c_inst, width=wc, color=PAL["blue"], alpha=0.85, label="Single-Model SHAP")
axes[2].set_xticks(xc); axes[2].set_xticklabels(c_lbl, rotation=32, ha="right", fontsize=7.6)
axes[2].set_ylabel("Total Two-Point MKS Share [%]")
axes[2].set_ylim(0, 84)
axes[2].set_title("(c) Collinearity Audit: Coalition vs. Single-Model SHAP")
axes[2].legend(fontsize=7.8, loc="upper left"); axes[2].grid(axis="y", alpha=0.25)

plt.tight_layout(rect=[0, 0.08, 1, 1])
plt.show()
"""),
    md(r"""
## 5. Summary of Attribution Takeaways

1. **Both blocks carry major Shapley shares, but their *irreplaceable* roles split sharply by physics and regressor:**
   - **Smooth linear statistical-mechanics properties** (nonpolar gas uptake at finite loading, harmonic phonon DOS & $C_V$, pure-geometry screening): **Two-Point MKS holds 40–61% Coalition Shapley share**, **+3% to +31% unique irreplaceable gain**, and recovers **31–75% of Local Physics's unexplained linear residual variance** ($X_T^{\perp L} \to r_L$).
   - **Nonlinear solid-graph & activated bottleneck transport** (COF thermal conductivity $\kappa$, MOF Xe diffusion): Two-Point MKS still earns **30–45% Coalition Shapley share**, but URS separates two very different mechanisms — on **COF $\kappa$ XGBoost**, `93.3%` is redundant with `F1` solid-graph physics (2PS acts as a linear basis expansion for Ridge), whereas on **MOF Xe diffusion**, `2PS` doubles its TreeSHAP importance in open `Mid`/`Large` pores (`6.5% → 13.6%`) where single-bottleneck barriers no longer tell the whole transport story.
   - **Discrete quantum branching** (NPG $E_g$): SVR relies heavily on 2PS (`64.7%` Shapley, `+26.2%` unique), whereas XGBoost draws its unique edge (`+8.1%`) from explicit ribbon-width `S1` splits matching $W \bmod 3$.
2. **Methodological best practice:** Because single-model SHAP (TreeSHAP / Linear SHAP) systematically shifts credit toward whichever correlated block has lower dimensionality or sharper splits (e.g., `9.9%` vs. `29.9%` 2PS on Study 3 Fusion XGB), **always pair single-model SHAP with Exact Coalition Shapley + URS + Orthogonalized Residual Projection**.
"""),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {
    "display_name": "Python 3 (phd-notebooks)",
    "language": "python",
    "name": "python3",
}
NB_PATH.write_text(nbf.writes(nb))
print(f"Wrote {NB_PATH} ({len(cells)} cells)")
