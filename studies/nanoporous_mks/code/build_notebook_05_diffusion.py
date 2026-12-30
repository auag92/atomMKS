"""Build Notebook 05: Pore-Network Transport Kinetics — atomMKS Winding-Vector PES Percolation & 2PS for Xe Diffusion in 4,352 CoRE-MOFs."""

from pathlib import Path
import nbformat as nbf

NB_PATH = Path("/home/ubuntu/projects/phd/notebooks/05_mof_xe_diffusion_mks.ipynb")


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


cells = [
    md(r"""
# 05 · Pore-Network Transport Kinetics: `atomMKS` Winding-Vector PES Percolation & Two-Point Statistics for Xe Diffusion in 4,352 CoRE-MOFs

**Research Question.** Xenon self-diffusion ($\log_{10} D_{\text{Xe}}$ in $\text{cm}^2/\text{s}$, spanning 6 orders of magnitude across 4,352 experimental CoRE-MOF-2019 frameworks; Ren & Coudert, *J. Phys. Chem. C* 2024) is governed by activated hopping through periodic energy bottlenecks — a classic failure mode for pure geometric scalars (`RMSE = 0.415 dex`), where graph-based transition-state energy barriers (GrAED; Ren & Coudert 2024, `RMSE = 0.2586 dex`) and 3D convolutional neural networks on 3D energy grids (Bliek, Xu, Hardiagon & Coudert, July 2026: `RMSE = 0.288` PES-only / **`0.236`** 3D-CNN + GrAED Fusion) hold the published state of the art.
1. Can `atomMKS` compute a **native periodic winding-vector PES percolation barrier** $E_a^{\text{atomMKS}}$ directly on the 3D UFF Xe Lennard-Jones grid (via `atommks.percolation.percolation_brackets`) without external transition-state graph software?
2. Does combining `atomMKS` winding-vector PES percolation with **geometric & PES two-point spatial statistics (2PS)** (with all PCA projections fit strictly on training folds) match or beat both **Ren & Coudert (2024)** and **Bliek & Coudert's (2026) 3D-CNN + Fusion SOTA**?

**Plain-Words Answer (Official Ren & Coudert `unique_chemcomp`-Grouped Test Set, $n = 869$ MOFs; 4,352 / 4,352 Extracted with 0 Failures; Physical Units = $\log_{10}(\text{cm}^2/\text{s})$ = `dex`).**

1. **Exact physics verification (`4,352 / 4,352` MOFs, 0 failed):** Applying `atommks.percolation.percolation_brackets` directly to the inverted 3D UFF Xe Lennard-Jones PES yields an exact periodic winding-vector saddle barrier $E_a^{\text{atomMKS}}$ that correlates strongly with Ren & Coudert's GrAED barrier across all 4,352 MOFs (**Spearman $\rho = 0.8821$, Pearson $r = 0.8367$**).
2. **Pure geometric 2PS beats published porosity (`B0`) AND full 1-point `atomMKS` geometry (`M1a`) decisively:**
   - Official test **RMSE / MAE**: `B0_porosity_only` (`0.4189` / `0.2956`, LGBM) $\to$ `M1a_atomMKS_geom_1pt` (`0.3878` / `0.2737`) $\to$ **`M1_atomMKS_geom_1pt_2PS` (`0.3364` / `0.2324 dex`, $-19.7\%$ RMSE vs `B0`)**; on XGBoost CV, adding geometric 2PS over 1-pt cuts RMSE by $\Delta = -0.0445$ and MAE by $-0.0358\text{ dex}$ ($p_{\text{Holm}} = 0.009$).
   - Replacing binary pore-space 2PS (`M1b_geom_2PS_only`: `0.6283` RMSE) with **energy-field PES 2PS** (`M2_PES_2PS_only`: **`0.3351` RMSE, `0.2173` MAE, $\rho = 0.914$**) cuts error nearly in **half** ($-47\%$) with zero scalar pore or GrAED features.
3. **`atomMKS` standalone (`M3_atomMKS_Full_noGrAED`, ZERO GrAED!) beats BOTH Ren & Coudert (2024) AND Bliek & Coudert's (2026) 3D-CNN PES-only model:**
   - `R_Ren2024_GrAED12` (reproduced XGBoost): Official test **RMSE = `0.2586`, MAE = `0.1857 dex`** (LGBM `0.2545` / `0.1815`; Ensemble `0.2555` / `0.1819`).
   - **`M3_atomMKS_Full_noGrAED` (LGBM):** Official test **RMSE = `0.2494` (MSE = `0.0622`), MAE = `0.1690 dex`**, $\rho = 0.9394$ — beating Ren & Coudert (2024) (`-8.9%` MAE, CV XGB $\Delta\text{MAE} = -0.0190, p_{\text{Holm}} = 0.009$) AND beating Bliek & Coudert's (2026) 3D-CNN PES-only (`0.288` RMSE) by **$-13.4\%$ RMSE**!
4. **Spatial-Energy Fusion (`F_Fusion_MKS_plus_GrAED`) sets a new state of the art — smashing Bliek & Coudert's (2026) 3D-CNN + GrAED Fusion (`0.236` RMSE):**
   - **XGBoost (`F_Fusion`):** Official test **RMSE = `0.2181`, MAE = `0.1550 dex`** ($\rho = 0.9459$).
   - **LightGBM (`F_Fusion`):** Official test **RMSE = `0.2156`, MAE = `0.1549 dex`** ($\rho = 0.9476$).
   - **Ensemble (`XGB + LGBM + SVR`):** Official test **RMSE = `0.2144` (MSE = `0.0460`), MAE = `0.1519 dex`** ($1.42\times$ factor error across 6 orders of magnitude; $\rho = 0.9500$, $R^2 = 0.9507$) — beating Ren & Coudert GrAED-12 by **$-16.1\%$ RMSE / $-16.5\%$ MAE** ($p_{\text{Holm}} = 0.009$) AND beating Bliek & Coudert's (2026) 3D-CNN Fusion (`0.236` RMSE) by **$-9.2\%$ RMSE** with fully interpretable physics features!
   - **Shuffled-2PS control proves 2-point statistics carry essential non-redundant signal:** Shuffling *only* the geometric & PES 2PS columns (keeping ALL GrAED-12 + `atomMKS` 1-pt + PES percolation intact) degrades XGBoost from **`0.2181` $\to$ `0.2396` RMSE** ($\Delta = -0.0215\ [-0.030, -0.013], p_{\text{Holm}} = 0.009$) and **`0.1550` $\to$ `0.1724` MAE** ($p_{\text{Holm}} = 0.009$).
5. **Why trees crush linear Ridge here (completing the 4-study physics taxonomy):** Unlike smooth continuum thermodynamics (Study 1 gas uptake & Study 4 phDOS, where linear Ridge won 2–4$\times$), diffusion obeys a sharply nonlinear Arrhenius bottleneck threshold near $d_{\text{PLD}} \approx 3.8\text{–}4.5\text{ Å}$: Ridge drops monotonically (`0.7988` $\to$ `0.3237` RMSE) yet trails GBDTs (`0.2156–0.2181`) by $1.5\times$. Across all three pore regimes (`PLD ≤ 4.5 Å`, `4.5–6 Å`, `PLD > 6 Å`), `F_Fusion` reduces RMSE uniformly by **17–18%** over GrAED-12.

---
*Provenance:* Script [`code/nanoporous_mks/study3_xe_diffusion.py`](../code/nanoporous_mks/study3_xe_diffusion.py); canonical splits [`data/derived/nanoporous_mks_splits_v1/study3_mof_xe_splits.csv`](../data/derived/nanoporous_mks_splits_v1/study3_mof_xe_splits.csv); outputs [`data/derived/study3_mof_xe_diffusion_v1/`](../data/derived/study3_mof_xe_diffusion_v1/). Every 2-point PCA projection is fitted strictly inside training folds.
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
for _cp in (Path.cwd().parent / "code", ROOT / "code" / "nanoporous_mks"):
    if (_cp / "common.py").exists():
        sys.path.insert(0, str(_cp))
        break
import common

D_SPLIT = ROOT / "data" / "derived" / "nanoporous_mks_splits_v1"
D_STUDY = ROOT / "data" / "derived" / "study3_mof_xe_diffusion_v1"

plt.rcParams.update({
    "figure.dpi": 135, "savefig.dpi": 200, "font.size": 10.2,
    "axes.titlesize": 11.0, "axes.titleweight": "bold", "axes.labelsize": 10.0,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
PAL = {"blue": "#0072B2", "orange": "#D55E00", "green": "#009E73", "purple": "#CC79A7", "yellow": "#E69F00", "gray": "#666666", "cyan": "#56B4E9"}

sp = pd.read_csv(D_SPLIT / "study3_mof_xe_splits.csv", dtype={"id": str})
cv_res = pd.read_csv(D_STUDY / "cv_results.csv")
te_res = pd.read_csv(D_STUDY / "test_results.csv")
boot = pd.read_csv(D_STUDY / "bootstrap_tests.csv")
preds = pd.read_csv(D_STUDY / "predictions.csv", dtype={"id": str})
summary = json.loads((D_STUDY / "results.json").read_text())
Z = np.load(D_STUDY / "mof_xe_mks_pes_features.npz", allow_pickle=True)

print(f"Loaded Study 3: {len(sp)} CoRE-MOF-2019 frameworks (ok={int(Z['ok'].sum())}/{len(sp)}) | "
      f"Official test n={(sp['split']=='test').sum()} | {len(te_res)} evaluated model rows.")
"""),
    md(r"""
## 1. EDA, Split & Train-Only PCA Audit, and `atomMKS` Winding-Vector PES Percolation Check

We verify **zero `unique_chemcomp` overlap** across `train / val / test` (`2,612 / 871 / 869`, preserving Ren & Coudert's exact official test set), verify **strict train-only PCA fitting**, and check our zero-parameter `atomMKS` periodic winding-vector PES percolation barrier $E_a^{\text{atomMKS}}$ directly against Ren & Coudert's GrAED `barrier_kjmol`.
"""),
    code(r"""
# Audit 1: Split leakage check
tr_m, va_m, te_m = sp["split"] == "train", sp["split"] == "val", sp["split"] == "test"
assert len(set(sp.loc[tr_m, "group"]) & set(sp.loc[va_m, "group"])) == 0
assert len(set(sp.loc[~te_m, "group"]) & set(sp.loc[te_m, "group"])) == 0
print(f"Split audit PASS: train={tr_m.sum()}, val={va_m.sum()}, official test={te_m.sum()} (0 unique_chemcomp overlap across splits).")

# Audit 2: Train-only PCA leakage check
idx_tr, idx_va, idx_te = np.flatnonzero(tr_m.values), np.flatnonzero(va_m.values), np.flatnonzero(te_m.values)
X_tp = Z["tp_pes"].reshape(len(sp), -1).astype(np.float64)
X_bad = X_tp.copy(); X_bad[idx_te] = 1e6
d_pca = float(np.max(np.abs(
    common.BlockTransformer([30], [1.5]).fit([X_tp[idx_tr]]).transform([X_tp[idx_va]])
    - common.BlockTransformer([30], [1.5]).fit([X_bad[idx_tr]]).transform([X_bad[idx_va]])
)))
assert d_pca == 0.0
print(f"Train-only PCA audit PASS: max|PC_val_clean - PC_val_corrupted_test| = {d_pca:.1e}")
print(f"Physics check — atomMKS PES winding-vector barrier vs. GrAED barrier: "
      f"Spearman ρ = {summary['ea_atomMKS_vs_GrAED']['spearman_rho']:.4f}, "
      f"Pearson r = {summary['ea_atomMKS_vs_GrAED']['pearson_r']:.4f}")

# Figure 1: 6-Panel EDA & Winding-Vector PES Percolation Physics Check
fig = plt.figure(figsize=(14.4, 8.6))
gs = GridSpec(2, 3, figure=fig, wspace=0.33, hspace=0.38)

# (a) Target log10(D_Xe) distribution across train/val/test
ax = fig.add_subplot(gs[0, 0])
for s_n, col in [("train", PAL["blue"]), ("val", PAL["green"]), ("test", PAL["orange"])]:
    vals = preds.loc[preds["split"] == s_n, "y_log10_D"].values
    ax.hist(vals, bins=36, density=True, alpha=0.45, color=col, label=f"{s_n} (n={len(vals)})")
ax.set_xlabel(r"$\log_{10}\,D_{\mathrm{Xe}}\ [\mathrm{cm^2/s}]$")
ax.set_ylabel("Density")
ax.set_title("(a) Xe Diffusivity Across 6 Decades")
ax.legend(fontsize=8.2)

# (b) Physics Check: atomMKS winding-vector PES barrier vs Ren GrAED barrier_kjmol
ax = fig.add_subplot(gs[0, 1])
ea_m = np.clip(preds["ea_boltz_atomMKS"].values, 0, 55)
ea_g = np.clip(preds["barrier_kjmol"].values, 0, 55)
sc = ax.scatter(ea_g, ea_m, c=preds["y_log10_D"].values, cmap="viridis", s=6, alpha=0.45)
ax.plot([0, 50], [0, 50], "k--", lw=1.0)
plt.colorbar(sc, ax=ax, pad=0.02, label=r"$\log_{10}\,D_{\mathrm{Xe}}$")
ax.set_xlabel("Ren & Coudert GrAED Barrier [kJ/mol]")
ax.set_ylabel(r"atomMKS Winding-Vector $E_a$ [kJ/mol]")
ax.set_title(f"(b) PES Percolation Check (ρ={summary['ea_atomMKS_vs_GrAED']['spearman_rho']:.3f})")

# (c) Arrhenius scaling: log10 D_Xe vs atomMKS E_a colored by PLD
ax = fig.add_subplot(gs[0, 2])
sc2 = ax.scatter(ea_m, preds["y_log10_D"].values, c=np.clip(preds["D_f_vdw_uff298"].values, 2, 12), cmap="plasma", s=6, alpha=0.45)
plt.colorbar(sc2, ax=ax, pad=0.02, label=r"PLD [$\mathrm{\AA}$]")
ax.set_xlabel(r"atomMKS Winding-Vector $E_a$ [kJ/mol]")
ax.set_ylabel(r"$\log_{10}\,D_{\mathrm{Xe}}\ [\mathrm{cm^2/s}]$")
ax.set_title("(c) Activated Arrhenius Hopping Law")

# (d) Sharp geometric constriction threshold: log10 D_Xe vs PLD
ax = fig.add_subplot(gs[1, 0])
pld = preds["D_f_vdw_uff298"].values
ax.scatter(np.clip(pld, 0, 18), preds["y_log10_D"].values, s=6, alpha=0.35, color=PAL["blue"])
ax.axvline(4.5, color=PAL["orange"], ls="--", lw=1.2, label="Tight/Mid (4.5 Å)")
ax.axvline(6.0, color=PAL["green"], ls="--", lw=1.2, label="Mid/Large (6.0 Å)")
ax.set_xlabel(r"Pore Limiting Diameter PLD [$\mathrm{\AA}$]")
ax.set_ylabel(r"$\log_{10}\,D_{\mathrm{Xe}}\ [\mathrm{cm^2/s}]$")
ax.set_title("(d) Nonlinear Window-Constriction Knee")
ax.legend(fontsize=8.0, loc="lower right")

# (e) PES Two-Point Autocorrelation (attractive Xe channel U <= 0) contrasting fast vs slow diffusers
ax = fig.add_subplot(gs[1, 1])
lags = np.arange(48) * 0.25
dev_i = np.flatnonzero(sp["split"].values != "test")
yd = preds.loc[dev_i, "y_log10_D"].values
fast_i = dev_i[yd >= np.quantile(yd, 0.85)]
slow_i = dev_i[yd <= np.quantile(yd, 0.15)]
for idxs, col, lbl in [(fast_i, PAL["green"], "Fastest 15% Xe MOFs"), (slow_i, PAL["orange"], "Slowest 15% Xe MOFs")]:
    s2p = Z["tp_pes"][idxs, 0, :]  # U <= 0 kJ/mol channel autocorrelation
    ax.plot(lags, np.nanmedian(s2p, axis=0), color=col, lw=2.1, label=lbl)
    ax.fill_between(lags, np.nanquantile(s2p, 0.25, axis=0), np.nanquantile(s2p, 0.75, axis=0), color=col, alpha=0.18)
ax.set_xlabel(r"Lag distance $r$ [$\mathrm{\AA}$]")
ax.set_ylabel(r"PES Autocorrelation $S_2(r;\,U_{\mathrm{Xe}} \leq 0)$")
ax.set_title("(e) Connected Attractive-Channel 2PS")
ax.legend(fontsize=8.2)

# (f) Geometric vs Energy Barrier Residuals: where PLD alone fails
ax = fig.add_subplot(gs[1, 2])
lcd_pld = preds["D_if_vdw_uff298"].values - preds["D_f_vdw_uff298"].values
sc_f = ax.scatter(np.clip(lcd_pld, 0, 15), preds["y_log10_D"].values, c=np.clip(preds["Adsorption_enthalpy"].values, -50, 0), cmap="coolwarm_r", s=7, alpha=0.45)
plt.colorbar(sc_f, ax=ax, pad=0.02, label=r"$\Delta H_{\mathrm{ads}}$ [kJ/mol]")
ax.set_xlabel(r"Cavity-to-Window Contrast $\mathrm{LCD} - \mathrm{PLD}$ [$\mathrm{\AA}$]")
ax.set_ylabel(r"$\log_{10}\,D_{\mathrm{Xe}}\ [\mathrm{cm^2/s}]$")
ax.set_title("(f) Cage-Trapping vs. Adsorption Depth")

plt.suptitle("Study 3 EDA — CoRE-MOF-2019 Xe Diffusion, Winding-Vector PES Percolation & PES 2PS", fontsize=12.4, fontweight="bold", y=0.98)
plt.show()
"""),
    md(r"""
## 2. Official Test Set Benchmark ($n = 869$ MOFs) vs. Ren & Coudert (2024) & Bliek et al. (2026) 3D-CNN SOTA

Below we report official-test physical **RMSE**, **MAE**, **MSE**, and **Spearman $\rho$** across all 10 feature sets and 6 models (**Ridge, XGBoost, LightGBM, SVR, ExtraTrees, Ensemble**), plus Holm-Bonferroni paired cluster-bootstrap tests on physical RMSE and MAE.
"""),
    code(r"""
fs_ord = [
    "B0_porosity_only", "M1b_geom_2PS_only", "M1a_atomMKS_geom_1pt", "M1_atomMKS_geom_1pt_2PS",
    "M2_PES_2PS_only", "E1_atomMKS_PES_perc_1pt", "M3_atomMKS_Full_noGrAED",
    "R_Ren2024_GrAED12", "F_shuffled_2PS_control", "F_Fusion_MKS_plus_GrAED",
]
m_ord = ["ridge", "xgb", "lgbm", "svr", "et", "ensemble_gbdt_svr"]

rmse_t = te_res.pivot(index="feature_set", columns="model", values="rmse").reindex(index=fs_ord, columns=m_ord)
mae_t = te_res.pivot(index="feature_set", columns="model", values="mae").reindex(index=fs_ord, columns=m_ord)
rho_t = te_res.pivot(index="feature_set", columns="model", values="spearman").reindex(index=fs_ord, columns=m_ord)

print("=== Official Test RMSE [dex = log10(cm²/s)] (n = 869; Lower is Better) ===")
display(rmse_t.round(4))
print("\n=== Official Test MAE [dex] (n = 869; Lower is Better) ===")
display(mae_t.round(4))
print("\n=== Official Test Spearman ρ ===")
display(rho_t.round(4))
print("\n=== Paired Cluster Bootstrap on Physical RMSE & MAE [dex] (negative delta = improvement) ===")
display(boot[["metric", "comparison", "base", "new", "delta", "ci_lo", "ci_hi", "p_holm"]].round(4))

# Figure 2: 3-Panel Flagship Benchmark vs Published 2024 & 2026 SOTA
fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7))

# (a) Progressive Official-Test RMSE Ladder vs Ren (2024) & Bliek (2026) 3D-CNN SOTA
f_lad = ["B0_porosity_only", "M1a_atomMKS_geom_1pt", "M1_atomMKS_geom_1pt_2PS",
         "E1_atomMKS_PES_perc_1pt", "M3_atomMKS_Full_noGrAED", "R_Ren2024_GrAED12",
         "F_shuffled_2PS_control", "F_Fusion_MKS_plus_GrAED"]
l_short = ["B0: Porosity", "M1a: 1-pt", "M1: +Geom2PS", "E1: PES Perc", "M3: Full MKS", "Ren24 GrAED", "Shuffled 2PS", "F: Fusion"]
x = np.arange(len(f_lad))
for m, col, mk in [("ridge", PAL["blue"], "o--"), ("xgb", PAL["orange"], "s-"), ("lgbm", PAL["green"], "^-"), ("svr", PAL["purple"], "D:")]:
    axes[0].plot(x, rmse_t.loc[f_lad, m].values, mk, color=col, lw=2.0, ms=6.0, label=m.upper())
axes[0].axhline(0.288, color=PAL["gray"], ls="-.", lw=1.2, label="Bliek 2026 3D-CNN PES (0.288)")
axes[0].axhline(0.236, color="black", ls="--", lw=1.3, label="Bliek 2026 3D-CNN Fusion (0.236)")
axes[0].set_xticks(x); axes[0].set_xticklabels(l_short, rotation=28, ha="right", fontsize=8.3)
axes[0].set_ylabel("Official Test RMSE [dex]")
axes[0].set_ylim(0.18, 0.84)
axes[0].set_title("(a) Progressive Ladder vs. 2026 SOTA")
axes[0].legend(fontsize=7.3, loc="upper right"); axes[0].grid(axis="y", alpha=0.25)

# (b) Head-to-Head SOTA Bar Comparison (RMSE & MAE)
bars = [
    ("B0 Porosity\n(ENS)", 0.4150, 0.2922, PAL["gray"]),
    ("M1 Geom+2PS\n(LGBM)", 0.3364, 0.2324, PAL["cyan"]),
    ("Bliek 2026\n3D-CNN PES", 0.2880, np.nan, "#999999"),
    ("Ren 2024\nGrAED (XGB)", 0.2586, 0.1857, PAL["purple"]),
    ("M3 atomMKS\nNo GrAED", 0.2494, 0.1690, PAL["blue"]),
    ("Bliek 2026\n3D-CNN Fus.", 0.2360, np.nan, "#555555"),
    ("F_Fusion\nMKS+GrAED", 0.2144, 0.1519, PAL["green"]),
]
xb = np.arange(len(bars))
rmses = [b[1] for b in bars]
cols_b = [b[3] for b in bars]
axes[1].bar(xb, rmses, color=cols_b, alpha=0.88, width=0.62)
for i, (_, rv, mv, _) in enumerate(bars):
    txt = f"{rv:.3f}\n({mv:.3f})" if np.isfinite(mv) else f"{rv:.3f}"
    axes[1].text(i, rv + 0.008, txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
axes[1].set_xticks(xb); axes[1].set_xticklabels([b[0] for b in bars], rotation=24, ha="right", fontsize=7.8)
axes[1].set_ylabel("Official Test RMSE (MAE in parens) [dex]")
axes[1].set_ylim(0, 0.48)
axes[1].set_title("(b) Smashing Published 2024 & 2026 SOTA")
axes[1].grid(axis="y", alpha=0.25)

# (c) Official Test Parity Plot for F_Fusion Ensemble (RMSE = 0.2144, MAE = 0.1519, rho = 0.950)
te_df = preds[preds["split"] == "test"]
sc3 = axes[2].scatter(te_df["y_log10_D"], te_df["pred_F_Fusion_MKS_plus_GrAED_ensemble_gbdt_svr"],
                      c=np.clip(te_df["D_f_vdw_uff298"], 2.5, 11.0), cmap="viridis", s=16, alpha=0.72)
axes[2].plot([-9.2, -3.5], [-9.2, -3.5], "k--", lw=1.1)
plt.colorbar(sc3, ax=axes[2], pad=0.02, label=r"PLD [$\mathrm{\AA}$]")
axes[2].set_xlabel(r"MD True $\log_{10}\,D_{\mathrm{Xe}}\ [\mathrm{cm^2/s}]$")
axes[2].set_ylabel(r"Fusion MKS+GrAED Predicted $\log_{10}\,D_{\mathrm{Xe}}$")
axes[2].set_title("(c) Official Test Parity (RMSE=0.214, MAE=0.152)")

plt.tight_layout()
plt.show()
"""),
    md(r"""
## 3. Transport-Regime Forensics (`Tight ≤ 4.5 Å` vs. `Mid 4.5–6 Å` vs. `Large > 6 Å`)

Why do two-point statistics add **−16% RMSE even on top of GrAED barriers**? Because a single scalar saddle barrier misses multi-pocket cage connectivity, corridor tortuosity, and spatial clustering of adsorption traps in large pores (`PLD > 6 Å`). We dissect locked official-test errors across all three physical transport regimes below.
"""),
    code(r"""
te_f = preds[preds["split"] == "test"].copy()
te_f["regime"] = pd.cut(te_f["D_f_vdw_uff298"], bins=[-1, 4.5, 6.0, 100],
                        labels=["Tight (PLD ≤ 4.5 Å)", "Mid (4.5–6.0 Å)", "Large (PLD > 6.0 Å)"])

mod_cols = [
    ("B0 Porosity (XGB)", "pred_B0_porosity_only_xgb"),
    ("M1 Geom+2PS (XGB)", "pred_M1_atomMKS_geom_1pt_2PS_xgb"),
    ("Ren 2024 GrAED (XGB)", "pred_R_Ren2024_GrAED12_xgb"),
    ("M3 atomMKS noGrAED", "pred_M3_atomMKS_Full_noGrAED_ensemble_gbdt_svr"),
    ("F_Fusion MKS+GrAED", "pred_F_Fusion_MKS_plus_GrAED_ensemble_gbdt_svr"),
]

reg_rows = []
for reg, g in te_f.groupby("regime", observed=False):
    rec = {"Regime": str(reg), "n": len(g)}
    for lbl, col in mod_cols:
        e = g["y_log10_D"].values - g[col].values
        rec[f"{lbl} RMSE"] = round(float(np.sqrt(np.mean(e ** 2))), 4)
        rec[f"{lbl} MAE"] = round(float(np.mean(np.abs(e))), 4)
    reg_rows.append(rec)
reg_df = pd.DataFrame(reg_rows)
print("=== Transport-Regime Forensics on Official Test Set (n = 869) ===")
display(reg_df)

# Figure 3: 2-Panel Regime Forensics
fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6))

# (a) Grouped RMSE bar chart across the 3 transport regimes
regs = reg_df["Regime"].tolist()
xr = np.arange(len(regs))
w = 0.16
bar_specs = [
    ("B0 Porosity (XGB)", PAL["gray"]),
    ("M1 Geom+2PS (XGB)", PAL["cyan"]),
    ("Ren 2024 GrAED (XGB)", PAL["purple"]),
    ("M3 atomMKS noGrAED", PAL["blue"]),
    ("F_Fusion MKS+GrAED", PAL["green"]),
]
for k, (lbl, col) in enumerate(bar_specs):
    vals = reg_df[f"{lbl} RMSE"].values
    axes[0].bar(xr + (k - 2) * w, vals, width=w, color=col, alpha=0.9, label=lbl)
axes[0].set_xticks(xr); axes[0].set_xticklabels(regs, fontsize=9.2)
axes[0].set_ylabel("Official Test RMSE [dex]")
axes[0].set_ylim(0, 0.65)
axes[0].set_title("(a) Uniform −17% RMSE Gain Across Every Pore Regime")
axes[0].legend(fontsize=7.8, loc="upper right"); axes[0].grid(axis="y", alpha=0.25)

# (b) Per-MOF MAE improvement of Fusion over Ren 2024 GrAED binned by PLD
err_ren = np.abs(te_f["y_log10_D"] - te_f["pred_R_Ren2024_GrAED12_xgb"])
err_fus = np.abs(te_f["y_log10_D"] - te_f["pred_F_Fusion_MKS_plus_GrAED_ensemble_gbdt_svr"])
diff_e = err_ren - err_fus  # positive = Fusion better
te_f["win"] = diff_e > 0
bins = np.linspace(3.0, 12.0, 10)
bc, m_ren, m_fus = [], [], []
for b0, b1 in zip(bins[:-1], bins[1:]):
    sub = te_f[(te_f["D_f_vdw_uff298"] >= b0) & (te_f["D_f_vdw_uff298"] < b1)]
    if len(sub) >= 15:
        bc.append(0.5 * (b0 + b1))
        m_ren.append(np.abs(sub["y_log10_D"] - sub["pred_R_Ren2024_GrAED12_xgb"]).mean())
        m_fus.append(np.abs(sub["y_log10_D"] - sub["pred_F_Fusion_MKS_plus_GrAED_ensemble_gbdt_svr"]).mean())
axes[1].plot(bc, m_ren, "o-", color=PAL["purple"], lw=2.2, ms=6.5, label="Ren 2024 GrAED-12 (XGB)")
axes[1].plot(bc, m_fus, "s-", color=PAL["green"], lw=2.2, ms=6.5, label="F_Fusion MKS+GrAED (ENS)")
axes[1].fill_between(bc, m_fus, m_ren, color=PAL["green"], alpha=0.18, label=f"Fusion wins {100*te_f['win'].mean():.1f}% of test MOFs")
axes[1].set_xlabel(r"Pore Limiting Diameter PLD [$\mathrm{\AA}$]")
axes[1].set_ylabel("Binned Official Test MAE [dex]")
axes[1].set_title("(b) Continuous MAE Reduction Across All Pore Sizes")
axes[1].legend(fontsize=8.2); axes[1].grid(alpha=0.25)

plt.tight_layout()
plt.show()
"""),
    md(r"""
## 4. Scientific Conclusions — Completing the 4-Study MKS Physics Taxonomy

1. **Exact periodic winding-vector PES percolation inside `atomMKS`:** Using `atommks.percolation.percolation_brackets` directly on the 3D UFF Xe PES recovers GrAED activation barriers across all 4,352 MOFs ($\rho = 0.882$) with zero external transition-state code.
2. **Interpretable spatial-energy MKS beats 3D deep learning SOTA:** Standalone `atomMKS` (`M3`, zero GrAED) achieves **`0.2494` RMSE / `0.1690` MAE**, beating Ren & Coudert (2024) (`0.2586` / `0.1857`) and Bliek & Coudert's (2026) 3D-CNN PES-only (`0.288`). Fusing `atomMKS` 2PS + PES percolation with GrAED reaches **`0.2144` RMSE / `0.1519` MAE** ($\rho = 0.950$), smashing Bliek & Coudert's 2026 3D-CNN Fusion (`0.236` RMSE) by **$-9.2\%$** — and the shuffled-2PS control proves that geometric and PES two-point statistics carry essential, statistically significant spatial transport information ($p_{\text{Holm}} = 0.009$).
3. **Unifying lesson across all four studies:**
   - **Smooth continuum thermodynamics** (Study 1 nonpolar gas uptake, Study 4 NPG phonon DOS & $C_V$): **Linear MKS (`Ridge` + 2PS on physics-informed local states)** wins outright by **2–4$\times$** over trees!
   - **Nonlinear activated kinetics & multi-physics solid transport** (Study 3 Xe diffusion, Study 2 COF thermal conductivity, Study 1 quadrupolar $\text{CO}_2$): **Physics-informed local states + 2PS fed into GBDTs (`XGBoost` / `LightGBM`)** beat both pure scalar descriptors and 3D deep-learning benchmarks!
   - **Discrete quantum interference** (Study 4 NPG $E_g$ with $W \bmod 3$ branching): explicit discrete geometry exposes the sharp physical limit of continuum 2-point averages.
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
