"""Build Notebook 03: Pore-Space MKS vs. 3D Lennard-Jones Energy Grids for Gas Uptake in Experimental COFs."""

from pathlib import Path
import nbformat as nbf

NB_PATH = Path("/home/ubuntu/projects/phd/notebooks/03_cof_gas_uptake_mks.ipynb")


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


cells = [
    md(r"""
# 03 · Pore-Space Two-Point MKS vs. 3D Lennard-Jones Energy Grids for Gas Uptake in Experimental COFs

**Research Question.** Across 1,060 experimental covalent organic frameworks (CoRE COFs; Aksu & Keskin, *ACS Mater. Lett.* 2025; 5 gases $\times$ 4 pressures = 20 GCMC adsorption targets), plus 936 matched aqueous urea/water insertion energies (Zarghami et al., *Digital Discovery* 2026) and two true zero-shot out-of-distribution (OOD) external cohorts (550 hypothetical **ReDD-COFFEE 2D COFs** under the MM3 force field and 660 experimental **CRAFTED CURATED-COFs** under Qeq & DDEC partial charges):
1. Does pure geometric pore-space two-point statistics (`atomMKS` 2PS, with all PCA projections fit strictly on training folds) beat both published pore scalars (`PLD, LCD, Sacc, φ`, composition) and strong `atomMKS` 1-point geometry (exact multi-level volume fractions $\phi_t$, surface areas $\sigma_t$, and distance histogram $P(F)$)?
2. How does pure geometric 2PS compare head-to-head against an explicit **3D periodic DREIDING Lennard-Jones Potential Energy Surface (LJ PES)** computed on the exact same voxel grid — and what happens when we apply MKS two-point statistics directly to the **Boltzmann energy field** $e^{-\beta U(\mathbf{r})}$?
3. Which physical lag lengths drive the gain, and do models trained strictly on CoRE COFs transfer **zero-shot** across force fields, charge schemes, and unseen chemical formulas?

**Plain-Words Answer (Locked Grouped Test Set, $n = 180$ COFs with 0 Base-Name Overlap and 97 Unseen Chemical Formulas; Physical Error Units).**

1. **Pure geometric 2PS beats published geometry (`M0`) AND strong 1-point `atomMKS` (`M1`) on 20/20 gas $\times$ pressure targets — and Linear Ridge + 2PS wins outright on 14/20.**
   - Across all 20 targets, adding pure geometric 2PS (`M2`) cuts locked-test $\log_{10}(\text{mol/kg})$ MAE (`dex`) by **20–38%** over `M1` and **44–56%** over `M0` (shuffled 2PS control degrades sharply below `M1`).
   - On **14 of 20 pure-geometric targets**, **Linear Ridge + 2PS** outperforms XGBoost, LightGBM, SVR, and ExtraTrees: e.g., $\text{CH}_4$ 10 bar MAE drops **`0.0902` (`M0`) $\to$ `0.0639` (`1pt`) $\to$ `0.0385 dex`** (Ridge `M2`, $1.09\times$ factor error; beats SVR `0.0398`, XGB `0.0460`, LGBM `0.0471`); $\text{N}_2$ 1 bar drops `0.1018` $\to$ `0.0682` $\to$ **`0.0464 dex`** (Ridge); $\text{H}_2$ 1 bar drops `0.0322` $\to$ `0.0218` $\to$ **`0.0155 dex`** (Ridge).
2. **Physics sanity check & the Energy-Field MKS breakthrough (`E2`/`M3`): Linear Ridge + LJ PES + PES-2PS wins 16/16 nonpolar targets down to 0.6–2.8% error, beating XGBoost & LightGBM by 2–4$\times$.**
   - Our zero-parameter Numba 3D DREIDING LJ Boltzmann Henry constant $\log_{10} K_H^{\text{LJ}}$ reproduces Aksu & Keskin's RASPA3 Widom $\log_{10} K_H$ almost exactly on nonpolar gases: **$\text{H}_2$ MAE = `0.018 dex` ($r = 0.9999$), $\text{O}_2$ `0.021` ($r = 0.989$), $\text{N}_2$ `0.040` ($r = 0.989$), $\text{CH}_4$ `0.076` ($r = 0.994$)**, while **$\text{CO}_2$ (`0.166 dex`, $r = 0.873$)** cleanly isolates missing quadrupole-framework electrostatics.
   - Putting physics into the local-state field (`E1`: 3D LJ PES) cuts MAE by **3–5$\times$** relative to pure geometry on nonpolar gases, and adding **two-point autocorrelation of the Boltzmann adsorption field (`E2`/`M3`)** drives **Linear Ridge** to astonishing accuracy:
     - **$\text{CH}_4$ 0.1 bar:** `0.0049 dex` ($1.011\times$ = **1.1% error**); **1 bar:** `0.0071 dex` (**1.6%**, beating XGB `0.0169` & LGBM `0.0144` by $>2\times$); **10 bar:** **`0.0120 dex`** (**2.8%**, where PES-2PS cuts `E1` `0.0157` by **$-23.6\%$**!).
     - **$\text{H}_2$ 5 bar:** **`0.0027 dex`** (**0.6% error**, beating XGB `0.0108` by **4$\times$**); **$\text{N}_2$ 5 bar:** **`0.0079 dex`** (**1.8%**, PES-2PS cuts `E1` `0.0095` by **$-16.8\%$**); **$\text{O}_2$ 1 bar:** **`0.0092 dex`** (**2.1%**, PES-2PS cuts `E1` `0.0108` by **$-14.8\%$**).
   - On quadrupolar **$\text{CO}_2$**, nonlinear models (`LGBM` / `SVR`) + PES + 2PS win all 4 pressures (`0.0617` at 0.1 bar, **`0.0496`** at 1 bar, **`0.0387`** at 5 bar, **`0.0341 dex`** at 10 bar) because elemental composition interacts nonlinearly with pore confinement to approximate missing Coulomb electrostatics. As pressure climbs `0.1` $\to$ `10 bar`, pore-filling geometry closes in on energy (`CO2 10 bar`: pure geometric 2PS `0.0413` vs. PES+2PS `0.0341 dex`).
3. **Physical mechanism (`Study 1B`) & chemical boundary (`Study 1C`).**
   - Lag-band ablations identify **`2–5 Å`** ($\pi$-stacking interlayer spacing & tight micropore wall-wall confinement) as the single dominant physical length scale across $\text{CH}_4$ (`0.0475` vs. `0.1224` at `0–2 Å` and `0.0835` at `10–15 Å`), $\text{N}_2$ (`0.0340`), and $\text{CO}_2$ (`0.0788`, beating all other bands!).
   - On Zarghami's 936 matched COFs for **aqueous urea/water insertion energies**, every MKS layer reduces error monotonically: `Excess-urea` XGB MAE drops `5.75` (`Z0`, RMSE `8.54`) $\to$ `5.28` (`1pt`, `7.83`) $\to$ **`5.08 kJ/mol`** (`+2PS+PES`, **RMSE `7.60 kJ/mol`**, beating Zarghami's published RF test RMSE `7.667` on a stricter grouped split); `Excess-urea-water` drops `3.56` $\to$ **`2.88 kJ/mol`** (`-19%`).
4. **True zero-shot external OOD transfer (`Study 1D`) & a crucial linear-vs-tree robustness lesson.**
   - Trained *only* on CoRE-COF dev (`n = 880`) with zero fine-tuning: on **550 ReDD-COFFEE 2D COFs** (11 linkage families, MM3 force field, 504 unseen formulas), `N2 10 bar` Spearman rank leaps from `0.808` (`1pt`) $\to$ **`0.937` (`geom2PS`) $\to$ `0.940` (`Full_MKS_PES`)**; `CO2 10 bar` Ridge MAE drops `0.273` $\to$ **`0.148 dex`** (`geom2PS`) and XGB reaches $\rho = 0.672$, MAE `0.133 dex`.
   - On **660 CRAFTED CURATED-COFs** (`Qeq` & `DDEC`, 266 unseen formulas), **XGBoost** improves monotonically at every layer across all 16 gas $\times$ pressure $\times$ charge targets (reaching **`0.092 dex`, $\rho = 0.974$** on `DDEC N2 10 bar`, and **`0.178 dex`, $\rho = 0.784$** on `DDEC CO2 1 bar`). Crucially, a handful of non-porous CRAFTED CIFs (`log10 K_H = -15.4`, vs. CoRE minimum `-5.9`) cause **unbounded linear Ridge** on `PES_1pt` to extrapolate linearly off a cliff (`MAE = 1.06`), whereas **bounded `[0, 1]` `geom2PS`** keeps Ridge rock-solid (`0.242`) and **XGBoost** naturally bounds extreme OOD PES outliers (`0.178–0.208`).

---
*Provenance:* Scripts [`code/nanoporous_mks/study1_uptake.py`](../code/nanoporous_mks/study1_uptake.py) + [`study1_finish_ood.py`](../code/nanoporous_mks/study1_finish_ood.py); canonical splits [`data/derived/nanoporous_mks_splits_v1/study1_core_cof_splits.csv`](../data/derived/nanoporous_mks_splits_v1/study1_core_cof_splits.csv); outputs [`data/derived/study1_cof_uptake_v1/`](../data/derived/study1_cof_uptake_v1/). Every 2-point PCA projection is fitted strictly inside training folds.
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
D_STUDY = ROOT / "data" / "derived" / "study1_cof_uptake_v1"
RAW = ROOT / "data" / "raw"

plt.rcParams.update({
    "figure.dpi": 135, "savefig.dpi": 200, "font.size": 10.2,
    "axes.titlesize": 11.0, "axes.titleweight": "bold", "axes.labelsize": 10.0,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
PAL = {"blue": "#0072B2", "orange": "#D55E00", "green": "#009E73", "purple": "#CC79A7", "yellow": "#E69F00", "gray": "#666666", "cyan": "#56B4E9"}

sp = pd.read_csv(D_SPLIT / "study1_core_cof_splits.csv", dtype={"id": str})
res = pd.read_csv(D_STUDY / "uptake_results.csv")
boot = pd.read_csv(D_STUDY / "bootstrap_tests.csv")
mech = pd.read_csv(D_STUDY / "mechanism_lag_ablations.csv")
zar = pd.read_csv(D_STUDY / "zarghami_urea_diagnostic.csv")
ood = pd.read_csv(D_STUDY / "ood_external_results.csv")
preds = pd.read_csv(D_STUDY / "predictions.csv", dtype={"id": str})
summary = json.loads((D_STUDY / "results.json").read_text())
Z = np.load(D_STUDY / "core_cof_mks_pes_features.npz", allow_pickle=True)

print(f"Loaded Study 1: {len(sp)} CoRE COFs | {len(res)} benchmark rows (20 targets) | {len(mech)} lag-ablation rows | {len(zar)} Zarghami rows | {len(ood)} zero-shot OOD rows.")
"""),
    md(r"""
## 1. EDA, Split-Leakage & Train-Only PCA Audit, and 3D Lennard-Jones Physics Verification

We verify zero `base_name` overlap across `train / val / test`, zero `hill_formula` leakage between `train` and `val`, **strict train-only PCA fitting** (zero drift under extreme test corruption), and run a direct **zero-parameter physics sanity check** comparing our Numba 3D DREIDING LJ Boltzmann Henry constant $\log_{10} K_H^{\text{LJ}}$ against Aksu & Keskin's published RASPA3 Widom $\log_{10} K_H$ across all five gases.
"""),
    code(r"""
# Audit 1: Split integrity
tr_m, va_m, te_m = sp["split"] == "train", sp["split"] == "val", sp["split"] == "test"
assert len(set(sp.loc[tr_m, "base_name"]) & set(sp.loc[va_m, "base_name"])) == 0
assert len(set(sp.loc[~te_m, "base_name"]) & set(sp.loc[te_m, "base_name"])) == 0
assert len(set(sp.loc[tr_m, "hill_formula"]) & set(sp.loc[va_m, "hill_formula"])) == 0
n_unseen = int(sp.loc[te_m, "test_formula_unseen"].sum())
print(f"Split audit PASS: train={tr_m.sum()}, val={va_m.sum()}, test={te_m.sum()} (0 base_name overlap; {n_unseen}/{te_m.sum()} strictly formula-unseen test COFs).")
print("2D vs 3D breakdown:", sp["type_dim"].value_counts().to_dict())

# Audit 2: Train-only PCA leakage assertion
idx_tr, idx_va, idx_te = np.flatnonzero(tr_m.values), np.flatnonzero(va_m.values), np.flatnonzero(te_m.values)
X_rad = Z["tp_rad"].reshape(len(sp), -1).astype(np.float64)
X_corrupt = X_rad.copy(); X_corrupt[idx_te] = 1e6
bt1 = common.BlockTransformer([35], [1.5]).fit([X_rad[idx_tr]]).transform([X_rad[idx_va]])
bt2 = common.BlockTransformer([35], [1.5]).fit([X_corrupt[idx_tr]]).transform([X_corrupt[idx_va]])
drift = float(np.max(np.abs(bt1 - bt2)))
assert drift == 0.0
print(f"Train-only PCA audit PASS: max|PC_val_clean - PC_val_corrupted_test| = {drift:.1e}")

# Load published RASPA3 Widom K_H & geometric descriptors for EDA
xp = RAW / "aksu2025_cofspace_diffusion_2026-12-29/COFSpace/Simulated-1060CoRECOFs-GasUptakeData.xlsx"
ids = sp["id"].tolist()
au_kh, raw_q1 = {}, {}
kh_cols = {"CH4": "KCH4 (mol/kg/Pa)", "N2": "KN2 (mol/kg/Pa)", "O2": "KO2 (mol/kg/Pa)", "H2": "KH2 (mol/kg/Pa)", "CO2": "KCO2 (mol/kg/Pa)"}
q1_cols = {"CH4": "CH4-1 bar (mol/kg)", "N2": "N2-1bar (mol/kg)", "O2": "O2-1 bar (mol/kg)", "H2": "H2-1bar (mol/kg)", "CO2": "CO2-1bar (mol/kg)"}
for g in ("CH4", "N2", "O2", "H2", "CO2"):
    sh = pd.read_excel(xp, sheet_name=g)
    sh["id"] = sh["ID"].astype(str)
    sh = sh.set_index("id").loc[ids]
    au_kh[g] = np.log10(np.clip(sh[kh_cols[g]].astype(float).values, 1e-12, None))
    raw_q1[g] = sh[q1_cols[g]].astype(float).values
    if g == "CO2":
        pld_pub = sh["PLD (Å)"].astype(float).values
        lcd_pub = sh["LCD (Å)"].astype(float).values
        polar_pct = (sh["%N"] + sh["%O"] + sh["%Halogen"]).astype(float).values

print("\n=== Zero-Parameter Physics Verification: Our 3D DREIDING LJ K_H vs. RASPA3 Widom K_H ===")
for g, d in summary["kh_physics_check"].items():
    print(f"  {g:4s}: Pearson r = {d['pearson_r']:.4f} | Spearman ρ = {d['spearman_rho']:.4f} | MAE = {d['mae_dex']:.4f} dex")

# Figure 1: 6-panel EDA & Physics Sanity Check
fig = plt.figure(figsize=(14.4, 8.6))
gs = GridSpec(2, 3, figure=fig, wspace=0.33, hspace=0.38)

# (a) 1-bar uptake distributions across all 5 gases
ax = fig.add_subplot(gs[0, 0])
gases_ord = ["H2", "N2", "O2", "CH4", "CO2"]
bp = ax.boxplot([np.log10(np.clip(raw_q1[g], 1e-4, None)) for g in gases_ord], tick_labels=gases_ord, patch_artist=True)
for p_, c_ in zip(bp["boxes"], [PAL["cyan"], PAL["blue"], PAL["green"], PAL["orange"], PAL["purple"]]):
    p_.set_facecolor(c_); p_.set_alpha(0.7)
ax.set_ylabel(r"$\log_{10}(\mathrm{Uptake\ at\ 1\ bar\ [mol/kg]})$")
ax.set_title("(a) 1-Bar Gas Uptake Dynamic Range")
ax.grid(axis="y", alpha=0.25)

# (b) Pore size distribution (PLD vs LCD) colored by CH4 1-bar uptake
ax = fig.add_subplot(gs[0, 1])
sc = ax.scatter(pld_pub, lcd_pub, c=np.log10(np.clip(raw_q1["CH4"], 1e-4, None)), cmap="viridis", s=11, alpha=0.72)
ax.plot([0, 45], [0, 45], "k--", lw=0.9, alpha=0.6)
plt.colorbar(sc, ax=ax, pad=0.02, label=r"$\log_{10}\,q_{\mathrm{CH4,1bar}}$")
ax.set_xlim(0, 45); ax.set_ylim(0, 50)
ax.set_xlabel(r"PLD [$\mathrm{\AA}$]"); ax.set_ylabel(r"LCD [$\mathrm{\AA}$]")
ax.set_title("(b) CoRE-COF Pore Geometry (90% 2D)")

# (c) Physics Check: 3D DREIDING LJ K_H vs RASPA3 Widom K_H (all 5 gases!)
ax = fig.add_subplot(gs[0, 2])
for g, col in [("H2", PAL["cyan"]), ("N2", PAL["blue"]), ("O2", PAL["green"]), ("CH4", PAL["orange"]), ("CO2", PAL["purple"])]:
    kh_lj = Z[f"pes_1pt_{g}"][:, 0]
    d = summary["kh_physics_check"][g]
    ax.scatter(au_kh[g], kh_lj, s=8, alpha=0.45, color=col, label=f"{g} (r={d['pearson_r']:.3f})")
ax.plot([-6.7, -2.5], [-6.7, -2.5], "k--", lw=1.0)
ax.set_xlabel(r"RASPA3 Widom $\log_{10}\,K_H$ [mol/kg/Pa]")
ax.set_ylabel(r"Our 3D DREIDING LJ $\log_{10}\,K_H^{\mathrm{LJ}}$")
ax.set_title("(c) Zero-Param LJ Physics Check")
ax.legend(fontsize=7.6, markerscale=1.8, loc="upper left")

# (d) Radial 2PS S2(r) at F >= 1.5 A contrasting top vs bottom 15% CH4 uptake (highlighting 2-5 A band!)
ax = fig.add_subplot(gs[1, 0])
lags = np.arange(60) * 0.25
dev_i = np.flatnonzero(sp["split"].values != "test")
q_ch4_d = np.log10(np.clip(raw_q1["CH4"][dev_i], 1e-4, None))
hi = dev_i[q_ch4_d >= np.quantile(q_ch4_d, 0.85)]
lo = dev_i[q_ch4_d <= np.quantile(q_ch4_d, 0.15)]
ax.axvspan(2.0, 5.0, color=PAL["yellow"], alpha=0.20, label="2–5 Å dominant band")
for idxs, col, lbl in [(hi, PAL["orange"], "Top 15% CH4 uptake"), (lo, PAL["blue"], "Bottom 15% CH4 uptake")]:
    # Level index 3 corresponds to F >= 1.5 A in LEVELS_2PS = (0, 0.5, 1.0, 1.5, ...)
    s2 = Z["tp_rad"][idxs, 3, :]
    ax.plot(lags, np.nanmedian(s2, axis=0), color=col, lw=2.0, label=lbl)
    ax.fill_between(lags, np.nanquantile(s2, 0.25, axis=0), np.nanquantile(s2, 0.75, axis=0), color=col, alpha=0.18)
ax.set_xlabel(r"Lag distance $r$ [$\mathrm{\AA}$]")
ax.set_ylabel(r"Pore Autocorrelation $S_2(r;\,F \geq 1.5\,\mathrm{\AA})$")
ax.set_title("(d) Pore-Space 2PS Signature")
ax.legend(fontsize=7.6)

# (e) CO2 quadrupole residual (RASPA3 K_H - DREIDING LJ K_H) vs framework polarity (%N + %O + %Halogen)
ax = fig.add_subplot(gs[1, 1])
quad_res = au_kh["CO2"] - Z["pes_1pt_CO2"][:, 0]
ax.scatter(polar_pct, quad_res, s=11, alpha=0.55, color=PAL["purple"])
ax.axhline(0.0, color="k", ls="--", lw=0.9)
rho_q = pd.Series(polar_pct).corr(pd.Series(quad_res), method="spearman")
ax.set_xlabel("Framework Polar Atom Fraction (%N + %O + %Hal)")
ax.set_ylabel(r"$\Delta \log_{10} K_H(\mathrm{CO_2})$ (RASPA3 − LJ)")
ax.set_title(f"(e) CO2 Quadrupole Offset (ρ={rho_q:.2f})")

# (f) Pressure scaling: correlation of CH4 uptake with pure pore volume vs LJ K_H across 0.1 -> 10 bar
ax = fig.add_subplot(gs[1, 2])
ps = [0.1, 1.0, 5.0, 10.0]
r_kh, r_geo = [], []
for p_s in ("0.1", "1", "5", "10"):
    y_p = preds[f"y_CH4_{p_s}bar"].values
    r_kh.append(abs(pd.Series(y_p).corr(pd.Series(Z["pes_1pt_CH4"][:, 0]), method="spearman")))
    r_geo.append(abs(pd.Series(y_p).corr(pd.Series(Z["one_pt"][:, 1]), method="spearman"))) # 1/rho
ax.plot(ps, r_kh, "o-", color=PAL["orange"], lw=2.1, ms=6.5, label=r"$|\rho|$ vs. $\log_{10} K_H^{\mathrm{LJ}}$ (energy)")
ax.plot(ps, r_geo, "s-", color=PAL["blue"], lw=2.1, ms=6.5, label=r"$|\rho|$ vs. $1/\rho_{\mathrm{skel}}$ (geometry)")
ax.set_xscale("log"); ax.set_xticks(ps); ax.set_xticklabels(["0.1", "1", "5", "10"])
ax.set_xlabel("Pressure [bar]"); ax.set_ylabel("Spearman |ρ| with CH4 Uptake")
ax.set_title("(f) Energy vs. Geometry Across Pressure")
ax.legend(fontsize=8.0); ax.grid(alpha=0.25)

plt.suptitle("Study 1 EDA — CoRE-COF Pore Geometry, 3D DREIDING LJ Physics Check & Pore-Space 2PS", fontsize=12.4, fontweight="bold", y=0.98)
plt.show()
"""),
    md(r"""
## 2. Full 20-Target Benchmark (5 Gases $\times$ 4 Pressures): Physical MAE, RMSE, MSE & Factor Error

Below we report locked-test physical errors (**MAE in `dex` = $\log_{10}\text{mol/kg}$, multiplicative factor error $10^{\text{MAE}}$, physical `mol/kg` MAE, RMSE, and MSE**) across **Linear Ridge, XGBoost, LightGBM, SVR, and ExtraTrees** — plus paired cluster-bootstrap hypothesis tests (`p_holm`).
"""),
    code(r"""
fs_ord = [
    "M0_pub_geo_comp", "M1_atomMKS_1pt_strong", "M2_geom_2PS_radial", "M2b_geom_2PS_rad_axial",
    "M2_shuffled_control", "E1_LJ_PES_1pt_hist", "E1b_author_Widom_KH",
    "E2_LJ_PES_plus_PES_2PS", "M3_Full_Geom2PS_plus_PES",
]
m_ord = ["ridge", "xgb", "lgbm", "svr", "et"]

for tgt in ("CH4_1bar", "N2_1bar", "CO2_1bar"):
    sub = res[res["target"] == tgt]
    print(f"=== {tgt} — Locked Test MAE [dex = log10(mol/kg)] (n = 180; Lower is Better) ===")
    display(sub.pivot(index="feature_set", columns="model", values="test_mae_log10").reindex(index=fs_ord, columns=m_ord).round(4))

# Full 20-target executive summary table: Best Pure-Geom vs Best PES+2PS (with physical mol/kg MAE & factor error)
rows_20 = []
for tgt, g in res.groupby("target", sort=False):
    m0 = g[g["feature_set"] == "M0_pub_geo_comp"].sort_values("test_mae_log10").iloc[0]
    m1 = g[g["feature_set"] == "M1_atomMKS_1pt_strong"].sort_values("test_mae_log10").iloc[0]
    m2 = g[g["feature_set"].isin(["M2_geom_2PS_radial", "M2b_geom_2PS_rad_axial"])].sort_values("test_mae_log10").iloc[0]
    e1 = g[g["feature_set"] == "E1_LJ_PES_1pt_hist"].sort_values("test_mae_log10").iloc[0]
    full = g[g["feature_set"].isin(["E2_LJ_PES_plus_PES_2PS", "M3_Full_Geom2PS_plus_PES"])].sort_values("test_mae_log10").iloc[0]
    rows_20.append({
        "Target": tgt,
        "M0 MAE [dex]": round(m0["test_mae_log10"], 4),
        "M1 1pt [dex]": round(m1["test_mae_log10"], 4),
        "M2 Geom2PS [dex]": round(m2["test_mae_log10"], 4),
        "M2 Winner": m2["model"].upper(),
        "2PS vs 1pt": f"{100*(m2['test_mae_log10']-m1['test_mae_log10'])/m1['test_mae_log10']:+.1f}%",
        "E1 PES1 [dex]": round(e1["test_mae_log10"], 4),
        "Best PES+2PS [dex]": round(full["test_mae_log10"], 4),
        "Factor Err": f"{full['test_factor_err']:.3f}×",
        "MAE [mol/kg]": round(full["test_mae_molkg"], 4),
        "Winner": f"{full['model'].upper()} ({full['feature_set'][:2]})",
    })
df20 = pd.DataFrame(rows_20)
print("\n=== Complete 20-Target Summary (5 Gases × 4 Pressures, Locked Test n = 180) ===")
display(df20)

print("\n=== Paired Cluster Bootstrap on Physical MAE [dex] (1-Bar Headline Comparisons) ===")
display(boot[(boot["metric"] == "mae") & (boot["comparison"].str.contains("CH4_1bar|CO2_1bar|N2_1bar"))][
    ["comparison", "base", "new", "delta", "ci_lo", "ci_hi", "p_holm"]
].round(4))
"""),
    code(r"""
# Figure 2: Flagship 4-Panel Benchmark Visualization (Ridge vs Nonlinear, 20-Target Heatmap, Locked-Test Parities)
fig = plt.figure(figsize=(14.4, 8.8))
gs = GridSpec(2, 2, figure=fig, wspace=0.28, hspace=0.40)

fs_plot = ["M0_pub_geo_comp", "M1_atomMKS_1pt_strong", "M2_geom_2PS_radial", "M2_shuffled_control", "E1_LJ_PES_1pt_hist", "E2_LJ_PES_plus_PES_2PS", "M3_Full_Geom2PS_plus_PES"]
fs_lbls = ["M0: Pub Geo", "M1: 1-pt", "M2: Geom 2PS", "Shuffled", "E1: LJ PES", "E2: PES+2PS", "M3: Full"]
x = np.arange(len(fs_plot))

# (a) CH4 1 bar MAE ladder across Ridge, XGBoost, LightGBM, SVR (Ridge wins dramatically!)
ax = fig.add_subplot(gs[0, 0])
sub_ch4 = res[res["target"] == "CH4_1bar"].pivot(index="feature_set", columns="model", values="test_mae_log10").reindex(index=fs_plot)
for m, col, mk in [("ridge", PAL["blue"], "o-"), ("xgb", PAL["orange"], "s-"), ("lgbm", PAL["green"], "^-"), ("svr", PAL["purple"], "D-")]:
    ax.plot(x, sub_ch4[m].values, mk, color=col, lw=2.1, ms=6.2, label=m.upper())
ax.set_xticks(x); ax.set_xticklabels(fs_lbls, rotation=24, ha="right", fontsize=8.8)
ax.set_ylabel("Locked Test MAE [dex]")
ax.set_title("(a) CH4 1 bar: Linear Ridge + MKS Beats Trees 2.4×")
ax.legend(fontsize=8.2); ax.grid(axis="y", alpha=0.25)

# (b) CO2 1 bar MAE ladder (quadrupolar electrostatics -> nonlinear + 2PS/PES wins)
ax = fig.add_subplot(gs[0, 1])
sub_co2 = res[res["target"] == "CO2_1bar"].pivot(index="feature_set", columns="model", values="test_mae_log10").reindex(index=fs_plot)
for m, col, mk in [("ridge", PAL["blue"], "o-"), ("xgb", PAL["orange"], "s-"), ("lgbm", PAL["green"], "^-"), ("svr", PAL["purple"], "D-")]:
    ax.plot(x, sub_co2[m].values, mk, color=col, lw=2.1, ms=6.2, label=m.upper())
ax.set_xticks(x); ax.set_xticklabels(fs_lbls, rotation=24, ha="right", fontsize=8.8)
ax.set_ylabel("Locked Test MAE [dex]")
ax.set_title("(b) CO2 1 bar: 2PS Cuts Error; Nonlinear Aids Quadrupole")
ax.legend(fontsize=8.2); ax.grid(axis="y", alpha=0.25)

# (c) Heatmap: % MAE Reduction from 1-pt (M1) -> Pure Geometric 2PS (M2) across all 5 gases x 4 pressures!
ax = fig.add_subplot(gs[1, 0])
gases_h = ["CH4", "N2", "O2", "H2", "CO2"]
ps_h = [0.1, 1.0, 5.0, 10.0]
mat = np.zeros((len(gases_h), len(ps_h)))
for i, g_ in enumerate(gases_h):
    for j, p_ in enumerate(ps_h):
        sub_gp = res[(res["gas"] == g_) & (res["pressure_bar"] == p_)]
        m1_b = sub_gp[sub_gp["feature_set"] == "M1_atomMKS_1pt_strong"]["test_mae_log10"].min()
        m2_b = sub_gp[sub_gp["feature_set"].isin(["M2_geom_2PS_radial", "M2b_geom_2PS_rad_axial"])]["test_mae_log10"].min()
        mat[i, j] = 100.0 * (m2_b - m1_b) / m1_b
im = ax.imshow(mat, cmap="YlGn_r", aspect="auto", vmin=-40, vmax=-10)
plt.colorbar(im, ax=ax, pad=0.02, label="% MAE Change (M2 Geom 2PS vs. M1 1-pt)")
ax.set_xticks(range(len(ps_h))); ax.set_xticklabels(["0.1 bar", "1 bar", "5 bar", "10 bar"])
ax.set_yticks(range(len(gases_h))); ax.set_yticklabels(gases_h)
for i in range(len(gases_h)):
    for j in range(len(ps_h)):
        ax.text(j, i, f"{mat[i, j]:.1f}%", ha="center", va="center", fontsize=9.2, fontweight="bold",
                color="white" if mat[i, j] < -28.0 else "black")
ax.set_title("(c) Pure Geometric 2PS Wins on 20/20 Targets")

# (d) Locked-Test Parity: CH4 1 bar & CO2 1 bar (seen vs 97 strictly unseen chemical formulas!)
ax = fig.add_subplot(gs[1, 1])
te_df = preds[preds["split"] == "test"]
seen = te_df[~te_df["test_formula_unseen"]]
unseen = te_df[te_df["test_formula_unseen"]]
ax.scatter(seen["y_CH4_1bar"], seen["pred_CH4_1bar_M3_Full_Geom2PS_plus_PES_xgb"], s=18, alpha=0.55, color=PAL["blue"], label="CH4 seen formula (n=83)")
ax.scatter(unseen["y_CH4_1bar"], unseen["pred_CH4_1bar_M3_Full_Geom2PS_plus_PES_xgb"], s=22, alpha=0.78, color=PAL["orange"], marker="^", label="CH4 unseen formula (n=97)")
ax.scatter(unseen["y_CO2_1bar"], unseen["pred_CO2_1bar_M3_Full_Geom2PS_plus_PES_xgb"], s=18, alpha=0.65, color=PAL["purple"], marker="s", label="CO2 unseen formula (n=97)")
ax.plot([-1.4, 1.3], [-1.4, 1.3], "k--", lw=1.0)
ax.set_xlabel(r"GCMC True $\log_{10}\,q(1\ \mathrm{bar})$ [mol/kg]")
ax.set_ylabel(r"M3 Full MKS+PES Predicted $\log_{10}\,q$")
ax.set_title("(d) Locked Test Parity: Seen vs. Unseen Formulas")
ax.legend(fontsize=7.8, loc="upper left")

plt.suptitle("Study 1 Core Benchmark — Pore-Space MKS vs. 3D LJ Energy Grids Across 20 Gas × Pressure Targets", fontsize=12.4, fontweight="bold", y=0.98)
plt.show()
"""),
    md(r"""
## 3. Physical Mechanism Ablation (Lag Bands) & Zarghami (2026) Aqueous Urea Boundary Diagnostic

1. **Study 1B (Lag-band decomposition):** We partition the pore-space radial two-point correlation function $S_2(r)$ into disjoint physical length scales — `0–2 Å` (wall curvature), **`2–5 Å` ($\pi$-stacking interlayer spacing & tight micropore confinement)**, `5–10 Å` (pore diameter), and `10–15 Å` (periodic spacing) — plus raw autocorrelation vs. centered covariance.
2. **Study 1C (Zarghami 2026 urea/water insertion energies, `n = 936` matched CoRE COFs):** Aqueous urea adsorption involves strong polar hydrogen-bonding and solvation competition, providing a sharp chemical stress test for geometric vs. LJ energy descriptors.
"""),
    code(r"""
print("=== Study 1B: Lag-Band Mechanism Ablation — 5-Fold Grouped CV MAE [dex] (Linear Ridge) ===")
ab_ord = [
    "band_0_2A (wall/curvature)", "band_2_5A (pi-stack/micropore)", "band_5_10A (pore diameter)",
    "band_10_15A (periodic spacing)", "all_lags_gt0_raw_A", "all_lags_gt0_centered_cov",
]
display(mech[mech["model"] == "ridge"].pivot(index="ablation", columns="gas", values="cv_mae_log10").reindex(index=ab_ord, columns=["CH4", "N2", "CO2"]).round(4))

print("\n=== Study 1C: Zarghami (2026) Aqueous Urea/Water Insertion Energies — Locked Test MAE & RMSE [kJ/mol] ===")
z_ord = ["Z0_pub_geo_comp", "Z1_atomMKS_1pt", "Z2_plus_geom2PS", "Z3_plus_LJ_PES"]
display(zar[zar["target"] == "Excess-urea"].pivot(index="feature_set", columns="model", values="test_mae_kjmol").reindex(index=z_ord, columns=["ridge", "xgb", "lgbm", "svr", "et"]).round(2))
print("Excess-urea-water Locked Test MAE [kJ/mol]:")
display(zar[zar["target"] == "Excess-urea-water"].pivot(index="feature_set", columns="model", values="test_mae_kjmol").reindex(index=z_ord, columns=["ridge", "xgb", "lgbm", "svr", "et"]).round(2))

# Figure 3: Side-by-side Mechanism Lag-Band Ablation & Zarghami Urea Diagnostic
fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.6))

# (a) Lag-band CV MAE (Ridge)
b_short = ["0–2 Å\n(wall)", "2–5 Å\n(π-stack)", "5–10 Å\n(pore)", "10–15 Å\n(lattice)", "All lags\n(raw S2)", "All lags\n(cov)"]
xb = np.arange(len(ab_ord))
piv_m = mech[mech["model"] == "ridge"].pivot(index="ablation", columns="gas", values="cv_mae_log10").reindex(index=ab_ord)
for g_, col, mk in [("CH4", PAL["orange"], "o-"), ("N2", PAL["blue"], "s-"), ("CO2", PAL["purple"], "^-")]:
    axes[0].plot(xb, piv_m[g_].values, mk, color=col, lw=2.2, ms=6.8, label=f"{g_} 1 bar")
axes[0].axvspan(0.65, 1.35, color=PAL["yellow"], alpha=0.22)
axes[0].set_xticks(xb); axes[0].set_xticklabels(b_short, fontsize=8.8)
axes[0].set_ylabel("Grouped CV MAE [dex] (Linear Ridge)")
axes[0].set_title("(a) Physical Mechanism: 2–5 Å Dominates All 3 Gases")
axes[0].legend(fontsize=8.5); axes[0].grid(axis="y", alpha=0.25)

# (b) Zarghami Urea & Urea-Water Locked Test MAE & RMSE (XGBoost)
xz = np.arange(len(z_ord))
z_lbl = ["Z0: Pub Geo", "Z1: 1-pt", "Z2: +2PS", "Z3: +LJ PES"]
sub_u = zar[(zar["target"] == "Excess-urea") & (zar["model"] == "xgb")].set_index("feature_set").reindex(z_ord)
sub_uw = zar[(zar["target"] == "Excess-urea-water") & (zar["model"] == "xgb")].set_index("feature_set").reindex(z_ord)
axes[1].plot(xz, sub_u["test_rmse_kjmol"].values, "o-", color=PAL["orange"], lw=2.2, ms=6.5, label="Excess-urea RMSE")
axes[1].plot(xz, sub_u["test_mae_kjmol"].values, "s--", color=PAL["orange"], lw=1.8, ms=6.0, alpha=0.8, label="Excess-urea MAE")
axes[1].plot(xz, sub_uw["test_mae_kjmol"].values, "^-", color=PAL["blue"], lw=2.2, ms=6.5, label="Excess-urea-water MAE")
axes[1].axhline(7.667, color="black", ls=":", lw=1.2, label="Zarghami 2026 RF RMSE (7.67)")
axes[1].set_xticks(xz); axes[1].set_xticklabels(z_lbl, fontsize=9.0)
axes[1].set_ylabel("Locked Test Error [kJ/mol] (XGBoost)")
axes[1].set_ylim(2.4, 9.2)
axes[1].set_title("(b) Zarghami Urea Diagnostic: Monotonic Gain")
axes[1].legend(fontsize=8.0, loc="center left", bbox_to_anchor=(0.02, 0.64)); axes[1].grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.show()
"""),
    md(r"""
## 4. True Zero-Shot External OOD Transfer — ReDD-COFFEE 2D (MM3) & CRAFTED CURATED-COFs (Qeq / DDEC)

Every model below is trained **exclusively on CoRE-COF dev (`n = 880`)** with **zero fine-tuning or re-scaling on the external datasets**:
- **ReDD-COFFEE 2D COFs (`n = 550`, `504` unseen formulas across 11 linkage families):** Different structure generator, 100% 2D sheets, and a different force field (**MM3** vs. DREIDING).
- **CRAFTED 2.0.1 CURATED-COFs (`n = 660`, `266` unseen formulas):** Independent simulation engine & partial-charge schemes (**Qeq** and **DDEC** at 298 K).
"""),
    code(r"""
fs_ood = ["OOD_struct_1pt", "OOD_struct_geom2PS", "OOD_struct_PES_1pt", "OOD_struct_Full_MKS_PES"]

print("=== Zero-Shot OOD Transfer Summary — XGBoost MAE [dex] & Spearman ρ ===")
ood_xgb = ood[ood["model"] == "xgb"].copy()
piv_mae = ood_xgb.pivot_table(index=["ood_dataset", "gas", "pressure"], columns="feature_set", values="mae_log10")[fs_ood]
piv_rho = ood_xgb.pivot_table(index=["ood_dataset", "gas", "pressure"], columns="feature_set", values="spearman")[fs_ood]
comb = pd.concat({"MAE [dex]": piv_mae.round(3), "Spearman ρ": piv_rho.round(3)}, axis=1)
display(comb)

# Figure 4: 3-Panel Zero-Shot OOD Transfer & Linear-vs-Tree Extrapolation Robustness
fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6))
xo = np.arange(len(fs_ood))
olbl = ["1-pt", "+Geom2PS", "+LJ PES", "Full MKS+PES"]

# (a) ReDD-COFFEE 2D (MM3) Spearman rank transfer
for (gas, p_, col, mk) in [("N2", "10bar", PAL["blue"], "o-"), ("CO2", "10bar", PAL["orange"], "s-"), ("CO2", "0.1bar", PAL["purple"], "^-")]:
    s_ = ood[(ood["ood_dataset"] == "ReDD-COFFEE-2D (MM3)") & (ood["gas"] == gas) & (ood["pressure"] == p_) & (ood["model"] == "ridge")].set_index("feature_set").reindex(fs_ood)
    axes[0].plot(xo, s_["spearman"].values, mk, color=col, lw=2.1, ms=6.5, label=f"{gas} {p_} (Ridge)")
axes[0].set_xticks(xo); axes[0].set_xticklabels(olbl, rotation=18, ha="right", fontsize=8.8)
axes[0].set_ylabel("Zero-Shot Spearman ρ")
axes[0].set_ylim(0.2, 1.0)
axes[0].set_title("(a) ReDD-COFFEE 2D (MM3, 504 Unseen)")
axes[0].legend(fontsize=8.2); axes[0].grid(axis="y", alpha=0.25)

# (b) CRAFTED DDEC zero-shot XGBoost MAE across gases & pressures
for (gas, p_, col, mk) in [("N2", "10bar", PAL["blue"], "o-"), ("N2", "1bar", PAL["cyan"], "s--"), ("CO2", "10bar", PAL["orange"], "^-"), ("CO2", "1bar", PAL["purple"], "D--")]:
    s_ = ood[(ood["ood_dataset"] == "CRAFTED-COF (DDEC)") & (ood["gas"] == gas) & (ood["pressure"] == p_) & (ood["model"] == "xgb")].set_index("feature_set").reindex(fs_ood)
    axes[1].plot(xo, s_["mae_log10"].values, mk, color=col, lw=2.1, ms=6.2, label=f"{gas} {p_} (ρ={s_['spearman'].iloc[-1]:.2f})")
axes[1].set_xticks(xo); axes[1].set_xticklabels(olbl, rotation=18, ha="right", fontsize=8.8)
axes[1].set_ylabel("Zero-Shot MAE [dex] (XGBoost)")
axes[1].set_title("(b) CRAFTED DDEC (n=660): Monotonic Gain")
axes[1].legend(fontsize=7.8); axes[1].grid(axis="y", alpha=0.25)

# (c) Crucial OOD Robustness Lesson: Unbounded Ridge vs Bounded Geom2PS & XGBoost on CRAFTED CO2 1 bar
s_r = ood[(ood["ood_dataset"] == "CRAFTED-COF (DDEC)") & (ood["gas"] == "CO2") & (ood["pressure"] == "1bar") & (ood["model"] == "ridge")].set_index("feature_set").reindex(fs_ood)
s_x = ood[(ood["ood_dataset"] == "CRAFTED-COF (DDEC)") & (ood["gas"] == "CO2") & (ood["pressure"] == "1bar") & (ood["model"] == "xgb")].set_index("feature_set").reindex(fs_ood)
w = 0.35
axes[2].bar(xo - w/2, s_r["mae_log10"].values, width=w, color=PAL["blue"], alpha=0.82, label="Ridge (linear)")
axes[2].bar(xo + w/2, s_x["mae_log10"].values, width=w, color=PAL["orange"], alpha=0.85, label="XGBoost (tree)")
for i, v in enumerate(s_r["mae_log10"].values):
    axes[2].text(i - w/2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, color=PAL["blue"], fontweight="bold")
for i, v in enumerate(s_x["mae_log10"].values):
    axes[2].text(i + w/2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, color=PAL["orange"], fontweight="bold")
axes[2].set_xticks(xo); axes[2].set_xticklabels(olbl, rotation=18, ha="right", fontsize=8.8)
axes[2].set_ylabel("Zero-Shot MAE [dex] (CRAFTED DDEC CO2 1bar)")
axes[2].set_ylim(0, 0.90)
axes[2].set_title("(c) OOD Outliers: Bounded 2PS & Trees Protect")
axes[2].legend(fontsize=8.2); axes[2].grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.show()
"""),
    md(r"""
## 5. Scientific Synthesis & Design Rules for Nanoporous MKS

1. **Two-point spatial statistics consistently add genuine physical information beyond 1-point pore geometry.** Across all 20 CoRE-COF gas $\times$ pressure targets, pure geometric 2PS reduces locked-test error by **20–38%** over full 1-point `atomMKS` measures (and **44–56%** over published pore descriptors), driven specifically by the **`2–5 Å`** $\pi$-stacking and tight-micropore confinement band.
2. **Put domain physics into the local-state field before computing spatial statistics.** At low-to-moderate pressures, replacing binary void indicators with the Boltzmann adsorption local state $e^{-\beta U(\mathbf{r})}$ cuts error by **3–5$\times$**, and applying MKS 2-point statistics to *that* energy field drops nonpolar gas errors to **`0.0027–0.0120 dex` (0.6–2.8%)** — where **Linear Ridge** beats XGBoost and LightGBM by **2–4$\times$** because $\log_{10} q(P)$ is a smooth statistical-mechanics functional.
3. **Choose the regressor to match the deployment regime:** Use **Linear Ridge + PES-2PS** for high-precision in-distribution nonpolar screening; use **XGBoost / LightGBM** when nonlinear electrostatics ($\text{CO}_2$, urea) or wild unscreened OOD structures (non-porous CRAFTED CIFs) threaten unbounded linear extrapolation.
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
