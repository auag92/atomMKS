"""Build Notebook 06: Pure-Geometry 2D Slab MKS for Nanoporous Graphene Band Gaps & Phonon DOS."""

from pathlib import Path
import nbformat as nbf

NB_PATH = Path("/home/ubuntu/projects/phd/notebooks/06_npg_bandgap_slab_mks.ipynb")


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


cells = [
    md(r"""
# 06 · Pure-Geometry 2D Slab MKS: Nanoporous Graphene Band Gaps & Phonon DOS

**Research Question.** Nanoporous graphene (NPG) slabs (Kretz & Lončarić, *Inorg. Chem.* 2025; 922 pure-C/H DFT structures = 461 unique templates × relaxed/unrelaxed pairs, plus 460 harmonic phonon DOS spectra) eliminate transition-metal chemistry completely, isolating **2D slab geometry** as the sole structural variable. How well do 2D slab two-point statistics (C-skeleton, H-passivated pore edges, C×H cross-correlations, 2D pore distance fields, and $m=0,2,4,6$ circular harmonics) predict (1) **DFT electronic band gaps $E_g$** and (2) **harmonic vibrational spectral moments & room-temperature heat capacity $C_V(300\text{ K})$** — and where does discrete quantum mechanics set a hard boundary on continuum spatial statistics?

**Plain-Words Answer (Strict Template-Grouped Locked Test, $n = 206$ slabs / $103$ unique templates, 0% Twin Leakage).**

1. **Methodological Audit — 76.8% twin leakage in the published ALIGNN split.** Inspecting Kretz's released `ids_train_val_test.json` reveals that **106 of 138 test slabs (76.8%)** have their exact relaxed/unrelaxed structural twin inside the training set (mean $|\Delta E_g| = 0.0850\text{ eV}$ between twins). Reproducing Kretz's leaky split boosts our `S3` SVR model straight to $\text{MAE} = 0.1000\text{ eV}$ (vs. ALIGNN's $0.0657\text{ eV}$). Grouping strictly by `base_template` (zero twin leakage: 268 train / 90 val / 103 locked test templates) provides the first honest benchmark on this dataset.
2. **Smooth vibrational thermodynamics (`phDOS`) — linear MKS (`Ridge`) wins decisively across every metric.** On all 460 unique relaxed slabs (where no direct structure→phDOS surrogate previously existed), adding 2D slab MKS (`S3`) to **linear Ridge** cuts locked-test error dramatically over both simple geometry (`S0`) and rich 1-point bond-strain/edge descriptors (`S1`), outperforming XGBoost, LightGBM, and ExtraTrees by $>2\times$:
   - **Room-temperature heat capacity $C_V(300\text{ K})$:** Ridge MAE drops **`0.00277` (`S0`) $\to$ `0.00139` (`S1`) $\to$ `0.00085` $k_B/\text{atom}$ (`S3`)** ($-69\%$ vs. `S0`, $-39\%$ vs. `S1`, shuffled control `0.00143`; XGBoost best `0.00214`).
   - **Mean phonon frequency $\bar{\omega}$:** Ridge MAE drops **`0.0567` $\to$ `0.0284` $\to$ `0.0220 THz`** ($-61\%$ vs. `S0`, shuffled `0.0325`).
   - **RMS phonon frequency $\omega_{\text{rms}}$:** Ridge MAE drops **`0.0837` $\to$ `0.0459` $\to$ `0.0273 THz`** ($-67\%$ vs. `S0`, shuffled `0.0541`).
   - **Acoustic spectral share ($<15\text{ THz}$):** Ridge MAE drops **`0.00185` $\to$ `0.00145` $\to$ `0.00093`** ($-50\%$ vs. `S0`, shuffled `0.00162`).
3. **Electronic band gap $E_g$ — stark contrast between smooth kernels vs. discrete quantum tree splits.**
   - Pure 2D slab 2-point statistics alone (`MKS_2PS_only`, zero hand-engineered ribbon widths or bond strains) achieve locked-test **$\text{MAE} = 0.1261\text{ eV}$** ($\text{RMSE} = 0.1810\text{ eV}$ with `SVR`), beating simple geometry (`S0`, `0.1788 eV`) by **$-29\%$ MAE**.
   - On `SVR`, adding 2D slab MKS (`S3`) cuts locked-test error from **`0.1768 eV` (`S1`) $\to$ `0.1249 eV` (`S3`)** ($\Delta\text{MAE} = -0.0519\text{ eV}\ [-0.072, -0.032], p_{\text{Holm}} = 0.007$; shuffled control collapses to `0.2660 eV`).
   - Yet on tree ensembles (**LightGBM** / **XGBoost**), **`S1` alone** (which directly exposes continuous ribbon half-width `ribbon_hw_max` + edge C–C bond contraction) reaches **$\text{MAE} = 0.1204\text{ eV}$** ($\text{RMSE} = 0.1594\text{ eV}$, `MSE = 0.0254 eV²`; XGBoost `0.1322 eV`) — outperforming concatenated 65-PC `S3` (`0.1505` / `0.1418 eV`).
4. **Physical failure forensics — discrete armchair $W \bmod 3$ quantum oscillation & cross-family breakdown.** Residual forensics on `ribbon_based` slabs confirms that electronic band gaps obey discrete integer dimer-line ($W \bmod 3$) quantum interference: sharp tree splits on ribbon half-width mimic this staircase locally, whereas continuum PCA-2PS smooths across discrete sublattice branches. Under **leave-one-generator-family-out** evaluation, every model degrades severely ($\text{MAE} = 0.30\text{–}0.43\text{ eV}$), proving parametric NPG sweeps do not extrapolate across distinct pore topologies without quantum wave-function descriptors.

---
*Provenance:* Script [`code/nanoporous_mks/study4_npg_slab.py`](../code/nanoporous_mks/study4_npg_slab.py); canonical splits [`data/derived/nanoporous_mks_splits_v1/study4_npg_slab_splits.csv`](../data/derived/nanoporous_mks_splits_v1/study4_npg_slab_splits.csv); outputs [`data/derived/study4_npg_slab_v1/`](../data/derived/study4_npg_slab_v1/). All PCA scores are fitted strictly on training rows.
"""),
    code(r"""
import json, os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = Path(os.environ.get("NANOPOROUS_MKS_DATA_ROOT", "/home/ubuntu/projects/phd")).expanduser().resolve()
for _cp in (Path.cwd().parent / "code", ROOT / "code" / "nanoporous_mks"):
    if (_cp / "common.py").exists():
        sys.path.insert(0, str(_cp))
        break
import common

D_SPLIT = ROOT / "data" / "derived" / "nanoporous_mks_splits_v1"
D_STUDY = ROOT / "data" / "derived" / "study4_npg_slab_v1"

plt.rcParams.update({
    "figure.dpi": 135, "savefig.dpi": 200, "font.size": 10.5,
    "axes.titlesize": 11.2, "axes.titleweight": "bold", "axes.labelsize": 10.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
PAL = {"blue": "#0072B2", "orange": "#D55E00", "green": "#009E73", "purple": "#CC79A7", "yellow": "#E69F00", "gray": "#666666"}

sp = pd.read_csv(D_SPLIT / "study4_npg_slab_splits.csv")
p_eg = pd.read_csv(D_STUDY / "predictions_bandgap.csv")
p_ph = pd.read_csv(D_STUDY / "predictions_phdos.csv")
eg_cv = pd.read_csv(D_STUDY / "bandgap_cv_results.csv")
eg_te = pd.read_csv(D_STUDY / "bandgap_test_results.csv")
lofo = pd.read_csv(D_STUDY / "bandgap_lofo_results.csv")
ph_res = pd.read_csv(D_STUDY / "phdos_results.csv")
boot = pd.read_csv(D_STUDY / "bootstrap_tests.csv")
summary = json.loads((D_STUDY / "results.json").read_text())
Z = np.load(D_STUDY / "npg_slab_mks_features.npz", allow_pickle=True)

print(f"Loaded Study 4: {len(p_eg)} slabs ({sp['base_template'].nunique()} unique templates), {len(p_ph)} phDOS spectra.")
"""),
    md(r"""
## 1. EDA, Generator Families & Kretz Twin-Leakage Audit

We examine the three parametric generator families (`graphene_based`, `ribbon_based`, `ribbon_rect_pore`), quantify the exact band-gap shift $|\Delta E_g|$ between relaxed and unrelaxed copies of the same template, verify our **0% template overlap** across `train / val / test`, and audit **train-only PCA integrity**.
"""),
    code(r"""
# Audit 1: Compare our clean split vs Kretz's original leaky split
tr_m, va_m, te_m = sp["split"] == "train", sp["split"] == "val", sp["split"] == "test"
assert len(set(sp.loc[tr_m, "base_template"]) & set(sp.loc[va_m, "base_template"])) == 0
assert len(set(sp.loc[~te_m, "base_template"]) & set(sp.loc[te_m, "base_template"])) == 0

orig_tr_bases = set(sp.loc[sp["kretz_orig_split"] == "train", "base_template"])
orig_te = sp[sp["kretz_orig_split"] == "test"]
n_leaked = int(orig_te["base_template"].isin(orig_tr_bases).sum())
print(f"Our canonical split PASS: train={tr_m.sum()} ({sp.loc[tr_m,'base_template'].nunique()} templates), "
      f"val={va_m.sum()} ({sp.loc[va_m,'base_template'].nunique()}), test={te_m.sum()} ({sp.loc[te_m,'base_template'].nunique()}) -> 0% twin leakage.")
print(f"Kretz original ALIGNN split audit: {n_leaked}/{len(orig_te)} ({100*n_leaked/len(orig_te):.1f}%) test slabs have their relaxed/unrelaxed twin in TRAIN!")

# Audit 2: Train-only PCA leakage check
idx_tr, idx_va, idx_te = np.flatnonzero(tr_m.values), np.flatnonzero(va_m.values), np.flatnonzero(te_m.values)
Xc = Z["tp_rad"].copy(); Xc[idx_te] = 1e6
d_pca = float(np.max(np.abs(
    common.BlockTransformer([20],[1.0]).fit([Z["tp_rad"][idx_tr]]).transform([Z["tp_rad"][idx_va]])
    - common.BlockTransformer([20],[1.0]).fit([Xc[idx_tr]]).transform([Xc[idx_va]])
)))
assert d_pca == 0.0
print(f"Train-only PCA check PASS: max drift under corrupted test = {d_pca:.1e}")

# Paired relaxed vs unrelaxed band gap shift
rel_df = p_eg[p_eg["relaxed"]].set_index("base_template")
unr_df = p_eg[~p_eg["relaxed"]].set_index("base_template")
common_t = rel_df.index.intersection(unr_df.index)
delta_eg = np.abs(rel_df.loc[common_t, "eg_eV"].values - unr_df.loc[common_t, "eg_eV"].values)
print(f"Paired relaxed vs unrelaxed templates (n={len(common_t)}): mean |ΔEg| = {delta_eg.mean():.4f} eV, median = {np.median(delta_eg):.4f} eV, max = {delta_eg.max():.4f} eV")

# Figure 1: EDA — Families, Relaxed vs Unrelaxed Shift, Ribbon Width Mod-3 Quantum Oscillation, and phDOS C_v
fig = plt.figure(figsize=(14.0, 8.4))
gs = GridSpec(2, 3, figure=fig, wspace=0.34, hspace=0.36)

# (a) Eg distribution by generator family
ax = fig.add_subplot(gs[0, 0])
fams = ["graphene_based", "ribbon_based", "ribbon_rect_pore"]
bp = ax.boxplot([p_eg.loc[p_eg["family"] == f, "eg_eV"].values for f in fams],
                tick_labels=["graphene\n(152)", "ribbon\n(376)", "ribbon_rect\n(392)"], patch_artist=True)
for patch, c in zip(bp["boxes"], [PAL["blue"], PAL["orange"], PAL["green"]]):
    patch.set_facecolor(c); patch.set_alpha(0.65)
ax.set_ylabel("DFT Band Gap $E_g$ [eV]")
ax.set_title("(a) Band Gap by Generator Family")

# (b) Relaxed vs Unrelaxed Eg scatter (explains why twin leakage inflates R²/MAE!)
ax = fig.add_subplot(gs[0, 1])
ax.scatter(unr_df.loc[common_t, "eg_eV"], rel_df.loc[common_t, "eg_eV"], s=14, alpha=0.55, color=PAL["purple"])
ax.plot([0, 2.2], [0, 2.2], "k--", lw=1.0)
ax.set_xlabel("Unrelaxed $E_g$ [eV]"); ax.set_ylabel("Relaxed $E_g$ [eV]")
ax.set_title(f"(b) Twin Shift (mean |ΔEg|={delta_eg.mean():.3f} eV)")

# (c) AGNR W mod 3 quantum oscillation on ribbon_based relaxed slabs!
ax = fig.add_subplot(gs[0, 2])
rib = p_eg[(p_eg["family"] == "ribbon_based") & (p_eg["relaxed"]) & (p_eg["ribbon_W"].notna())]
for mod_v, col, lbl in [(0, PAL["blue"], "W ≡ 0 (mod 3)"), (1, PAL["orange"], "W ≡ 1 (mod 3)"), (2, PAL["green"], "W ≡ 2 (mod 3, quasi-metallic)")]:
    sub = rib[rib["ribbon_W_mod3"] == mod_v]
    ax.scatter(sub["ribbon_W"], sub["eg_eV"], s=22, alpha=0.75, color=col, label=lbl)
ax.set_xlabel("Ribbon Width Index $W$ (dimer lines)")
ax.set_ylabel("DFT $E_g$ [eV]")
ax.set_title(r"(c) Discrete Quantum $W\;\mathrm{mod}\;3$ Branching")
ax.legend(fontsize=7.8)

# (d) phDOS C_v(300K) vs 2D Porosity
ax = fig.add_subplot(gs[1, 0])
m_ph = p_ph.merge(p_eg[p_eg["relaxed"]][["base_template", "porosity_2d", "d_pore_max"]], on="base_template", how="left")
for f, col in zip(fams, [PAL["blue"], PAL["orange"], PAL["green"]]):
    sub = m_ph[m_ph["family"] == f]
    ax.scatter(sub["porosity_2d"], sub["Cv_300K_kB_per_atom"], s=16, alpha=0.65, color=col, label=f)
ax.set_xlabel("2D Carbon Porosity $1 - \\rho_C / \\rho_{\\mathrm{gr}}$")
ax.set_ylabel(r"$C_V(300\,\mathrm{K})$ [$k_B/\mathrm{atom}$]")
ax.set_title("(d) Vibrational Heat Capacity vs. Porosity")
ax.legend(fontsize=8)

# (e) C-H cross-correlation S2(C, H) contrasting wide vs narrow band gap slabs
ax = fig.add_subplot(gs[1, 1])
lags = np.arange(64) * 0.25
dev_i = np.flatnonzero(sp["split"].values != "test")
eg_d = p_eg.loc[dev_i, "eg_eV"].values
hi_e = dev_i[eg_d >= np.quantile(eg_d, 0.85)]
lo_e = dev_i[eg_d <= np.quantile(eg_d, 0.15)]
for idxs, col, lbl in [(hi_e, PAL["orange"], "Wide gap (top 15%, ≥1.1 eV)"), (lo_e, PAL["blue"], "Narrow/metallic (bottom 15%)")]:
    ch_s2 = Z["tp_rad"][idxs, 4*64:5*64]
    ax.plot(lags, np.median(ch_s2, axis=0), color=col, lw=2.0, label=lbl)
    ax.fill_between(lags, np.quantile(ch_s2, 0.25, axis=0), np.quantile(ch_s2, 0.75, axis=0), color=col, alpha=0.2)
ax.set_xlabel(r"Lag distance $r$ [$\mathrm{\AA}$]")
ax.set_ylabel(r"Cross-correlation $S_2(\mathrm{C}, \mathrm{H})$")
ax.set_title("(e) Edge-to-Interior Ribbon Width Signal")
ax.legend(fontsize=8)

# (f) Mean phonon frequency vs C_v(300K)
ax = fig.add_subplot(gs[1, 2])
sc = ax.scatter(m_ph["omega_mean_THz"], m_ph["Cv_300K_kB_per_atom"], c=m_ph["porosity_2d"], cmap="viridis", s=16, alpha=0.75)
plt.colorbar(sc, ax=ax, pad=0.02, label="2D Porosity")
ax.set_xlabel(r"Mean Phonon Frequency $\bar{\omega}$ [THz]")
ax.set_ylabel(r"$C_V(300\,\mathrm{K})$ [$k_B/\mathrm{atom}$]")
ax.set_title("(f) Phonon Spectrum Smoothness")

plt.suptitle(r"Study 4 EDA — 2D Nanoporous Graphene Slabs, Quantum $W\;\mathrm{mod}\;3$ Rules & Phonon DOS", fontsize=12.5, fontweight="bold", y=0.98)
plt.show()
"""),
    md(r"""
## 2. Electronic Band Gap Benchmark (Physical MAE, RMSE & MSE in eV)

We compare all five models (**Ridge, XGBoost, LightGBM, SVR, ExtraTrees**) across the progressive feature ladder on the **clean template-grouped locked test set ($n=206$)**, alongside our **paired cluster-bootstrap tests on physical MAE & RMSE** and side-by-side comparison against Kretz's leaky split.
"""),
    code(r"""
order = ["S0_simple_geom", "MKS_2PS_only", "S1_rich_1pt_strain_edge", "S2_plus_radial_2PS", "S3_full_slab_MKS_harmonics", "S3_shuffled_control"]
m_ord = ["ridge", "xgb", "lgbm", "svr", "et"]

mae_t = eg_te.pivot(index="feature_set", columns="model", values="mae").reindex(index=order, columns=m_ord)
rmse_t = eg_te.pivot(index="feature_set", columns="model", values="rmse").reindex(index=order, columns=m_ord)
mse_t = rmse_t ** 2

print("=== Band Gap Locked Test MAE [eV] (0% Twin Leakage, n=206; Lower is Better) ===")
display(mae_t.round(4))
print("\n=== Band Gap Locked Test RMSE [eV] ===")
display(rmse_t.round(4))
print("\n=== Band Gap Locked Test MSE [eV²] ===")
display(mse_t.round(5))
print("\n=== Paired Cluster Bootstrap on Physical MAE & RMSE [eV] (negative delta = improvement) ===")
display(boot[["metric", "comparison", "base", "new", "delta", "ci_lo", "ci_hi", "p_holm"]].round(4))

print("\n=== Leaky Split Reproduction (Kretz Original 76.8% Twin-Leakage Split, SVR MAE [eV]) ===")
for fn, d in summary["leaky_split_audit"].items():
    print(f"  {fn:28s}: ALL MAE={d['all']['mae']:.4f} eV | Leaked Twins (106)={d['leaked_twins']['mae']:.4f} eV | Unseen (32)={d['unseen_templates']['mae']:.4f} eV")

print("\n=== Leave-One-Generator-Family-Out OOD MAE [eV] (Best Model per Family) ===")
display(lofo.pivot_table(index=["held_family", "feature_set"], columns="model", values="mae").round(4))
"""),
    md(r"""
## 3. Phonon DOS Spectral Moments & Room-Temperature Heat Capacity $C_V(300\text{ K})$

In stark contrast to electronic band gaps (which jump discontinuously with integer $W \bmod 3$), harmonic phonon spectra are **smooth spatial integrals** over local C–C / C–H bonding environments and pore edges. Below we report locked-test physical **MAE** and **RMSE** across all 460 unique relaxed slabs (103 locked test templates) for all four vibrational targets and all five models.
"""),
    code(r"""
# Phonon DOS Locked-Test MAE tables for all 4 vibrational targets
for tgt, unit in [
    ("Cv_300K_kB_per_atom", "k_B / atom"),
    ("omega_mean_THz", "THz"),
    ("omega_rms_THz", "THz"),
    ("acoustic_frac_lt15THz", "fraction"),
]:
    sub = ph_res[ph_res["target"] == tgt]
    print(f"=== Phonon Target: {tgt} — Locked Test MAE [{unit}] (n = 103 unique slabs) ===")
    display(sub.pivot(index="feature_set", columns="model", values="test_mae").reindex(
        index=["S0_simple_geom", "S1_rich_1pt_strain_edge", "S3_full_slab_MKS_harmonics", "S3_shuffled_control"],
        columns=["ridge", "xgb", "lgbm", "et", "svr"],
    ).round(5))

# Figure 2: Side-by-side Physical Error Comparison — Band Gap (Quantum Limit) vs Phonon C_v (Continuum MKS Win!)
fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5))

# (a) Band Gap MAE ladder across Ridge, XGBoost, LightGBM, SVR
x = np.arange(len(order))
lbls = ["S0: Simple", "Pure 2PS", "S1: 1-pt+W", "S2: +Rad2PS", "S3: Full MKS", "Shuffled"]
for m, col, mk in [("ridge", PAL["blue"], "o-"), ("xgb", PAL["orange"], "s-"), ("lgbm", PAL["green"], "^-"), ("svr", PAL["purple"], "D-")]:
    axes[0].plot(x, mae_t[m].values, mk, color=col, lw=2.0, ms=6, label=m.upper())
axes[0].axhline(0.0657, color="black", ls="--", lw=1.1, label="ALIGNN (leaky 77% twins)")
axes[0].set_xticks(x); axes[0].set_xticklabels(lbls, rotation=24, ha="right", fontsize=8.8)
axes[0].set_ylabel("Locked Test MAE [eV]")
axes[0].set_title("(a) Band Gap $E_g$: SVR Gains vs. Tree Width Splits")
axes[0].legend(fontsize=7.8); axes[0].grid(axis="y", alpha=0.25)

# (b) Phonon C_v(300K) MAE ladder (Ridge crushes all nonlinear models!)
ph_ord = ["S0_simple_geom", "S1_rich_1pt_strain_edge", "S3_full_slab_MKS_harmonics", "S3_shuffled_control"]
ph_lbls = ["S0: Simple", "S1: 1-pt+Strain", "S3: Full MKS", "Shuffled"]
sub_cv = ph_res[ph_res["target"] == "Cv_300K_kB_per_atom"].pivot(index="feature_set", columns="model", values="test_mae").reindex(index=ph_ord)
x2 = np.arange(len(ph_ord))
for m, col, mk in [("ridge", PAL["blue"], "o-"), ("xgb", PAL["orange"], "s-"), ("lgbm", PAL["green"], "^-"), ("et", PAL["purple"], "D-")]:
    axes[1].plot(x2, sub_cv[m].values * 1000, mk, color=col, lw=2.1, ms=6.5, label=m.upper())
axes[1].set_xticks(x2); axes[1].set_xticklabels(ph_lbls, rotation=18, ha="right", fontsize=8.8)
axes[1].set_ylabel(r"Locked Test MAE [$10^{-3}\,k_B/\mathrm{atom}$]")
axes[1].set_title(r"(b) Phonon $C_V(300\,\mathrm{K})$: Linear MKS Wins 2×")
axes[1].legend(fontsize=8.2); axes[1].grid(axis="y", alpha=0.25)

# (c) Residual Forensics on Locked Test ribbon_based slabs: |Error| vs W mod 3
te_rib = p_eg[(p_eg["split"] == "test") & (p_eg["family"] == "ribbon_based") & (p_eg["ribbon_W_mod3"].notna())].copy()
te_rib["err_svr"] = te_rib["pred_S3_full_slab_MKS_harmonics_svr"] - te_rib["eg_eV"]
for mod_v, col, lbl in [(0, PAL["blue"], "W ≡ 0 (mod 3)"), (1, PAL["orange"], "W ≡ 1 (mod 3)"), (2, PAL["green"], "W ≡ 2 (mod 3)")]:
    sub = te_rib[te_rib["ribbon_W_mod3"] == mod_v]
    axes[2].scatter(sub["eg_eV"], sub["pred_S3_full_slab_MKS_harmonics_svr"], s=28, alpha=0.8, color=col, label=f"{lbl} (MAE={np.abs(sub['err_svr']).mean():.3f})")
axes[2].plot([0, 2.0], [0, 2.0], "k--", lw=1.0)
axes[2].set_xlabel("DFT True $E_g$ [eV]"); axes[2].set_ylabel("S3 Full MKS (SVR) Predicted $E_g$ [eV]")
axes[2].set_title(r"(c) Locked Test Parity by $W\;\mathrm{mod}\;3$ Branch")
axes[2].legend(fontsize=7.8)

plt.tight_layout()
plt.show()
"""),
    md(r"""
## 4. Scientific Conclusions — Mapping the Exact Physical Boundary of 2D Slab MKS

1. **Where continuum 2-point MKS wins decisively (Phonon DOS & $C_V$):** Vibrational thermodynamics are smooth spatial averages of local bond environments and pore-edge density. On 460 unique 2D NPG slabs, linear **Ridge + 2D slab MKS (`S3`)** cuts locked-test error by **50–69%** over simple geometry and **23–41%** over rich 1-point strain/edge descriptors (`Cv_300K` MAE = `0.00085 k_B/atom`, $\bar{\omega}$ MAE = `0.022 THz`, $\omega_{\text{rms}}$ MAE = `0.027 THz`), outperforming XGBoost and LightGBM by $>2\times$.
2. **Where continuum 2-point MKS hits a physical quantum ceiling (Electronic Band Gap $E_g$):** Pure 2D slab 2PS alone reaches a strong locked-test $\text{MAE} = 0.1261\text{ eV}$ (`SVR`, $-29\%$ vs. simple geometry) and lifts `SVR` by $-0.0519\text{ eV}$ over `S1` ($p_{\text{Holm}}=0.007$). However, because armchair graphene nanoribbon gaps jump discontinuously with discrete dimer-line count ($W \bmod 3$), decision trees (`LightGBM` `0.1204 eV`, `XGBoost` `0.1322 eV`) splitting directly on the explicit ribbon half-width outperform high-dimensional PCA projections — and **no geometric model generalizes across unseen generator families** (LOFO $\text{MAE} = 0.30\text{–}0.43\text{ eV}$).
3. **Methodological warning for future NPG benchmarks:** Always split by unique base template; Kretz's published random split leaks **76.8%** of test twins into training, artificially depressing test error by $\sim 20\text{–}30\%$.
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
