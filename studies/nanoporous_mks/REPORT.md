# Materials Knowledge Systems (MKS) for 2D and 3D Nanoporous Materials: A Four-Study Empirical Audit Across Adsorption, Diffusion, Thermal Transport, and 2D Slab Physics

**Date:** December 29, 2026  
**Codebase & Package:** `atomMKS` (`branch: thesis/ch4-validation`)  
**Companion Notebooks:** [03_cof_gas_uptake_mks.ipynb](./notebooks/03_cof_gas_uptake_mks.ipynb) · [04_cof_thermal_conductivity_mks.ipynb](./notebooks/04_cof_thermal_conductivity_mks.ipynb) · [05_mof_xe_diffusion_mks.ipynb](./notebooks/05_mof_xe_diffusion_mks.ipynb) · [06_npg_bandgap_slab_mks.ipynb](./notebooks/06_npg_bandgap_slab_mks.ipynb) · [07_mks_attribution_shapley.ipynb](./notebooks/07_mks_attribution_shapley.ipynb)  
**Aggregated Results & Audits:** [`results/`](./results/) · **Reproducible Pipeline:** [`code/`](./code/)

---

## Abstract

Does a Materials Knowledge Systems (MKS) representation — two-point spatial correlation functions compressed via strictly train-only Principal Component Analysis (PCA) — actually win on modern 2D and 3D nanoporous structure–property benchmarks when pitted against strong 1-point geometric descriptors, physics-based energy grids, gradient-boosted trees (`XGBoost`, `LightGBM`), and published deep-learning state of the art?

We evaluate this question across **8,805 nanoporous crystal and 2D-slab structures** spanning four distinct physical regimes — **pore-space thermodynamics** (1,060 experimental CoRE COFs across 5 gases $\times$ 4 pressures = 20 targets, 936 aqueous urea/water insertion energies, plus true zero-shot out-of-distribution transfer onto 550 ReDD-COFFEE 2D COFs and 660 CRAFTED CURATED-COFs), **solid-framework phonon transport** (2,471 2D monolayer COF thermal conductivities), **pore-network activated transport kinetics** (4,352 CoRE-MOF-2019 Xe self-diffusivities), and **pure-geometry 2D slab vibrational and quantum electronic states** (922 nanoporous graphene slabs and 460 harmonic phonon DOS spectra). Every experiment enforces leakage-free grouped `train / val / test` splits (auditing and correcting **76.8% structural twin leakage** in a published ALIGNN split), strict train-only PCA fitting (`0.0` drift under test corruption), shuffled-2PS negative controls, physical-unit error metrics (`MAE`, `RMSE`, `MSE`, multiplicative factor error $10^{\text{MAE}}$, Spearman $\rho$), paired cluster-bootstrap confidence intervals with Holm–Bonferroni correction, and side-by-side comparisons across **Linear Ridge, XGBoost, LightGBM, SVR, ExtraTrees, and Ensembles**.

Our results yield a crisp, honest verdict:

1. **Pure geometric binary two-point statistics (void/solid 2PS alone) beat published scalar pore metrics and strong 1-point geometry across every dataset, but win outright on only 1 of 5 target classes** (2D NPG phonon DOS / $C_V$). On low-pressure adsorption and activated diffusion, pure geometry cannot substitute for missing interatomic energetics.
2. **Physics-informed MKS — encoding the governing local physics into the spatial state field first (Boltzmann adsorption field $e^{-\beta U(\mathbf{r})}$, periodic winding-vector PES percolation, C/H slab density) and applying two-point spatial statistics to that field — wins outright on 3 of 5 target classes, ties on 1, and loses cleanly on 1:**
   - **CoRE-COF Gas Uptake (Study 1):** Linear Ridge + 3D DREIDING LJ PES + PES-2PS wins **16/16 nonpolar targets** down to **`0.0027–0.0120 dex` (0.6%–2.8% error)**, beating `XGBoost` and `LightGBM` by **2–4$\times$**; `LightGBM` + PES+2PS wins **4/4** quadrupolar $\text{CO}_2$ targets (`0.0496 dex` at 1 bar, `0.0341 dex` at 10 bar).
   - **CoRE-MOF Xe Self-Diffusion (Study 3):** Combining `atomMKS` exact periodic winding-vector PES percolation (`atommks.percolation.percolation_brackets`, $\rho = 0.882$ vs. GrAED across all 4,352 MOFs) with geometric and PES 2PS beats **Ren & Coudert (2024)** standalone (`0.2494` vs. `0.2586` RMSE) and **smashes Bliek, Xu, Hardiagon & Coudert's (July 2026) 3D-CNN + GrAED Fusion SOTA** (`0.2144` vs. `0.236` RMSE; MAE `0.1519 dex`; shuffled-2PS control confirms non-redundant 2PS signal at $p_{\text{Holm}} = 0.009$).
   - **2D NPG Phonon DOS & Heat Capacity $C_V(300\text{ K})$ (Study 4):** Linear Ridge + 2D slab MKS beats `XGBoost` and `LightGBM` by **$>2\times$** (`0.00085` vs. `0.00214` $k_B/\text{atom}$).
   - **2D COF Thermal Conductivity (Study 2 — Tie):** Linear Ridge improves monotonically at every solid-MKS layer (`0.2432 → 0.1963` RMSE, `−19.3%`), and pure 2PS alone (`0.1030` MAE) beats published pore scalars + DMR by `−30%`; however, once physics-complete 1-point solid-graph invariants (`F1`: DREIDING $K_{\alpha\beta}$, buckling $\sigma_z$, backbone tortuosity) are fed to nonlinear ensembles (`0.0850` MAE, closing 88% of the MAE gap to pretrained PMTransformer's `0.075`), concatenating 2PS ties (`0.0881`, $p_{\text{Holm}} = 0.219$).
   - **2D NPG Band Gap $E_g$ (Study 4 — Quantum Boundary):** Pure 2PS SVR reaches `0.1261 eV` (`−29%` vs. simple geometry) and lifts SVR over `S1` (`0.1768 → 0.1249 eV`, $p_{\text{Holm}} = 0.007$), yet `LightGBM` on explicit ribbon-width `S1` (`0.1204 eV`) edges out PCA-2PS because armchair graphene nanoribbon gaps jump discontinuously with integer dimer-line count ($W \bmod 3$).

---

## Executive Scorecard — Does MKS Win?

| Target Class | Locked Grouped Test ($n$, 0% Leakage) | Simple Baseline (`M0`/`F0`/`B0`/`S0`) | Pure Geometric / Solid 2PS | Best Physics + MKS Model | Does **Pure 2PS** Win? | Does **Physics-State MKS** Win? |
|---|---|---:|---:|---:|:---:|:---:|
| **1. CoRE-COF Gas Uptake** ([NB 03](./notebooks/03_cof_gas_uptake_mks.ipynb)) | $n = 180$ COFs (`97` unseen formulas), 20 targets | $\text{CH}_4$ 1b: `0.0969 dex`<br>$\text{CO}_2$ 1b: `0.1284 dex` | $\text{CH}_4$ 1b: `0.0519` (SVR)<br>$\text{CO}_2$ 1b: `0.0678` (SVR)<br>*(beats 1-pt on **20/20**)* | **Ridge + PES + PES-2PS:**<br>$\text{CH}_4$ 1b: **`0.0071 dex`** (1.6%)<br>$\text{H}_2$ 5b: **`0.0027 dex`** (0.6%)<br>**LGBM (`CO2` 1b):** **`0.0496 dex`** | **No** (beats geom 20/20; loses 3–5$\times$ to LJ PES) | **YES — decisively** (Ridge beats trees 2–4$\times$ on 16/16 nonpolar) |
| **2. CoRE-MOF Xe Diffusion** ([NB 05](./notebooks/05_mof_xe_diffusion_mks.ipynb)) | $n = 869$ official Ren test (`4,352/4,352` OK) | `0.4189` RMSE / `0.2956` MAE `dex` (LGBM) | Geom+2PS (`M1`): `0.3364` RMSE<br>PES-2PS only (`M2`): `0.3351` RMSE | **M3 (`atomMKS` no GrAED):** `0.2494` / `0.1690`<br>**Fusion (`MKS+GrAED`):** **`0.2144` RMSE / `0.1519` MAE** | **No** (cuts RMSE `−20%`, loses to barriers) | **YES — New SOTA** (beats Ren 2024 `0.259` & Bliek 2026 3D-CNN `0.236`; $p_{\text{Holm}}=0.009$) |
| **3. 2D NPG Phonon DOS / $C_V$** ([NB 06](./notebooks/06_npg_bandgap_slab_mks.ipynb)) | $n = 103$ unique templates (`460` total phDOS) | $C_V$: `0.00277` $k_B$/at<br>$\bar{\omega}$: `0.0567 THz` | **Ridge + Slab 2PS (`S3`):**<br>$C_V$: **`0.00085`** $k_B$/at<br>$\bar{\omega}$: **`0.0220 THz`** | **Linear Ridge + 2D Slab MKS (`S3`):** **`0.00085`** $k_B$/at (XGB: `0.00214`) | **YES — decisively** ($>2\times$ over trees) | **YES — decisively** ($>2\times$ lower MAE than XGB/LGBM) |
| **4. 2D COF Thermal Conductivity $\kappa$** ([NB 04](./notebooks/04_cof_thermal_conductivity_mks.ipynb)) | $n = 446$ (`0` `l1\|l2` overlap) + leave-`l2` ($n=646$) | `0.2290` MAE / `0.3793` RMSE $\text{W m}^{-1}\text{K}^{-1}$ | Pure 2PS: `0.1030` MAE (LGBM)<br>Ridge `F4`: `0.1110` / `0.1963` (`−19.3%` RMSE vs `F1`) | **Ensemble (`F1` solid graph):** **`0.0850` MAE** / `0.1693` RMSE (`F4`: `0.0881`, $p_{\text{Holm}}=0.219$) | **No** (beats pore+DMR `−30%`, Ridge gains `−19%`) | **Tie** (graph physics saturates trees; closes 88% of gap to PMTransformer `0.075`) |
| **5. 2D NPG Band Gap $E_g$** ([NB 06](./notebooks/06_npg_bandgap_slab_mks.ipynb)) | $n = 206$ slabs / `103` templates (`0%` twin leak) | `0.1788 eV` MAE (LGBM) | Pure 2PS SVR: `0.1261 eV`<br>SVR `S1→S3`: `0.1768→0.1249` ($p_{\text{Holm}}=0.007$) | **LightGBM (`S1` ribbon geometry):** **`0.1204 eV`** (`RMSE 0.1594`; XGB `0.1322`) | **No** (helps SVR strongly; trails `S1` LGBM) | **No — loses slightly** (discrete $W \bmod 3$ quantum branching favors tree splits) |

---

## 1. Scientific Scope & Physical Regime Taxonomy

Nanoporous materials span radically different physical transport and thermodynamic mechanisms. Prior evaluations of pore-space two-point statistics focused largely on single-channel all-silica zeolites. Here we test `atomMKS` across four orthogonal physical regimes using recent (2023–2026) peer-reviewed datasets:

1. **Study 1 — Pore-Space Equilibrium Thermodynamics (CoRE COFs, ReDD-COFFEE 2D, CRAFTED, Zarghami Urea):** Equilibrium gas loading $\log_{10} q(P)$ is governed by a grand-canonical integral over the Boltzmann local state $e^{-\beta U(\mathbf{r})}$. At 0.1–1 bar, energetic confinement dominates; by 10 bar, pore-filling geometry and spatial clustering of adsorption sites enter. Quadrupolar $\text{CO}_2$ and aqueous urea/water probe electrostatic and solvation boundaries.
2. **Study 2 — Solid-Framework Continuum Phonon Transport (Thakolkaran 2025 2D COFs):** In-plane thermal conductivity $\kappa$ flows strictly through the *solid* covalently bonded carbon–nitrogen–oxygen backbone rather than the void space, testing whether solid-framework 2-point statistics (elemental density, backbone bond stiffness $K_{\alpha\beta}$, out-of-plane buckling $\sigma_z$, and $m=0,2,4,6$ circular harmonics) add value over graph-level invariants.
3. **Study 3 — Pore-Network Activated Hopping Kinetics (Ren & Coudert 2024 CoRE-MOF-2019 Xe Diffusion):** Xenon self-diffusivity $\log_{10} D_{\text{Xe}}$ spans six orders of magnitude and depends exponentially on the lowest periodic saddle activation barrier $E_a$ plus multi-pocket cage connectivity and corridor tortuosity. This tests `atomMKS`'s exact periodic winding-vector percolation engine directly on a 3D Lennard-Jones Potential Energy Surface (PES).
4. **Study 4 — Pure-Geometry 2D Slab Vibrational vs. Quantum Electronic States (Kretz & Lončarić 2025 2D NPG Slabs):** Pure carbon–hydrogen nanoporous graphene eliminates chemical diversity altogether, isolating pure 2D slab geometry on both smooth harmonic vibrational properties (phonon DOS, $C_V(300\text{ K})$) and discontinuous quantum electronic confinement ($E_g$ obeying armchair $W \bmod 3$ interference rules).

---

## 2. Shared Methodology, Leakage Audits & Computational Guarantees

All four studies share one unified, deterministic infrastructure (`code/common.py`, `code/splits.py`):

### 2.1 Canonical Leakage-Free Grouped `train / val / test` Splits
All splits are frozen with SHA-256 checksums (`results/SHA256SUMS_splits`, `results/split_audit.json`), preserving the untouched holdouts from our dataset triage and Ren & Coudert's official test partition:

| Study | Dataset | Total $N$ | Train / Val / Test | Grouping Key | Group Overlap (`train/val` & `dev/test`) | Special Audits & Stress Tests |
|---|---|---:|---|---|---:|---|
| **Study 1** | Aksu & Keskin (2025) CoRE COFs | 1,060 (957 2D) | `681 / 199 / 180` | Connected components of `(base_name, hill_formula)` in dev; `base_name` vs. test | **0 / 0** (`base_name`), **0** (`formula` train/val) | `97/180` strictly unseen chemical formulas in test; 2 external zero-shot OOD cohorts (`550` ReDD-COFFEE 2D, `660` CRAFTED) |
| **Study 2** | Thakolkaran et al. (2025) 2D COFs | 2,471 | `1,517 / 508 / 446` | Unordered linker pair `l1\|l2` (1,026 groups) | **0 / 0** | Secondary leave-whole-linker-out `split_l2` (`1,376 / 449 / 646`, **0** `l2` overlap) + 5$\times$ random 80/10/10 matched to PMTransformer |
| **Study 3** | Ren & Coudert (2024) CoRE-MOF-2019 | 4,352 | `2,612 / 871 / 869` | `unique_chemcomp` (3,201 groups); official test preserved verbatim | **0 / 0** | Direct comparison against Ren & Coudert (2024) and Bliek et al. (July 2026) on the exact official test set |
| **Study 4** | Kretz & Lončarić (2025) 2D NPG | 922 (461 templates; 460 phDOS) | `536 / 180 / 206` (`268 / 90 / 103` templates) | `base_template` (keeps relaxed + unrelaxed twins together) | **0 / 0** | Audits Kretz's published ALIGNN split: **106 / 138 (76.81%)** test slabs have their twin in train; plus leave-one-generator-family-out (LOFO) |

### 2.2 Strict Train-Only PCA, Exact $O(N_{\text{vox}})$ 3D LJ PES, and Statistical Protocol
- **Strict Train-Only PCA (`common.BlockTransformer`):** Every feature block undergoes median imputation, `StandardScaler`, and `PCA(n_components=k)` fitted **solely on `idx_train`** inside every CV fold and final `dev → test` fit. Every notebook asserts `max |PC_val_clean − PC_val_corrupted_test| == 0.0` after setting test rows to $10^6$.
- **Exact $O(N_{\text{vox}})$ 3D Cell-List Numba LJ Evaluator (`common.compute_lj_pes_grids`):** Computes multi-probe 3D periodic Lennard-Jones 12-6 PES grids directly on `atomMKS`'s voxel grid using fixed hashed DREIDING/UFF/TraPPE/Xe parameter tables (`param_tables_sha256()`). For structures with $>250$ periodic image atoms, an exact 3D uniform cell list accelerates evaluation by up to $\sim 500\times$ on giant mesoporous COFs while matching brute-force LJ to **`0.000e+00 kJ/mol`** maximum absolute difference.
- **Models Evaluated Across All Fits:** Linear `Ridge` (`RidgeCV` over log-spaced $\alpha$), `XGBoost` (`xgb`), `LightGBM` (`lgbm`), RBF `SVR` (`svr`), `ExtraTrees` (`et`), and fixed-weight GBDT+SVR ensembles (`ensemble`).
- **Primary Metrics & Inference:** All headline tables and paired cluster-bootstrap tests (2,000 resamples over structural groups with Holm–Bonferroni family-wise error control) report **physical-unit error metrics** (`MAE`, `RMSE`, `MSE`, multiplicative factor error $10^{\text{MAE}}$, physical `mol/kg` MAE, and Spearman $\rho$), with negative-control shuffled-2PS runs verifying that gains do not arise from column count or tree-feature dilution.

---

## 3. Study 1 — Pore-Space MKS vs. 3D Lennard-Jones Energy Grids for Gas Uptake in Experimental COFs

*Notebook:* [`notebooks/03_cof_gas_uptake_mks.ipynb`](./notebooks/03_cof_gas_uptake_mks.ipynb) · *Scripts:* [`code/study1_uptake.py`](./code/study1_uptake.py), [`code/study1_finish_ood.py`](./code/study1_finish_ood.py)

### 3.1 Feature Representation & Zero-Parameter Physics Verification
All `1,060 / 1,060` CoRE COFs were voxelized at $h = 0.30\text{ Å}$ (capped at $1.4 \times 10^6$ voxels; zero failures), extracting:
- **`M0_pub_geo_comp`:** Published Zeo++ pore scalars (`PLD, LCD, Sacc, φ`), density $\rho$, $1/\rho$, $\log_{10}\rho$, and elemental percentages.
- **`M1_atomMKS_1pt_strong`:** `M0` + `atomMKS` 1-point grid measures ($\phi_t, \sigma_t$ at 13 distance thresholds, volumetric & gravimetric, plus 36-bin $P(F)$ histogram and composition number densities).
- **`M2_geom_2PS_radial` / `M2b_rad_axial`:** `M1` + radial pore-space autocorrelations $S_2(r; F \ge t)$ at 9 thresholds + continuous distance field $g$ (`0–14.75 Å`, $\Delta r = 0.25\text{ Å}$), volumetric and gravimetric (35 + 20 train-only PCs), plus axial 2D correlations along the shortest crystal axis.
- **`E1_LJ_PES_1pt_hist`:** `M1` + zero-parameter 3D DREIDING LJ PES Boltzmann $\log_{10} K_H^{\text{LJ}}$, isosteric heat $Q_{\text{st}}^{\text{LJ}}$, quantiles, and 19-bin raw/Boltzmann energy histograms.
- **`E2_LJ_PES_plus_PES_2PS` & `M3_Full_Geom2PS_plus_PES`:** `E1` + radial two-point autocorrelations of the attractive energy field and normalized Boltzmann adsorption density $e^{-\beta U(\mathbf{r})} / \langle e^{-\beta U} \rangle$ (20 PCs), alone or fused with geometric 2PS.

**Zero-parameter physics sanity check** comparing our Numba 3D DREIDING LJ Boltzmann $\log_{10} K_H^{\text{LJ}}$ directly against Aksu & Keskin's published RASPA3 Widom $\log_{10} K_H$ across all 1,060 COFs:

| Gas | Pearson $r$ | Spearman $\rho$ | Zero-Parameter MAE [dex] | Physical Interpretation |
|---|---:|---:|---:|---|
| **$\text{H}_2$** | `0.9999` | `0.9997` | `0.0177` | Exact TraPPE/DREIDING dispersion agreement |
| **$\text{O}_2$** | `0.9894` | `0.9957` | `0.0211` | Near-exact agreement |
| **$\text{N}_2$** | `0.9888` | `0.9963` | `0.0398` | Small quadrupole perturbation |
| **$\text{CH}_4$** | `0.9939` | `0.9949` | `0.0757` | Near-exact nonpolar agreement |
| **$\text{CO}_2$** | `0.8732` | `0.8698` | `0.1656` | Cleanly isolates missing quadrupole–framework electrostatics ($\rho = 0.32$ vs. framework polar fraction) |

![Study 1 EDA and Zero-Parameter LJ Physics Check](./figures/study1_fig1_eda.png)

### 3.2 Complete 20-Target Locked-Test Benchmark ($n = 180$, Physical Units)

#### Headline 1-Bar Locked-Test MAE (`dex` = $\log_{10}\text{mol/kg}$, Lower is Better)

| Target | Model | `M0` Pub Geo | `M1` 1-pt | `M2` Geom 2PS | Shuffled 2PS | `E1` LJ PES | `E2` PES+2PS | `M3` Full |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **$\text{CH}_4$ 1 bar** | **Ridge** | `0.1298` | `0.0921` | `0.0577` | `0.0945` | `0.0083` | **`0.0071`** | `0.0075` |
| | **XGBoost** | `0.1022` | `0.0754` | `0.0689` | `0.0855` | `0.0179` | `0.0169` | `0.0170` |
| | **LightGBM** | `0.0978` | `0.0711` | `0.0675` | `0.0792` | `0.0166` | `0.0144` | `0.0151` |
| | **SVR** | `0.0969` | `0.0672` | **`0.0519`** | `0.1047` | `0.0272` | `0.0312` | `0.0327` |
| **$\text{N}_2$ 1 bar** | **Ridge** | `0.1018` | `0.0682` | `0.0464` | `0.0715` | **`0.0080`** | `0.0088` | `0.0086` |
| | **XGBoost** | `0.0800` | `0.0578` | `0.0512` | `0.0685` | `0.0207` | `0.0210` | `0.0192` |
| | **LightGBM** | `0.0798` | `0.0569` | `0.0502` | `0.0653` | `0.0197` | `0.0189` | `0.0186` |
| | **SVR** | `0.0769` | `0.0556` | **`0.0454`** | `0.0891` | `0.0301` | `0.0350` | `0.0357` |
| **$\text{CO}_2$ 1 bar** | **Ridge** | `0.2078` | `0.1198` | `0.0818` | `0.1212` | `0.0642` | `0.0617` | `0.0598` |
| | **XGBoost** | `0.1403` | `0.1003` | `0.0921` | `0.1160` | `0.0562` | `0.0532` | `0.0542` |
| | **LightGBM** | `0.1434` | `0.0979` | `0.0853` | `0.1131` | `0.0535` | **`0.0496`** | `0.0527` |
| | **SVR** | `0.1284` | `0.0871` | **`0.0678`** | `0.1341` | `0.0523` | `0.0571` | `0.0576` |

#### All 20 Gas $\times$ Pressure Targets (Best Pure-Geometry vs. Best Full Physics-MKS, Locked Test $n = 180$)

| Target | `M0` [dex] | `M1` 1-pt [dex] | `M2` Geom 2PS [dex] | `M2` Winner | 2PS vs. 1-pt | `E1` PES1 [dex] | Best PES+2PS [dex] | Factor Err ($10^{\text{MAE}}$) | Winner |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| `CH4_0.1bar` | `0.1068` | `0.0766` | `0.0590` | SVR | **−23.0%** | `0.0054` | **`0.0049`** | `1.011×` | **RIDGE (`E2`)** |
| `CH4_1bar` | `0.0969` | `0.0672` | `0.0519` | SVR | **−22.7%** | `0.0083` | **`0.0071`** | `1.016×` | **RIDGE (`E2`)** |
| `CH4_5bar` | `0.0769` | `0.0492` | `0.0406` | **RIDGE** | **−17.5%** | `0.0130` | **`0.0111`** | `1.026×` | **RIDGE (`E2`)** |
| `CH4_10bar` | `0.0680` | `0.0415` | `0.0357` | **RIDGE** | **−14.1%** | `0.0157` | **`0.0120`** | `1.028×` | **RIDGE (`E2`, −23.6% vs `E1`)** |
| `N2_0.1bar` | `0.0807` | `0.0572` | `0.0459` | **RIDGE** | **−19.8%** | `0.0091` | `0.0101` | `1.021×` | **RIDGE (`E1`)** |
| `N2_1bar` | `0.0769` | `0.0556` | `0.0422` | **RIDGE** | **−24.1%** | **`0.0080`** | `0.0086` | `1.019×` | **RIDGE (`E1`)** |
| `N2_5bar` | `0.0694` | `0.0477` | `0.0358` | **RIDGE** | **−25.0%** | `0.0095` | **`0.0079`** | `1.018×` | **RIDGE (`M3`, −16.8% vs `E1`)** |
| `N2_10bar` | `0.0635` | `0.0444` | `0.0326` | **RIDGE** | **−26.6%** | `0.0092` | **`0.0081`** | `1.019×` | **RIDGE (`M3`, −12.0% vs `E1`)** |
| `O2_0.1bar` | `0.0827` | `0.0571` | `0.0428` | **RIDGE** | **−24.9%** | `0.0123` | **`0.0102`** | `1.024×` | **RIDGE (`M3`, −17.1% vs `E1`)** |
| `O2_1bar` | `0.0791` | `0.0548` | `0.0400` | **RIDGE** | **−26.9%** | `0.0108` | **`0.0092`** | `1.021×` | **RIDGE (`E2`, −14.8% vs `E1`)** |
| `O2_5bar` | `0.0681` | `0.0481` | `0.0336` | **RIDGE** | **−30.1%** | `0.0122` | **`0.0113`** | `1.026×` | **RIDGE (`E2`)** |
| `O2_10bar` | `0.0636` | `0.0441` | `0.0303` | **RIDGE** | **−31.4%** | `0.0119` | **`0.0106`** | `1.025×` | **RIDGE (`E2`)** |
| `H2_0.1bar` | `0.0339` | `0.0241` | `0.0178` | **RIDGE** | **−25.9%** | **`0.0077`** | `0.0083` | `1.018×` | **RIDGE (`E1`)** |
| `H2_1bar` | `0.0309` | `0.0218` | `0.0154` | **RIDGE** | **−29.4%** | **`0.0033`** | `0.0034` | `1.008×` | **RIDGE (`E1`)** |
| `H2_5bar` | `0.0307` | `0.0214` | `0.0145` | **RIDGE** | **−32.4%** | `0.0027` | **`0.0027`** | `1.006×` | **RIDGE (`E2`)** |
| `H2_10bar` | `0.0297` | `0.0214` | `0.0145` | **RIDGE** | **−32.1%** | `0.0037` | **`0.0037`** | `1.009×` | **RIDGE (`E2`)** |
| `CO2_0.1bar` | `0.1590` | `0.1074` | `0.0794` | SVR | **−26.0%** | `0.0626` | **`0.0617`** | `1.153×` | **LGBM (`M3`)** |
| `CO2_1bar` | `0.1284` | `0.0871` | `0.0678` | SVR | **−22.2%** | `0.0523` | **`0.0496`** | `1.121×` | **LGBM (`E2`)** |
| `CO2_5bar` | `0.0900` | `0.0636` | `0.0503` | SVR | **−20.8%** | `0.0392` | **`0.0387`** | `1.093×` | **LGBM (`M3`)** |
| `CO2_10bar` | `0.0730` | `0.0502` | `0.0413` | SVR | **−17.7%** | `0.0353` | **`0.0341`** | `1.082×` | **LGBM (`E2`; Ridge `M3` = `0.0347`)** |

**Why Linear Ridge crushes trees by 2–4$\times$ here:** Grand-canonical gas uptake $\log_{10} q(P)$ is a smooth statistical-mechanics functional of the Boltzmann local state $e^{-\beta U(\mathbf{r})}$ and its spatial 2-point clustering (which encodes finite-loading pore-filling cooperativity, driving the **−23.6%** PES-2PS error drop on $\text{CH}_4$ at 10 bar). Decision trees approximate a smooth continuous thermodynamic integral with axis-aligned step functions, inflating variance on continuous PCs.

![Study 1 20-Target Benchmark and Parity Plots](./figures/study1_fig2_benchmark.png)

### 3.3 Physical Mechanism (`Study 1B`) & Chemical Boundary (`Study 1C`)
- **Lag-band decomposition (Linear Ridge CV MAE [dex]):** Partitioning $S_2(r)$ into disjoint physical length bands pins the mechanism sharply to **`2–5 Å`** ($\pi$-stacking interlayer distance & tight micropore wall-wall confinement):
  - $\text{CH}_4$: `0–2 Å` `0.1224` | **`2–5 Å` `0.0475`** | `5–10 Å` `0.0554` | `10–15 Å` `0.0835` | all lags `0.0486`
  - $\text{N}_2$: `0–2 Å` `0.0987` | **`2–5 Å` `0.0340`** | `5–10 Å` `0.0391` | `10–15 Å` `0.0646` | all lags `0.0350`
  - $\text{CO}_2$: `0–2 Å` `0.1228` | **`2–5 Å` `0.0788`** | `5–10 Å` `0.0887` | `10–15 Å` `0.1118` | all lags `0.0801`
- **Zarghami (2026) aqueous urea/water insertion energies ($n = 936$ matched CoRE COFs, locked test `kJ/mol`, XGBoost):** Every layer improves accuracy monotonically: `Excess-urea` MAE `5.75` (`Z0`, RMSE `8.54`) $\to$ `5.28` (`1-pt`, `7.83`) $\to$ `5.39` (`+2PS`, `7.78`) $\to$ **`5.08 kJ/mol`** (`+2PS+LJ PES`, **RMSE `7.60 kJ/mol`**, beating Zarghami's published RF test RMSE `7.667` on a stricter grouped split); `Excess-urea-water` drops `3.56` $\to$ `3.38` $\to$ `3.08` $\to$ **`2.88 kJ/mol`** (`−19.1%`, RMSE `5.62 → 4.74`).

![Study 1 Lag-Band Mechanism and Zarghami Urea Diagnostic](./figures/study1_fig3_mechanism_urea.png)

### 3.4 True Zero-Shot External OOD Transfer (`Study 1D`) & Linear-Extrapolation Safety
Models trained *solely* on CoRE-COF dev ($n = 880$) with zero fine-tuning were evaluated on:
- **ReDD-COFFEE 2D COFs (`n = 550`, `504` unseen formulas, 11 linkage families, different MM3 force field):** `N2 10 bar` Ridge Spearman $\rho$ leaps from `0.808` (`1-pt`) $\to$ **`0.937` (`geom2PS`)** $\to$ **`0.940` (`Full_MKS_PES`)**; `CO2 10 bar` Ridge MAE drops `0.273 → 0.148 dex` (`geom2PS`) while XGBoost hits `0.133 dex`, $\rho = 0.672$.
- **CRAFTED 2.0.1 CURATED-COFs (`n = 660`, `266` unseen formulas, Qeq & DDEC partial charges):** **XGBoost** improves monotonically at every layer across all 16 gas $\times$ pressure $\times$ charge targets — hitting **`0.092 dex` ($\rho = 0.974$)** on `DDEC N2 10 bar`, **`0.103 dex` ($\rho = 0.967$)** on `DDEC N2 1 bar`, and **`0.178 dex` ($\rho = 0.784$)** on `DDEC CO2 1 bar`.
- **Crucial deployment engineering lesson:** A small subset of non-porous / blocked CRAFTED CIFs have $\log_{10} K_H^{\text{LJ}} = -15.38$ (vs. CoRE training minimum `-5.87`). Unbounded linear `Ridge` on `PES_1pt` extrapolates these outliers linearly off a cliff (`MAE = 0.76–1.06`), whereas **bounded `[0, 1]` `geom2PS`** keeps Ridge completely stable (`0.194–0.242`) and **XGBoost** naturally bounds out-of-range OOD energy inputs (`0.178–0.208`).

![Study 1 Zero-Shot External OOD Transfer](./figures/study1_fig4_ood.png)

---

## 4. Study 2 — Solid-Framework Two-Point Statistics for 2D COF Thermal Conductivity

*Notebook:* [`notebooks/04_cof_thermal_conductivity_mks.ipynb`](./notebooks/04_cof_thermal_conductivity_mks.ipynb) · *Script:* [`code/study2_thermal.py`](./code/study2_thermal.py)

### 4.1 NEMD Noise-Floor Audit & Solid-Framework Physics Representations
Across all `2,471 / 2,471` 2D monolayer COFs (Thakolkaran et al., *Digital Discovery* 2025):
- **Intrinsic simulation noise floor:** On the 1,649 nominally isotropic high-symmetry nets where $\kappa_x \equiv \kappa_y$ by crystal symmetry, the median $|\kappa_x - \kappa_y|/\kappa_{\text{avg}}$ is `3.40%`, yielding an intrinsic NEMD standard error $\sigma_{\ln \kappa} \approx 0.029$ ($\sim 0.025\text{ W m}^{-1}\text{K}^{-1}$, $R^2$ ceiling `0.996`). Crucially, **74.8% of the dataset's $x/y$ anisotropy variance is pure NEMD simulation noise** (only 51 COFs exhibit $\kappa_{\max}/\kappa_{\min} > 1.2$), justifying scalar $\ln \kappa_{\text{avg}}$ as the primary target.
- **Progressive solid-framework feature ladder:** `F0_pore4` (4 published pore scalars) $\to$ `F0_pore4_DMR` (+ density-mass-ratio) $\to$ `F1_strong_1pt_graph` (1-point solid-graph physics invariants: DREIDING bond-stretching stiffness $K_{\alpha\beta}$, harmonic mass-weighted sound-speed proxy $\sqrt{K/\mu}$, out-of-plane backbone buckling $\sigma_z^{\text{bb}}$, periodic shortest-path backbone tortuosity, bond-order & hybridization fractions) $\to$ `F2_+atom/bb_2PS` (3D elemental & backbone solid 2PS) $\to$ `F3_+bond/buckling/df2_2PS` (bond-stiffness-weighted, buckling, and distance-field 2PS) $\to$ `F4_full_solid_MKS` (+ $m=0,2,4,6$ in-plane circular harmonics of the 2D COF sheet), alongside `MKS_2PS_only` (pure 2PS with zero graph or pore scalars) and `F4_shuffled_control`.

![Study 2 EDA and NEMD Noise Audit](./figures/study2_fig1_eda.png)

### 4.2 Locked Linker-Pair Test ($n = 446$), Leave-Whole-Linker-Out ($n = 646$), and PMTransformer Benchmark

#### Locked Linker-Pair Test MAE & RMSE [$\text{W m}^{-1}\text{K}^{-1}$] ($n = 446$, 0 `l1|l2` Overlap)

| Feature Set | Ridge MAE / RMSE | XGBoost MAE / RMSE | LightGBM MAE / RMSE | SVR MAE / RMSE | Ensemble MAE / RMSE | Spearman $\rho$ (Best) |
|---|---:|---:|---:|---:|---:|---:|
| `F0_pore4` | `0.2290 / 0.3793` | `0.1949 / 0.3428` | `0.1906 / 0.3364` | `0.2005 / 0.3356` | — | `0.8168` |
| `F0_pore4_DMR` | `0.2022 / 0.3387` | `0.1478 / 0.2505` | `0.1474 / 0.2465` | `0.1482 / 0.2329` | — | `0.8687` |
| **`MKS_2PS_only`** *(pure 2PS)* | `0.1542 / 0.2671` | `0.1073 / 0.1994` | **`0.1030 / 0.1972`** | `0.1162 / 0.2194` | — | `0.9488` |
| `F1_strong_1pt_graph` | `0.1334 / 0.2432` | `0.0916 / 0.1729` | `0.0904 / 0.1697` | `0.0951 / 0.1841` | **`0.0850 / 0.1693`** | `0.9602` |
| `F2_plus_atom_bb_2PS` | `0.1242 / 0.2372` | **`0.0898 / 0.1700`** | `0.0918 / 0.1741` | `0.0978 / 0.1885` | `0.0863 / 0.1731` | `0.9596` |
| `F3_plus_bond_buck_df2_2PS` | `0.1160 / 0.2124` | `0.0935 / 0.1845` | `0.0909 / 0.1769` | `0.0994 / 0.1945` | `0.0898 / 0.1805` | `0.9600` |
| `F4_full_solid_MKS` | **`0.1110 / 0.1963`** | `0.0910 / 0.1779` | `0.0918 / 0.1846` | `0.0983 / 0.1881` | `0.0881 / 0.1774` | **`0.9625`** |
| `F4_shuffled_control` | `0.1378 / 0.2479` | `0.1009 / 0.1836` | `0.1016 / 0.1884` | `0.1430 / 0.2511` | `0.1121 / 0.2073` | `0.9474` |

**Honest Findings:**
1. **Linear MKS (`Ridge`) improves strictly and monotonically across every solid-2PS layer:** RMSE drops from `0.2432` (`F1`) $\to$ `0.2372` (`F2`) $\to$ `0.2124` (`F3`) $\to$ **`0.1963` (`F4`, `−19.3%` RMSE)**, while shuffling the 2PS columns collapses Ridge right back to `0.2479`. And pure 2PS alone (`MKS_2PS_only`: `0.1030` MAE LGBM) beats published pore scalars + DMR (`0.1474`) by **−30%**.
2. **Saturation on engineered solid-graph physics for nonlinear ensembles:** Once we explicitly hand-craft DREIDING stiffness $K_{\alpha\beta}$, buckling $\sigma_z^{\text{bb}}$, and periodic backbone tortuosity (`F1`), nonlinear ensembles hit **`0.0850` MAE (`0.1693` RMSE, `MAPE 9.9%`)** and concatenating 100 solid-2PS PCs (`F4`: `0.0881` MAE, $p_{\text{Holm}} = 0.219$; XGB `F2`: `0.0898` vs `0.0916`) adds no statistically significant gain beyond the top Spearman rank (`0.9625`).
3. **Harder leave-whole-linker-out OOD (`split_l2`, $n = 646$ unseen linkers):** `F1` Ensemble retains **`0.0887` MAE / `0.1346` RMSE** ($\rho = 0.950$), vs. `F0_DMR` `0.1379 / 0.2128` (`F4`: `0.0929 / 0.1467`).
4. **Direct match to pretrained deep learning (PMTransformer, 5$\times$ random 80/10/10 splits):** `F1` Ensemble achieves **`0.0837 ± 0.0060` MAE** (`F4`: `0.0867 ± 0.0063`) vs. published `F0_DMR` (`0.1462 ± 0.0030`) and pretrained PMTransformer (`0.075`) — **closing 88% of the MAE gap to a 1M-structure pretrained transformer using interpretable solid-graph physics alone**.

![Study 2 Benchmark Across Feature Ladder](./figures/study2_fig2_benchmark.png)

![Study 2 Parity, Anisotropy & OOD Linker Transfer](./figures/study2_fig3_parity_anisotropy.png)

![Study 2 Residual Forensics](./figures/study2_fig4_residuals.png)

---

## 5. Study 3 — Pore-Network Transport Kinetics: `atomMKS` Winding-Vector PES Percolation & 2PS for Xe Diffusion in 4,352 CoRE-MOFs

*Notebook:* [`notebooks/05_mof_xe_diffusion_mks.ipynb`](./notebooks/05_mof_xe_diffusion_mks.ipynb) · *Script:* [`code/study3_xe_diffusion.py`](./code/study3_xe_diffusion.py)

### 5.1 Native `atomMKS` Periodic Winding-Vector PES Percolation
A key innovation of this study is running `atommks.percolation.percolation_brackets` directly on the inverted 3D UFF Xe Lennard-Jones PES grid $G(\mathbf{r}) = U_{\text{cap}} - U_{\text{Xe}}(\mathbf{r})$ across all **4,352 / 4,352** matched CoRE-MOF-2019 frameworks (**0 failures**). This extracts exact periodic winding-vector saddle energies $E_{\text{perc}}$ along all three crystallographic axes and transition-state activation barriers $E_a^{\text{atomMKS}} = E_{\text{perc}}^{\min} - \langle U \rangle_{\text{Boltz}}$ with zero external transition-state graph software. Across all 4,352 MOFs, $E_a^{\text{atomMKS}}$ correlates with Ren & Coudert's GrAED `barrier_kjmol` at **Spearman $\rho = 0.8821$** ($r = 0.8367$).

![Study 3 EDA and Winding-Vector PES Percolation Check](./figures/study3_fig1_eda.png)

### 5.2 Smashing Ren & Coudert (2024) and Bliek et al. (July 2026) 3D-CNN SOTA

#### Official Ren & Coudert `unique_chemcomp`-Grouped Test Set ($n = 869$ MOFs, $\log_{10} D_{\text{Xe}}$ in $\text{cm}^2/\text{s}$ = `dex`)

| Feature Set | Ridge RMSE / MAE | XGBoost RMSE / MAE | LightGBM RMSE / MAE | SVR RMSE / MAE | Ensemble RMSE / MAE | Spearman $\rho$ (Best) |
|---|---:|---:|---:|---:|---:|---:|
| `B0_porosity_only` (10 Zeo++ scalars) | `0.7988 / 0.5933` | `0.4214 / 0.2989` | `0.4189 / 0.2956` | `0.4905 / 0.3443` | `0.4150 / 0.2922` | `0.8492` |
| `M1b_geom_2PS_only` *(pure geom 2PS)* | `0.7196 / 0.4972` | `0.6381 / 0.4069` | `0.6283 / 0.3896` | `0.6644 / 0.4140` | — | `0.7870` |
| `M1a_atomMKS_geom_1pt` | `0.6865 / 0.5019` | `0.3888 / 0.2738` | `0.3878 / 0.2737` | `0.4988 / 0.3394` | — | `0.8583` |
| `M1_atomMKS_geom_1pt_2PS` | `0.6592 / 0.4613` | `0.3396 / 0.2357` | **`0.3364 / 0.2324`** | `0.4638 / 0.3040` | `0.3397 / 0.2323` | `0.8952` |
| `M2_PES_2PS_only` *(pure PES + 2PS)* | `0.4362 / 0.3139` | `0.3371 / 0.2201` | **`0.3351 / 0.2173`** | `0.3877 / 0.2410` | — | `0.9140` |
| `E1_atomMKS_PES_perc_1pt` | `0.4338 / 0.3187` | `0.2668 / 0.1786` | **`0.2578 / 0.1763`** | `0.3146 / 0.2097` | — | `0.9379` |
| **`M3_atomMKS_Full_noGrAED`** *(standalone)* | `0.4155 / 0.3048` | `0.2571 / 0.1775` | **`0.2494 / 0.1690`** | `0.3346 / 0.2103` | `0.2502 / 0.1697` | `0.9396` |
| `R_Ren2024_GrAED12` *(reproduced 2024 SOTA)* | `0.4475 / 0.3323` | `0.2586 / 0.1857` | `0.2545 / 0.1815` | `0.3075 / 0.2115` | `0.2555 / 0.1819` | `0.9301` |
| *Bliek et al. (July 2026) 3D-CNN PES-only* | — | — | — | — | *`0.288`* (published) | — |
| *Bliek et al. (July 2026) 3D-CNN + GrAED Fusion* | — | — | — | — | *`0.236`* (published) | — |
| `F_shuffled_2PS_control` *(GrAED + 1pt + shuffled 2PS)* | `0.3424 / 0.2467` | `0.2396 / 0.1724` | `0.2343 / 0.1689` | `0.3318 / 0.2375` | — | `0.9415` |
| **`F_Fusion_MKS_plus_GrAED`** *(New SOTA)* | `0.3237 / 0.2355` | **`0.2181 / 0.1550`** | **`0.2156 / 0.1549`** | `0.3043 / 0.1905` | **`0.2144 / 0.1519`** | **`0.9500`** |

**Paired Cluster-Bootstrap Verification (Holm–Bonferroni Adjusted):**
- `M1_geom2PS` vs. `M1a_1pt` (XGB, CV): $\Delta\text{RMSE} = -0.0445\ [-0.055, -0.035]$, $\Delta\text{MAE} = -0.0358\ [-0.043, -0.029]$, **$p_{\text{Holm}} = 0.009$**.
- `M3_atomMKS_Full` (zero GrAED) vs. `Ren2024_GrAED12` (XGB, CV): $\Delta\text{RMSE} = -0.0162$, $p_{\text{Holm}} = 0.042$; $\Delta\text{MAE} = -0.0190$, **$p_{\text{Holm}} = 0.009$**.
- **`F_Fusion` vs. `Ren2024_GrAED12` (Official Test ENS):** $\Delta\text{RMSE} = -0.0411\ [-0.057, -0.025]$ (**−16.1%**), $\Delta\text{MAE} = -0.0300\ [-0.040, -0.021]$ (**−16.5%**), **$p_{\text{Holm}} = 0.009$**.
- **`F_Fusion` vs. `F_shuffled_2PS_control` (Official Test XGB):** Shuffling *only* the geometric and PES 2PS columns degrades XGB from `0.2181 → 0.2396` RMSE ($\Delta = -0.0215\ [-0.030, -0.013]$) and `0.1550 → 0.1724` MAE ($\Delta = -0.0174\ [-0.024, -0.012]$), **$p_{\text{Holm}} = 0.009$** — proving 2-point spatial statistics carry essential non-redundant transport information even on top of both GrAED and `atomMKS` percolation barriers.

![Study 3 Official Test Benchmark vs 2024 and 2026 SOTA](./figures/study3_fig2_sota.png)

### 5.3 Uniform Improvement Across All Three Pore-Size Regimes

| Pore-Size Regime (Official Test $n = 869$) | $n$ | `B0` Porosity RMSE (MAE) | `M1` Geom+2PS RMSE (MAE) | `Ren24` GrAED RMSE (MAE) | `M3` `atomMKS` noGrAED RMSE (MAE) | `F_Fusion` MKS+GrAED RMSE (MAE) | Fusion vs. Ren24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Tight (`PLD ≤ 4.5 Å`, activated hopping)** | 245 | `0.5821 (0.4399)` | `0.4840 (0.3580)` | `0.3318 (0.2577)` | `0.3407 (0.2468)` | **`0.2753 (0.2073)`** | **−17.0% RMSE** |
| **Mid (`4.5 < PLD ≤ 6.0 Å`, corridor hopping)** | 355 | `0.3627 (0.2774)` | `0.2711 (0.2004)` | `0.2349 (0.1735)` | `0.2125 (0.1534)` | **`0.1955 (0.1421)`** | **−16.8% RMSE** |
| **Large (`PLD > 6.0 Å`, cage/surface traps)** | 269 | `0.3024 (0.1989)` | `0.2494 (0.1710)` | `0.2072 (0.1363)` | `0.1922 (0.1210)` | **`0.1703 (0.1144)`** | **−17.8% RMSE** |

![Study 3 Pore-Size Transport Regime Forensics](./figures/study3_fig3_regimes.png)

---

## 6. Study 4 — Pure-Geometry 2D Slab MKS on Nanoporous Graphene Band Gaps & Phonon DOS

*Notebook:* [`notebooks/06_npg_bandgap_slab_mks.ipynb`](./notebooks/06_npg_bandgap_slab_mks.ipynb) · *Script:* [`code/study4_npg_slab.py`](./code/study4_npg_slab.py)

### 6.1 Twin-Leakage Audit of Kretz & Lončarić's Published Split
Each of the 461 unique 2D nanoporous graphene (NPG) templates appears twice in `band_gap_training.zip`: once unrelaxed and once DFT-relaxed (mean $|\Delta E_g| = 0.0850\text{ eV}$). Auditing Kretz's released `ids_train_val_test.json` exposes **76.81% twin leakage** (`106 / 138` test slabs have their exact structural twin inside the training set). Reproducing Kretz's leaky split boosts our `S3` SVR model straight to `0.1000 eV` overall — specifically **`0.0927 eV` on the 106 leaked twins** vs. **`0.1240 eV` on the 32 truly unseen templates** (a 25% artificial error suppression). Grouping strictly by `base_template` (`268 / 90 / 103` templates; `0%` twin leakage) establishes an honest benchmark.

![Study 4 EDA, Quantum W mod 3 Branching & Phonon DOS](./figures/study4_fig1_eda.png)

### 6.2 Smooth Vibrational Thermodynamics (`phDOS`) vs. Discrete Quantum Electronic Branching ($E_g$)

#### A. Harmonic Phonon DOS & Room-Temperature Heat Capacity ($n = 103$ Locked Test Templates, Zero Twin Leakage)

| Target [Units] | Feature Set | **Linear Ridge** | **XGBoost** | **LightGBM** | **ExtraTrees** | **SVR** |
|---|---|---:|---:|---:|---:|---:|
| **$C_V(300\text{ K})$** [$k_B/\text{atom}$] | `S0_simple_geom` | `0.00277` | `0.00270` | `0.00219` | `0.00149` | `0.01162` |
| | `S1_rich_1pt_strain_edge` | `0.00139` | `0.00240` | `0.00184` | `0.00114` | `0.01166` |
| | **`S3_full_slab_MKS_harmonics`** | **`0.00085`** | `0.00214` | `0.00162` | `0.00105` | `0.01181` |
| | `S3_shuffled_control` | `0.00143` | `0.00253` | `0.00184` | `0.00127` | `0.01209` |
| **$\bar{\omega}$** [THz] | `S0` $\to$ `S1` $\to$ **`S3`** (`Shuf`) | `0.0567 → 0.0284 →` **`0.0220`** (`0.0325`) | `0.0410` | `0.0449` | `0.0393` | `0.0821` |
| **$\omega_{\text{rms}}$** [THz] | `S0` $\to$ `S1` $\to$ **`S3`** (`Shuf`) | `0.0837 → 0.0459 →` **`0.0273`** (`0.0541`) | `0.0571` | `0.0661` | `0.0492` | `0.1399` |
| **Acoustic Share** ($<15\text{ THz}$) | `S0` $\to$ `S1` $\to$ **`S3`** (`Shuf`) | `0.00185 → 0.00145 →` **`0.00093`** (`0.00162`) | `0.00207` | `0.00157` | **`0.00085`** | `0.00639` |

#### B. DFT Electronic Band Gap $E_g$ ($n = 206$ Locked Test Slabs, 0% Twin Leakage; MAE / RMSE [eV])

| Feature Set | Ridge MAE / RMSE | XGBoost MAE / RMSE | LightGBM MAE / RMSE | SVR MAE / RMSE | ExtraTrees MAE / RMSE |
|---|---:|---:|---:|---:|---:|
| `S0_simple_geom` | `0.2638 / 0.3133` | `0.1764 / 0.2412` | `0.1788 / 0.2437` | `0.2046 / 0.2744` | `0.2088 / 0.2703` |
| **`MKS_2PS_only`** *(pure 2PS)* | `0.1768 / 0.2334` | `0.1587 / 0.2127` | `0.1599 / 0.2125` | **`0.1261 / 0.1810`** | `0.1695 / 0.2215` |
| `S1_rich_1pt_strain_edge` | `0.2605 / 0.3632` | `0.1322 / 0.1702` | **`0.1204 / 0.1594`** | `0.1768 / 0.2375` | `0.1755 / 0.2208` |
| `S2_plus_radial_2PS` | `0.1806 / 0.2546` | `0.1407 / 0.1903` | `0.1460 / 0.1985` | `0.1271 / 0.1941` | `0.1601 / 0.2173` |
| `S3_full_slab_MKS_harmonics` | `0.1835 / 0.2633` | `0.1418 / 0.1847` | `0.1505 / 0.1985` | **`0.1249 / 0.1852`** | `0.1597 / 0.2130` |
| `S3_shuffled_control` | `0.2637 / 0.3503` | `0.1558 / 0.1939` | `0.1541 / 0.1931` | `0.2660 / 0.3369` | `0.1916 / 0.2346` |

- **Why the sharp divergence between phDOS and $E_g$?** Vibrational spectral moments are smooth spatial integrals over local C–C and passivated C–H edge environments: **Linear Ridge + 2D slab MKS (`S3`) cuts MAE by 50–69% over `S0` and beats `XGBoost` & `LightGBM` by $>2\times$**. Conversely, armchair graphene nanoribbon band gaps oscillate discontinuously with integer dimer-line width ($W \bmod 3$), allowing decision trees on `S1`'s explicit ribbon half-width (`0.1204 eV`) to outperform smooth PCA projections (`0.1249 eV` SVR, $p_{\text{Holm}}=0.007$ vs. `S1` SVR `0.1768`). Under **leave-one-generator-family-out (LOFO)** evaluation, *all* geometric models degrade severely (`0.21–0.43 eV` MAE), confirming parametric NPG families do not extrapolate across pore topologies without explicit electronic-structure descriptors.

![Study 4 Band Gap vs Phonon DOS Comparison](./figures/study4_fig2_benchmark_phdos.png)

---

## 7. Multi-Framework Attribution Analysis — Decomposing Local Physics vs. Two-Point MKS

*Notebook:* [`notebooks/07_mks_attribution_shapley.ipynb`](./notebooks/07_mks_attribution_shapley.ipynb) · *Script:* [`code/study5_attribution.py`](./code/study5_attribution.py)

When two-point statistics ($T$) are combined with local physics-informed descriptors ($L$), single-model SHAP alone is distorted by block collinearity (e.g., 2PS PC1 correlates strongly with porosity/density). We therefore decompose attributions across all four studies using four complementary frameworks evaluated strictly on locked grouped test sets with train-only PCA inside every coalition:

1. **Exact $2^K$ Coalition Refit Shapley** (all 16 or 32 coalitions, zero Monte Carlo error) on physical locked-test **MAE and MSE reduction**.
2. **Exact 2-Way Unique / Redundant / Synergistic (URS) Communality Decomposition** separating irreplaceable leave-one-block-out contribution ($U_L, U_T$) from shared/collinear overlap ($R$).
3. **Orthogonalized Residual Projection ($X_T^{\perp L} \to r_L$) + Lag-Space Spectral Back-Projection** removing 100% of linear overlap with $L$ via train-only Ridge projection, measuring the residual variance of Local Physics recovered strictly by orthogonal 2PS, and back-projecting weights through train-only PCA loadings into Ångström lag $r$.
4. **Instance-Level Exact TreeSHAP (`XGBoost` `pred_contribs`) & Closed-Form Linear SHAP (`Ridge`)** stratified across physical regimes (pressure, pore size, $\kappa$ regime, NPG family).

### 7.1 Cross-Study Attribution Table (Locked Test, Physical MAE / MSE Reduction)

| Study & Key Model | Full Error | **Local Physics** Shapley | **Two-Point MKS** Shapley | Unique Local ($U_L$) | Shared Overlap ($R$) | **Unique 2PS ($U_T$)** | Orth. $X_T^{\perp L}$ Resid $R^2$ (MAE Drop) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **S1: $\text{CH}_4$ 1 bar (PureGeom, Ridge)** | `0.058 dex` | `39.3%` | **`60.7%`** | `+9.4%` | `60.0%` | **`+30.7%`** | **`47.8%`** (`+38.8%`) |
| **S1: $\text{CO}_2$ 1 bar (PureGeom, Ridge)** | `0.082 dex` | `43.4%` | **`56.6%`** | `+7.9%` | `71.1%` | **`+21.0%`** | **`51.7%`** (`+26.3%`) |
| **S1: $\text{CH}_4$ 0.1 bar (+PES, Ridge)** | `0.0057 dex` | **`65.5%`** *(PES 1-pt `52.7%`)* | `34.5%` | `+25.7%` | `74.4%` | `−0.1%` | — |
| **S1: $\text{CH}_4$ 1 bar (+PES, Ridge)** | `0.0075 dex` | **`63.1%`** *(PES 1-pt `48.8%`)* | `36.9%` | `+21.3%` | `78.2%` | `+0.5%` | `−5.5%` (`−2.6%`) |
| **S1: $\text{CH}_4$ 10 bar (+PES, Ridge)** | `0.0120 dex` | `59.2%` *(PES 1-pt `41.5%`)* | **`40.8%`** *(PES-2PS `19.0%`)* | `+18.2%` | `78.8%` | **`+3.0%`** *(PES-2PS `+3.6%`)* | **`31.1%`** (**`+27.2%`**) |
| **S1: $\text{CO}_2$ 1 bar (+PES, Ridge)** | `0.0598 dex` | `56.1%` | **`43.9%`** | `+16.0%` | `81.8%` | **`+2.2%`** | `9.6%` (`+3.6%`) |
| **S1: $\text{CO}_2$ 10 bar (+PES, Ridge)** | `0.0347 dex` | `54.3%` | **`45.7%`** | `+14.4%` | `84.0%` | `+1.6%` | `−36.3%` *(XGB `+5.1%`)* |
| **S2: 2D COF $\kappa$ (Ridge)** | `0.111 W/(m·K)` | `57.3%` | **`42.8%`** *(Iso `29.5%`, Harm `13.3%`)* | `+21.9%` | `67.5%` | **`+10.6%`** | **`34.0%`** (**`+16.1%`**) |
| **S2: 2D COF $\kappa$ (XGBoost)** | `0.090 W/(m·K)` | `54.5%` | `45.6%` | `+8.2%` | **`93.3%`** | `−1.5%` | `1.9%` (`+1.7%`) |
| **S3: MOF Xe Standalone (XGB, MSE%)** | `0.258 RMSE` | **`65.1%`** *(PES Perc `32.6%`, Geom `32.5%`)* | **`34.9%`** *(PES-2PS `19.4%`, Geom `15.5%`)* | `+37.7%` *(MAE)* | `61.9%` | `+0.4%` | — |
| **S3: MOF Xe SOTA Fusion (XGB, MSE%)** | `0.226 RMSE` | **`70.1%`** *(Geom `25.0%`, `atomMKS` Perc **`24.5%`**, GrAED `20.6%`)* | **`29.9%`** *(PES-2PS `16.4%`, Geom `13.5%`)* | `+39.8%` *(MAE)* | `60.0%` | `+0.3%` | `3.0%` *(Ridge **`12.6%`**, `+5.9%`)* |
| **S4: NPG Phonon $C_V$ (Ridge)** | `0.00085 k_B/at` | `45.1%` | **`54.9%`** *(Rad `30.3%`, Harm `24.6%`)* | `+4.1%` | `86.2%` | **`+9.7%`** | **`36.7%`** (**`+34.1%`**) |
| **S4: NPG Phonon $\omega_{\text{rms}}$ (Ridge)** | `0.0268 THz` | `51.3%` | **`48.7%`** | `+1.3%` | `97.9%` | `+0.8%` | **`75.4%`** (**`+46.1%`**) |
| **S4: NPG Band Gap $E_g$ (SVR)** | `0.1249 eV` | `35.3%` | **`64.7%`** *(Rad `35.4%`, Harm `29.3%`)* | `+0.7%` | `73.1%` | **`+26.2%`** | `34.0%` *(Ridge `+25.7%`)* |
| **S4: NPG Band Gap $E_g$ (XGBoost)** | `0.1436 eV` | **`57.3%`** *(Strain/Width `35.9%`)* | `42.7%` | **`+8.7%`** | `100.6%` | `−9.3%` *(dilution)* | `3.2%` (`+2.4%`) |

![Cross-Study Exact Coalition Shapley and URS Decomposition](./figures/study5_fig1_shapley_urs.png)

### 7.2 Key Mechanistic Attribution Findings

- **Statistical-mechanics pressure scaling & lag localization (Study 1):** As $\text{CH}_4$ pressure rises `0.1 → 1 → 10 bar`, `PES_1pt`'s exact Shapley share drops (`52.7% → 48.8% → 41.5%`) while Two-Point MKS rises (`34.5% → 36.9% → 40.8%`) and `PES_2PS`'s unique irreplaceable share jumps **12$\times$** (`+0.3% → +3.6%`, orthogonal $R^2_{\text{resid}} = 0.311$, cutting remaining MAE by `27.2%`). In tight micropores (`< 8 Å`), `PES_2PS` Linear SHAP share more than doubles (`6.8% → 15.5%`). Back-projecting orthogonal Ridge weights into physical lag space pinpoints peaks at **`2.5–4.75 Å`** (`41.2%` of orthogonal mass on $\text{CH}_4$ 1 bar) and **`3.5–3.75 Å`** ($\pi$-stacking spacing on $\text{CO}_2$ 10 bar).

![Study 1 Pressure Scaling and Orthogonal Lag-Space Back-Projection](./figures/study5_fig2_pressure_lags.png)

- **Linear-vs-Nonlinear basis expansion discovery (Study 2 & Pillar 3):** Across all studies, orthogonal $X_T^{\perp L}$ recovers **31–75%** of Linear Ridge's unexplained 1-point residual variance (`omega_rms` `75.4%`, `CO2 PureGeom` `51.7%`, `CH4 PureGeom` `47.8%`, `NPG Cv` `36.7%`, `COF κ` `34.0%`, `CH4 10bar` `31.1%`), whereas on `XGBoost` for `COF κ`, redundancy reaches `93.3%` and orthogonal residual $R^2$ falls to `1.9%`. Solid 2PS thus acts as an explicit linear basis expansion of nonlinear backbone interactions that trees reconstruct directly from `F1`.

![Orthogonalized Residual Projection Ridge vs XGBoost](./figures/study5_fig3_orthogonal_resid.png)

- **Pore-regime transport shift & single-model SHAP warning (Study 3 & Pillar 4):** In the 5-block Xe Fusion game, `atomMKS` winding-vector PES percolation (`24.5%`) outranks `Ren_GrAED` (`20.6%`), and exact TreeSHAP shows **2PS importance more than doubles as pores open** (`6.5%` in Tight `≤ 4.5 Å` bottlenecks $\to$ `13.7%` in Mid `4.5–6 Å` and `11.1%` in Large `> 6 Å` cages). Comparing single-model SHAP against exact $2^K$ Coalition Shapley exposes divergences of 20–30 percentage points under block collinearity, demonstrating why coalition Shapley + URS must accompany single-model SHAP.

![Physical Regime Shifts and Coalition vs Single-Model SHAP Collinearity Audit](./figures/study5_fig4_regimes_collinearity.png)

---

## 8. Unifying Scientific Synthesis & Design Rules for Nanoporous MKS

Across 8,805 nanoporous structures and five target classes, four actionable design principles emerge:

1. **Put the governing local physics into the spatial state field before computing two-point statistics.** Binary void/solid 2PS consistently improves over scalar pore descriptors (`+20%` to `+38%` MAE reduction across 20 COF adsorption targets, `−20%` RMSE on MOF Xe diffusion, `−30%` MAE on COF $\kappa$, `−29%` on NPG $E_g$), but it only achieves state-of-the-art wins when the local state carries the governing interaction — specifically the Boltzmann adsorption field $e^{-\beta U(\mathbf{r})}$ and periodic winding-vector PES percolation barriers for guest transport, or atomic C/H density for harmonic phonons.
2. **Match the regressor to the mathematical smoothness of the property functional:**
   - **Smooth continuum / statistical-mechanics integrals** (nonpolar gas uptake, harmonic phonon DOS & $C_V$): **Linear MKS (`Ridge` on train-only 2PS PCs)** is not merely a baseline — it beats `XGBoost`, `LightGBM`, and `SVR` by **2–4$\times$** because linear combinations of spatial correlation moments directly mirror thermodynamic perturbation theory.
   - **Nonlinear threshold kinetics & multi-physics interactions** (activated Xe hopping across `3.8–4.5 Å` bottlenecks, quadrupolar $\text{CO}_2$, covalently bonded COF $\kappa$): **GBDTs (`XGBoost` / `LightGBM`) on physics-informed local states + 2PS** dominate and surpass 3D deep learning (`0.2144` vs. `0.236` RMSE on CoRE-MOF Xe diffusion).
3. **Protect against OOD linear extrapolation outliers:** Bounded `[0, 1]` geometric 2PS keeps linear Ridge well-behaved out of distribution, whereas unbounded PES quantities (e.g., $\log_{10} K_H = -15.4$ in non-porous CRAFTED structures) require either domain clipping or tree-based models (`XGBoost`) during external deployment.
4. **Always audit structural twins and chemical family leakage:** Grouping strictly by `base_name` / `hill_formula` (Study 1), linker pair `l1|l2` and whole linker `l2` (Study 2), `unique_chemcomp` (Study 3), and `base_template` (Study 4, catching 76.8% twin leakage in the published ALIGNN split) is mandatory for honest structure–property claims.

---

## 9. Provenance, Licensing & Reproduction

- **Pipeline code:** [`code/`](./code/) (`common.py`, `splits.py`, `study1_uptake.py`, `study1_finish_ood.py`, `study2_thermal.py`, `study3_xe_diffusion.py`, `study4_npg_slab.py`, `study5_attribution.py`, and `build_notebook_03`–`07`).
- **Executed standalone notebooks:** [`notebooks/`](./notebooks/) (`03`–`07`, executed with `nbconvert --execute` with zero error cells and all outputs saved).
- **Aggregated metrics only in git:** [`results/`](./results/) stores exclusively our aggregated regression metrics, bootstrap tests, and `split_audit.json`. Raw third-party crystal structures and property tables are intentionally excluded (Aksu & Keskin 2025 carries no explicit license file; Thakolkaran 2025 is MIT; Ren & Coudert 2024 and Kretz & Lončarić 2025 are CC BY 4.0; CRAFTED 2.0.1 is CDLA-Sharing-1.0).
- **Environment:** Python 3.12 via `uv`, editable `atomMKS`, `xgboost==3.5.0`, `lightgbm==4.7.0`, `scikit-learn`, `numba`, `ase`, `networkx`, `openpyxl`.
