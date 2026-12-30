# Nanoporous MKS Studies (`studies/nanoporous_mks`)

Four *Acta Materialia*-grade structure–property studies evaluating `atomMKS` two-point statistics, 3D Lennard-Jones Potential Energy Surfaces, and exact periodic winding-vector PES percolation across **8,805 2D and 3D nanoporous structures**.

Start with the full illustrated technical report: **[REPORT.md](./REPORT.md)**.

## Contents

| Path | Description |
|---|---|
| [`REPORT.md`](./REPORT.md) | Complete compiled study report with all tables, leakage audits, 4-pillar attribution analysis, and 17 embedded figures |
| [`notebooks/03_cof_gas_uptake_mks.ipynb`](./notebooks/03_cof_gas_uptake_mks.ipynb) | **Study 1:** CoRE-COF gas uptake (5 gases × 4 pressures), lag-band ablation, Zarghami urea diagnostic, and zero-shot OOD transfer (ReDD-COFFEE 2D + CRAFTED) |
| [`notebooks/04_cof_thermal_conductivity_mks.ipynb`](./notebooks/04_cof_thermal_conductivity_mks.ipynb) | **Study 2:** Thakolkaran (2025) 2,471 2D COF thermal conductivities, solid-framework 2PS, NEMD noise audit, leave-linker-out OOD, and PMTransformer comparison |
| [`notebooks/05_mof_xe_diffusion_mks.ipynb`](./notebooks/05_mof_xe_diffusion_mks.ipynb) | **Study 3:** Ren & Coudert (2024) 4,352 CoRE-MOF-2019 Xe self-diffusivities, `atomMKS` winding-vector PES percolation, and SOTA comparison against 2026 3D-CNN Fusion |
| [`notebooks/06_npg_bandgap_slab_mks.ipynb`](./notebooks/06_npg_bandgap_slab_mks.ipynb) | **Study 4:** Kretz & Lončarić (2025) 922 2D NPG slabs & 460 harmonic phDOS spectra, 76.8% twin-leakage audit, and continuum phonon vs. $W \bmod 3$ quantum boundary |
| [`notebooks/07_mks_attribution_shapley.ipynb`](./notebooks/07_mks_attribution_shapley.ipynb) | **Study 5 (Attribution):** Exact $2^K$ Coalition Shapley, Unique/Redundant/Synergistic (URS) decomposition, Orthogonalized Residual Projection + lag-space back-projection, and Exact TreeSHAP/Linear SHAP regime shifts |
| [`code/`](./code/) | Reproducible shared infrastructure (`common.py`, `splits.py`), study runners (`study1`–`study4`), and notebook builders |
| [`results/`](./results/) | Aggregated benchmark CSVs, Holm–Bonferroni paired cluster-bootstrap CIs, JSON summaries, and `split_audit.json` (no raw third-party datasets or labels) |
| [`figures/`](./figures/) | High-resolution PNG figures extracted directly from the executed notebooks |

## Notes on Data & Reproduction

Like `scripts/ch4/`, the study runners read external raw datasets (CoRE COFs, Thakolkaran 2D COFs, CoRE-MOF-2019, Kretz 2D NPG, ReDD-COFFEE 2D, CRAFTED 2.0.1) that are not redistributed in this repository. All four executed notebooks preserve full outputs and figures so they can be inspected directly on GitHub or in JupyterLab without re-running extraction.

To run the scripts or notebooks against the companion data backup archive (`nanoporous_mks_backup_2026-12-29.zip`) on any machine with zero path edits:

```bash
unzip nanoporous_mks_backup_2026-12-29.zip -d /path/to/nanoporous_mks_data
export NANOPOROUS_MKS_DATA_ROOT=/path/to/nanoporous_mks_data
# Run any study script (automatically uses preserved splits & cached .npz, or extracts from raw CIFs)
uv run --project /path/to/env python studies/nanoporous_mks/code/study3_xe_diffusion.py
# Or open & execute any notebook under studies/nanoporous_mks/notebooks/
```

All canonical split CSVs (`data/derived/nanoporous_mks_splits_v1/study*_splits.csv`) stay byte-identical (preserving their original `SHA256SUMS`); `common.resolve_data_path()` transparently remaps recorded paths onto `$NANOPOROUS_MKS_DATA_ROOT`.
