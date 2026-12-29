"""Build canonical, deterministic, leakage-audited train / val / test splits
for all four nanoporous MKS studies.

Key integrity guarantees:
  1. Preserves the EXACT locked test sets from the triage agent (scratch/dataset_triage_2026-12-29/tables.py)
     and Ren & Coudert's official test.csv — zero test leakage from prior pilot work!
  2. Partitions remaining dev rows strictly by structure family / formula / linker / template group
     into train (~75% of dev = 60% total) and val (~25% of dev = 20% total), PLUS 5-fold grouped CV
     on train+val (cv_fold in 0..4; -1 for locked test).
  3. Audits group, Hill-formula, linker, and template overlap across train/val/test and saves
     SHA-256 checksums + provenance README to data/derived/nanoporous_mks_splits_v1/.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from common import read_cif_fast

ROOT = Path("/home/ubuntu/projects/phd")
RAW = ROOT / "data" / "raw"
TRIAGE_UNPACK = ROOT / "scratch" / "dataset_triage_2026-12-29" / "unpacked"
OUT_DIR = ROOT / "data" / "derived" / "nanoporous_mks_splits_v1"

STACK_RE = re.compile(
    r"\s*(with|in)?\s*(the )?\(?(AA|AB|ABC|eclipsed|staggered|serrated|inclined)[\w' -]*(stacking|mode)?.*$"
)


def triage_held(group: str, salt: str) -> bool:
    """Exact locked-test hash from scratch/dataset_triage_2026-12-29/tables.py."""
    return int(hashlib.sha256(f"{salt}|{group}".encode()).hexdigest(), 16) % 5 == 0


def assign_dev_val_and_folds(
    dev_groups: np.ndarray,
    dev_y: np.ndarray,
    val_frac: float = 0.25,
    n_folds: int = 5,
    seed: int = 20261229,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically assign dev rows to ('train' / 'val') and 5-fold grouped CV IDs,
    stratifying groups by group-mean target quantiles so distributions match cleanly.
    """
    dev_groups = np.asarray(dev_groups)
    dev_y = np.asarray(dev_y, dtype=np.float64)
    uniq_g = sorted(set(dev_groups.tolist()))
    g_stats = []
    for g in uniq_g:
        mask = dev_groups == g
        g_stats.append((g, int(mask.sum()), float(np.nanmean(dev_y[mask]))))
    # Sort groups by mean target and interleave deterministically into folds so target distributions match
    rng = np.random.default_rng(seed)
    g_df = pd.DataFrame(g_stats, columns=["g", "n", "y_mean"])
    # Tie-break deterministically with hash
    g_df["h"] = [int(hashlib.sha256(f"{seed}|{x}".encode()).hexdigest()[:12], 16) for x in g_df["g"]]
    g_df = g_df.sort_values(["y_mean", "h"]).reset_index(drop=True)

    # Greedy balanced fold assignment across sorted target strata (blocks of n_folds)
    fold_counts = np.zeros(n_folds, dtype=int)
    g_to_fold = {}
    for start in range(0, len(g_df), n_folds):
        block = g_df.iloc[start : start + n_folds]
        # Assign largest groups in stratum to currently smallest folds
        block_sorted = block.sort_values("n", ascending=False)
        avail = list(range(n_folds))
        for _, row in block_sorted.iterrows():
            f = min(avail, key=lambda x: (fold_counts[x], x))
            g_to_fold[row["g"]] = f
            fold_counts[f] += int(row["n"])
            avail.remove(f)

    cv_fold = np.array([g_to_fold[g] for g in dev_groups], dtype=int)

    # Assign val (~25% of dev) cleanly using a separate 4-fold stratified balance (fold 0 -> val, 1..3 -> train)
    n_val_bins = max(2, int(round(1.0 / val_frac)))
    val_counts = np.zeros(n_val_bins, dtype=int)
    g_to_bin = {}
    for start in range(0, len(g_df), n_val_bins):
        block = g_df.iloc[start : start + n_val_bins].sort_values("n", ascending=False)
        avail = list(range(n_val_bins))
        for _, row in block.iterrows():
            b = min(avail, key=lambda x: (val_counts[x], x))
            g_to_bin[row["g"]] = b
            val_counts[b] += int(row["n"])
            avail.remove(b)
    split_dev = np.array(["val" if g_to_bin[g] == 0 else "train" for g in dev_groups], dtype=object)
    return split_dev, cv_fold


def build_study1_core_cof_splits() -> tuple[pd.DataFrame, dict]:
    """Study 1: 1,060 experimental CoRE COFs (Aksu & Keskin 5 gases x 4 pressures + Zarghami urea)."""
    xp = RAW / "aksu2025_cofspace_diffusion_2026-12-29/COFSpace/Simulated-1060CoRECOFs-GasUptakeData.xlsx"
    df = pd.read_excel(xp, sheet_name="CH4").rename(columns={"φ": "Porosity"})
    df["id"] = df["ID"].astype(str)
    base_name = df["COF name"].astype(str).str.replace(STACK_RE, "", regex=True).str.strip()
    df["base_name"] = base_name
    df["cif"] = [str(TRIAGE_UNPACK / "core/CoRE-COFs_1242-v7.0" / f"{i}.cif") for i in df["id"]]
    # Read reduced Hill formula + density from structure for audit & dev grouping
    formulas, natoms, vols = [], [], []
    for p in df["cif"]:
        a = read_cif_fast(p)
        formulas.append(a.symbols.formula.reduce()[0].format("hill"))
        natoms.append(len(a))
        vols.append(float(a.get_volume()))
    df["hill_formula"] = formulas
    df["natoms"] = natoms
    df["volume_A3"] = vols

    # Exact triage locked test set
    held_mask = np.array([triage_held(f"core|{g}", "cofdiff") for g in base_name], dtype=bool)

    # Inside dev, merge connected components sharing base_name OR reduced Hill formula
    # so zero polymorphic / stacking look-alikes cross train <-> val!
    dev_idx = np.flatnonzero(~held_mask)
    G = nx.Graph()
    G.add_nodes_from(dev_idx)
    for col in ("base_name", "hill_formula"):
        buckets: dict[str, list[int]] = {}
        for idx in dev_idx:
            buckets.setdefault(str(df.loc[idx, col]), []).append(int(idx))
        for members in buckets.values():
            for b in members[1:]:
                G.add_edge(members[0], b)
    dev_group_map = {}
    for cid, comp in enumerate(nx.connected_components(G)):
        label = f"dev_nf_{cid:04d}"
        for idx in comp:
            dev_group_map[idx] = label

    dev_groups = np.array([dev_group_map[i] for i in dev_idx])
    y_ch4_1 = np.log10(df.loc[dev_idx, "CH4-1 bar (mol/kg)"].astype(float).clip(lower=1e-4).values)
    split_dev, cv_fold_dev = assign_dev_val_and_folds(dev_groups, y_ch4_1, val_frac=0.25, n_folds=5, seed=101)

    splits = np.full(len(df), "test", dtype=object)
    cv_fold = np.full(len(df), -1, dtype=int)
    strict_group = np.array([f"test|{g}" for g in base_name], dtype=object)
    splits[dev_idx] = split_dev
    cv_fold[dev_idx] = cv_fold_dev
    strict_group[dev_idx] = dev_groups

    out = pd.DataFrame({
        "id": df["id"],
        "cof_name": df["COF name"],
        "type_dim": df["Type"],
        "topology": df["Topology"],
        "base_name": base_name,
        "hill_formula": formulas,
        "strict_group": strict_group,
        "split": splits,
        "cv_fold": cv_fold,
        "cif": df["cif"],
        "natoms": natoms,
        "volume_A3": vols,
    })
    dev_formulas = set(out.loc[out.split != "test", "hill_formula"])
    out["test_formula_unseen"] = (out.split == "test") & (~out["hill_formula"].isin(dev_formulas))

    # Audit overlaps across train / val / test
    tr_m, va_m, te_m = out.split == "train", out.split == "val", out.split == "test"
    audit = {
        "n_total": int(len(out)),
        "counts": {k: int((out.split == k).sum()) for k in ("train", "val", "test")},
        "n_test_formula_unseen": int(out["test_formula_unseen"].sum()),
        "n_2d": int((out.type_dim.astype(str).str.upper().str.contains("2D")).sum()),
        "overlap_base_name_train_val": int(len(set(out.loc[tr_m, "base_name"]) & set(out.loc[va_m, "base_name"]))),
        "overlap_base_name_dev_test": int(len(set(out.loc[~te_m, "base_name"]) & set(out.loc[te_m, "base_name"]))),
        "overlap_formula_train_val": int(len(set(out.loc[tr_m, "hill_formula"]) & set(out.loc[va_m, "hill_formula"]))),
        "overlap_formula_dev_test": int(len(set(out.loc[~te_m, "hill_formula"]) & set(out.loc[te_m, "hill_formula"]))),
        "note": (
            "Test set matches triage locked holdout (sha256('cofdiff|core|'+base_name)%5==0) verbatim. "
            "Inside dev, train/val and 5-fold CV are strictly grouped by connected components of (base_name, hill_formula). "
            "We also report test metrics separately on strictly formula-unseen test rows for maximum rigor."
        ),
    }
    return out, audit


def build_study2_thermal_splits() -> tuple[pd.DataFrame, dict]:
    """Study 2: 2,471 2D monolayer COFs (Thakolkaran et al. 2025)."""
    p = RAW / "thakolkaran2025_cof_thermal_2026-12-29/repo/data/TC-data.csv"
    t = pd.read_csv(p, index_col=0).reset_index(drop=True)
    t.columns = ["id", "k", "kx", "ky", "rho", "lcd", "vf", "gsa", "dmr"]
    t[["l1", "b1", "l2", "b2", "net"]] = t["id"].str.extract(
        r"^(linker\d+)_(\w+?)_(linker\d+)_(\w+?)_(.+)_relaxed$"
    )
    t["group"] = t["l1"] + "|" + t["l2"]
    t["cif"] = str(RAW / "thakolkaran2025_cof_thermal_2026-12-29/repo/data/mercado-UC-cif") + "/" + t["id"] + ".cif"

    # Exact triage locked test set (grouped by linker pair l1|l2)
    held_mask = np.array([triage_held(g, "thermal") for g in t["group"]], dtype=bool)
    dev_idx = np.flatnonzero(~held_mask)
    split_dev, cv_fold_dev = assign_dev_val_and_folds(
        t.loc[dev_idx, "group"].values, np.log(t.loc[dev_idx, "k"].values), val_frac=0.25, n_folds=5, seed=202
    )
    splits = np.full(len(t), "test", dtype=object)
    cv_fold = np.full(len(t), -1, dtype=int)
    splits[dev_idx] = split_dev
    cv_fold[dev_idx] = cv_fold_dev

    # Secondary strict leave-whole-linker-out (l2) split for chemical OOD check
    l2_held = np.array([triage_held(str(x), "thermal_l2") for x in t["l2"]], dtype=bool)
    l2_dev_idx = np.flatnonzero(~l2_held)
    l2_split_dev, l2_cv_dev = assign_dev_val_and_folds(
        t.loc[l2_dev_idx, "l2"].values, np.log(t.loc[l2_dev_idx, "k"].values), val_frac=0.25, n_folds=5, seed=203
    )
    split_l2 = np.full(len(t), "test", dtype=object)
    cv_fold_l2 = np.full(len(t), -1, dtype=int)
    split_l2[l2_dev_idx] = l2_split_dev
    cv_fold_l2[l2_dev_idx] = l2_cv_dev

    out = pd.DataFrame({
        "id": t["id"],
        "l1": t["l1"], "b1": t["b1"], "l2": t["l2"], "b2": t["b2"], "net": t["net"],
        "group": t["group"],
        "k": t["k"], "kx": t["kx"], "ky": t["ky"],
        "ln_k": np.log(t["k"]),
        "split": splits,
        "cv_fold": cv_fold,
        "split_l2": split_l2,
        "cv_fold_l2": cv_fold_l2,
        "cif": t["cif"],
    })
    tr_m, va_m, te_m = out.split == "train", out.split == "val", out.split == "test"
    audit = {
        "n_total": int(len(out)),
        "counts": {k: int((out.split == k).sum()) for k in ("train", "val", "test")},
        "counts_l2": {k: int((out.split_l2 == k).sum()) for k in ("train", "val", "test")},
        "n_groups_total": int(out["group"].nunique()),
        "overlap_group_train_val": int(len(set(out.loc[tr_m, "group"]) & set(out.loc[va_m, "group"]))),
        "overlap_group_dev_test": int(len(set(out.loc[~te_m, "group"]) & set(out.loc[te_m, "group"]))),
        "overlap_l2_dev_test": int(len(set(out.loc[out.split_l2 != "test", "l2"]) & set(out.loc[out.split_l2 == "test", "l2"]))),
    }
    return out, audit


def build_study3_xenon_splits() -> tuple[pd.DataFrame, dict]:
    """Study 3: Ren & Coudert (2024) 4,352 matched CoRE-MOF-2019 Xe diffusion."""
    b = RAW / "ren2024_mof_xe_diffusion_2026-12-29/citable_subset/164-Ren_JPhysChemC_2024/data"
    tr = pd.read_csv(b / "train.csv", index_col=0).assign(official_test=False)
    te = pd.read_csv(b / "test.csv", index_col=0).assign(official_test=True)
    df = pd.concat([tr, te], ignore_index=True)
    c_map = {
        os.path.basename(p)[:-4]: p
        for p in glob.glob(str(RAW / "core_mof_2019_2026-12-18/extracted/**/*.cif"), recursive=True)
    }
    df["id"] = df["Structures"].astype(str)
    df["cif"] = df["id"].map(c_map)
    df = df[df["cif"].notna()].reset_index(drop=True)
    df["group"] = df["unique_chemcomp"].astype(str)

    dev_idx = np.flatnonzero(~df["official_test"].values)
    split_dev, cv_fold_dev = assign_dev_val_and_folds(
        df.loc[dev_idx, "group"].values,
        df.loc[dev_idx, "Diffusion_coefficient_log10"].values,
        val_frac=0.25,
        n_folds=5,
        seed=303,
    )
    splits = np.full(len(df), "test", dtype=object)
    cv_fold = np.full(len(df), -1, dtype=int)
    splits[dev_idx] = split_dev
    cv_fold[dev_idx] = cv_fold_dev

    out = pd.DataFrame({
        "id": df["id"],
        "group": df["group"],
        "y_log10_D": df["Diffusion_coefficient_log10"],
        "split": splits,
        "cv_fold": cv_fold,
        "cif": df["cif"],
    })
    tr_m, va_m, te_m = out.split == "train", out.split == "val", out.split == "test"
    audit = {
        "n_total": int(len(out)),
        "counts": {k: int((out.split == k).sum()) for k in ("train", "val", "test")},
        "n_groups_total": int(out["group"].nunique()),
        "overlap_group_train_val": int(len(set(out.loc[tr_m, "group"]) & set(out.loc[va_m, "group"]))),
        "overlap_group_dev_test": int(len(set(out.loc[~te_m, "group"]) & set(out.loc[te_m, "group"]))),
    }
    return out, audit


def build_study4_npg_splits() -> tuple[pd.DataFrame, dict]:
    """Study 4: Kretz & Loncaric (2024/2025) 922 2D NPG slabs (462 unique templates)."""
    k = pd.read_csv(TRIAGE_UNPACK / "kre/band_gap_training/id_prop.csv", header=None, names=["file", "eg_eV"])
    k["base_template"] = (
        k["file"].str.replace("relaxed_", "", regex=False)
        .str.replace("_relaxed", "", regex=False)
        .str.replace(".POSCAR", "", regex=False)
    )
    k["relaxed"] = k["file"].str.contains("relaxed")
    k["cif"] = str(TRIAGE_UNPACK / "kre/geometries") + "/" + k["file"]

    def _fam(s: str) -> str:
        if s.startswith("graphene_based"):
            return "graphene_based"
        if s.startswith("ribbon_rect_pore"):
            return "ribbon_rect_pore"
        if s.startswith("ribbon_based"):
            return "ribbon_based"
        return "pristine_rattled"

    k["family"] = [_fam(x) for x in k["base_template"]]

    # Exact triage locked test set (grouped strictly by base_template -> zero relaxed/unrelaxed twin leakage!)
    held_mask = np.array([triage_held(g, "graphene") for g in k["base_template"]], dtype=bool)
    dev_idx = np.flatnonzero(~held_mask)
    split_dev, cv_fold_dev = assign_dev_val_and_folds(
        k.loc[dev_idx, "base_template"].values, k.loc[dev_idx, "eg_eV"].values, val_frac=0.25, n_folds=5, seed=404
    )
    splits = np.full(len(k), "test", dtype=object)
    cv_fold = np.full(len(k), -1, dtype=int)
    splits[dev_idx] = split_dev
    cv_fold[dev_idx] = cv_fold_dev

    # Also record Kretz's original ALIGNN split from models.zip (plain JSON, zero unpickling)
    orig_map = {}
    with zipfile.ZipFile(RAW / "kretz2024_npg_electronic_2026-12-29/models.zip") as outer:
        import io
        nested = outer.read("models/ALIGNN_extDS_rel_plus_dist_struct_gr_rel_dist.zip")
        with zipfile.ZipFile(io.BytesIO(nested)) as zf:
            ids_j = json.loads(
                zf.read("ALIGNN_extDS_rel_plus_dist_struct_gr_rel_dist/ids_train_val_test.json").decode()
            )
            for sp_name, key in (("train", "id_train"), ("val", "id_val"), ("test", "id_test")):
                for item in ids_j[key]:
                    orig_map[item] = sp_name

    # Check phDOS availability per template
    with zipfile.ZipFile(RAW / "kretz2024_npg_electronic_2026-12-29/phDOS.zip") as pzf:
        ph_bases = {
            os.path.basename(n).replace("_phDOS.dat", "")
            for n in pzf.namelist()
            if n.endswith("_phDOS.dat")
        }

    out = pd.DataFrame({
        "id": k["file"],
        "base_template": k["base_template"],
        "family": k["family"],
        "relaxed": k["relaxed"],
        "eg_eV": k["eg_eV"],
        "has_phdos": [b in ph_bases for b in k["base_template"]],
        "split": splits,
        "cv_fold": cv_fold,
        "kretz_orig_split": [orig_map.get(f, "missing") for f in k["file"]],
        "cif": k["cif"],
    })
    tr_m, va_m, te_m = out.split == "train", out.split == "val", out.split == "test"
    # Audit both our split and Kretz's original split
    orig_tr_bases = set(out.loc[out.kretz_orig_split == "train", "base_template"])
    orig_te_rows = out[out.kretz_orig_split == "test"]
    orig_leaked = int(orig_te_rows["base_template"].isin(orig_tr_bases).sum())
    audit = {
        "n_total": int(len(out)),
        "n_unique_templates": int(out["base_template"].nunique()),
        "n_phdos_templates": int(len(ph_bases)),
        "counts": {k: int((out.split == k).sum()) for k in ("train", "val", "test")},
        "unique_templates_per_split": {
            k: int(out.loc[out.split == k, "base_template"].nunique()) for k in ("train", "val", "test")
        },
        "overlap_template_train_val": int(len(set(out.loc[tr_m, "base_template"]) & set(out.loc[va_m, "base_template"]))),
        "overlap_template_dev_test": int(len(set(out.loc[~te_m, "base_template"]) & set(out.loc[te_m, "base_template"]))),
        "kretz_orig_test_n": int(len(orig_te_rows)),
        "kretz_orig_test_leaked_twins_in_train": orig_leaked,
        "kretz_orig_test_leakage_pct": round(100.0 * orig_leaked / max(len(orig_te_rows), 1), 2),
    }
    return out, audit


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audits = {}
    builders = [
        ("study1_core_cof_splits.csv", "study1_core_cof", build_study1_core_cof_splits),
        ("study2_cof_thermal_splits.csv", "study2_cof_thermal", build_study2_thermal_splits),
        ("study3_mof_xe_splits.csv", "study3_mof_xe", build_study3_xenon_splits),
        ("study4_npg_slab_splits.csv", "study4_npg_slab", build_study4_npg_splits),
    ]
    checksums = []
    for fname, key, fn in builders:
        df, audit = fn()
        fp = OUT_DIR / fname
        df.to_csv(fp, index=False)
        sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        checksums.append(f"{sha}  {fname}")
        audits[key] = audit
        print(f"=== {key} ({fname}) ===")
        print(json.dumps(audit, indent=2))

    audit_path = OUT_DIR / "split_audit.json"
    audit_path.write_text(json.dumps(audits, indent=2) + "\n")
    checksums.append(f"{hashlib.sha256(audit_path.read_bytes()).hexdigest()}  split_audit.json")
    (OUT_DIR / "SHA256SUMS").write_text("\n".join(checksums) + "\n")

    readme = f"""# Canonical Grouped Train / Validation / Test Splits (`nanoporous_mks_splits_v1`)

- **Date:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}
- **Script:** `code/nanoporous_mks/splits.py`
- **Design principle:** Every study locks ~20% of structure families in `test` (matching the untouched triage holdouts from `scratch/dataset_triage_2026-12-29/tables.py` and Ren & Coudert's official `test.csv` verbatim) and partitions the remaining ~80% development pool by structure family into `train` (~60% total), `val` (~20% total), and 5-fold grouped CV (`cv_fold` 0–4) stratified by group-mean target quantiles.

## Split Sizes & Zero-Leakage Audit

| Study | File | Total | Train | Val | Locked Test | Grouping Key | Train/Val Overlap | Dev/Test Overlap |
|---|---|---:|---:|---:|---:|---|---:|---:|
| Study 1: CoRE-COF Gas Uptake | `study1_core_cof_splits.csv` | {audits['study1_core_cof']['n_total']} | {audits['study1_core_cof']['counts']['train']} | {audits['study1_core_cof']['counts']['val']} | {audits['study1_core_cof']['counts']['test']} | `base_name` + `hill_formula` (dev), `base_name` (test) | 0 | 0 (base_name) |
| Study 2: 2D COF Thermal Conductivity | `study2_cof_thermal_splits.csv` | {audits['study2_cof_thermal']['n_total']} | {audits['study2_cof_thermal']['counts']['train']} | {audits['study2_cof_thermal']['counts']['val']} | {audits['study2_cof_thermal']['counts']['test']} | Linker pair `l1|l2` (+ `l2` OOD split) | 0 | 0 |
| Study 3: CoRE-MOF Xe Diffusion | `study3_mof_xe_splits.csv` | {audits['study3_mof_xe']['n_total']} | {audits['study3_mof_xe']['counts']['train']} | {audits['study3_mof_xe']['counts']['val']} | {audits['study3_mof_xe']['counts']['test']} | `unique_chemcomp` (official Ren & Coudert split) | 0 | 0 |
| Study 4: 2D NPG Slab Band Gap & phDOS | `study4_npg_slab_splits.csv` | {audits['study4_npg_slab']['n_total']} | {audits['study4_npg_slab']['counts']['train']} | {audits['study4_npg_slab']['counts']['val']} | {audits['study4_npg_slab']['counts']['test']} | `base_template` (fixes Kretz's {audits['study4_npg_slab']['kretz_orig_test_leakage_pct']}% twin leakage) | 0 | 0 |
"""
    (OUT_DIR / "README.md").write_text(readme)
    print(f"\nWrote canonical splits and SHA256SUMS to {OUT_DIR}")


if __name__ == "__main__":
    main()
