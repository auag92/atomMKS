"""Queue A4 (Ch4 spec §6.4): legacy against corrected pore diameters, for the IZA frameworks and the slabs.

Inputs (all under the workspace):
  legacy, archived     data/raw/legacy_descriptors_2020/{iza_bulk,slabs_minEnergy}.csv (copies of
                       archive/…/notebooks/csv/; IZA at Si = O = 1.35 Å, slabs at covalent radii)
  legacy, fresh        data/derived/legacy_vs_corrected_v1/legacy_runs/<set>_<radii>/legacy.csv
                       (scripts/ch4/legacy_run.py: the code at tag legacy-2024, run as test_gridGen runs it)
  corrected            data/derived/{iza,slab}_descriptors_v1/summary.csv (describe(), h = 0.1 Å)

Run from code/atomMKS:  uv run python scripts/ch4/legacy_vs_corrected.py [OUT]
Default OUT: data/derived/legacy_vs_corrected_v1 (needs a clean tree). Writes iza.csv, slabs.csv (one row
per structure), differences.csv, flips.csv, reproduction.csv, summary.json and README.md.

Pre-registered rules (logbook 2026-11-29_A4-old-new-slab-similarity.md, root commit a2fc9f5):
  R1 admits a 2.0 Å sphere      PLD >= 2.0
  R2 admits 3.8 Å, blocks 4.3   3.8 <= PLD < 4.3
  R3 large cavity               LCD > 7.0
A corrected `None` (no channel) counts as PLD = 0. Legacy blocked structures (about 1.1 Å) are used as is.
Bulk pairs: legacy pld against corrected pld_c (like-for-like) and against corrected pld (max over axes).
Slabs: legacy pld against pld_through; LCD against lcd_slab. Orthogonal: all cell angles within 0.01° of 90°.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402

from atommks import ch4_config  # noqa: E402

W = provenance.WORKSPACE
RAW = W / "data" / "raw" / "legacy_descriptors_2020"
DER = provenance.DERIVED
RULES = {
    "R1_admits_2.0": ("pld", lambda x: x >= 2.0),
    "R2_admits_3.8_blocks_4.3": ("pld", lambda x: (x >= 3.8) & (x < 4.3)),
    "R3_lcd_above_7": ("lcd", lambda x: x > 7.0),
}


def orthogonal(cellpar):
    ang = np.array([float(v) for v in str(cellpar).split()][3:])
    return bool(np.all(np.abs(ang - 90.0) < 0.01))


def load_legacy_fresh(out, name):
    p = out / "legacy_runs" / name / "legacy.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    if d["error"].notna().any() and (d["error"].fillna("") != "").any():
        bad = d[d["error"].fillna("") != ""]
        print(f"WARNING {name}: {len(bad)} legacy failures: {list(bad['id'])[:5]}")
    return d.set_index("id")[["pld", "lcd"]]


def describe_diff(x):
    x = pd.Series(x).dropna()
    if len(x) == 0:
        return {"n": 0}
    q = np.percentile(x, [0, 5, 25, 50, 75, 95, 100])
    return {"n": int(len(x)), "mean": round(float(x.mean()), 4), "sd": round(float(x.std(ddof=1)), 4) if len(x) > 1 else None,
            "min": round(q[0], 4), "p5": round(q[1], 4), "p25": round(q[2], 4), "median": round(q[3], 4),
            "p75": round(q[4], 4), "p95": round(q[5], 4), "max": round(q[6], 4),
            "share_abs_gt_0.3": round(float((x.abs() > 0.3).mean()), 4)}


def build_iza(out):
    c = pd.read_csv(DER / "iza_descriptors_v1" / "summary.csv").set_index("id")
    t = pd.DataFrame(index=c.index)
    t["orthogonal"] = c["cellpar"].map(orthogonal)
    t["corr_pld_c"] = c["pld_c"].fillna(0.0)
    t["corr_pld"] = c["pld"].fillna(0.0)
    t["corr_lcd"] = c["lcd"]
    a = pd.read_csv(RAW / "iza_bulk.csv", index_col=0).set_index("cif")
    t["leg_arch_pld"] = a["pld"]
    t["leg_arch_lcd"] = a["lcd"]
    f = load_legacy_fresh(out, "iza_1.35")
    if f is not None:
        t["leg_fresh135_pld"] = f["pld"]
        t["leg_fresh135_lcd"] = f["lcd"]
    return t


def build_slabs(out):
    c = pd.read_csv(DER / "slab_descriptors_v1" / "summary.csv")
    c["key"] = c["id"].str.replace(r"^zz_", "", regex=True)
    c = c.set_index("key")
    t = pd.DataFrame(index=c.index)
    t["id"] = c["id"]
    t["orthogonal"] = c["cellpar"].map(orthogonal)
    t["corr_pld_c"] = c["pld_through"].fillna(0.0)
    t["corr_lcd"] = c["lcd_slab"]
    a = pd.read_csv(RAW / "slabs_minEnergy.csv", index_col=0).set_index("cif")
    t["leg_arch_pld"] = a["pld"]
    t["leg_arch_lcd"] = a["lcd"]
    for name, col in (("slabs_1.35", "fresh135"), ("slabs_cov", "freshcov")):
        f = load_legacy_fresh(out, name)
        if f is not None:
            f.index = f.index.str.replace(r"^zz_", "", regex=True)
            t[f"leg_{col}_pld"] = f["pld"]
            t[f"leg_{col}_lcd"] = f["lcd"]
    return t


def comparisons(t, dataset):
    """(label, legacy column prefix, corrected PLD column) pairs available in t."""
    out = []
    for leg in ("arch", "fresh135", "freshcov"):
        if f"leg_{leg}_pld" not in t:
            continue
        out.append((leg, "corr_pld_c"))
        if dataset == "iza":
            out.append((leg, "corr_pld"))
    return out


def tables(t, dataset):
    diffs, flips = [], []
    groups = {"all": t.index, "orthogonal": t.index[t["orthogonal"]], "non-orthogonal": t.index[~t["orthogonal"]]}
    for leg, cp in comparisons(t, dataset):
        for g, idx in groups.items():
            s = t.loc[idx]
            m = s[f"leg_{leg}_pld"].notna()
            s = s[m]
            for q, lc, cc in (("PLD", f"leg_{leg}_pld", cp), ("LCD", f"leg_{leg}_lcd", "corr_lcd")):
                if q == "LCD" and cp == "corr_pld":
                    continue  # LCD has one pairing; listed once under corr_pld_c
                diffs.append({"dataset": dataset, "legacy": leg, "corrected": cc, "quantity": q, "cells": g,
                              **describe_diff(s[cc] - s[lc])})
            for rule, (kind, f) in RULES.items():
                if kind == "lcd" and cp == "corr_pld":
                    continue
                old = f(s[f"leg_{leg}_{kind}"]) if kind == "lcd" else f(s[f"leg_{leg}_pld"])
                new = f(s["corr_lcd"]) if kind == "lcd" else f(s[cp])
                flips.append({"dataset": dataset, "legacy": leg, "corrected": "corr_lcd" if kind == "lcd" else cp,
                              "rule": rule, "cells": g, "n": int(len(s)),
                              "legacy_yes": int(old.sum()), "corrected_yes": int(new.sum()),
                              "flips": int((old != new).sum()), "yes_to_no": int((old & ~new).sum()),
                              "no_to_yes": int((~old & new).sum()),
                              "share_flipped": round(float((old != new).mean()), 4) if len(s) else None})
    return diffs, flips


def reproduction(t, dataset):
    """Does the fresh legacy run reproduce the archived legacy values (same radii)?"""
    rows = []
    pairs = [("fresh135", "arch")] if dataset == "iza" else [("freshcov", "arch")]
    for a, b in pairs:
        if f"leg_{a}_pld" not in t:
            continue
        s = t[t[f"leg_{a}_pld"].notna() & t[f"leg_{b}_pld"].notna()]
        for q in ("pld", "lcd"):
            d = (s[f"leg_{a}_{q}"] - s[f"leg_{b}_{q}"]).abs()
            rows.append({"dataset": dataset, "fresh": a, "archived": b, "quantity": q, "n": int(len(s)),
                         "identical_1e-4": int((d < 1e-4).sum()), "within_0.15": int((d <= 0.15).sum()),
                         "max_abs_diff": round(float(d.max()), 4) if len(d) else None,
                         "differing_ids": ";".join(list(s.index[d >= 1e-4])[:20])})
    return rows


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(args[0]) if args else DER / "legacy_vs_corrected_v1"
    out.mkdir(parents=True, exist_ok=True)
    head, state = provenance.check_tree(out, allow_dirty="--allow-dirty" in sys.argv)
    cfg = ch4_config.load()
    iza, slabs = build_iza(out), build_slabs(out)
    iza.to_csv(out / "iza.csv")
    slabs.to_csv(out / "slabs.csv")
    d1, f1 = tables(iza, "iza")
    d2, f2 = tables(slabs, "slabs")
    diffs, flips = pd.DataFrame(d1 + d2), pd.DataFrame(f1 + f2)
    rep = pd.DataFrame(reproduction(iza, "iza") + reproduction(slabs, "slabs"))
    diffs.to_csv(out / "differences.csv", index=False)
    flips.to_csv(out / "flips.csv", index=False)
    rep.to_csv(out / "reproduction.csv", index=False)
    prov = provenance.record(__file__, cfg, head, state, git_describe=provenance.git("describe", "--tags", head),
                             command=" ".join(["uv run python", *sys.argv]),
                             counts={"iza": int(len(iza)), "iza_orthogonal": int(iza["orthogonal"].sum()),
                                     "slabs": int(len(slabs)), "slabs_orthogonal": int(slabs["orthogonal"].sum())},
                             legacy_runs={p.name: json.loads((p / "run.json").read_text())
                                          for p in sorted((out / "legacy_runs").glob("*")) if (p / "run.json").exists()})
    (out / "summary.json").write_text(json.dumps(prov, indent=1, default=str) + "\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(rep.to_string())
    print(diffs.to_string())
    print(flips.to_string())


if __name__ == "__main__":
    main()
