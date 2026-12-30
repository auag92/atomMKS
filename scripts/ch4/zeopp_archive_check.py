"""Queue item A2, second check: the fresh Zeo++ table against the archived master-pld tables.

Run from code/atomMKS, after scripts/ch4/zeopp_reference.py:
    uv run python scripts/ch4/zeopp_archive_check.py [OUT_DIR] [--allow-dirty] [--ref=FRESH_TABLE_DIR]
Default OUT_DIR: <workspace>/data/derived/zeopp_archive_check_v1 (needs a clean commit).
Inputs: data/derived/zeopp_reference_v1/ (iza.csv and its P1 CIFs) and the copies in
data/raw/master_pld_tables/ of archive/.../pore-analytics/archive/master-pld/.

1. PLD_list_zeo_hal.csv (191 frameworks). Header "Frameworks,Di,da,db,da,df,LCD_h,PLD_h,diff":
   the second "da" is dc; df = max(da, db, dc). These look like IZA-database values (included
   sphere, free sphere along a, b, c) taken when IZA printed 0.06 Å less than today. If so they
   equal the 1.35 Å hard-sphere geometry, i.e. the fresh Zeo++ run with radii from the config.
   Counts agreement at several thresholds, for Zeo++ and for atomMKS, per quantity.
2. iza_zeopp_poredata/poredata_d.txt and poredata_nd.txt (211 frameworks): old Zeo++ -resex and
   -res output with Zeo++'s default radii (Si 2.1, O 1.52 in zeo++-0.3/networkinfo.cc). Reruns
   our build with default radii (with and without -ha, on the P1 CIFs and on the original
   symmetric CIFs) to confirm the column layout and whether this build reproduces those runs.
3. Zeo++ with the config radii on the original symmetric CIFs against the P1 CIFs of the table:
   does the input form (Zeo++'s or ASE's symmetry expansion, atom order) change Zeo++'s answer?
"""

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from atommks import ch4_config

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402

CFG = ch4_config.load()
W = provenance.WORKSPACE
REF = next((Path(a.split("=", 1)[1]) for a in sys.argv[1:] if a.startswith("--ref=")),
           W / "data" / "derived" / "zeopp_reference_v1")  # --ref= for trial runs
RAW = W / "data" / "raw" / "master_pld_tables"
IZA_DIR = W / "data" / "raw" / "iza_bulk_structures"
ZEOPP = W / "code" / "third_party" / "zeo++-0.3" / "network"
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = Path(ARGS[0]) if ARGS else provenance.DERIVED / "zeopp_archive_check_v1"
THRESHOLDS = (0.005, 0.01, 0.02, 0.05, CFG.tol["zeopp_diameter_A"])
QUANT = ("di", "da", "db", "dc")


def num(x):
    return None if x in ("", "None", None) else float(x)


def to_json(obj):
    return json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n"


def read_archive_table():
    rows = {}
    with open(RAW / "PLD_list_zeo_hal.csv") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        assert header == ["Frameworks", "Di", "da", "db", "da", "df", "LCD_h", "PLD_h", "diff"], header
        for r in reader:
            if r and r[0]:
                rows[r[0].strip()] = dict(zip(("di", "da", "db", "dc", "df", "lcd_h", "pld_h", "diff_h"),
                                              (num(x) for x in r[1:9])))
    return rows


def run_zeopp(cif, radii_file, high_accuracy):
    with tempfile.TemporaryDirectory() as tmp:
        res = Path(tmp) / "out.res"
        cmd = [str(ZEOPP), *(["-ha", CFG.zeopp_high_accuracy] if high_accuracy else []),
               "-r", *([str(radii_file)] if radii_file else []), "-resex", str(res), str(cif)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0 or not res.exists():
            return None
        return [float(x) for x in res.read_text().split()[1:10]]


def main():
    head, state = provenance.check_tree(OUT, "--allow-dirty" in sys.argv)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(REF / "iza.csv") as fh:
        fresh = {r["framework"]: r for r in csv.DictReader(fh)}
    arch = read_archive_table()

    # 1. archived IZA-style columns against the fresh Zeo++ (config radii) and atomMKS
    table, missing = [], sorted(set(arch) - set(fresh))
    for fw in sorted(set(arch) & set(fresh)):
        a, f = arch[fw], fresh[fw]
        z = {"di": num(f["zeopp_di"]), "da": num(f["zeopp_df_a"]), "db": num(f["zeopp_df_b"]), "dc": num(f["zeopp_df_c"])}
        m = {"di": num(f["atommks_lcd"]), "da": num(f["atommks_pld_a"]), "db": num(f["atommks_pld_b"]),
             "dc": num(f["atommks_pld_c"])}
        row = {"framework": fw, "cell": f["cell"]}
        for q in QUANT:
            row[f"archive_{q}"], row[f"zeopp_{q}"], row[f"atommks_{q}"] = a[q], z[q], m[q]
            row[f"zeopp_minus_archive_{q}"] = None if None in (a[q], z[q]) else round(z[q] - a[q], 5)
            row[f"atommks_minus_archive_{q}"] = None if None in (a[q], m[q]) else round(m[q] - a[q], 5)
        za = sorted(z[q] for q in ("da", "db", "dc"))
        aa = sorted(a[q] for q in ("da", "db", "dc"))
        row["axes_match_only_after_sorting"] = (
            max(abs(x - y) for x, y in zip(za, aa)) <= 0.01
            and max(abs(z[q] - a[q]) for q in ("da", "db", "dc")) > 0.01)
        table.append(row)
    with open(OUT / "archive_vs_fresh.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    def agreement(prefix):
        out = {}
        for q in QUANT:
            d = np.array([abs(r[f"{prefix}_minus_archive_{q}"]) for r in table if r[f"{prefix}_minus_archive_{q}"] is not None])
            out[q] = {"n": len(d), **{f"within_{t}": int((d <= t + 1e-9).sum()) for t in THRESHOLDS},
                      "max_abs": round(float(d.max()), 4)}
        allv = np.array([abs(r[f"{prefix}_minus_archive_{q}"]) for r in table for q in QUANT
                         if r[f"{prefix}_minus_archive_{q}"] is not None])
        out["all_four"] = {"n": len(allv), **{f"within_{t}": int((allv <= t + 1e-9).sum()) for t in THRESHOLDS}}
        return out

    offset = float(CFG.raw["reference"]["iza_offset_A"])
    six = {fw: {"archive": [arch[fw][q] for q in QUANT], "iza_page": list(v),
                "archive_equals_page_minus_offset": all(abs(arch[fw][q] - (x - offset)) < 1e-6 for q, x in zip(QUANT, v))}
           for fw, v in CFG.iza_page.items() if fw in arch}
    worst = sorted(table, key=lambda r: -max(abs(r[f"zeopp_minus_archive_{q}"] or 0) for q in QUANT))[:25]
    summary1 = {
        "frameworks_in_archive_table": len(arch), "compared": len(table), "missing_from_fresh": missing,
        "thresholds_A": THRESHOLDS,
        "zeopp_vs_archive": agreement("zeopp"), "atommks_vs_archive": agreement("atommks"),
        "axes_match_only_after_sorting": [r["framework"] for r in table if r["axes_match_only_after_sorting"]],
        "six_reference_frameworks": six,
        "largest_zeopp_minus_archive": [{"framework": r["framework"],
                                         **{q: r[f"zeopp_minus_archive_{q}"] for q in QUANT}} for r in worst],
    }

    # 2. old Zeo++ runs with default radii: layout and reproducibility of this build
    old = {}
    for line in (RAW / "iza_zeopp_poredata" / "poredata_d.txt").read_text().splitlines():
        tok = line.split()
        if tok:
            old[Path(tok[0]).stem] = [float(x) for x in tok[1:10]]
    nd = {Path(line.split()[0]).stem: [float(x) for x in line.split()[1:4]]
          for line in (RAW / "iza_zeopp_poredata" / "poredata_nd.txt").read_text().splitlines() if line.split()}
    variants = {"p1_ha": (REF / "p1_cifs", True), "p1_noha": (REF / "p1_cifs", False),
                "original_ha": (IZA_DIR, True), "original_noha": (IZA_DIR, False)}
    rerun_rows, summary2 = [], {"rows_d": len(old), "rows_nd": len(nd),
                                "nd_equals_first_three_of_d": sum(nd.get(k) == v[:3] for k, v in old.items()),
                                "layout": "name Di Df Dif Df_a Df_b Df_c Dif_a Dif_b Dif_c (network.cc:455-520)",
                                "variants": {}}
    for name, (folder, ha) in variants.items():
        diffs, failed = [], []
        for fw, ref in sorted(old.items()):
            cif = folder / f"{fw}.cif"
            got = run_zeopp(cif, None, ha) if cif.exists() else None
            if got is None:
                failed.append(fw)
                continue
            d = max(abs(x - y) for x, y in zip(got, ref))
            diffs.append(d)
            rerun_rows.append({"variant": name, "framework": fw, "max_abs_diff_9_numbers": round(d, 5),
                               **{f"old_{i}": v for i, v in enumerate(ref)}, **{f"new_{i}": v for i, v in enumerate(got)}})
        d = np.array(diffs)
        summary2["variants"][name] = {"compared": len(d), "failed": failed,
                                      **{f"max_abs_within_{t}": int((d <= t).sum()) for t in (1e-4, 1e-3, 0.01, 0.05)},
                                      "median_max_abs": round(float(np.median(d)), 5) if len(d) else None}
    with open(OUT / "default_radii_rerun.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rerun_rows[0]))
        w.writeheader()
        w.writerows(rerun_rows)
    # 3. input sensitivity: Zeo++ with the config radii on the original symmetric CIFs (Zeo++'s own
    #    symmetry expansion) against the P1 files used in the table (ASE's expansion)
    sens_rows = []
    for fw, f in sorted(fresh.items()):
        got = run_zeopp(IZA_DIR / f"{fw}.cif", REF / "radii.rad", True)
        p1 = [num(f[k]) for k in ("zeopp_di", "zeopp_df", "zeopp_dif", "zeopp_df_a", "zeopp_df_b", "zeopp_df_c",
                                  "zeopp_dif_a", "zeopp_dif_b", "zeopp_dif_c")]
        if got is None or None in p1:
            sens_rows.append({"framework": fw, "failed": True})
            continue
        sens_rows.append({"framework": fw, "failed": False,
                          "max_abs_diff_di_dfabc": round(max(abs(got[i] - p1[i]) for i in (0, 3, 4, 5)), 5),
                          "max_abs_diff_all9": round(max(abs(x - y) for x, y in zip(got, p1)), 5),
                          **{f"original_{k}": got[i] for i, k in ((0, "di"), (3, "df_a"), (4, "df_b"), (5, "df_c"))}})
    with open(OUT / "input_sensitivity.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in sens_rows for k in r)))
        w.writeheader()
        w.writerows(sens_rows)
    dd = np.array([r["max_abs_diff_di_dfabc"] for r in sens_rows if not r["failed"]])
    summary3 = {"compared": len(dd), "failed": [r["framework"] for r in sens_rows if r["failed"]],
                **{f"di_and_df_abc_within_{t}": int((dd <= t).sum()) for t in (1e-4, 1e-3, 0.01, 0.05)},
                "largest": sorted(({"framework": r["framework"], "max_abs_diff_di_dfabc": r["max_abs_diff_di_dfabc"]}
                                   for r in sens_rows if not r["failed"]), key=lambda r: -r["max_abs_diff_di_dfabc"])[:10]}
    summary = {"master_pld_PLD_list_zeo_hal": summary1, "iza_zeopp_poredata_default_radii": summary2,
               "zeopp_original_vs_p1_cif_config_radii": summary3}
    (OUT / "summary.json").write_text(to_json(summary))
    prov = provenance.record(
        __file__, CFG, head, state,
        inputs={"fresh_table": "data/derived/zeopp_reference_v1/iza.csv",
                "fresh_table_sha256": provenance.sha256(REF / "iza.csv"),
                "archive_copies": {p.relative_to(W).as_posix(): provenance.sha256(p) for p in sorted(RAW.rglob("*.*"))}},
        zeopp_binary_sha256=provenance.sha256(ZEOPP))
    (OUT / "provenance.json").write_text(to_json(prov))
    print(to_json(summary))


if __name__ == "__main__":
    main()
