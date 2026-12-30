"""Queue item A1b: before/after table against Zeo++ from zeopp_reference_v2 (h = 0.05 and 0.1).

Run from code/atomMKS, after scripts/ch4/zeopp_reference.py has written <V2>/h0.05 and <V2>/h0.1:
    uv run python scripts/ch4/zeopp_v2_compare.py [V2_DIR] [--v1=DIR] [--allow-dirty]
Default V2_DIR: <workspace>/data/derived/zeopp_reference_v2; --v1 default: .../zeopp_reference_v1.

Writes into V2_DIR:
  comparison.json  per spacing: atomMKS - Zeo++ for the free sphere per axis (grid-only = before,
                   refined = after) and the included sphere (top-5 seeds = before, all local maxima
                   = after): n, mean, SD, min, max, median, counts within 0.01 / 0.05 / 0.15 Å;
                   the Gate 0 shares at the configured tolerance; refinement diagnostics; timing;
                   and the check that v2's grid-only values at h = 0.05 equal v1's atomMKS values.
  above_zeopp.csv  every axis where refined atomMKS is above Zeo++ by more than 0.001 Å, with the
                   values on the other axes, so a Zeo++ inconsistency across axes is visible.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from atommks import ch4_config

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402

CFG = ch4_config.load()
FLAGS = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True) for a in sys.argv[1:] if a.startswith("--")}
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
V2 = Path(ARGS[0]) if ARGS else provenance.DERIVED / "zeopp_reference_v2"
V1 = Path(FLAGS.get("--v1", provenance.DERIVED / "zeopp_reference_v1"))
AXES = "abc"


def num(x):
    return None if x in ("", "None", None) else float(x)


def read(path):
    with open(path) as fh:
        return {r["framework"]: r for r in csv.DictReader(fh)}


def dist(x):
    x = np.asarray(x, float)
    a = np.abs(x)
    return {"n": int(len(x)), "mean": round(float(x.mean()), 4), "sd": round(float(x.std()), 4),
            "min": round(float(x.min()), 4), "max": round(float(x.max()), 4), "median": round(float(np.median(x)), 4),
            "within_0.01": int((a <= 0.01).sum()), "within_0.05": int((a <= 0.05).sum()),
            "within_0.15": int((a <= 0.15).sum())}


def spacing(rows):
    pld_after, pld_before, lcd_after, lcd_before = [], [], [], []
    for r in rows.values():
        z_di = num(r["zeopp_di"])
        if z_di is not None:
            lcd_after.append(num(r["atommks_lcd"]) - z_di)
            lcd_before.append(num(r["atommks_lcd_top5"]) - z_di)
        for a in AXES:
            z = num(r[f"zeopp_df_{a}"])
            m, g = num(r[f"atommks_pld_{a}"]), num(r[f"atommks_pld_grid_{a}"])
            if z is not None and z > 0 and m is not None:
                pld_after.append(m - z)
                pld_before.append(g - z)
    tol = CFG.tol["zeopp_diameter_A"]
    diag = {k: int(sum(int(r[f"refine_{k}"]) for r in rows.values()))
            for k in ("windows", "saddles", "pockets", "pockets_explored", "ascents_failed", "edges_refined", "band_maxima", "merged")}
    t = {k: round(sum(float(r[k]) for r in rows.values()), 1)
         for k in ("time_field_s", "time_lcd_s", "time_lcd_top5_s", "time_pld_s", "time_pld_refine_s")}
    t["before_s"] = round(t["time_field_s"] + t["time_lcd_top5_s"] + t["time_pld_s"] - t["time_pld_refine_s"], 1)
    t["after_s"] = round(t["time_field_s"] + t["time_lcd_s"] + t["time_pld_s"], 1)
    t["ratio_after_before"] = round(t["after_s"] / t["before_s"], 3)
    ratios = [(float(r["time_field_s"]) + float(r["time_lcd_s"]) + float(r["time_pld_s"])) /
              (float(r["time_field_s"]) + float(r["time_lcd_top5_s"]) + float(r["time_pld_s"]) - float(r["time_pld_refine_s"]))
              for r in rows.values()]
    t["ratio_per_structure"] = {"median": round(float(np.median(ratios)), 3), "p90": round(float(np.percentile(ratios, 90)), 3),
                                "max": round(float(np.max(ratios)), 3)}
    return {"frameworks": len(rows),
            "free_sphere_per_axis": {"before_grid_only": dist(pld_before), "after_refined": dist(pld_after),
                                     "share_within_tolerance_after": round(float(np.mean(np.abs(pld_after) <= tol)), 4)},
            "included_sphere": {"before_top5_seeds": dist(lcd_before), "after_local_maxima_seeds": dist(lcd_after),
                                "share_within_tolerance_after": round(float(np.mean(np.abs(lcd_after) <= tol)), 4)},
            "consistent_all": all(r["refine_consistent"] == "True" for r in rows.values()),
            "flags": {fw: r["refine_flags"] for fw, r in rows.items() if r["refine_flags"]},
            "refinement_windows": diag, "time_s_3_processes": t}


def main():
    head, state = provenance.check_tree(V2, "--allow-dirty" in FLAGS)
    runs = {h: read(V2 / f"h{h}" / "iza.csv") for h in ("0.05", "0.1") if (V2 / f"h{h}" / "iza.csv").exists()}
    out = {h: spacing(rows) for h, rows in runs.items()}
    if "0.05" in runs and (V1 / "iza.csv").exists():
        v1 = read(V1 / "iza.csv")
        d = [abs(num(runs["0.05"][fw][f"atommks_pld_grid_{a}"]) - num(v1[fw][f"atommks_pld_{a}"]))
             for fw in v1 for a in AXES if num(v1[fw][f"atommks_pld_{a}"]) is not None]
        l5 = [abs(num(runs["0.05"][fw]["atommks_lcd_top5"]) - num(v1[fw]["atommks_lcd"])) for fw in v1]
        out["v1_reproduced_at_0.05"] = {"pld_grid_max_abs_diff": round(max(d), 6),
                                        "lcd_top5_max_abs_diff": round(max(l5), 6), "n_pld": len(d), "n_lcd": len(l5)}
    above = []
    for h, rows in runs.items():
        for fw, r in sorted(rows.items()):
            for a in AXES:
                z, m = num(r[f"zeopp_df_{a}"]), num(r[f"atommks_pld_{a}"])
                if z is not None and m is not None and z > 0 and m - z > 0.001:
                    above.append({"h": h, "framework": fw, "axis": a, "cell": r["cell"], "atommks": m, "zeopp": z,
                                  "diff": round(m - z, 5),
                                  **{f"atommks_{b}": r[f"atommks_pld_{b}"] for b in AXES},
                                  **{f"zeopp_{b}": r[f"zeopp_df_{b}"] for b in AXES},
                                  "zeopp_axis_spread": round(max(num(r[f"zeopp_df_{b}"]) for b in AXES if num(r[f"zeopp_df_{b}"]) and abs(num(r[f"atommks_pld_{b}"] or 0) - m) < 1e-4)
                                                             - min(num(r[f"zeopp_df_{b}"]) for b in AXES if num(r[f"zeopp_df_{b}"]) and abs(num(r[f"atommks_pld_{b}"] or 0) - m) < 1e-4), 5)})
    if above:
        with open(V2 / "above_zeopp.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(above[0]))
            w.writeheader()
            w.writerows(above)
    out["above_zeopp_by_more_than_0.001"] = {h: sum(1 for x in above if x["h"] == h) for h in runs}
    out["provenance"] = provenance.record(__file__, CFG, head, state, inputs={h: str(V2 / f"h{h}" / "iza.csv") for h in runs},
                                          sha256={h: provenance.sha256(V2 / f"h{h}" / "iza.csv") for h in runs})
    (V2 / "comparison.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "provenance"}, indent=2))


if __name__ == "__main__":
    main()
