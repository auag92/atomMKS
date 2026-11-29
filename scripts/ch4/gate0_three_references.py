"""Queue item A2b: atomMKS against Zeo++, PoreBlazer and mofography on the 231 IZA frameworks
(Ch4 spec §6.2 "Second and third references", §8 step 4b). One table, every disagreement with
its cause, and the pairwise agreement of the three external tools.

Run from code/atomMKS, after zeopp_reference.py (A2), poreblazer_reference.py,
mofography_reference.py and three_references_diagnostics.py:
    uv run python scripts/ch4/gate0_three_references.py [OUT_DIR] [--allow-dirty] [--diagnostics=CSV]
Default OUT_DIR: <workspace>/data/derived/gate0_three_references_v1; diagnostics.csv is read from
OUT_DIR unless --diagnostics names it (e.g. to recheck the table into a scratch folder:
  uv run python scripts/ch4/gate0_three_references.py /tmp/check --allow-dirty \
      --diagnostics=../../data/derived/gate0_three_references_v1/diagnostics.csv).

Quantities (spec §3): LCD = included-sphere diameter; PLD = max over axes of the per-axis
free-sphere diameter (PoreBlazer reports only this one number); PLD_i per axis and the channel /
no-channel verdict per axis (Zeo++ and mofography report these; PoreBlazer does not).
Tolerance: tolerances.reference_tools_diameter_A (0.15 Å, the same value as A2's
zeopp_diameter_A). The tolerance is applied, never widened.

Causes come from diagnostics.csv (three_references_diagnostics.py): each tool's grid is rebuilt
and the exact field evaluated on it, so a difference splits into
    grid sampling  = exact calculation on the tool's own grid - atomMKS (h = 0.05 Å),
    tool algorithm = tool - exact calculation on its grid,
with PoreBlazer's algorithm term split further with an emulation of its PLD routine.

Writes: merged.csv (one row per framework, all tools), agreement.csv (share within tolerance
per tool pair and quantity), disagreements.csv (every comparison outside tolerance, with
values, terms and cause), summary.json, provenance.json.
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from atommks import ch4_config

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402

CFG = ch4_config.load()
TOL = float(CFG.tol["reference_tools_diameter_A"])
D = provenance.DERIVED
FILES = {"zeopp": D / "zeopp_reference_v1" / "iza.csv",
         "poreblazer": D / "poreblazer_reference_v1" / "poreblazer.csv",
         "mofography": D / "mofography_reference_v1" / "mofography.csv"}
FLAGS = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True) for a in sys.argv[1:] if a.startswith("--")}
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = Path(ARGS[0]) if ARGS else D / "gate0_three_references_v1"
DIAG = Path(FLAGS["--diagnostics"]) if "--diagnostics" in FLAGS else OUT / "diagnostics.csv"
AX = "abc"
TOOLS = {"A": "atomMKS", "Z": "Zeo++", "P": "PoreBlazer", "M": "mofography"}
NOTE = TOL / 3  # a term smaller than this is not named as a cause


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(provenance.WORKSPACE)) if p.is_relative_to(provenance.WORKSPACE) else str(p)


def num(x):
    if x in (None, "", "None"):
        return None
    if x in ("True", "False"):
        return x == "True"
    try:
        return float(x)
    except ValueError:
        return x


def load():
    z = {r["framework"]: r for r in csv.DictReader(open(FILES["zeopp"]))}
    p = {r["framework"]: r for r in csv.DictReader(open(FILES["poreblazer"]))}
    m = {r["framework"]: r for r in csv.DictReader(open(FILES["mofography"]))}
    g = {r["framework"]: r for r in csv.DictReader(open(DIAG))} if DIAG.exists() else {}
    rows = []
    for fw in sorted(z):
        zr, pr, mr, gr = z[fw], p.get(fw, {}), m.get(fw, {}), g.get(fw, {})
        r = {"framework": fw, "cell": zr["cell"]}
        r["A_lcd"] = num(zr["atommks_lcd"])
        for a in AX:
            r[f"A_pld_{a}"] = num(zr[f"atommks_pld_{a}"])
            r[f"Z_pld_{a}"] = num(zr[f"zeopp_df_{a}"])
            r[f"M_pld_{a}"] = num(mr.get(f"mg_pld_{a}"))
            r[f"A_ch_{a}"] = r[f"A_pld_{a}"] is not None
            r[f"Z_ch_{a}"] = r[f"Z_pld_{a}"] is not None and r[f"Z_pld_{a}"] > 0
            r[f"M_ch_{a}"] = num(mr.get(f"mg_channel_{a}"))
            if not r[f"Z_ch_{a}"]:
                r[f"Z_pld_{a}"] = None
        r["A_pld"] = max((r[f"A_pld_{a}"] for a in AX if r[f"A_pld_{a}"] is not None), default=None)
        r["Z_lcd"], r["Z_pld"] = num(zr["zeopp_di"]), num(zr["zeopp_df"])
        r["P_lcd"], r["P_pld"], r["P_D"] = num(pr.get("pb_lcd")), num(pr.get("pb_pld")), num(pr.get("pb_D"))
        r["P_checked_same"] = num(pr.get("checked_same"))
        r["M_lcd"], r["M_pld"] = num(mr.get("mg_lcd")), num(mr.get("mg_pld"))
        r["M_error"] = mr.get("error", "")
        # No record yet (run still going) is "pending": left out of the denominators and listed.
        # A record with an error is a failure and counts against mofography.
        r["M_pending"] = (not mr) or r["M_error"] == "no result in raw/"
        for k, v in gr.items():
            if k not in ("framework", "cell"):
                r[f"g_{k}"] = num(v)
        rows.append(r)
    return rows


def terms(r, tool, q, a=None):
    """Named contributions to (tool - atomMKS) for quantity q (lcd, pld, pld_axis, channel)."""
    g = lambda k: r.get(f"g_{k}")  # noqa: E731
    out = []
    if tool == "P" and q == "lcd" and g("pbg_lcd_naive") is not None:
        out.append(("PoreBlazer 0.2 Å grid misses the cavity centre (grid sampling)", g("pbg_lcd_exact") - r["A_lcd"]))
        out.append(("PoreBlazer nearest-fractional-image distances on a skewed cell", g("pbg_lcd_naive") - g("pbg_lcd_exact")))
        out.append(("PoreBlazer output rounding / residual", r["P_lcd"] - g("pbg_lcd_naive")))
    elif tool == "P" and q == "pld" and g("pbe_pld") is not None and g("pbg_pld26") is not None:
        out.append(("PoreBlazer 0.2 Å grid misses the window centre (grid sampling)", g("pbg_pld26") - r["A_pld"]))
        out.append(("PoreBlazer 6-neighbour (face) connectivity instead of 26 (diagonal steps blocked)",
                    g("pbg_pld6") - g("pbg_pld26")))
        out.append(("PoreBlazer 'a cube in every plane' spanning test instead of a winding path",
                    g("pbc_exactF_pld") - g("pbg_pld6")))
        out.append(("PoreBlazer nearest-fractional-image distances on a skewed cell", g("pbc_pld") - g("pbc_exactF_pld")))
        out.append(("PoreBlazer bisection stops at 0.25 Å^2 in r^2 and prints the upper (non-percolating) bracket",
                    g("pbe_pld") - g("pbc_pld")))
        out.append(("PoreBlazer differs from an exact emulation of its routine (candidate: its Hoshen-Kopelman merge rule, "
                    "percolation.f90 `scenario`, sets parent labels without a find) / 0.01 Å rounding",
                    r["P_pld"] - g("pbe_pld")))
    elif tool == "M" and q == "lcd" and g("mgg_lcd") is not None:
        out.append(("mofography 0.1 Å grid (end points included) misses the cavity centre (grid sampling)",
                    g("mgg_lcd") - r["A_lcd"]))
        out.append(("mofography residual (float32 grid)", r["M_lcd"] - g("mgg_lcd")))
    elif tool == "M" and q == "pld" and g("mgg_pld") is not None:
        out.append(("mofography 0.1 Å grid misses the window centre (grid sampling)", g("mgg_pld") - r["A_pld"]))
        out.append(("mofography pore-graph PLD differs from exact winding on its own grid (segmentation / windows)",
                    r["M_pld"] - g("mgg_pld")))
    elif tool == "M" and q == "pld_axis" and g(f"mgg_pld_{a}") is not None and r[f"M_pld_{a}"] is not None:
        out.append(("mofography 0.1 Å grid misses the window centre (grid sampling)", g(f"mgg_pld_{a}") - r[f"A_pld_{a}"]))
        out.append(("mofography pore-graph PLD differs from exact winding on its own grid (segmentation / windows)",
                    r[f"M_pld_{a}"] - g(f"mgg_pld_{a}")))
    return out


def cause(r, tool, q, a=None):
    """Main cause (largest named term) and the full term list as text."""
    if tool == "Z":
        return ("Zeo++ (see data/derived/zeopp_miss_analysis_v1/)", "")
    if tool == "M" and q == "channel":
        gm = r.get(f"g_mgg_channel_{a}")
        if gm is None:
            return ("not diagnosed", "")
        if gm == r[f"A_ch_{a}"]:
            return ("mofography pore graph misses a channel that winds on its own grid (segmentation / windows)", "")
        return ("mofography 0.1 Å grid closes the channel (grid sampling)", "")
    t = terms(r, tool, q, a)
    if not t:
        return ("not diagnosed", "")
    named = sorted([x for x in t if abs(x[1]) >= NOTE], key=lambda x: -abs(x[1])) or [max(t, key=lambda x: abs(x[1]))]
    detail = "; ".join(f"{name} {val:+.3f}" for name, val in t)
    return (named[0][0], detail)


def pairs_of(rows, q, x, y):
    """(framework, axis, value_x, value_y) for quantity q where both tools give a number."""
    out = []
    for r in rows:
        if q in ("lcd", "pld"):
            vx, vy = r[f"{x}_{q}"], r[f"{y}_{q}"]
            if vx is not None and vy is not None:
                out.append((r, None, vx, vy))
        elif q == "pld_axis":
            for a in AX:
                vx, vy = r[f"{x}_pld_{a}"], r[f"{y}_pld_{a}"]
                if vx is not None and vy is not None:
                    out.append((r, a, vx, vy))
        elif q == "channel":
            for a in AX:
                vx, vy = r[f"{x}_ch_{a}"], r[f"{y}_ch_{a}"]
                if vx is not None and vy is not None:
                    out.append((r, a, vx, vy))
    return out


COMPARISONS = [("Z", "lcd"), ("Z", "pld"), ("Z", "pld_axis"), ("Z", "channel"),
               ("P", "lcd"), ("P", "pld"),
               ("M", "lcd"), ("M", "pld"), ("M", "pld_axis"), ("M", "channel")]
PAIRS = [("Z", "P", "lcd"), ("Z", "P", "pld"), ("Z", "M", "lcd"), ("Z", "M", "pld"), ("Z", "M", "pld_axis"),
         ("Z", "M", "channel"), ("P", "M", "lcd"), ("P", "M", "pld")]


def stats(d):
    d = np.array(d, dtype=float)
    if not len(d):
        return {}
    return {"mean": round(float(d.mean()), 4), "median": round(float(np.median(d)), 4), "sd": round(float(d.std()), 4),
            "min": round(float(d.min()), 4), "max": round(float(d.max()), 4)}


def compare(rows, x, y, q, missing_rows):
    """Agreement of tool y with tool x on q, over the rows given (pending frameworks already
    removed). A comparison where x has a value and y has none because y failed counts as a
    disagreement (missing_rows)."""
    pr = pairs_of(rows, q, x, y)
    dis = []
    if q == "channel":
        ok = sum(vx == vy for _, _, vx, vy in pr)
        dis = [(r, a, vx, vy, None) for r, a, vx, vy in pr if vx != vy]
        n = len(pr) + len(missing_rows)
        res = {"n": n, "within": ok, "share": round(ok / n, 4) if n else None, "missing": len(missing_rows)}
    else:
        diffs = [vy - vx for _, _, vx, vy in pr]
        ok = sum(abs(dv) <= TOL for dv in diffs)
        dis = [(r, a, vx, vy, vy - vx) for (r, a, vx, vy), dv in zip(pr, diffs) if abs(dv) > TOL]
        n_missing = len(missing_rows)
        res = {"n": len(pr) + n_missing, "within": ok, "share": round(ok / (len(pr) + n_missing), 4) if pr else None,
               "missing": n_missing, f"diff_{TOOLS[y]}_minus_{TOOLS[x]}": stats(diffs)}
    return res, dis


def main():
    head, state = provenance.check_tree(OUT, "--allow-dirty" in FLAGS)
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = load()
    pending = [r["framework"] for r in all_rows if r["M_pending"]]
    agreement, disagreements = [], []
    for y, q in COMPARISONS:
        rows = [r for r in all_rows if not (y == "M" and r["M_pending"])]
        if q in ("lcd", "pld"):
            missing = [r for r in rows if r[f"A_{q}"] is not None and r[f"{y}_{q}"] is None]
        else:  # a failed run has no axis values: three missing comparisons per framework
            missing = [r for r in rows for _ in AX if y == "M" and r["M_lcd"] is None]
        res, dis = compare(rows, "A", y, q, missing)
        if y == "M":
            res["pending"] = len(pending)
        agreement.append({"reference": "atomMKS", "tool": TOOLS[y], "quantity": q, **res})
        for r in {id(r): r for r in missing}.values():
            disagreements.append({"pair": f"atomMKS vs {TOOLS[y]}", "quantity": q, "framework": r["framework"],
                                  "axis": "", "cell": r["cell"], "atomMKS": r[f"A_{q}"], TOOLS[y]: None, "diff": None,
                                  "cause": f"{TOOLS[y]} gave no value ({r.get('M_error', '')[:80]})", "terms": ""})
        for r, a, vx, vy, dv in dis:
            c, detail = cause(r, y, q, a)
            disagreements.append({"pair": f"atomMKS vs {TOOLS[y]}", "quantity": q, "framework": r["framework"],
                                  "axis": a or "", "cell": r["cell"], "atomMKS": vx, "tool": vy,
                                  "diff": None if dv is None else round(dv, 4), "cause": c, "terms": detail})
    for x, y, q in PAIRS:
        rows = [r for r in all_rows if not ("M" in (x, y) and r["M_pending"])]
        res, dis = compare(rows, x, y, q, [])
        if "M" in (x, y):
            res["pending"] = len(pending)
        agreement.append({"reference": TOOLS[x], "tool": TOOLS[y], "quantity": q, **res})
        for r, a, vx, vy, dv in dis:
            parts = []
            for t in (x, y):
                if t == "Z":
                    continue
                key = q if q != "pld_axis" else "pld_axis"
                ref = r[f"A_{q}"] if q in ("lcd", "pld") else (r[f"A_pld_{a}"] if q == "pld_axis" else r[f"A_ch_{a}"])
                val = r[f"{t}_{q}"] if q in ("lcd", "pld") else (r[f"{t}_pld_{a}"] if q == "pld_axis" else r[f"{t}_ch_{a}"])
                if q == "channel":
                    off = val != ref
                else:
                    off = ref is not None and val is not None and abs(val - ref) > NOTE
                if off:
                    parts.append(f"{TOOLS[t]}: {cause(r, t, key, a)[0]}")
            disagreements.append({"pair": f"{TOOLS[x]} vs {TOOLS[y]}", "quantity": q, "framework": r["framework"],
                                  "axis": a or "", "cell": r["cell"], "atomMKS": None, "tool": None,
                                  TOOLS[x] + "_value": vx, TOOLS[y] + "_value": vy,
                                  "diff": None if dv is None else round(dv, 4),
                                  "cause": " | ".join(parts) or "offsets of opposite sign, each below tolerance/3",
                                  "terms": ""})
    # outputs
    keys = list(dict.fromkeys(k for r in all_rows for k in r))
    with open(OUT / "merged.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)
    with open(OUT / "agreement.csv", "w", newline="") as fh:
        flat = []
        for a in agreement:
            f = {k: v for k, v in a.items() if not isinstance(v, dict)}
            for k, v in a.items():
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        f[f"diff_{kk}"] = vv
            flat.append(f)
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for f in flat for k in f)))
        w.writeheader()
        w.writerows(flat)
    with open(OUT / "disagreements.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for d in disagreements for k in d)))
        w.writeheader()
        w.writerows(disagreements)
    by_cause = defaultdict(Counter)
    for d in disagreements:
        by_cause[f"{d['pair']} / {d['quantity']}"][d["cause"]] += 1
    summary = {"status": "INTERIM: mofography incomplete" if pending else "complete",
               "mofography_pending": pending, "n_mofography_pending": len(pending),
               "tolerance_A": TOL, "tolerance_key": "tolerances.reference_tools_diameter_A",
               "agreement": agreement, "disagreements_by_cause": {k: dict(v) for k, v in by_cause.items()},
               "n_disagreements": len(disagreements)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    prov = provenance.record(
        __file__, CFG, head, state,
        inputs={k: {"path": rel(v), "sha256": provenance.sha256(v)} for k, v in FILES.items()}
        | ({"diagnostics": {"path": rel(DIAG), "sha256": provenance.sha256(DIAG)}}
           if DIAG.exists() else {}),
        parameters={"tolerance_A": TOL, "cause_threshold_A": NOTE},
        sha256={p: provenance.sha256(provenance.PKG / p) for p in
                ("config/ch4_validation.toml", "scripts/ch4/gate0_three_references.py")})
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=2, default=str) + "\n")
    for a in agreement:
        print(f"{a['reference']:>10} vs {a['tool']:<10} {a['quantity']:<9} {a['within']}/{a['n']} = {a['share']}")
    print(f"{len(disagreements)} disagreements; mofography pending: {len(pending)}; wrote {OUT}")


if __name__ == "__main__":
    main()
