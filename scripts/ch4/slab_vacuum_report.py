"""Queue item A2: the vacuum report for the 845 study slabs (Ch4 spec §4.3).

Run from code/atomMKS:
    uv run python scripts/ch4/slab_vacuum_report.py [OUT_DIR] [--allow-dirty] [--limit=N]
(about 20 min: ASE's CIF reader is slow on the large slabs, e.g. 33 s for 3,504 atoms)
Default OUT_DIR: <workspace>/data/derived/slab_vacuum_report_v1 (needs a clean commit).

For every CIF in data/raw/slabs_likely_min_energy/ it runs prepare_slab (min_vacuum and radii
from config/ch4_validation.toml) and records the cell, the c tilt from the slab normal, the
largest gap, the thickness, the free vacuum before padding and whether the cell was padded.

Writes:
  slabs.csv: one row per slab;
  summary.json: distributions and counts, including a check of the 2026-11-28 review audit
      (395 slabs with c tilted, 449 with non-orthogonal cells, gap 12-76% of c);
  provenance.json.
"""

import csv
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import ase.io
import numpy as np

from atommks import ch4_config
from atommks.slab import prepare_slab

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402

CFG = ch4_config.load()
SLAB_DIR = provenance.WORKSPACE / "data" / "raw" / "slabs_likely_min_energy"
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = Path(ARGS[0]) if ARGS else provenance.DERIVED / "slab_vacuum_report_v1"
LIMIT = next((int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--limit=")), None)  # trial runs only


def to_json(obj):
    return json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n"


def stats(x):
    x = np.asarray(x, float)
    q = np.percentile(x, [0, 5, 25, 50, 75, 95, 100])
    return dict(zip(("min", "p5", "p25", "median", "p75", "p95", "max"), np.round(q, 4).tolist())) | {
        "mean": round(float(x.mean()), 4)}


def main():
    head, state = provenance.check_tree(OUT, "--allow-dirty" in sys.argv)
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(SLAB_DIR.glob("*.cif"))
    if LIMIT:
        if OUT.resolve().is_relative_to(provenance.DERIVED.resolve()):
            sys.exit("--limit is for trial runs outside data/derived/")
        files = files[::max(1, len(files) // LIMIT)][:LIMIT]
    rows = []
    for f in files:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            atoms = ase.io.read(f)
        alpha, beta, gamma = atoms.cell.cellpar()[3:]
        _, info = prepare_slab(atoms, min_vacuum=CFG.min_vacuum, radii=CFG.radii)
        counts = Counter(atoms.get_chemical_symbols())
        a, b, c = atoms.cell.lengths()
        rows.append({
            "file": f.name, "framework": f.name.split("ff-")[0].removeprefix("zz_"),
            "n_atoms": len(atoms), "n_Si": counts.get("Si", 0), "n_O": counts.get("O", 0), "n_H": counts.get("H", 0),
            "a": round(a, 4), "b": round(b, 4), "c": round(c, 4),
            "alpha": round(alpha, 4), "beta": round(beta, 4), "gamma": round(gamma, 4),
            "c_tilt_deg": round(info.c_tilt_deg, 4),
            "c_perp": round(info.c_perp_before, 4), "gap": round(info.gap, 4),
            "gap_fraction": round(info.gap / info.c_perp_before, 4),
            "thickness": round(info.thickness, 4), "free_vacuum_before": round(info.free_vacuum_before, 4),
            "padded": info.padded, "padding": round(info.padding, 4), "c_perp_after": round(info.c_perp, 4),
        })
    with open(OUT / "slabs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def off90(r, keys, tol):
        return any(abs(r[k] - 90) > tol for k in keys)

    tol_o, tol_a = CFG.orthogonal_angle_tol, CFG.audit_angle_tol
    counts = {}
    for name, tol in (("orthogonal_angle_tol_deg", tol_o), ("audit_angle_tol_deg", tol_a)):
        counts[f"{name}={tol}"] = {
            "non_orthogonal": sum(off90(r, ("alpha", "beta", "gamma"), tol) for r in rows),
            "c_tilted_alpha_or_beta_off_90": sum(off90(r, ("alpha", "beta"), tol) for r in rows),
            "c_tilt_from_normal_above_tol": sum(r["c_tilt_deg"] > tol for r in rows),
            "gamma_off_90": sum(off90(r, ("gamma",), tol) for r in rows),
        }
    fv = [r["free_vacuum_before"] for r in rows]
    summary = {
        "n_files": len(rows),
        "min_vacuum_A": CFG.min_vacuum,
        "padded": sum(r["padded"] for r in rows),
        "padding_A_among_padded": stats([r["padding"] for r in rows if r["padded"]]) if any(r["padded"] for r in rows) else None,
        "free_vacuum_before_A": stats(fv),
        "free_vacuum_histogram_A": dict(zip(
            [f"{lo}-{lo + 5}" for lo in range(0, 60, 5)] + ["60+"],
            np.histogram(fv, bins=list(range(0, 65, 5)) + [1e9])[0].tolist())),
        "gap_fraction_of_c_perp": stats([r["gap_fraction"] for r in rows]),
        "thickness_A": stats([r["thickness"] for r in rows]),
        "c_tilt_deg_among_tilted": stats([r["c_tilt_deg"] for r in rows if r["c_tilt_deg"] > tol_o]),
        "cell_counts": counts,
        "slabs_with_H": sum(r["n_H"] > 0 for r in rows),
        "frameworks": len({r["framework"] for r in rows}),
        "review_audit_claim": {"c_tilted": 395, "non_orthogonal": 449, "gamma_off_90": 181,
                               "gap_fraction_min_median_max": [0.12, 0.44, 0.76],
                               "source": "scratch/review_2026-11-28_checks/slab_cell_audit.txt (0.5 deg threshold)"},
    }
    (OUT / "summary.json").write_text(to_json(summary))
    prov = provenance.record(__file__, CFG, head, state,
                             inputs={"folder": "data/raw/slabs_likely_min_energy", "n_cif": len(files),
                                     "manifest_sha256": provenance.manifest_sha256(files)},
                             sha256={p: provenance.sha256(provenance.PKG / p) for p in
                                     ("atommks/slab.py", "config/ch4_validation.toml", "scripts/ch4/slab_vacuum_report.py")},
                             parameters={"min_vacuum_A": CFG.min_vacuum, "radii_A": CFG.radii,
                                         "orthogonal_angle_tol_deg": tol_o, "audit_angle_tol_deg": tol_a})
    (OUT / "provenance.json").write_text(to_json(prov))
    print(to_json(summary))


if __name__ == "__main__":
    main()
