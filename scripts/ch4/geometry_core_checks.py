"""Queue items A1, A1b: the new geometry core on the six T8 frameworks, at h = 0.1 and 0.05 Å.

Run from code/atomMKS:
    uv run python scripts/ch4/geometry_core_checks.py [OUT_DIR]
Default OUT_DIR: <workspace>/data/derived/geometry_core_checks_v2

Writes:
  iza_reference_table.csv: one row per framework and quantity (LCD, PLD_a, PLD_b, PLD_c),
      with the IZA value, the new core at h = 0.1 and 0.05 Å (refined as config [refinement]
      says; columns h<h>_grid: the A1/A2 values, LCD from the 5 highest voxels and grid-only PLD,
      from the same field), and the differences;
  provenance.json: git commit, whether the working tree is dirty, SHA-256 of the core files
      and the CIFs, parameters, timings, package versions, date.
"""

import csv
import hashlib
import json
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import ase.io

from atommks import ch4_config
from atommks.bottleneck import free_sphere_diameters
from atommks.geometry import WORKERS, distance_field, lcd

PKG = Path(__file__).resolve().parents[2]  # code/atomMKS
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else PKG.parents[1] / "data" / "derived" / "geometry_core_checks_v2"
CIF_DIR = PKG / "datasets" / "iza_zeolites"
# All settings come from config/ch4_validation.toml (or ATOMMKS_CH4_CONFIG); see its header.
CFG = ch4_config.load()
SPACINGS = (CFG.h_production, CFG.h_validation)
TOL = CFG.bisection_tol
IZA_PAGE = CFG.iza_page
REFERENCE = CFG.reference
QUANTITIES = ("lcd", "pld_a", "pld_b", "pld_c")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", str(PKG), *args], capture_output=True, text=True).stdout.strip()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, timings, grids = [], {}, {}
    for fw, ref in REFERENCE.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            atoms = ase.io.read(CIF_DIR / f"{fw}.cif")
        values, grid_values = {}, {}
        for h in SPACINGS:
            t0 = time.perf_counter()
            F, grid = distance_field(atoms, h, radii=CFG.radii, r_cut=CFG.r_cut)
            pld, info = free_sphere_diameters(atoms, F, grid, return_info=True, **CFG.pld_kwargs())
            values[h] = [lcd(atoms, F, grid, radii=CFG.radii, r_cut=CFG.r_cut, **CFG.lcd_kwargs())[0], *pld]
            grid_values[h] = [lcd(atoms, F, grid, radii=CFG.radii, r_cut=CFG.r_cut, n_starts=5, local_maxima=False)[0],
                              *info["grid"]]
            timings[f"{fw}_h{h}"] = round(time.perf_counter() - t0, 2)
            grids[f"{fw}_h{h}"] = list(grid.n)
            del F
        for k, (q, iza, r) in enumerate(zip(QUANTITIES, IZA_PAGE[fw], ref)):
            row = {"framework": fw, "quantity": q, "iza_page": iza, "reference": r, "reference_mode": CFG.reference_mode}
            for h in SPACINGS:
                x, g = values[h][k], grid_values[h][k]
                row[f"h{h}"] = None if x is None else round(x, 4)
                row[f"diff_h{h}"] = None if x is None else round(x - r, 4)
                row[f"h{h}_grid"] = None if g is None else round(g, 4)
                row[f"diff_h{h}_grid"] = None if g is None else round(g - r, 4)
            rows.append(row)
            print(row, flush=True)
    with open(OUT / "iza_reference_table.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    core = ["atommks/geometry.py", "atommks/percolation.py", "atommks/bottleneck.py", "atommks/ch4_config.py",
            "config/ch4_validation.toml",
            "tests/test_geometry_core.py",
            "scripts/ch4/geometry_core_checks.py", "pyproject.toml", "uv.lock"]
    provenance = {
        "script": "code/atomMKS/scripts/ch4/geometry_core_checks.py",
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_head": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "working_tree": "uncommitted working tree" if git("status", "--porcelain") else "clean",
        "sha256": {p: sha256(PKG / p) for p in core} | {f"datasets/iza_zeolites/{fw}.cif": sha256(CIF_DIR / f"{fw}.cif") for fw in REFERENCE},
        "config": CFG.summary(),
        "parameters": {"spacings_A": SPACINGS, "radii_A": CFG.radii, "r_cut_A": CFG.r_cut, "bisection_tol_r_A": TOL,
                       "refinement": CFG.refinement, "kdtree_workers": WORKERS,
                       "grid_columns": "h<h>_grid: LCD from the 5 highest voxels, PLD grid-only (A1/A2)"},
        "grid_n": grids,
        "seconds_per_framework_and_h": timings,
        "versions": {p: version(p) for p in ("numpy", "scipy", "ase")} | {"python": sys.version.split()[0]},
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"wrote {OUT / 'iza_reference_table.csv'} and provenance.json")


if __name__ == "__main__":
    main()
