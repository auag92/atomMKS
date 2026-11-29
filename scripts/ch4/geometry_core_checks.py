"""Queue item A1: the new geometry core on the six T8 frameworks, at h = 0.1 and 0.05 Å.

Run from code/atomMKS:
    uv run python scripts/ch4/geometry_core_checks.py [OUT_DIR]
Default OUT_DIR: <workspace>/data/derived/geometry_core_checks_v0

Writes:
  iza_reference_table.csv: one row per framework and quantity (LCD, PLD_a, PLD_b, PLD_c),
      with the IZA value, the new core at h = 0.1 and 0.05 Å, and the differences;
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

from atommks.geometry import RADII, WORKERS, distance_field, lcd
from atommks.percolation import limiting_diameters

PKG = Path(__file__).resolve().parents[2]  # code/atomMKS
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else PKG.parents[1] / "data" / "derived" / "geometry_core_checks_v0"
CIF_DIR = PKG / "datasets" / "iza_zeolites"
SPACINGS = (0.1, 0.05)
TOL = 0.005
# IZA database, europe.iza-structure.org/IZA-SC/framework.php?ID=<n>, read 2026-11-28 (same table as tests/).
IZA = {"MFI": (6.36, 4.70, 4.46, 4.46), "LTA": (11.05, 4.21, 4.21, 4.21), "FAU": (11.24, 7.35, 7.35, 7.35),
       "CHA": (7.37, 3.72, 3.72, 3.72), "DDR": (7.66, 3.65, 3.65, 2.63), "AFI": (8.30, 2.22, 2.22, 7.42)}
QUANTITIES = ("lcd", "pld_a", "pld_b", "pld_c")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", str(PKG), *args], capture_output=True, text=True).stdout.strip()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, timings, grids = [], {}, {}
    for fw, ref in IZA.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            atoms = ase.io.read(CIF_DIR / f"{fw}.cif")
        values = {}
        for h in SPACINGS:
            t0 = time.perf_counter()
            F, grid = distance_field(atoms, h)
            values[h] = [lcd(atoms, F, grid)[0], *limiting_diameters(F, grid.pbc, tol=TOL)]
            timings[f"{fw}_h{h}"] = round(time.perf_counter() - t0, 2)
            grids[f"{fw}_h{h}"] = list(grid.n)
            del F
        for q, iza, *v in zip(QUANTITIES, ref, *(values[h] for h in SPACINGS)):
            row = {"framework": fw, "quantity": q, "iza": iza}
            for h, x in zip(SPACINGS, v):
                row[f"h{h}"] = None if x is None else round(x, 4)
                row[f"diff_h{h}"] = None if x is None else round(x - iza, 4)
            rows.append(row)
            print(row, flush=True)
    with open(OUT / "iza_reference_table.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    core = ["atommks/geometry.py", "atommks/percolation.py", "tests/test_geometry_core.py",
            "scripts/ch4/geometry_core_checks.py", "pyproject.toml", "uv.lock"]
    provenance = {
        "script": "code/atomMKS/scripts/ch4/geometry_core_checks.py",
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_head": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "working_tree": "uncommitted working tree" if git("status", "--porcelain") else "clean",
        "sha256": {p: sha256(PKG / p) for p in core} | {f"datasets/iza_zeolites/{fw}.cif": sha256(CIF_DIR / f"{fw}.cif") for fw in IZA},
        "parameters": {"spacings_A": SPACINGS, "radii_A": RADII, "r_cut_A": 12.0, "bisection_tol_r_A": TOL,
                       "lcd_refinement": "Nelder-Mead from the 5 highest voxels", "kdtree_workers": WORKERS},
        "grid_n": grids,
        "seconds_per_framework_and_h": timings,
        "versions": {p: version(p) for p in ("numpy", "scipy", "ase")} | {"python": sys.version.split()[0]},
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"wrote {OUT / 'iza_reference_table.csv'} and provenance.json")


if __name__ == "__main__":
    main()
