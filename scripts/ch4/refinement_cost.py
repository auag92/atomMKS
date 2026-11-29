"""Queue item A1b: cost per structure of the off-grid refinement, before and after.

Run from code/atomMKS:
    uv run python scripts/ch4/refinement_cost.py OUT_DIR [--h=0.1] [--only=LTA,MFI] [--repeat=2] [--allow-dirty]

For each framework (data/raw/iza_bulk_structures), one process, one KD-tree thread, frameworks in turn:
  field   distance_field at spacing h;
  before  geometry.lcd from the 5 highest voxels + percolation.limiting_diameters (grid-only; A1/A2);
  after   geometry.lcd with config [refinement] seeds + bottleneck.free_sphere_diameters (refined).
Each part is timed `repeat` times and the minimum kept (the machine is shared). Writes cost.csv
(seconds per part, totals, ratio after/before) and provenance.json.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import ase.io  # noqa: E402
import numpy as np  # noqa: E402

from atommks import ch4_config  # noqa: E402
from atommks.bottleneck import free_sphere_diameters  # noqa: E402
from atommks.geometry import distance_field, lcd  # noqa: E402
from atommks.percolation import limiting_diameters  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402

CFG = ch4_config.load()
FLAGS = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True) for a in sys.argv[1:] if a.startswith("--")}
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = Path(ARGS[0])
H = float(FLAGS.get("--h", CFG.h_production))
REPEAT = int(FLAGS.get("--repeat", 2))
FRAMEWORKS = FLAGS.get("--only", "DFT,LTA,AFI,CHA,TON,CON,MFI,MEI,KFI,FAU").split(",")
IZA_DIR = provenance.WORKSPACE / "data" / "raw" / "iza_bulk_structures"


def best_of(fn):
    times, out = [], None
    for _ in range(REPEAT):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return min(times), out


def main():
    head, state = provenance.check_tree(OUT, "--allow-dirty" in FLAGS)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for fw in FRAMEWORKS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            atoms = ase.io.read(IZA_DIR / f"{fw}.cif")
        t_field, (F, grid) = best_of(lambda: distance_field(atoms, H, radii=CFG.radii, r_cut=CFG.r_cut, workers=1))
        t_lcd0, lcd0 = best_of(lambda: lcd(atoms, F, grid, radii=CFG.radii, r_cut=CFG.r_cut, n_starts=5,
                                           local_maxima=False)[0])
        t_pld0, pld0 = best_of(lambda: limiting_diameters(F, grid.pbc, tol=CFG.bisection_tol))
        t_lcd1, lcd1 = best_of(lambda: lcd(atoms, F, grid, radii=CFG.radii, r_cut=CFG.r_cut, **CFG.lcd_kwargs())[0])
        t_pld1, pld1 = best_of(lambda: free_sphere_diameters(atoms, F, grid, workers=1, **CFG.pld_kwargs()))
        before, after = t_field + t_lcd0 + t_pld0, t_field + t_lcd1 + t_pld1
        row = {"framework": fw, "h_A": H, "grid_n": "x".join(map(str, grid.n)), "n_voxels": int(np.prod(grid.n)),
               "field_s": round(t_field, 3), "lcd_before_s": round(t_lcd0, 3), "pld_before_s": round(t_pld0, 3),
               "lcd_after_s": round(t_lcd1, 3), "pld_after_s": round(t_pld1, 3),
               "total_before_s": round(before, 3), "total_after_s": round(after, 3),
               "ratio_after_before": round(after / before, 3),
               "lcd_before": round(lcd0, 5), "lcd_after": round(lcd1, 5),
               **{f"pld_{a}_before": (None if p is None else round(p, 5)) for a, p in zip("abc", pld0)},
               **{f"pld_{a}_after": (None if p is None else round(p, 5)) for a, p in zip("abc", pld1)}}
        rows.append(row)
        print(row, flush=True)
        del F
    with open(OUT / "cost.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ratios = np.array([r["ratio_after_before"] for r in rows])
    summary = {"ratio_after_before": {"median": float(np.median(ratios)), "min": float(ratios.min()),
                                      "max": float(ratios.max())},
               "total_before_s": round(sum(r["total_before_s"] for r in rows), 2),
               "total_after_s": round(sum(r["total_after_s"] for r in rows), 2)}
    prov = provenance.record(__file__, CFG, head, state, parameters={"h_A": H, "repeat_min_of": REPEAT,
                             "processes": 1, "kdtree_workers": 1, "frameworks": FRAMEWORKS,
                             "refinement": CFG.refinement}, summary=summary,
                             load_average_at_end=os.getloadavg())
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
