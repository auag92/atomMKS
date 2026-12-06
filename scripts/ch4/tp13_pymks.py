# /// script
# requires-python = ">=3.11,<3.12"
# # PyMKS 0.4.1 (the latest release, 2021) cannot be built on Python 3.12: its versioneer calls
# # configparser.SafeConfigParser, removed in 3.12. On 3.11 it also needs pkg_resources (setuptools < 70)
# # and pyarrow (today's dask.dataframe imports it). atommks itself declares Python >= 3.12, so it is not a
# # dependency here: its modules are imported from the source tree (they need only numpy, scipy and ase).
# dependencies = ["pymks==0.4.1", "setuptools<70", "pyarrow", "numpy", "scipy", "ase"]
# ///
"""Gate T, test TP13 (optional) of the MKS work order of 2026-12-05 (notes/mks_two_point_work_order.md §6.2).

PyMKS's two-point routine (pymks.two_point_stats, periodic, default cut-off) against atommks.twopoint.autocorrelation
on the raw 3-D array, for two Wang structures with orthogonal cells (bof, h8212223) at h = 0.2 Å, void indicator
[F >= 0] and the level [F >= 1.0]. PyMKS returns sum_s m[s] m[s + r] / S, fftshifted over the spatial axes and cut to
the centred cube of +-cutoff voxels, cutoff = floor((min n - 1) / 2) (its largest; it never returns the whole array of
a grid that is not cubic). It is compared with the same cube of numpy.fft.fftshift of ours (zero lag at index n // 2,
as PyMKS's center_slice). Pass: largest difference < 1e-10.

Run (about a minute the first time, to build the environment):
  uv run code/atomMKS/scripts/ch4/tp13_pymks.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[2]  # code/atomMKS
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / "scripts" / "ch4"))

import pymks  # noqa: E402
import structure_readers as sr  # noqa: E402
from pymks import two_point_stats  # noqa: E402

from atommks import ch4_config  # noqa: E402
from atommks.geometry import distance_field  # noqa: E402
from atommks.twopoint import autocorrelation  # noqa: E402

TOL = 1e-10


def main():
    cfg = ch4_config.load()
    wang = {i: (p, r) for i, p, r in sr.list_wang()}
    rows, worst = {}, 0.0
    for sid in ("bof", "h8212223"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            atoms = sr.read(*wang[sid])[0]
        angles = atoms.cell.cellpar()[3:]
        assert np.allclose(angles, 90.0), (sid, angles)
        F, grid = distance_field(atoms, 0.2, radii=cfg.radii, r_cut=cfg.r_cut)
        for t in (0.0, 1.0):
            m = (F >= np.float64(t)).astype(np.float64)
            theirs = np.asarray(two_point_stats(m[None], m[None], periodic_boundary=True))[0]
            cut = (theirs.shape[0] - 1) // 2
            assert cut == (min(m.shape) - 1) // 2 and theirs.shape == (2 * cut + 1,) * 3
            ours = np.fft.fftshift(autocorrelation(m))[tuple(slice(k // 2 - cut, k // 2 + cut + 1) for k in m.shape)]
            diff = float(np.abs(ours - theirs).max())
            rows[f"{sid} t={t}"] = {"grid": list(grid.n), "compared_cube": list(theirs.shape), "max_abs_diff": diff,
                                    "phi": float(m.mean()), "pymks_zero_lag": float(theirs[cut, cut, cut])}
            worst = max(worst, diff)
    out = {"id": "TP13", "pymks_version": pymks.__version__, "python": sys.version.split()[0], "rows": rows,
           "max_abs_diff": worst, "tol": TOL, "passed": worst < TOL}
    print(json.dumps(out, indent=1))
    return 0 if worst < TOL else 1


if __name__ == "__main__":
    sys.exit(main())
