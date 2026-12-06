"""Helpers for tests/test_measures.py and tests/test_twopoint.py (MKS work order of 2026-12-05, §6.2, Gate T).

- `record(test_id, **values)`: prints the measured values and, if ATOMMKS_GATE_T_RECORD names a file, appends
  them to it as one JSON line (the Gate T report is built from that file).
- Fixtures shared by both test files: the sphere crystals of the GM tests, the Wang pilot structures with their
  channel directions, and closed forms.
- **The planner's reference implementation** (TP12, GM2): `planner_lags`, `planner_hat`, `planner_radial`,
  `planner_axial` copied unchanged from scratch/verification_2026-12-05/two_point_tolerances.py, and
  `planner_area_hat` from grid_surface_area.py (PROGRESS X-34, X-36). They are a second implementation to
  compare against, as the work order asks; atommks.twopoint and atommks.measures do not use them. The
  planner's `axial` computes q as sqrt(|r|^2 - p^2), which loses digits for lags on the axis (§5.5).
"""

import csv
import functools
import itertools
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
from ase import Atoms
from numpy.polynomial import Polynomial

from atommks import ch4_config
from atommks.geometry import PeriodicField, distance_field

PKG = Path(__file__).resolve().parents[1]
WORKSPACE = PKG.parents[1]
SUMMARY = WORKSPACE / "data" / "derived" / "wang_descriptors_v1" / "summary.csv"
CFG = ch4_config.load()
RADII, R_CUT = CFG.radii, CFG.r_cut

# --- recording measured values ----------------------------------------------------------------------------


def _plain(v):
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return _plain(v.tolist())
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    return v


def record(test_id, **values):
    """Print the measured values of one test and append them to $ATOMMKS_GATE_T_RECORD (JSON lines)."""
    values = _plain(values)
    print(f"[{test_id}] " + json.dumps(values))
    path = os.environ.get("ATOMMKS_GATE_T_RECORD")
    if path:
        with open(path, "a") as fh:
            fh.write(json.dumps({"id": test_id, **values}) + "\n")


# --- sphere crystals (GM1-GM3, GM7, TP4, TP11) ------------------------------------------------------------

A0 = 10.0
R_SI = 1.35
CELLS = {
    "cubic": np.eye(3) * A0,
    "sheared": np.array([[A0, 0, 0], [A0, A0, 0], [0, 0, A0]]),  # the same crystal as "cubic"
    "skewed": np.array([[A0, 0, 0], [3.0, A0, 0], [2.0, 4.0, A0]]),  # det 1000
}
POSITIONS = np.random.default_rng(20261205).uniform(0, A0, size=(6, 3))  # the planner's six generic positions
LATTICE_POSITION = np.array([0.3, 0.7, 1.1])  # lies on the voxel lattice (TP4)
SMALL_SPHERE_POSITION = np.array([1.234, 2.345, 3.456])  # the planner's position for the small spheres


@functools.cache
def sphere_field(cell_name, position, h, radius=R_SI):
    """(F, grid) of one Si sphere of the given radius at Cartesian `position` (a tuple) in CELLS[cell_name]."""
    atoms = Atoms("Si", positions=[list(position)], cell=CELLS[cell_name], pbc=True)
    return distance_field(atoms, h, radii={"Si": radius}, r_cut=R_CUT)


def sphere_s2_nodes(R, volume, dr, n_nodes):
    """Closed form for one sphere: solid-solid two-point statistic phi (1 - 3r/(4R) + r^3/(16 R^3)) for r < 2R,
    0 beyond (valid while r < nearest image distance - 2R), hat-averaged over a continuum of lags in 3-D
    (weight hat_k(r) r^2), integrated exactly piece by piece. Same nodes and hat as twopoint.RadialNodes."""
    phi = 4.0 / 3.0 * np.pi * R ** 3 / volume
    s2 = phi * Polynomial([1.0, -3.0 / (4.0 * R), 0.0, 1.0 / (16.0 * R ** 3)])
    r2 = Polynomial([0.0, 0.0, 1.0])
    out = []
    for k in range(n_nodes):
        num = den = 0.0
        pieces = ((max((k - 1) * dr, 0.0), k * dr, Polynomial([-(k - 1.0), 1.0 / dr])),
                  (k * dr, (k + 1) * dr, Polynomial([k + 1.0, -1.0 / dr])))
        for lo, hi, hat in pieces:
            if hi <= lo:
                continue
            w = (hat * r2).integ()
            den += w(hi) - w(lo)
            top = min(hi, 2 * R)
            if top > lo:
                ws = (hat * r2 * s2).integ()
                num += ws(top) - ws(lo)
        out.append(num / den)
    return np.array(out)


def legacy_shell_area(F, grid):
    """The legacy rule (porosity.get_asa, re-implemented here, not imported): voxels gained by a periodic
    3 x 3 x 3 dilation of the solid, times h^2, per cell volume (GM7)."""
    from scipy import ndimage
    solid = np.asarray(F) < 0
    grown = ndimage.maximum_filter(solid.astype(np.uint8), size=3, mode="wrap") > 0
    volume = abs(np.linalg.det(np.asarray(grid.cell, float)))
    return float((grown.sum() - solid.sum()) * grid.h ** 2 / volume)


# --- Wang structures --------------------------------------------------------------------------------------

PILOT = ("h8001310", "h8001386", "bof", "h8212223")


@functools.cache
def _wang_index():
    sys.path.insert(0, str(PKG / "scripts" / "ch4"))
    import structure_readers as sr  # noqa: E402
    return sr, {i: (p, r) for i, p, r in sr.list_wang()}


def wang_available():
    try:
        return SUMMARY.exists() and len(_wang_index()[1]) > 0
    except Exception:
        return False


@functools.cache
def wang_atoms(sid):
    sr, index = _wang_index()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sr.read(*index[sid])[0]


@functools.cache
def wang_winding(sid):
    with open(SUMMARY) as fh:
        for row in csv.DictReader(fh):
            if row["id"] == sid:
                return tuple(int(x) for x in row["channel_winding_vector"].split())
    raise KeyError(sid)


@functools.cache
def wang_field(sid, h):
    return distance_field(wang_atoms(sid), h, radii=RADII, r_cut=R_CUT)


# --- off-grid Monte Carlo (TP10) --------------------------------------------------------------------------


def mc_radial_void(atoms, dr, n_nodes, m=150_000, seed=20261205):
    """Off-grid estimate of the hat-weighted radial two-point statistic of the void (F >= 0), without the grid.

    For node k: m points x uniform in the cell, m distances drawn from the hat around k dr (|k + T| dr with T
    triangular on [-1, 1]), directions uniform on the sphere; each pair weighted by r^2, so the estimate is the
    same hat-weighted shell average over a continuum of lags as the grid's radial form. Returns (mean, s.e.)."""
    rng = np.random.default_rng(seed)
    field = PeriodicField(atoms, RADII, R_CUT)
    C = np.asarray(atoms.cell[:], float)
    x = rng.random((m, 3)) @ C
    void_x = field.at(x) >= 0
    mean, se = np.zeros(n_nodes), np.zeros(n_nodes)
    for k in range(n_nodes):
        rr = dr * np.abs(k + rng.triangular(-1.0, 0.0, 1.0, m))
        v = rng.normal(size=(m, 3))
        v /= np.linalg.norm(v, axis=1)[:, None]
        hit = (void_x & (field.at(x + rr[:, None] * v) >= 0)).astype(float)
        w = rr ** 2
        mean[k] = np.sum(w * hit) / np.sum(w)
        se[k] = np.sqrt(np.sum(w ** 2 * (hit - mean[k]) ** 2)) / np.sum(w)
    return mean, se


# --- the planner's reference implementation (copied unchanged; see module docstring) ----------------------

R_MAX, DR = 12.0, 0.2
PAR_MAX, PERP_MAX, D = 12.0, 10.0, 0.4
NPAR, NPERP = int(round(PAR_MAX / D)), int(round(PERP_MAX / D))


def planner_lags(grid, r_max):
    C, n = np.asarray(grid.cell, float), np.asarray(grid.n)
    vol = abs(np.linalg.det(C))
    width = [vol / np.linalg.norm(np.cross(C[(i + 1) % 3], C[(i + 2) % 3])) for i in range(3)]
    m = [int(np.ceil(r_max / w)) for w in width]
    frac = np.stack(np.meshgrid(*[np.arange(k) / k for k in n], indexing="ij"), -1).reshape(-1, 3)
    base = frac @ C
    reach = 0.5 * max(np.linalg.norm(np.asarray(s) @ C) for s in itertools.product((-1, 1), repeat=3))
    centre = np.array([0.5, 0.5, 0.5]) @ C
    for s in itertools.product(*[range(-k, k) for k in m]):
        shift = np.asarray(s, float) @ C
        if np.linalg.norm(shift + centre) - reach > r_max:
            continue
        yield base + shift


def planner_hat(x):
    i = np.floor(x).astype(np.int64)
    t = x - i
    return ((i, 1.0 - t), (i + 1, t))


def planner_radial(A, grid, r_max=R_MAX, dr=DR):
    nb = int(round(r_max / dr))
    num, den, a = np.zeros(nb + 2), np.zeros(nb + 2), A.ravel()
    for r in planner_lags(grid, r_max + dr):
        d = np.sqrt(np.einsum("ij,ij->i", r, r))
        keep = d < r_max + dr
        for i, w in planner_hat(d[keep] / dr):
            i = np.minimum(i, nb + 1)
            num += np.bincount(i, w * a[keep], nb + 2)
            den += np.bincount(i, w, nb + 2)
    return num[:nb] / np.maximum(den[:nb], 1e-300)


def planner_axial(A, grid, u):
    shape = (NPAR + 2, NPERP + 2)
    num, den, a = np.zeros(shape[0] * shape[1]), np.zeros(shape[0] * shape[1]), A.ravel()
    for r in planner_lags(grid, float(np.hypot(PAR_MAX + D, PERP_MAX + D))):
        par = np.abs(r @ u)
        perp = np.sqrt(np.maximum(np.einsum("ij,ij->i", r, r) - par**2, 0.0))
        keep = (par < PAR_MAX + D) & (perp < PERP_MAX + D)
        for i, wi in planner_hat(par[keep] / D):
            for j, wj in planner_hat(perp[keep] / D):
                b = np.minimum(i, NPAR + 1) * shape[1] + np.minimum(j, NPERP + 1)
                num += np.bincount(b, wi * wj * a[keep], num.size)
                den += np.bincount(b, wi * wj, num.size)
    num, den = num.reshape(shape)[:NPAR, :NPERP], den.reshape(shape)[:NPAR, :NPERP]
    return (num / np.maximum(den, 1e-300)).ravel()


def planner_area_hat(F, t, delta):
    return float(np.mean(np.maximum(0.0, 1.0 - np.abs(F.astype(np.float64) - t) / delta))) / delta
