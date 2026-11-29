"""Gate 0 tests for the new geometry core (Ch4 spec §5): T1, T2, T3, T5, T6, T7, T8, T10.

T4 (slabs) and T9 (channels) belong to later queue items (A2, A3).
`uv run pytest` runs the fast tests; `uv run pytest -m slow` runs T7 (needs h = 0.05 Å)
and T10 (every orthogonal IZA framework).
"""

import functools
import re
import subprocess
import sys
import warnings
from pathlib import Path

import ase
import ase.io
import numpy as np
import pytest
from scipy import ndimage

from atommks import ch4_config
from atommks.geometry import F_at, distance_field, lcd
from atommks.percolation import limiting_diameters, percolation_brackets, winding

# Every radius, spacing, reference value and tolerance comes from config/ch4_validation.toml
# (or the file named by ATOMMKS_CH4_CONFIG). Change it there and rerun; see that file's header.
CFG = ch4_config.load()
RADII = CFG.radii
H = CFG.h_production
TOL = CFG.tol
PERIODIC = (True, True, True)
IZA_DIR = Path(__file__).parents[1] / "datasets" / "iza_zeolites"
# T8 reference: the IZA page values (config [reference.iza_page]) under the configured mode.
# "geometry_1.35" subtracts iza_offset_A = 0.06 Å: the IZA numbers sit 0.06 Å above the
# grid-free 1.35 Å hard-sphere value of these CIFs (logbook A1; checked independently in the
# kickoff logbook). "iza_page" uses the printed values unchanged.
IZA_PAGE = CFG.iza_page
REFERENCE = CFG.reference


def field(atoms, h=H):
    return distance_field(atoms, h, radii=RADII, r_cut=CFG.r_cut)

def read_iza(fw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # ASE: "crystal system ... is not interpreted"
        return ase.io.read(IZA_DIR / f"{fw}.cif")


def describe(atoms, h=H):
    """(LCD, [PLD_a, PLD_b, PLD_c]) in Å."""
    F, grid = field(atoms, h)
    return lcd(atoms, F, grid, radii=RADII, r_cut=CFG.r_cut)[0], limiting_diameters(F, grid.pbc, tol=CFG.bisection_tol)


@functools.cache
def describe_iza(fw, h):
    return describe(read_iza(fw), h)


def close(values, reference, tol):
    """Same None pattern, and every number within tol."""
    return all((v is None) == (r is None) and (v is None or abs(v - r) <= tol) for v, r in zip(values, reference))


def voxel_centres(n, h=H):
    return np.stack(np.meshgrid(*[(np.arange(k) + 0.5) * h for k in n], indexing="ij"), -1)


# T1: synthetic fields ------------------------------------------------------------------

def test_T1_cylinder():
    """F = R - (distance from the axis); axis along c through voxel centres. Open along c only."""
    R, X = 1.5, voxel_centres((41, 41, 30))
    F = R - np.hypot(X[..., 0] - X[20, 20, 0, 0], X[..., 1] - X[20, 20, 0, 1])
    a, b, c = limiting_diameters(F, PERIODIC)
    assert a is None and b is None and abs(c - 2 * R) <= H


def test_T1_slit():
    """F = w - |z - z0|: a slit open along a and b, closed across c."""
    w, X = 1.2, voxel_centres((30, 30, 41))
    F = w - np.abs(X[..., 2] - X[0, 0, 20, 2])
    a, b, c = limiting_diameters(F, PERIODIC)
    assert abs(a - 2 * w) <= H and abs(b - 2 * w) <= H and c is None


def test_T1_cylinder_off_grid_bias():
    """Axis midway between four voxel centres: the sampled maximum is R - h/sqrt(2), so the
    diameter is low by sqrt(2) h, more than the spec's 'within h'. Documents the sampling bias."""
    R, X = 1.5, voxel_centres((40, 40, 30))
    F = R - np.hypot(X[..., 0] - 2.0, X[..., 1] - 2.0)
    c = limiting_diameters(F, PERIODIC)[2]
    assert c == pytest.approx(2 * R - np.sqrt(2) * H, abs=1e-5)


# T2, T3: simple cubic crystal, plain and tilted cell -------------------------------------

A = 6.0
LCD_SC = 2 * (A * np.sqrt(3) / 2 - RADII["Si"])  # 7.692: cube centre to corner atoms
PLD_SC = 2 * (A / np.sqrt(2) - RADII["Si"])  # 5.785: centre of the square window
CELLS = {"cubic": [[A, 0, 0], [0, A, 0], [0, 0, A]], "tilted": [[A, 0, 0], [A, A, 0], [0, 0, A]]}


@functools.cache
def simple_cubic(cell):
    return describe(ase.Atoms("Si", positions=[[0, 0, 0]], cell=CELLS[cell], pbc=True))


def test_T2_simple_cubic():
    L, P = simple_cubic("cubic")
    tol = TOL["T2_T3_known_crystal_A"]
    assert abs(L - LCD_SC) <= tol and close(P, [PLD_SC] * 3, tol)


def test_T3_tilted_cell():
    """Same lattice with b' = a + b. b' winds through the b channel (displacement b' - a')."""
    (L2, P2), (L3, P3) = simple_cubic("cubic"), simple_cubic("tilted")
    assert abs(L3 - L2) <= 2 * H and close(P3, P2, 2 * H)


def test_T3_field_matches_brute_force_in_triclinic_cell():
    """F_at against an explicit lattice sum, in a thin, skewed cell with three elements."""
    cell = np.array([[5.0, 0, 0], [4.0, 3.0, 0], [1.0, -1.5, 3.5]])
    atoms = ase.Atoms("SiOH", scaled_positions=[[0.1, 0.2, 0.3], [0.6, 0.5, 0.9], [0.95, 0.05, 0.5]],
                      cell=cell, pbc=True)
    points = np.random.default_rng(0).uniform(-1, 2, (300, 3)) @ cell  # inside and outside the cell
    shifts = np.stack(np.meshgrid(*[np.arange(-8, 9)] * 3, indexing="ij"), -1).reshape(-1, 3) @ cell
    images = atoms.positions[:, None, :] + shifts[None]  # (atom, shift, xyz)
    radii = np.array([RADII[s] for s in atoms.get_chemical_symbols()])
    d = np.linalg.norm(points[:, None, None, :] - images[None], axis=-1)  # (point, atom, shift)
    brute = (d.min(axis=2) - radii).min(axis=1)
    assert np.allclose(F_at(atoms, points, radii=RADII), brute, atol=1e-9)


# T5: blocked, open, and the winding algorithm on small masks -----------------------------

def test_T5_blocked_and_open():
    assert limiting_diameters(-np.ones((20, 20, 20)), PERIODIC) == [None, None, None]
    assert winding(np.ones((20, 20, 20), bool), PERIODIC) == (True, True, True)
    assert winding(np.ones((20, 20, 20), bool), (True, True, False)) == (True, True, False)
    assert limiting_diameters(np.ones((20, 20, 20)), (True, True, False)) == [2.0, 2.0, None]


def test_T5_pocket_across_the_boundary_does_not_wind():
    mask = np.zeros((10, 10, 10), bool)
    mask[np.ix_([9, 0, 1], [9, 0, 1], [9, 0, 1])] = True  # one blob split over all eight corners
    assert winding(mask, PERIODIC) == (False, False, False)


def test_T5_diagonal_channel_winds_along_a_and_b():
    mask = np.zeros((10, 10, 10), bool)
    mask[np.arange(10), np.arange(10), 5] = True  # a 26-connected line along a + b
    assert winding(mask, PERIODIC) == (True, True, False)


# T6: invariance on MFI -------------------------------------------------------------------

@pytest.fixture(scope="module")
def mfi():
    atoms = read_iza("MFI")
    F, grid = field(atoms, H)
    return atoms, F, grid, describe_iza("MFI", H)


def test_T6_translation(mfi):
    atoms, _, _, (L0, P0) = mfi
    moved = atoms.copy()
    moved.translate(np.random.default_rng(1).uniform(0, 1, 3) @ atoms.cell[:])
    L, P = describe(moved)
    assert abs(L - L0) <= 2 * H and close(P, P0, 2 * H)


def test_T6_cyclic_permutation_of_axes(mfi):
    atoms, _, _, (L0, P0) = mfi
    permuted = ase.Atoms(atoms.get_chemical_symbols(), positions=atoms.positions,
                         cell=atoms.cell[:][[1, 2, 0]], pbc=True)
    L, P = describe(permuted)
    assert abs(L - L0) <= 2 * H and close(P, [P0[1], P0[2], P0[0]], 2 * H)


def test_T6_supercell_2x2x2(mfi):
    atoms, _, _, (L0, P0) = mfi
    L, P = describe(atoms.repeat((2, 2, 2)))
    assert abs(L - L0) <= 2 * H and close(P, P0, 2 * H)


def test_T6_recell_a_plus_b(mfi):
    """New cell (a + b, b, c). A lattice vector n1 a + n2 b + n3 c is (n1, n2 - n1, n3) in the new
    basis, so PLD along b' is the original crystal's free sphere for loops with n2 != n1, not
    PLD_b. In MFI the a channel (4.6 Å) winds along b', so PLD_b' > PLD_b by about 0.23 Å."""
    atoms, F, grid, (L0, _) = mfi
    expected = limiting_diameters(F, grid.pbc, tol=CFG.bisection_tol, directions=[(1, 0, 0), (-1, 1, 0), (0, 0, 1)])
    cell = atoms.cell[:]
    recelled = ase.Atoms(atoms.get_chemical_symbols(), positions=atoms.positions,
                         cell=[cell[0] + cell[1], cell[1], cell[2]], pbc=True)
    L, P = describe(recelled)
    assert abs(L - L0) <= 2 * H and close(P, expected, 2 * H)


# T7, T8: convergence and published values ------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("fw", ["MFI", "LTA", "FAU"])
def test_T7_convergence(fw):
    """Successive differences (h = 0.2 -> 0.1 -> 0.05 Å) shrink, and the last is below 0.1 Å.
    The spec's condition, kept as written. Sampling bias depends on where voxel centres fall
    relative to the window, not only on h, so it can fail for a correct field (logbook A1)."""
    v = {h: [describe_iza(fw, h)[0], *describe_iza(fw, h)[1]] for h in CFG.h_convergence}
    h0, h1, h2 = CFG.h_convergence
    d1 = np.abs(np.subtract(v[h1], v[h0]))
    d2 = np.abs(np.subtract(v[h2], v[h1]))
    print(f"\nT7 {fw}: values {v}\n  |h1-h0| = {d1.round(4)}  |h2-h1| = {d2.round(4)}")
    assert np.all(d2 < TOL["T7_last_step_A"]) and np.all(d2 <= d1)


@pytest.mark.parametrize("fw", list(REFERENCE))
def test_T8_published_values(fw):
    L, P = describe_iza(fw, H)
    print(f"\nT8 {fw} [{CFG.reference_mode}]: LCD {L:.3f} PLD {np.round(P, 3)}  "
          f"reference {REFERENCE[fw]}  IZA page {IZA_PAGE[fw]}")
    assert close([L, *P], REFERENCE[fw], TOL["T8_published_A"])


# T10: exact winding against the tiling method --------------------------------------------

def winds_tiling(mask, axis):
    """The review's method (iza_pld_check.py), rewritten for 26-connectivity: tile two cells
    along `axis`, make the transverse axes periodic, and ask whether some voxel is connected to
    its own image one cell along. No false positives; can miss loops longer than two cells."""
    M = np.moveaxis(mask, axis, 0)
    n, m1, m2 = M.shape
    lab, k = ndimage.label(np.pad(np.concatenate([M, M]), ((0, 0), (1, 1), (1, 1)), mode="wrap"),
                           structure=np.ones((3, 3, 3)))
    parent = list(range(k + 1))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ring = np.ones((m1 + 2, m2 + 2), bool)
    ring[1:-1, 1:-1] = False
    j, kk = np.nonzero(ring)  # pad voxels are images of home voxels: join their labels
    p, q = lab[:, j, kk], lab[:, (j - 1) % m1 + 1, (kk - 1) % m2 + 1]
    for x, y in set(zip(p[(p > 0) & (q > 0)].tolist(), q[(p > 0) & (q > 0)].tolist())):
        parent[find(x)] = find(y)
    root = np.array([find(i) for i in range(k + 1)])
    first, second = root[lab[:n, 1:-1, 1:-1]], root[lab[n:, 1:-1, 1:-1]]
    return bool(np.any((first == second) & (first > 0)))


def _angles(path):
    text = path.read_text()
    return [float(re.search(rf"_cell_angle_{x}\s+([\d.]+)", text).group(1)) for x in ("alpha", "beta", "gamma")]


ORTHOGONAL = [p.stem for p in sorted(IZA_DIR.glob("*.cif")) if np.allclose(_angles(p), 90)]


@pytest.mark.slow
@pytest.mark.parametrize("fw", ORTHOGONAL)
def test_T10_exact_vs_tiling(fw):
    """On the brackets found by the exact method, the tiling method must give the same answer:
    winds at lo, does not wind at hi, and no channel where the exact method finds none."""
    F, grid = field(read_iza(fw), H)
    brackets = percolation_brackets(F, grid.pbc, tol=CFG.bisection_tol)
    for axis, b in enumerate(brackets):
        if b is None:
            assert not winds_tiling(F > 0, axis), (fw, axis)
            continue
        lo, hi = b
        assert winds_tiling(F > 0 if lo == 0 else F >= lo, axis), (fw, axis, b)
        assert hi == lo or not winds_tiling(F >= hi, axis), (fw, axis, b)
    print(f"\nT10 {fw}: PLD {[None if b is None else round(2 * b[0], 3) for b in brackets]} agree")


# Packaging -------------------------------------------------------------------------------

def test_core_imports_without_legacy_extra():
    code = ("import sys, atommks.geometry, atommks.percolation; "
            "print([m for m in ('skimage', 'numba', 'toolz', 'edt', 'torch') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
