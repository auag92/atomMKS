"""Gate 0 tests for the new geometry core (Ch4 spec §5): T1, T2, T3, T5, T6, T7, T8, T10,
and the off-grid refinement of queue item A1b (tests named test_A1b_*).

T4 (slabs) is in test_slab.py; T9 (channels) belongs to A3.
`uv run pytest` runs the fast tests; `uv run pytest -m slow` runs T7 (needs h = 0.05 Å),
T10 (every orthogonal IZA framework) and the A1b checks at h = 0.05 Å.

Since A1b, `describe` reports refined diameters: LCD from Nelder-Mead on F_at started at every
grid local maximum near the top (geometry.lcd), PLD_i from bottleneck.free_sphere_diameters
(exact saddles of F on the grid's basin graph). Both follow config [refinement]; with
pld_refine = false the PLD is the grid-only value of A1/A2. T1, T5 and T10 test the grid-level
percolation itself and stay grid-only.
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
from atommks.bottleneck import free_sphere_diameters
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


def describe(atoms, h=H, directions=None):
    """(LCD, [PLD_a, PLD_b, PLD_c]) in Å, refined as config [refinement] says."""
    F, grid = field(atoms, h)
    return (lcd(atoms, F, grid, radii=RADII, r_cut=CFG.r_cut, **CFG.lcd_kwargs())[0],
            free_sphere_diameters(atoms, F, grid, directions=directions, **CFG.pld_kwargs()))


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
    expected = free_sphere_diameters(atoms, F, grid, directions=[(1, 0, 0), (-1, 1, 0), (0, 0, 1)], **CFG.pld_kwargs())
    cell = atoms.cell[:]
    recelled = ase.Atoms(atoms.get_chemical_symbols(), positions=atoms.positions,
                         cell=[cell[0] + cell[1], cell[1], cell[2]], pbc=True)
    L, P = describe(recelled)
    assert abs(L - L0) <= 2 * H and close(P, expected, 2 * H)


# T7, T8: convergence and published values ------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("fw", ["MFI", "LTA", "FAU"])
def test_T7_convergence(fw):
    """All spacings in h_convergence (0.2, 0.1, 0.05 Å) give the same LCD and PLD_a/b/c within
    T7_spacing_agreement_A (0.01 Å); an axis with no channel must have none at every spacing.
    Apaar's condition, 2026-11-29. It replaces "successive differences shrink and the last is below
    0.1 Å", which compared floating-point noise once PLD was refined off the grid (logbook A1b)."""
    v = {h: [describe_iza(fw, h)[0], *describe_iza(fw, h)[1]] for h in CFG.h_convergence}
    spreads = []
    for q in range(4):
        vals = [v[h][q] for h in CFG.h_convergence]
        assert all(x is None for x in vals) or all(x is not None for x in vals), (fw, q, vals)
        spreads.append(0.0 if vals[0] is None else max(vals) - min(vals))
    print(f"\nT7 {fw}: values {v}\n  spread over spacings (LCD, PLD_a, PLD_b, PLD_c) = {np.round(spreads, 6)}")
    assert max(spreads) <= TOL["T7_spacing_agreement_A"]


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


# A1b: off-grid refinement ----------------------------------------------------------------

def test_A1b_refine_false_is_the_grid_value(mfi):
    """refine=False keeps the A1/A2 grid-only PLD, for comparison."""
    atoms, F, grid, _ = mfi
    kw = dict(CFG.pld_kwargs(), refine=False)
    assert free_sphere_diameters(atoms, F, grid, **kw) == limiting_diameters(F, grid.pbc, tol=CFG.bisection_tol)


def _lta_exact():
    """LTA's 8-ring window (centre at fractional (1/2, 1/2, 0)) and alpha-cage (1/2, 1/2, 1/2), from F_at."""
    atoms = read_iza("LTA")
    pts = np.array([[0.5, 0.5, 0.0], [0.5, 0.5, 0.5]]) @ atoms.cell[:]
    window, cage = 2 * F_at(atoms, pts, radii=RADII, r_cut=CFG.r_cut)
    return atoms, window, cage


# h giving n = 120 (even), 119 (odd) near 0.1 Å, and 239 (odd), 240 (even) near 0.05 Å, on a = 11.919 Å
LTA_SPACINGS = [pytest.param(0.1, 120, id="h0.1-n120"), pytest.param(0.1002, 119, id="h0.1002-n119"),
                pytest.param(0.05, 239, id="h0.05-n239", marks=pytest.mark.slow),
                pytest.param(0.0498, 240, id="h0.0498-n240", marks=pytest.mark.slow)]


@pytest.mark.parametrize("h, n", LTA_SPACINGS)
def test_A1b_LTA_window_at_any_grid_alignment(h, n):
    """Grid PLDs of LTA depend on whether a voxel centre falls on the window (A1: n = 239 gives the
    exact 4.1537, n = 240 gives 4.080). Refined: within 0.01 Å of the exact window for even and odd
    n, and LCD within 0.005 Å of the exact cage."""
    atoms, window, cage = _lta_exact()
    F, grid = field(atoms, h)
    assert grid.n == (n, n, n)
    L = lcd(atoms, F, grid, radii=RADII, r_cut=CFG.r_cut, **CFG.lcd_kwargs())[0]
    P = free_sphere_diameters(atoms, F, grid, **CFG.pld_kwargs())
    G = limiting_diameters(F, grid.pbc, tol=CFG.bisection_tol)
    print(f"\nA1b LTA h={h} n={n}: PLD {np.round(P, 4)} (grid {np.round(G, 4)}), exact {window:.4f}; "
          f"LCD {L:.4f}, exact {cage:.4f}")
    assert all(abs(p - window) <= 0.01 for p in P)
    assert abs(L - cage) <= 0.005


def _competition(kind, h=0.2):
    """Two windows that the grid ranks the wrong way round (radii Si 1.35, O 1.31; h = 0.2 Å).

    series: cell a x a x 2a, a = 6. An Si layer and an O layer, each with a square window; every
        path along c crosses both, so PLD_c = 2 (a/sqrt(2) - 1.35), the Si window. Its centre is on a
        voxel centre; the larger O window is half a voxel off in x and y, so the grid reads it lower
        and takes it for the bottleneck.
    parallel: one layer of Si rows along x with alternating spacings 5.8 and 6.0 (cell 11.8 x 6 x 6):
        two rectangular windows side by side, either is enough, so PLD_c = the larger one. The small
        window is on a voxel centre, the large one half a voxel off in x; the grid sees only the small.
    Returns (atoms, radii, true PLD_c, the other window's diameter)."""
    radii = {"Si": 1.35, "O": 1.31, "H": 1.20}
    if kind == "series":
        a = 6.0
        atoms = ase.Atoms("SiO", positions=[[h / 2, h / 2, h / 2], [0.0, 0.0, a + h / 2]], cell=[a, a, 2 * a], pbc=True)
        return atoms, radii, 2 * (a / np.sqrt(2) - 1.35), 2 * (a / np.sqrt(2) - 1.31)
    w1, w2, b = 5.8, 6.0, 6.0
    x0, y0 = h / 2 - (w1 / 2) % h, h / 2 - (b / 2) % h
    atoms = ase.Atoms("Si2", positions=[[x0, y0, h / 2], [x0 + w1, y0, h / 2]], cell=[w1 + w2, b, 6.0], pbc=True)
    return atoms, radii, 2 * (0.5 * np.hypot(w2, b) - 1.35), 2 * (0.5 * np.hypot(w1, b) - 1.35)


@pytest.mark.parametrize("kind", ["series", "parallel"])
def test_A1b_competing_bottlenecks(kind):
    """The reported value is still the largest r for which {F >= r} winds when the grid misranks
    two windows: refining only the grid's bottleneck would give the other window's value."""
    h = 0.2
    atoms, radii, true, other = _competition(kind, h)
    F, grid = distance_field(atoms, h, radii=radii, r_cut=CFG.r_cut)
    pc = free_sphere_diameters(atoms, F, grid, radii=radii, r_cut=CFG.r_cut, tol=CFG.bisection_tol,
                               settings=CFG.pld_kwargs()["settings"])[2]
    gc = limiting_diameters(F, grid.pbc, tol=CFG.bisection_tol)[2]
    print(f"\nA1b {kind}: refined {pc:.4f}, true {true:.4f}, grid {gc:.4f}, other window {other:.4f}")
    assert abs(pc - true) <= 0.002
    assert abs(pc - other) >= 0.05
    if kind == "series":
        assert gc < true - 0.1  # the grid's bottleneck is the (larger, off-grid) O window
    else:
        assert gc <= other + 0.002  # the grid never sees the larger window


@pytest.mark.slow
@pytest.mark.parametrize("h", [0.1, 0.05])
def test_A1b_CON_included_sphere(h):
    """CON (A2): starting Nelder-Mead from the 5 highest voxels found a lower maximum, 0.011 Å low at
    h = 0.05. With every local maximum near the top as a seed: the same LCD at both spacings, equal
    to an independent lattice-sum clearance at the centre, and no higher clearance on a fine search
    around the centre."""
    atoms = read_iza("CON")
    F, grid = field(atoms, h)
    L, x = lcd(atoms, F, grid, radii=RADII, r_cut=CFG.r_cut, **CFG.lcd_kwargs())
    old = lcd(atoms, F, grid, radii=RADII, r_cut=CFG.r_cut, n_starts=CFG.lcd_kwargs()["n_starts"], local_maxima=False)[0]
    shifts = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3) @ atoms.cell[:]
    images = (atoms.positions[:, None, :] + shifts[None]).reshape(-1, 3)  # explicit lattice sum, no KD-tree
    radius = np.repeat([RADII[sym] for sym in atoms.get_chemical_symbols()], len(shifts))

    def brute(points):
        return np.concatenate([2 * (np.linalg.norm(c[:, None, :] - images[None], axis=-1) - radius).min(axis=1)
                               for c in np.array_split(points, max(1, len(points) // 64))])

    g = np.linspace(-0.05, 0.05, 11)
    around = x + np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    print(f"\nA1b CON h={h}: LCD {L:.5f} (top-5 seeds {old:.5f}); brute force at centre {brute(x[None])[0]:.5f}, "
          f"max on +-0.05 A cube {brute(around).max():.5f}")
    assert abs(brute(x[None])[0] - L) <= 1e-6
    assert brute(around).max() <= L + 1e-6
    assert L >= old


ZEOPP_V1 = Path(__file__).parents[3] / "data" / "derived" / "zeopp_reference_v1" / "iza.csv"
# Frameworks whose 231-framework run exposed a refinement failure while A1b was developed (logbook
# 2026-11-29_A1b-refinement): tiny maxima of F between two saddles (ITN, TON, CON), saddles just
# beyond 3h of the grid pass (AEN, RWR), grid basins inside windows (MON, BCT, OSO, SOS), and a
# merged-basin offset sign (ISV). Zeo++ is self-consistent on all their axes.
A1B_CONTROLS = ["AEN", "BCT", "CON", "ISV", "ITN", "MON", "OSO", "RWR", "SOS", "TON"]


@pytest.mark.slow
@pytest.mark.skipif(not ZEOPP_V1.exists(), reason="needs data/derived/zeopp_reference_v1/iza.csv")
@pytest.mark.parametrize("fw", A1B_CONTROLS)
def test_A1b_controls_match_zeopp(fw):
    """Refined PLD_a/b/c at h_production within A1b_controls_vs_zeopp_A of Zeo++ (same 1.35 Å radii)."""
    import csv
    with open(ZEOPP_V1) as fh:
        row = next(r for r in csv.DictReader(fh) if r["framework"] == fw)
    zeopp = [float(row[f"zeopp_df_{a}"]) for a in "abc"]
    _, P = describe_iza(fw, H)
    print(f"\nA1b control {fw}: refined {np.round(P, 5)}  Zeo++ {zeopp}")
    assert all(abs(p - z) <= TOL["A1b_controls_vs_zeopp_A"] for p, z in zip(P, zeopp))


# Packaging -------------------------------------------------------------------------------

def test_core_imports_without_legacy_extra():
    code = ("import sys, atommks.geometry, atommks.percolation; "
            "print([m for m in ('skimage', 'numba', 'toolz', 'edt', 'torch') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
