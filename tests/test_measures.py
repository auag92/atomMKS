"""Gate T, grid measures: tests GM1 to GM7 of the MKS work order of 2026-12-05 (notes/mks_two_point_work_order.md
§6.2), for atommks.measures (volume fraction and surface area straight from the distance field, §5.3).

Tolerances are the work order's, copied here unchanged; "measured" values in comments are the planner's. A
test that misses is reported with its measured value, not loosened. Each test records what it measured with
twopoint_helpers.record (set ATOMMKS_GATE_T_RECORD=<file> to collect them; `pytest -s` prints them).
GM4 needs h = 0.05 Å and is marked slow.

GM5b and GM5c (added by item M1b, 2026-12-06, after the orchestrator's review of M1) test that the accessible
surface area does not depend on how the cell is described; their tolerances are set here from measured
discretisation errors (reasons beside each), not taken from the work order.
"""

import itertools
import warnings

import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial import cKDTree

from atommks import measures
from atommks.descriptors import accessible_fraction
from atommks.geometry import Grid, distance_field
from twopoint_helpers import (CELLS, POSITIONS, R_CUT, R_SI, RADII, SMALL_SPHERE_POSITION, legacy_shell_area,
                              planner_area_hat, record, sphere_field, wang_atoms, wang_available, wang_field)

DELTA = 0.2
needs_wang = pytest.mark.skipif(not wang_available(), reason="Wang structures or descriptor table not found")


def _sphere_runs(h, cells=("cubic", "sheared", "skewed"), radius=R_SI, positions=POSITIONS):
    for name in cells:
        volume = abs(np.linalg.det(CELLS[name]))
        for p in positions:
            F, grid = sphere_field(name, tuple(float(x) for x in p), h, radius)
            yield name, volume, F, grid


# GM1 ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("h, tol", [(0.2, 0.02), (0.1, 0.005)])  # measured 1.0% and 0.18%
def test_GM1_volume_fraction_sphere(h, tol):
    errs = {}
    for name, volume, F, _ in _sphere_runs(h):
        exact = 4.0 / 3.0 * np.pi * R_SI ** 3 / volume
        errs.setdefault(name, []).append((1.0 - measures.volume_fraction(F, 0.0)) / exact - 1.0)
    worst = {k: max(v, key=abs) for k, v in errs.items()}
    record(f"GM1 h={h}", worst_rel_err_by_cell=worst, max_abs_rel_err=max(abs(x) for x in worst.values()), tol=tol)
    assert max(abs(x) for x in worst.values()) <= tol


# GM2 ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("h, tol", [(0.2, 0.015), (0.1, 0.010)])  # measured 0.62% and 0.40%
def test_GM2_surface_area_sphere(h, tol):
    errs, vs_planner = {}, 0.0
    for name, volume, F, _ in _sphere_runs(h):
        exact = 4.0 * np.pi * R_SI ** 2 / volume
        s = measures.surface_area(F, 0.0, DELTA)
        errs.setdefault(name, []).append(s / exact - 1.0)
        vs_planner = max(vs_planner, abs(s - planner_area_hat(F, 0.0, DELTA)))
    worst = {k: max(v, key=abs) for k, v in errs.items()}
    record(f"GM2 h={h}", worst_rel_err_by_cell=worst, max_abs_rel_err=max(abs(x) for x in worst.values()), tol=tol,
           max_abs_diff_vs_planner_area_hat=vs_planner)
    assert max(abs(x) for x in worst.values()) <= tol
    assert vs_planner < 1e-12


# GM3 ------------------------------------------------------------------------------------------------------

def test_GM3_curvature_term_small_spheres():
    """Relative error minus delta^2 / (6 R^2), within +-0.3 percentage points; cubic cell, h = 0.1. Measured at the
    planner's position and at the six generic positions."""
    h, tol = 0.1, 0.003
    rows, worst = {}, 0.0
    for radius in (0.9, 0.6, 0.45, 0.3):
        predicted = DELTA ** 2 / (6 * radius ** 2)
        errs = []
        for p in [SMALL_SPHERE_POSITION, *POSITIONS]:
            F, _ = sphere_field("cubic", tuple(float(x) for x in p), h, radius)
            errs.append(measures.surface_area(F, 0.0, DELTA) / (4 * np.pi * radius ** 2 / 1000.0) - 1.0)
        dev = [e - predicted for e in errs]
        rows[f"R={radius}"] = {"err_planner_position": errs[0], "err_range": [min(errs), max(errs)],
                               "predicted": predicted, "max_abs_deviation": max(abs(x) for x in dev)}
        worst = max(worst, max(abs(x) for x in dev))
    record("GM3", by_radius=rows, max_abs_deviation_pp=100 * worst, tol_pp=100 * tol)
    assert worst <= tol


# GM4 ------------------------------------------------------------------------------------------------------

@pytest.mark.slow
@needs_wang
def test_GM4_convergence_h01_vs_h005():
    rows, worst_a, worst_v = {}, 0.0, 0.0
    for sid in ("h8001310", "bof"):
        F1, _ = wang_field(sid, 0.1)
        F05, _ = wang_field(sid, 0.05)
        for t in (0.0, 1.0, 1.5, 2.0):
            da = measures.surface_area(F1, t) / measures.surface_area(F05, t) - 1.0
            dv = measures.volume_fraction(F1, t) / measures.volume_fraction(F05, t) - 1.0
            rows[f"{sid} t={t}"] = {"area_rel_diff": da, "phi_rel_diff": dv}
            worst_a, worst_v = max(worst_a, abs(da)), max(worst_v, abs(dv))
    record("GM4", rows=rows, max_abs_area_rel_diff=worst_a, max_abs_phi_rel_diff=worst_v, tol_area=0.002, tol_phi=0.003)
    assert worst_a <= 0.002  # measured 0.04%
    assert worst_v <= 0.003  # measured 0.07%


# GM5 ------------------------------------------------------------------------------------------------------

def _cylinder_and_cavity(h=0.1, Rc=3.0, Rs=2.5, cell=(16.0, 16.0, 10.0), axis_xy=(4.0, 4.0), cavity=(11.5, 11.5, 5.0)):
    """Synthetic field on an orthogonal grid: solid everywhere except a straight cylindrical pore along z (winds)
    and one closed spherical cavity (does not): F = max(Rc - rho, Rs - |x - c|), minimum image, float32."""
    L = np.asarray(cell)
    n = tuple(int(np.ceil(x / h)) for x in L)
    x = [(np.arange(k) + 0.5) * (Lk / k) for k, Lk in zip(n, L)]
    X, Y, Z = np.meshgrid(*x, indexing="ij")

    def wrap(d, Lk):
        return d - Lk * np.round(d / Lk)

    rho = np.hypot(wrap(X - axis_xy[0], L[0]), wrap(Y - axis_xy[1], L[1]))
    dist = np.sqrt(wrap(X - cavity[0], L[0]) ** 2 + wrap(Y - cavity[1], L[1]) ** 2 + wrap(Z - cavity[2], L[2]) ** 2)
    F = np.maximum(Rc - rho, Rs - dist).astype(np.float32)
    grid = Grid(np.diag(L), n, h, (True, True, True), float(np.prod(L) / np.prod(n)))
    return F, grid, L


def test_GM5_accessible_surface_area_synthetic():
    Rc, Rs = 3.0, 2.5
    F, grid, L = _cylinder_and_cavity(Rc=Rc, Rs=Rs)
    volume = float(np.prod(L))
    rows, worst = {}, 0.0
    for t in (0.0, 0.5):
        cyl, sph = 2 * np.pi * (Rc - t) * L[2], 4 * np.pi * (Rs - t) ** 2
        parts = measures.accessible_surface_area(F, grid, t, DELTA, parts=True)
        tot, acc = parts["total"] * volume, parts["accessible"] * volume
        e_tot, e_acc = tot / (cyl + sph) - 1.0, acc / cyl - 1.0
        e_inacc = parts["inaccessible"] * volume / sph - 1.0
        rows[f"t={t}"] = {"total_A2": tot, "expected_total_A2": cyl + sph, "total_rel_err": e_tot,
                          "accessible_A2": acc, "expected_accessible_A2": cyl, "accessible_rel_err": e_acc,
                          "inaccessible_rel_err_vs_cavity": e_inacc, "unreached_A2": parts["unreached"] * volume,
                          "n_unreached": parts["n_unreached"], "reach_A": parts["reach"]}
        worst = max(worst, abs(e_tot), abs(e_acc))
    record("GM5 synthetic", rows=rows, max_abs_rel_err=worst, tol=0.02)
    assert worst <= 0.02


def _winding_mask_by_tiling(pore):
    """Independent of atommks.percolation: the voxels of a fully periodic mask whose periodic component winds.
    Tile the cell 3 x 3 x 3, label with the same 26-neighbour structure (no wrapping), and keep a central-tile
    voxel if its label reaches the outer layer of the block. A winding component's lift is connected and
    unbounded, so it always reaches it; a closed component's copy stays inside the block when it spans less than
    one cell beyond the central tile (true for the cavities of the structures used here; a failure would show
    as a mismatch, not a pass)."""
    big = np.tile(pore, (3, 3, 3))
    lab, _ = ndimage.label(big, structure=np.ones((3, 3, 3), dtype=int))
    edge = np.zeros_like(big)
    for ax in range(3):
        sl = [slice(None)] * 3
        sl[ax] = 0
        edge[tuple(sl)] = True
        sl[ax] = -1
        edge[tuple(sl)] = True
    reach_edge = np.zeros(lab.max() + 1, dtype=bool)
    reach_edge[np.unique(lab[edge & big])] = True
    reach_edge[0] = False
    n = pore.shape
    return reach_edge[lab[n[0]:2 * n[0], n[1]:2 * n[1], n[2]:2 * n[2]]]


@needs_wang
def test_GM5_accessible_le_total_real():
    """On real structures (h = 0.2, all 17 levels):
      - the accessible mask `measures.accessible_mask` equals, voxel for voxel, an independent construction
        (`_winding_mask_by_tiling`: 3 x 3 x 3 tiling and scipy.ndimage.label); its mean equals the descriptor
        `descriptors.accessible_fraction` (which returns only the fraction, so the fractions are what is compared
        with it);
      - accessible <= total. This holds by construction (the accessible weight is a subset of the shell weights),
        so it is a sanity check, not evidence that the rule attributes the right voxels: GM5b and GM5c are."""
    levels = [0.25 * k for k in range(17)]
    rows, ok = {}, True
    for sid in ("h8001310", "bof"):
        F, grid = wang_field(sid, 0.2)
        r = []
        for t in levels:
            p = measures.accessible_surface_area(F, grid, t, DELTA, parts=True)
            acc_mask, pore = measures.accessible_mask(F, grid.pbc, t)
            mask_same = bool(np.array_equal(acc_mask, _winding_mask_by_tiling(pore)))
            frac_same = float(acc_mask.mean()) == accessible_fraction(F, grid.pbc, t)
            ok &= p["accessible"] <= p["total"] + 1e-15 and mask_same and frac_same
            r.append([t, p["total"], p["accessible"], p["unreached"], p["n_unreached"], float(acc_mask.mean()),
                      mask_same, frac_same])
        rows[sid] = r
    record("GM5 real", columns=["t", "total", "accessible", "unreached", "n_unreached", "accessible_fraction",
                                "mask_same_as_tiling", "fraction_same_as_descriptors"], rows=rows, all_ok=ok)
    assert ok


# GM5b, GM5c: re-description invariance (added by M1b) ----------------------------------------------------

_WIN_L = np.array([10.0, 10.0, 8.0])
_WIN_RC = _WIN_RS = 2.0
_WIN_AXIS = np.array([2.5, 5.0])
_WIN_RW = 0.4  # free radius of the window: closed for t > 0.4
_WIN_CAV = np.array([2.5 + _WIN_RC + _WIN_RS - 2 * _WIN_RW, 5.0, 4.0])  # F's saddle in the window is _WIN_RW
_WIN_DESCRIPTIONS = {  # the same orthogonal lattice, described by other bases (smallest angle between vectors)
    "orthogonal": [[10, 0, 0], [0, 10, 0], [0, 0, 8]],
    "b'=b+a (45.0 deg)": [[10, 0, 0], [10, 10, 0], [0, 0, 8]],
    "b'=b+2a (26.6 deg)": [[10, 0, 0], [20, 10, 0], [0, 0, 8]],
    "b'=b+4a (14.0 deg)": [[10, 0, 0], [40, 10, 0], [0, 0, 8]],
    "c'=c+b (38.7 deg)": [[10, 0, 0], [0, 10, 0], [0, 10, 8]],
    "c'=c+3b (14.9 deg)": [[10, 0, 0], [0, 10, 0], [0, 30, 8]],
}


def _window_field(cell, h):
    """Channel (radius Rc along z) and cavity (radius Rs) joined by a window of free radius 0.4 Å, on the grid
    of the description `cell`: F = max(Rc - rho, Rs - |x - c|) with minimum images of the orthogonal lattice,
    float32. Also returns `chan`, the voxels where the channel term attains the max (the reference)."""
    cell = np.asarray(cell, dtype=np.float64)
    n = tuple(int(np.ceil(np.linalg.norm(cell[i]) / h)) for i in range(3))
    frac = np.stack(np.meshgrid(*[(np.arange(k) + 0.5) / k for k in n], indexing="ij"), -1).reshape(-1, 3)
    X = frac @ cell

    def mi(d, Lk):
        return d - Lk * np.round(d / Lk)

    rho = np.hypot(mi(X[:, 0] - _WIN_AXIS[0], _WIN_L[0]), mi(X[:, 1] - _WIN_AXIS[1], _WIN_L[1]))
    dist = np.sqrt(sum(mi(X[:, k] - _WIN_CAV[k], _WIN_L[k]) ** 2 for k in range(3)))
    fc, fs = _WIN_RC - rho, _WIN_RS - dist
    F = np.maximum(fc, fs).astype(np.float32).reshape(n)
    grid = Grid(cell, n, h, (True, True, True), abs(np.linalg.det(cell)) / np.prod(n))
    return F, (fc >= fs).reshape(n), grid


def test_GM5b_redescription_invariance_synthetic():
    """The accessible area must not depend on how the cell is described. The window case of the M1 review
    (scratch/mks_phase1_2026-12-06/review_m1/refute_leak/syn.py) at h = 0.1 Å:
      - t = 0.5 Å (window closed, by 0.1 Å): accessible against the channel's own share of the shell weights
        (voxels where the channel term attains the max in F, computed on the same grid, so the only difference
        is how the rule attributes solid-side voxels near the window), and the descriptions against each other;
      - t = 0 (window open, one winding component): accessible = total.
    Preconditions asserted in every description: the cavity's pore voxels are not accessible at t = 0.5 and are
    at t = 0 (at h = 0.2 the grid bridges the 0.2 Å gap in the b' descriptions, so the case is run at h = 0.1).
    Measured with the M1 rule (09abddd): accessible - reference = +2.5%, +7.1%, +10.6%, +18.2% of the cavity's
    area at 90, 45, 26.6, 14.0 deg (scratch/mks_phase1_2026-12-06/m1b_window_descriptions.py)."""
    h, delta = 0.1, DELTA
    V = float(np.prod(_WIN_L))
    rows, acc_half = {}, {}
    worst_ref = worst_open = 0.0
    for name, cell in _WIN_DESCRIPTIONS.items():
        F, chan, grid = _window_field(cell, h)
        cavity_pore_05 = measures.level_mask(F, 0.5) & ~chan
        acc05, _ = measures.accessible_mask(F, grid.pbc, 0.5)
        acc00, pore00 = measures.accessible_mask(F, grid.pbc, 0.0)
        assert cavity_pore_05.any() and not (acc05 & cavity_pore_05).any(), name  # window closed at t = 0.5
        assert np.array_equal(acc00, pore00), name  # window open at t = 0
        flat = F.ravel().astype(np.float64)
        w = np.maximum(0.0, 1.0 - np.abs(flat - 0.5) / delta) * (np.abs(flat - 0.5) < delta)
        ref = float(w[chan.ravel()].sum() / F.size / delta)
        p05 = measures.accessible_surface_area(F, grid, 0.5, delta, parts=True)
        p00 = measures.accessible_surface_area(F, grid, 0.0, delta, parts=True)
        e_ref = p05["accessible"] / ref - 1.0
        e_open = p00["accessible"] / p00["total"] - 1.0
        acc_half[name] = p05["accessible"] * V
        rows[name] = {"n": list(grid.n), "reach_A": p05["reach"], "total_t05_A2": p05["total"] * V,
                      "reference_t05_A2": ref * V, "accessible_t05_A2": p05["accessible"] * V,
                      "accessible_vs_reference": e_ref, "n_unreached_t05": p05["n_unreached"],
                      "total_t0_A2": p00["total"] * V, "accessible_t0_A2": p00["accessible"] * V,
                      "accessible_vs_total_t0": e_open, "n_unreached_t0": p00["n_unreached"]}
        worst_ref, worst_open = max(worst_ref, abs(e_ref)), max(worst_open, abs(e_open))
    spread = max(acc_half.values()) / min(acc_half.values()) - 1.0
    totals = [r["total_t05_A2"] for r in rows.values()]
    record("GM5b", rows=rows, max_abs_accessible_vs_reference=worst_ref, accessible_spread_between_descriptions=spread,
           total_spread_between_descriptions=max(totals) / min(totals) - 1.0, max_abs_accessible_vs_total_t0=worst_open,
           tol_vs_reference=0.002, tol_spread=0.005, tol_t0=1e-12)
    # Measured 0.027% (largest over six descriptions). The reference is on the same grid, so this is only the
    # attribution near the window; 0.2% is about 7x that, and the M1 rule missed it by 0.95% (orthogonal) to 6.8%.
    # (The brief's 2% also holds.)
    assert worst_ref <= 0.002
    # Measured 0.21%, set by the totals' own discretisation between descriptions (0.18%); 0.5% is about twice that,
    # and the M1 rule spread 5.7%. (The brief's 1% also holds.)
    assert spread <= 0.005
    # One winding component holds every pore voxel and no solid-side voxel is unreached, so the rule counts every
    # shell voxel: equal to rounding (measured 0). (The brief's 2% also holds.)
    assert worst_open <= 1e-12


GM5C_LEVELS = [0.25 * k for k in range(9)]  # 0 to 2.0 Å
# Tolerance on the difference of the accessible shares (accessible / total) between the two descriptions. The
# share carries the discretisation of both its terms: the totals alone differ by up to 0.11% between the
# descriptions (t = 1.75 Å) and the shares by 0.18% (measured in M1b, scratch/mks_phase1_2026-12-06/
# m1b_real_descriptions_h0.1.out). 0.5% leaves about 3x headroom and is a tenth of the M1 rule's 5.6% at t = 1.0.
GM5C_TOL = 0.005


@pytest.mark.slow
@needs_wang
def test_GM5c_redescription_invariance_real():
    """h8029631 (the most skewed Wang cell: angles 27.6, 27.4, 10.6 deg) against the same crystal Niggli-reduced
    (ase.build.niggli_reduce), h = 0.1 Å, every level from 0 to 2.0 Å where both descriptions have a winding
    component: the accessible share of the area (accessible / total) must agree. Measured with the M1 rule at
    t = 1.0: 0.812 against 0.756."""
    from ase.build import niggli_reduce

    a = wang_atoms("h8029631")
    b = a.copy()
    niggli_reduce(b)
    res = {}
    for name, atoms in (("original", a), ("niggli", b)):
        F, grid = distance_field(atoms, 0.1, radii=RADII, r_cut=R_CUT)
        for t in GM5C_LEVELS:
            p = measures.accessible_surface_area(F, grid, t, DELTA, parts=True)
            acc, _ = measures.accessible_mask(F, grid.pbc, t)
            res[name, t] = {"n": list(grid.n), "total": p["total"], "accessible": p["accessible"],
                            "winds": bool(acc.any()), "unreached": p["unreached"], "n_unreached": p["n_unreached"],
                            "reach_A": p["reach"]}
    rows, compared, excluded = {}, [], []
    worst_ratio = worst_total = 0.0
    for t in GM5C_LEVELS:
        o, n_ = res["original", t], res["niggli", t]
        row = {"original": o, "niggli": n_}
        if o["winds"] and n_["winds"] and o["total"] > 0 and n_["total"] > 0:
            d_ratio = o["accessible"] / o["total"] - n_["accessible"] / n_["total"]
            d_total = o["total"] / n_["total"] - 1.0
            row.update(ratio_original=o["accessible"] / o["total"], ratio_niggli=n_["accessible"] / n_["total"],
                       ratio_diff=d_ratio, total_rel_diff=d_total)
            worst_ratio, worst_total = max(worst_ratio, abs(d_ratio)), max(worst_total, abs(d_total))
            compared.append(t)
        else:
            excluded.append(t)
        rows[f"t={t}"] = row
    record("GM5c", rows=rows, levels_compared=compared, levels_excluded_no_winding_in_both=excluded,
           max_abs_ratio_diff=worst_ratio, max_abs_total_rel_diff=worst_total, tol_ratio=GM5C_TOL)
    assert compared, "no level winds in both descriptions"
    assert worst_ratio <= GM5C_TOL


# GM6 ------------------------------------------------------------------------------------------------------

def test_GM6_empty_level_and_all_solid():
    F, grid = sphere_field("cubic", tuple(float(x) for x in POSITIONS[0]), 0.2)
    above = float(F.max()) + 0.1  # within delta above the largest F: shell voxels exist, but the level is empty
    fields = {"empty level (t = max F + 0.1)": (F, grid, above), "empty level (t = max F + 1)": (F, grid, above + 0.9),
              "all solid, F = -1": (np.full((20, 20, 20), -1.0, np.float32), grid, 0.0),
              "all solid, F = -0.1": (np.full((20, 20, 20), -0.1, np.float32), grid, 0.0)}
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name, (G, g, t) in fields.items():
            gg = Grid(g.cell, G.shape, g.h, g.pbc, g.voxel_volume)
            phi, area = measures.grid_measures(G, [t, t + 0.25])
            vals = [measures.volume_fraction(G, t), measures.surface_area(G, t), *phi, *area,
                    measures.accessible_surface_area(G, gg, t)]
            out[name] = vals
            assert all(v == 0.0 for v in vals), (name, vals)
            assert not np.any(np.isnan(vals))
    record("GM6", values=out)


# GM7 ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("h", [0.2, 0.1])
def test_GM7_legacy_shell_rule_recorded(h):
    """Recorded, no pass condition: the legacy voxel-shell count on the GM2 spheres (planner: 65% to 151% high)."""
    errs = {}
    for name, volume, F, grid in _sphere_runs(h):
        errs.setdefault(name, []).append(legacy_shell_area(F, grid) / (4 * np.pi * R_SI ** 2 / volume) - 1.0)
    record(f"GM7 h={h}", rel_err_range_by_cell={k: [min(v), max(v)] for k, v in errs.items()},
           overall_range=[min(min(v) for v in errs.values()), max(max(v) for v in errs.values())])


# consistency (not in the §6.2 table) ----------------------------------------------------------------------

def test_measures_float64_and_mask_consistency():
    """phi is the mean of the same mask the two-point module uses, and the area equals the work order's formula
    evaluated directly over every voxel."""
    F, grid = sphere_field("skewed", tuple(float(x) for x in POSITIONS[1]), 0.2)
    for t in (0.0, 0.25, 1.0, 2.0):
        assert measures.volume_fraction(F, t) == float(np.mean(measures.level_mask(F, t)))
        direct = np.mean(np.maximum(0.0, 1.0 - np.abs(F.astype(np.float64) - t) / DELTA)) / DELTA
        assert abs(measures.surface_area(F, t) - direct) < 1e-14


def _accessible_area_unfiltered(F, grid, t, delta, reach):
    """The M1b rule by a plain search: every pore voxel (no layer cut by F) in all 27 neighbouring cells (no
    image filter), unbounded nearest-neighbour queries, the reach applied afterwards. Valid when every
    perpendicular width of the cell exceeds `reach` (then 27 cells hold every image within reach)."""
    acc, pore = measures.accessible_mask(F, grid.pbc, t)
    flat = F.ravel().astype(np.float64)
    shell = np.flatnonzero((flat > t - delta) & (flat < t + delta))
    w = np.maximum(0.0, 1.0 - np.abs(flat[shell] - t) / delta)
    on_pore = pore.ravel()[shell]
    xyz = ((np.indices(F.shape).reshape(3, -1).T + 0.5) / np.asarray(F.shape)) @ np.asarray(grid.cell, float)
    P = np.flatnonzero(pore.ravel())
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3))) @ np.asarray(grid.cell, float)
    pts = (xyz[P][None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    lab = np.tile(acc.ravel()[P], len(shifts))
    q = shell[~on_pore]
    d_acc = cKDTree(pts[lab]).query(xyz[q])[0] if lab.any() else np.full(q.size, np.inf)
    d_non = cKDTree(pts[~lab]).query(xyz[q])[0] if (~lab).any() else np.full(q.size, np.inf)
    counted = on_pore & acc.ravel()[shell]
    counted[~on_pore] = (d_acc <= reach) & (d_acc <= d_non)
    unreached = (d_acc > reach) & (d_non > reach)
    return float(w[counted].sum() / F.size / delta), int(unreached.sum())


def test_accessible_area_matches_unfiltered_search():
    """Not in the §6.2 table (M1b): `accessible_surface_area` searches only pore voxels with F < t + reach and
    only the periodic images that can lie within reach; both cuts must change nothing. Against a plain search
    (`_accessible_area_unfiltered`) on a real structure and on the most skewed GM5b description, h = 0.2."""
    cases = [("window b'=b+4a", *_window_field(_WIN_DESCRIPTIONS["b'=b+4a (14.0 deg)"], 0.2)[::2])]
    if wang_available():
        cases.append(("h8001310", *wang_field("h8001310", 0.2)))
    rows, worst = {}, 0.0
    for name, F, grid in cases:
        reach = measures.surface_reach(grid)
        C = np.asarray(grid.cell, float)
        widths = abs(np.linalg.det(C)) / np.linalg.norm(np.cross(C[[1, 2, 0]], C[[2, 0, 1]]), axis=1)
        assert widths.min() > reach, name
        for t in (0.0, 0.5, 1.0):
            p = measures.accessible_surface_area(F, grid, t, DELTA, parts=True)
            ref, n_unr = _accessible_area_unfiltered(F, grid, t, DELTA, reach)
            d = abs(p["accessible"] - ref)
            rows[f"{name} t={t}"] = {"accessible": p["accessible"], "plain_search": ref, "abs_diff": d,
                                     "n_unreached": p["n_unreached"], "n_unreached_plain": n_unr}
            worst = max(worst, d)
            assert p["n_unreached"] == n_unr, (name, t)
    record("X-M1b unfiltered search", rows=rows, max_abs_diff=worst)
    assert worst <= 1e-14  # the same voxels; only the summation order differs (measured 1.1e-16)

