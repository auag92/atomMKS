"""Gate T, grid measures: tests GM1 to GM7 of the MKS work order of 2026-12-05 (notes/mks_two_point_work_order.md
§6.2), for atommks.measures (volume fraction and surface area straight from the distance field, §5.3).

Tolerances are the work order's, copied here unchanged; "measured" values in comments are the planner's. A
test that misses is reported with its measured value, not loosened. Each test records what it measured with
twopoint_helpers.record (set ATOMMKS_GATE_T_RECORD=<file> to collect them; `pytest -s` prints them).
GM4 needs h = 0.05 Å and is marked slow.
"""

import warnings

import numpy as np
import pytest

from atommks import measures
from atommks.descriptors import accessible_fraction
from atommks.geometry import Grid
from twopoint_helpers import (CELLS, POSITIONS, R_SI, SMALL_SPHERE_POSITION, legacy_shell_area, planner_area_hat,
                              record, sphere_field, wang_available, wang_field)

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
                          "dilation_steps": parts["steps"]}
        worst = max(worst, abs(e_tot), abs(e_acc))
    record("GM5 synthetic", rows=rows, max_abs_rel_err=worst, tol=0.02)
    assert worst <= 0.02


@needs_wang
def test_GM5_accessible_le_total_real():
    """On real structures: accessible <= total at every level, and the accessible voxels are exactly the ones
    descriptors.accessible_fraction counts."""
    levels = [0.25 * k for k in range(17)]
    rows, ok = {}, True
    for sid in ("h8001310", "bof"):
        F, grid = wang_field(sid, 0.2)
        r = []
        for t in levels:
            p = measures.accessible_surface_area(F, grid, t, DELTA, parts=True)
            acc_mask, _ = measures.accessible_mask(F, grid.pbc, t)
            same = float(acc_mask.mean()) == accessible_fraction(F, grid.pbc, t)
            ok &= p["accessible"] <= p["total"] + 1e-15 and same
            r.append([t, p["total"], p["accessible"], p["unreached"], float(acc_mask.mean()), same])
        rows[sid] = r
    record("GM5 real", columns=["t", "total", "accessible", "unreached", "accessible_fraction", "same_as_descriptors"],
           rows=rows, all_ok=ok)
    assert ok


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
