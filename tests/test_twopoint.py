"""Gate T, two-point statistics: tests TP1 to TP12 of the MKS work order of 2026-12-05
(notes/mks_two_point_work_order.md §6.2), for atommks.twopoint (§5.4 to §5.6). TP13 (PyMKS) is a separate
PEP 723 script with its own environment (Python 3.11): `uv run code/atomMKS/scripts/ch4/tp13_pymks.py`.

Tolerances are the work order's, copied unchanged; "measured" values in comments are the planner's. A test that
misses is reported with its measured value, not loosened. Measured values are recorded with
twopoint_helpers.record (ATOMMKS_GATE_T_RECORD=<file> collects them; `pytest -s` prints them). Tests over about
20 s are marked slow. Tests named test_X* are checks of this implementation beyond the §6.2 table.
"""

import itertools
import warnings

import numpy as np
import pytest

from atommks import measures
from atommks import twopoint as tp
from atommks.geometry import Grid, distance_field
from twopoint_helpers import (CELLS, LATTICE_POSITION, POSITIONS, PILOT, R_CUT, R_SI, RADII, SMALL_SPHERE_POSITION,
                              mc_radial_void, planner_axial, planner_radial, record, sphere_field, sphere_s2_nodes,
                              wang_atoms, wang_available, wang_field, wang_winding)

needs_wang = pytest.mark.skipif(not wang_available(), reason="Wang structures or descriptor table not found")
SETTINGS = tp.TwoPointSettings.load()


def _u(sid, grid):
    return tp.channel_direction(wang_winding(sid), grid.cell)


def _flip_index(A):
    """A[-K] for every K (indices mod n)."""
    return np.roll(np.flip(A, axis=(0, 1, 2)), 1, axis=(0, 1, 2))


# TP1 ------------------------------------------------------------------------------------------------------

def test_TP1_fft_against_direct_double_loop():
    rng = np.random.default_rng(1)
    worst = 0.0
    for shape in ((7, 9, 11), (5, 8, 6), (4, 3, 10)):
        m = rng.normal(size=shape)
        A = tp.autocorrelation(m)
        direct = np.empty(shape)
        for K in itertools.product(*[range(k) for k in shape]):
            direct[K] = np.mean(m * np.roll(m, tuple(-k for k in K), axis=(0, 1, 2)))
        worst = max(worst, float(np.abs(A - direct).max()))
    record("TP1", max_abs_diff=worst, tol=1e-12)
    assert worst < 1e-12


# TP2, TP3 -------------------------------------------------------------------------------------------------

@needs_wang
def test_TP2_sum_rules_real_structure():
    F, _ = wang_field("h8001310", 0.2)
    e0 = e1 = e2 = 0.0
    for t in SETTINGS.levels:
        m = measures.level_mask(F, t)
        phi = measures.volume_fraction(F, t)
        A = tp.autocorrelation(m)
        e0 = max(e0, abs(A.flat[0] - phi))
        e1 = max(e1, abs(A.mean() - phi ** 2))
        e2 = max(e2, float(np.abs(A - _flip_index(A)).max()))
    record("TP2", structure="h8001310 h=0.2, 17 levels", A0_minus_phi=e0, mean_minus_phi2=e1, max_A_minus_A_neg=e2,
           tol=1e-12)
    assert max(e0, e1, e2) < 1e-12


@needs_wang
def test_TP3_complement():
    F, _ = wang_field("h8001310", 0.2)
    worst = 0.0
    for t in (0.0, 1.0, 2.0):
        void = measures.level_mask(F, t)
        solid = ~void
        phi_solid = float(solid.mean())
        worst = max(worst, float(np.abs(tp.autocorrelation(void) - (1 - 2 * phi_solid + tp.autocorrelation(solid))).max()))
    record("TP3", structure="h8001310 h=0.2, t = 0, 1, 2", max_abs_diff=worst, tol=1e-12)
    assert worst < 1e-12


# TP4 ------------------------------------------------------------------------------------------------------

N_VALID = 35  # nodes r <= 6.8 Å: their hats end at 7.0 Å, below the first image overlap at 10 - 2R = 7.3 Å


def _tp4(h):
    exact = sphere_s2_nodes(R_SI, 1000.0, 0.2, N_VALID)
    rows, worst = {}, 0.0
    for cell in ("cubic", "sheared"):
        for label, p in [("lattice", LATTICE_POSITION)] + [(f"generic{i}", POSITIONS[i]) for i in range(3)]:
            F, grid = sphere_field(cell, tuple(float(x) for x in p), h)
            A = tp.autocorrelation(np.asarray(F) < 0)
            s2, _ = tp.radial_average(A, grid, r_max=N_VALID * 0.2, dr=0.2)
            err = np.abs(s2 - exact)
            rows[f"{cell} {label}"] = {"max_err": float(err.max()), "at_r_A": round(0.2 * int(err.argmax()), 1)}
            worst = max(worst, float(err.max()))
    return rows, worst


@pytest.mark.parametrize("h, tol", [(0.2, 2e-3), (0.1, 4e-4)])  # measured 8.5e-4 and 1.5e-4
def test_TP4_sphere_closed_form(h, tol):
    rows, worst = _tp4(h)
    record(f"TP4 h={h}", rows=rows, max_abs_err=worst, tol=tol)
    assert worst <= tol


@pytest.mark.slow
def test_TP4_sphere_closed_form_h005():
    rows, worst = _tp4(0.05)
    record("TP4 h=0.05", rows=rows, max_abs_err=worst, tol=1e-4)  # measured 3.2e-5
    assert worst <= 1e-4


# TP5 ------------------------------------------------------------------------------------------------------

def _tiled(F, grid, reps):
    reps = np.asarray(reps)
    g = Grid(np.asarray(grid.cell, float) * reps[:, None], tuple(int(n * k) for n, k in zip(grid.n, reps)), grid.h,
             grid.pbc, grid.voxel_volume)
    return np.tile(F, tuple(reps)), g


def _forms(F, grid, u):
    A = tp.autocorrelation(np.asarray(F) >= 0)
    return tp.radial_average(A, grid)[0], tp.axial_average(A, grid, u)[0]


def _tp5_cases():
    cases = [("sphere cubic", *sphere_field("cubic", tuple(LATTICE_POSITION), 0.2), np.array([1.0, 2.0, 3.0])),
             ("sphere sheared", *sphere_field("sheared", tuple(LATTICE_POSITION), 0.2), np.array([1.0, 2.0, 3.0]))]
    # §6.2 asks for one Wang structure: without the Wang data the test fails, it does not pass on the spheres alone
    if not wang_available():
        pytest.fail("TP5 needs a Wang structure (work order §6.2), and the Wang structures or descriptor table "
                    "were not found")
    for sid in ("h8001310", "h8001386"):
        F, grid = wang_field(sid, 0.2)
        cases.append((sid, F, grid, _u(sid, grid)))
    return cases


def test_TP5_supercell_by_tiling():
    rows, wr, wa = {}, 0.0, 0.0
    for name, F, grid, u in _tp5_cases():
        r0, a0 = _forms(F, grid, u)
        for reps in ((2, 2, 2), (1, 2, 3)):
            Ft, gt = _tiled(F, grid, reps)
            r1, a1 = _forms(Ft, gt, u)
            dr, da = float(np.abs(r1 - r0).max()), float(np.abs(a1 - a0).max())
            rows[f"{name} {reps}"] = {"radial": dr, "axial": da}
            wr, wa = max(wr, dr), max(wa, da)
    record("TP5", rows=rows, max_radial=wr, max_axial=wa, tol_radial=1e-12, tol_axial=1e-9)
    assert wr < 1e-12  # measured 1.2e-15
    assert wa < 1e-9  # measured 2.6e-10


# TP6 ------------------------------------------------------------------------------------------------------

@needs_wang
def test_TP6_rotation():
    rng = np.random.default_rng(7)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    rows, ok = {}, True
    for sid in ("h8001310", "h8001386"):
        atoms = wang_atoms(sid)
        F, grid = wang_field(sid, 0.2)
        u = _u(sid, grid)
        rot = atoms.copy()
        rot.set_cell(np.asarray(atoms.cell[:]) @ Q.T, scale_atoms=False)
        rot.set_positions(atoms.get_positions() @ Q.T)
        F2, g2 = distance_field(rot, 0.2, radii=RADII, r_cut=R_CUT)
        assert tuple(g2.n) == tuple(grid.n)
        f1 = tp.two_point_features(F, grid, u, SETTINGS)
        f2 = tp.two_point_features(F2, g2, u @ Q.T, SETTINGS)
        per_level = []
        for k, t in enumerate(SETTINGS.levels):
            flips = int(np.count_nonzero(measures.level_mask(F, t) != measures.level_mask(F2, t)))
            dr = float(np.abs(f1["radial"][k] - f2["radial"][k]).max())
            da = float(np.abs(f1["axial"][k] - f2["axial"][k]).max())
            tol = 1e-8 if flips == 0 else 2 * flips / F.size
            ok &= dr < tol and da < tol
            per_level.append([t, flips, dr, da, tol])
        rows[sid] = {"columns": ["t", "voxels_flipped", "radial", "axial", "tol"], "levels": per_level,
                     "max_radial": max(r[2] for r in per_level), "max_axial": max(r[3] for r in per_level),
                     "total_flips": sum(r[1] for r in per_level),
                     "recorded_only": {"phi": float(np.abs(f1["phi"] - f2["phi"]).max()),
                                       "area": float(np.abs(f1["area"] - f2["area"]).max()),
                                       "scalar_radial": float(np.abs(f1["scalar_radial"] - f2["scalar_radial"]).max()),
                                       "scalar_axial": float(np.abs(f1["scalar_axial"] - f2["scalar_axial"]).max())}}
    record("TP6", rows=rows, all_ok=ok)
    assert ok


# TP7 ------------------------------------------------------------------------------------------------------

def _orthogonal_pore(radius_of_z, L=(8.0, 9.0, 10.0), h=0.1, axis=(3.7, 4.1)):
    L = np.asarray(L)
    n = tuple(int(np.ceil(x / h)) for x in L)
    x = [(np.arange(k) + 0.5) * (Lk / k) for k, Lk in zip(n, L)]
    X, Y, Z = np.meshgrid(*x, indexing="ij")
    dx = X - axis[0] - L[0] * np.round((X - axis[0]) / L[0])
    dy = Y - axis[1] - L[1] * np.round((Y - axis[1]) / L[1])
    return (radius_of_z(Z) - np.hypot(dx, dy)).astype(np.float32)


def test_TP7_cylindrical_pore():
    F = _orthogonal_pore(lambda z: 2.5 + 0 * z)
    m = F >= 0
    A = tp.autocorrelation(m)
    phi = float(m.mean())
    straight = float(np.abs(A[0, 0, :] - phi).max())
    F2 = _orthogonal_pore(lambda z: 2.2 + 0.8 * np.sin(2 * np.pi * z / 10.0))
    m2 = F2 >= 0
    A2 = tp.autocorrelation(m2)
    phi2 = float(m2.mean())
    gap = float((phi2 - A2[0, 0, 1:]).min())
    record("TP7", straight_max_abs_A00k_minus_phi=straight, varying_min_phi_minus_A00k_off_period=gap,
           varying_A000_minus_phi=float(A2[0, 0, 0] - phi2))
    assert straight < 1e-12
    assert gap > 1e-12  # strictly below phi at every shift that is not a multiple of the period


# TP8 ------------------------------------------------------------------------------------------------------

def test_TP8_empty_and_full_masks():
    _, grid = sphere_field("skewed", tuple(float(x) for x in POSITIONS[0]), 0.2)
    shape = tuple(grid.n)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name, m, want in (("empty", np.zeros(shape, bool), 0.0), ("full", np.ones(shape, bool), 1.0)):
            A = tp.autocorrelation(m)
            r, _ = tp.radial_average(A, grid)
            a, _ = tp.axial_average(A, grid, [1.0, 1.0, 0.0])
            errs = [float(np.abs(x - want).max()) for x in (A, r, a)]
            nan = any(np.isnan(x).any() for x in (A, r, a))
            out[name] = {"max_abs_dev_A_radial_axial": errs, "nan": nan}
            assert max(errs) < 1e-12 and not nan
        # through two_point_features: all solid (every level empty) and all pore deeper than the cut-off
        for name, value in (("features, all solid", -1.0), ("features, all pore (F = 5)", 5.0)):
            f = tp.two_point_features(np.full(shape, value, np.float32), grid, [0.0, 0.0, 1.0], SETTINGS)
            arrays = [f[k] for k in ("phi", "area", "radial", "axial", "scalar_radial", "scalar_axial")]
            want = 0.0 if value < 0 else 1.0
            dev = {k: float(np.abs(f[k] - (0.0 if k == "area" else want)).max())
                   for k in ("phi", "area", "radial", "axial", "scalar_radial", "scalar_axial")}
            nan = any(np.isnan(x).any() for x in arrays)
            out[name] = {"max_abs_dev": dev, "nan": nan, "n_empty_levels": f["n_empty_levels"]}
            assert max(dev.values()) < 1e-12 and not nan
    record("TP8", rows=out)


# TP9 ------------------------------------------------------------------------------------------------------

def _min_weights(sid, h):
    F, grid = wang_field(sid, h)
    ones = np.ones((int(np.prod(grid.n)), 1))
    rv, rw = tp.lag_average_stack(ones, grid, SETTINGS.radial_nodes())
    av, aw = tp.lag_average_stack(ones, grid, SETTINGS.axial_nodes(_u(sid, grid)))
    return float(rw.min()), float(aw.min()), float(max(np.abs(rv - 1).max(), np.abs(av - 1).max()))


@needs_wang
@pytest.mark.parametrize("h", [0.2, pytest.param(0.1, marks=pytest.mark.slow)])
def test_TP9_no_empty_lag_node(h):
    rows = {sid: dict(zip(["radial_min_weight", "axial_min_weight", "mean_of_ones_dev"], _min_weights(sid, h)))
            for sid in PILOT}
    record(f"TP9 h={h}", rows=rows)
    assert all(r["radial_min_weight"] > 0 and r["axial_min_weight"] > 0 for r in rows.values())


# TP10 -----------------------------------------------------------------------------------------------------

@needs_wang
@pytest.mark.slow
@pytest.mark.parametrize("part, h, dr, n_nodes", [("a", 0.2, 0.4, 30), ("b", 0.1, 0.2, 60)])
def test_TP10_off_grid_monte_carlo(part, h, dr, n_nodes):
    rows, worst = {}, 0.0
    for sid in ("h8001310", "h8001386"):
        mc, se = mc_radial_void(wang_atoms(sid), dr, n_nodes)
        F, grid = wang_field(sid, h)
        s2, _ = tp.radial_average(tp.autocorrelation(np.asarray(F) >= 0), grid, r_max=n_nodes * dr, dr=dr)
        diff = np.abs(s2 - mc)
        rows[sid] = {"max_abs_diff": float(diff.max()), "at_node": int(diff.argmax()), "max_se": float(se.max()),
                     "max_abs_diff_over_se": float((diff / se).max())}
        worst = max(worst, float(diff.max()))
    record(f"TP10{part} h={h} dr={dr}", rows=rows, max_abs_diff=worst, tol=0.010)
    assert worst <= 0.010  # (a) measured 0.0044 (s.e. 0.002); (b) not measured by the planner


# TP11 -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("h, tol_exact, tol_direct", [(0.2, 0.025, 0.03), (0.1, 0.005, 0.015)])
def test_TP11_slope_against_direct_area(h, tol_exact, tol_direct):
    rows, we, wd = {}, 0.0, 0.0
    for cell in ("cubic", "skewed"):
        volume = abs(np.linalg.det(CELLS[cell]))
        for i in range(3):
            F, grid = sphere_field(cell, tuple(float(x) for x in POSITIONS[i]), h)
            A = tp.autocorrelation(measures.level_mask(F, 0.0))
            s_slope = tp.surface_area_from_slope(A, grid, SETTINGS.slope_r_fit, SETTINGS.slope_order)
            s_direct = measures.surface_area(F, 0.0)
            exact = 4 * np.pi * R_SI ** 2 / volume
            e, d = s_slope / exact - 1, s_slope / s_direct - 1
            rows[f"{cell} p{i}"] = {"slope_vs_exact": e, "slope_vs_direct": d}
            we, wd = max(we, abs(e)), max(wd, abs(d))
    small = {}
    if h == 0.1:  # recorded, no pass condition: the slope method on the GM3 spheres
        for radius in (0.9, 0.6, 0.45, 0.3):
            F, grid = sphere_field("cubic", tuple(SMALL_SPHERE_POSITION), 0.1, radius)
            s = tp.surface_area_from_slope(tp.autocorrelation(measures.level_mask(F, 0.0)), grid)
            small[f"R={radius}"] = s / (4 * np.pi * radius ** 2 / 1000.0) - 1
    record(f"TP11 h={h}", rows=rows, max_abs_slope_vs_exact=we, max_abs_slope_vs_direct=wd, tol_exact=tol_exact,
           tol_direct=tol_direct, small_spheres_slope_err=small)
    assert we <= tol_exact
    assert wd <= tol_direct


# TP12 -----------------------------------------------------------------------------------------------------

@needs_wang
def test_TP12_against_planner_implementation():
    rows, worst = {}, 0.0
    for sid in ("h8001310", "h8001386", "bof"):
        F, grid = wang_field(sid, 0.2)
        u = _u(sid, grid)
        A = tp.autocorrelation(np.asarray(F) >= 0)
        r_me, a_me = tp.radial_average(A, grid)[0], tp.axial_average(A, grid, u)[0]
        dr = float(np.abs(r_me - planner_radial(A, grid)).max())
        da = float(np.abs(a_me.ravel() - planner_axial(A, grid, u)).max())
        rows[sid] = {"radial": dr, "axial": da}
        worst = max(worst, dr, da)
    record("TP12", rows=rows, max_abs_diff=worst, tol=1e-9)
    assert worst < 1e-9


# checks of this implementation (not in the §6.2 table) -------------------------------------------------------

def _brute_force_lags(grid, region, box):
    """Every integer K in a large box whose lag lies in the region, by testing them all."""
    n = np.asarray(grid.n)
    E = np.asarray(grid.cell, float) / n[:, None]
    K = np.stack(np.meshgrid(*[np.arange(-b, b + 1) for b in box], indexing="ij"), -1).reshape(-1, 3)
    r = K[:, 0, None] * E[0] + K[:, 1, None] * E[1] + K[:, 2, None] * E[2]
    return {tuple(k) for k in K[region.contains(r)]}


def test_X1_lag_enumeration_is_exact():
    """_lag_blocks returns exactly the integer lags inside the region, each once, for a skewed cell, a sheared
    cell and a strongly tilted channel direction, against a brute-force search over a box twice as large."""
    rows = {}
    for cell, h in (("skewed", 0.5), ("sheared", 0.5)):
        _, grid = sphere_field(cell, tuple(float(x) for x in POSITIONS[0]), h)
        for name, region in (("ball 4.1", tp._Ball(4.1)),
                             ("cylinder (1,2,3)", tp.AxialNodes([1.0, 2.0, 3.0], 0.4, 9, 6).region),
                             ("cylinder (0,0,1)", tp.AxialNodes([0.0, 0.0, 1.0], 0.4, 9, 6).region)):
            got = np.concatenate([K for K, _ in tp._lag_blocks(grid, region, chunk=997)])
            got_set = {tuple(k) for k in got}
            G = np.linalg.inv(np.asarray(grid.cell, float))
            box = [int(np.ceil(2 * grid.n[i] * region.bound * np.linalg.norm(G[:, i]))) + 2 for i in range(3)]
            want = _brute_force_lags(grid, region, box)
            rows[f"{cell} {name}"] = {"lags": len(got), "unique": len(got_set), "brute_force": len(want)}
            assert len(got) == len(got_set) and got_set == want
    record("X1 enumeration", rows=rows)


def test_X2_operator_equals_streaming_and_chunk_independence():
    F, grid = sphere_field("skewed", tuple(float(x) for x in POSITIONS[2]), 0.2)
    A = tp.autocorrelation(measures.level_mask(F, 0.0))
    out = {}
    for name, nodes in (("radial", SETTINGS.radial_nodes()), ("axial", SETTINGS.axial_nodes([1.0, 2.0, 3.0]))):
        W, w_op = tp.lag_operator(grid, nodes)
        v_op = W @ A.ravel() / w_op
        v_st, w_st = tp.lag_average([A], grid, nodes)
        v_ch, _ = tp.lag_average([A], grid, nodes, chunk=50_000)
        out[name] = {"operator_vs_stream": float(np.abs(v_op - v_st[0].ravel()).max()),
                     "weights_rel": float(np.abs(w_op / w_st.ravel() - 1).max()),
                     "chunk_50000_vs_default": float(np.abs(v_ch - v_st).max())}
        assert max(out[name].values()) < 1e-12
    record("X2 operator vs streaming", rows=out)


@needs_wang
def test_X3_two_point_features_contract():
    """Shapes, agreement with the single-array functions, empty levels, weights, determinism, settings = §5."""
    assert tp.TwoPointSettings.load() == tp.TwoPointSettings()  # the config file holds the work order's values
    F, grid = wang_field("bof", 0.2)
    u = _u("bof", grid)
    f = tp.two_point_features(F, grid, u, SETTINGS)
    assert f["phi"].shape == f["area"].shape == (17,)
    assert f["radial"].shape == (17, 60) and f["axial"].shape == (17, 30, 25)
    assert f["scalar_radial"].shape == (60,) and f["scalar_axial"].shape == (30, 25)
    assert f["radial_weight"].shape == (60,) and f["axial_weight"].shape == (30, 25)
    phi, area = measures.grid_measures(F, SETTINGS.levels)
    assert np.array_equal(f["phi"], phi) and np.array_equal(f["area"], area)
    diffs = []
    for k in (0, 4, 8):
        A = tp.autocorrelation(measures.level_mask(F, SETTINGS.levels[k]))
        diffs.append(float(np.abs(f["radial"][k] - tp.radial_average(A, grid)[0]).max()))
        diffs.append(float(np.abs(f["axial"][k] - tp.axial_average(A, grid, u)[0]).max()))
    g = measures.scalar_field(F, SETTINGS.scalar_cutoff)
    Ag = tp.autocorrelation(g)
    diffs.append(float(np.abs(f["scalar_radial"] - tp.radial_average(Ag, grid)[0]).max()))
    assert max(diffs) < 1e-12
    assert abs(f["scalar_mean"] - g.mean()) < 1e-15
    empty = f["phi"] == 0
    assert np.array_equal(empty, f["empty_levels"]) and f["n_empty_levels"] == int(empty.sum())
    assert np.all(f["radial"][empty] == 0) and np.all(f["axial"][empty] == 0)
    assert f["radial_weight_min"] > 0 and f["axial_weight_min"] > 0
    f2 = tp.two_point_features(F.copy(), grid, u, SETTINGS)
    same = all(np.array_equal(f[k], f2[k]) for k in f if k != "timing_s")
    assert same
    record("X3 features contract", max_diff_vs_single_array=max(diffs), n_empty_levels=f["n_empty_levels"],
           bit_identical_on_repeat=same, timing_s=f["timing_s"])
