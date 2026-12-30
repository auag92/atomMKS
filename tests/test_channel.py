"""Gate 0 test T9 (Ch4 spec §5) for atommks.channel, and smoke tests of atommks.descriptors.describe.

T9: on the simple cubic crystal (T2) and on MFI along b,
  |2 min(profile) - PLD| <= T9_profile_vs_pld_h * h;
  simple cubic tortuosity = 1.00 within T9_tortuosity;
  the profile is unchanged within T9_translation_h * h under a random translation of all atoms.
The bulk path is a closed loop one period long (config [channel] closed_loop), so "unchanged" is
compared up to a cyclic shift of the profile: where the loop starts depends on the grid.

Also checked (queue A3, not in the spec's T9): a straight channel in a tilted cell has tortuosity 1
(the 26-neighbour staircase is smoothed out before arc length is measured), and channels whose period
is not a cell axis are found, followed for one full period and measured against that period, with and
without re-celling. All tolerances come from config/ch4_validation.toml.
"""

import functools
import json
import warnings
from pathlib import Path

import ase
import ase.io
import numpy as np
import pytest
from ase.build import make_supercell

from atommks import ch4_config
from atommks.bottleneck import free_sphere_diameters
from atommks.channel import _lattice_basis, bulk_channel, path_size_vector, widest_path
from atommks.descriptors import describe
from atommks.geometry import distance_field

CFG = ch4_config.load()
RADII = CFG.radii
H = CFG.h_production
TOL = CFG.tol
ST = CFG.channel_settings()
IZA_DIR = Path(__file__).parents[1] / "datasets" / "iza_zeolites"
SLAB_DIR = Path(__file__).resolve().parents[3] / "data" / "raw" / "slabs_likely_min_energy"
A = 6.0
PLD_SC = 2 * (A / np.sqrt(2) - RADII["Si"])  # 5.785: centre of the square window


def read_iza(fw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ase.io.read(IZA_DIR / f"{fw}.cif")


def simple_cubic(shift=(0.0, 0.0, 0.0), cell=((A, 0, 0), (0, A, 0), (0, 0, A))):
    at = ase.Atoms("Si", positions=[shift], cell=cell, pbc=True)
    at.wrap()
    return at


def columns(P=None, c=2.6):
    """Columns of overlapping spheres along z (a = b = 6, c = 2.6 Å): the only wide channel runs along z
    (free sphere 5.79 Å; across the columns 3.3 Å). P re-cells it (new cell = P @ cell)."""
    at = ase.Atoms("Si", positions=[(0, 0, 0)], cell=[(A, 0, 0), (0, A, 0), (0, 0, c)], pbc=True)
    return at if P is None else make_supercell(at, np.array(P), wrap=True)


def analyse(atoms, h=H):
    F, grid = distance_field(atoms, h, radii=RADII, r_cut=CFG.r_cut)
    plds, info = free_sphere_diameters(atoms, F, grid, return_info=True, **CFG.pld_kwargs())
    return F, grid, plds, info["grid"]


def channel(atoms, axis=None, **kw):
    F, grid, plds, gp = analyse(atoms)
    if axis is None:
        top = max(p for p in plds if p is not None)
        axis = next(i for i, p in enumerate(plds) if p is not None and p >= top - 1e-6)
    return bulk_channel(atoms, F, grid, plds, gp, axis, radii=RADII, r_cut=CFG.r_cut, settings=ST, **kw), plds


def cyclic_max_diff(a, b, n=400):
    """Largest pointwise difference between two closed-loop profiles, minimised over cyclic shifts.
    Each is resampled to n points over its own length (the duplicated end point dropped)."""
    def res(p):
        p = np.asarray(p, float)
        return np.interp(np.linspace(0, len(p) - 1, n, endpoint=False), np.arange(len(p)), p)
    ra, rb = res(a), res(b)
    return min(float(np.max(np.abs(ra - np.roll(rb, k)))) for k in range(n))


# T9 -----------------------------------------------------------------------------------------------

@functools.cache
def sc_channel(shift=(0.0, 0.0, 0.0)):
    return channel(simple_cubic(shift))


def test_T9_simple_cubic():
    ch, plds = sc_channel()
    print(f"\nT9 simple cubic: 2 min {2 * ch['min']:.4f} vs PLD {plds[0]:.4f}; tortuosity {ch['tortuosity']:.4f}; "
          f"length {ch['length']:.4f}; winding {ch['winding_vector']}")
    assert abs(2 * ch["min"] - plds[0]) <= TOL["T9_profile_vs_pld_h"] * H
    assert abs(ch["tortuosity"] - 1.0) <= TOL["T9_tortuosity"]
    assert ch["closed_loop"] and ch["winding_vector"] == [1, 0, 0] and not ch["off_axis"]


def test_T9_simple_cubic_translation():
    ch0, _ = sc_channel()
    ch1, _ = sc_channel((1.234, 2.71, 0.377))
    d = cyclic_max_diff(ch0["profile"], ch1["profile"])
    print(f"\nT9 simple cubic translated: profile max diff {d:.4f}; min {ch0['min']:.4f} / {ch1['min']:.4f}")
    assert d <= TOL["T9_translation_h"] * H
    for k in ("min", "max", "mean", "length"):
        assert abs(ch0[k] - ch1[k]) <= TOL["T9_translation_h"] * H


@functools.cache
def mfi_b(translate=False):
    atoms = read_iza("MFI")
    if translate:
        atoms.translate(np.random.default_rng(2026).random(3) @ np.asarray(atoms.cell[:]))
        atoms.wrap()
    F, grid, plds, gp = analyse(atoms)
    path = widest_path(F, grid, 1, plds[1], settings=ST)
    prof, length = path_size_vector(F, path, ST.profile_spacing_A, (ST.smooth_half_width, ST.smooth_passes))
    return prof, length, plds[1], path


def test_T9_mfi_b():
    prof, length, pld_b, path = mfi_b()
    print(f"\nT9 MFI b: 2 min {2 * prof.min():.4f} vs PLD_b {pld_b:.4f}; length {length:.3f} "
          f"(b = 19.738); closed {path.closed}; displacement {np.round(path.frac_displacement, 3).tolist()}")
    assert abs(2 * prof.min() - pld_b) <= TOL["T9_profile_vs_pld_h"] * H
    assert path.closed and np.allclose(path.frac_displacement, [0, 1, 0])


def test_T9_mfi_b_translation():
    p0, l0, _, _ = mfi_b()
    p1, l1, _, _ = mfi_b(translate=True)
    d = cyclic_max_diff(p0, p1)
    print(f"\nT9 MFI b translated: profile max diff {d:.4f}; length {l0:.3f} / {l1:.3f}")
    assert d <= TOL["T9_translation_h"] * H
    assert abs(l0 - l1) <= TOL["T9_translation_h"] * H


# Beyond the spec's T9: general cells and off-axis channels ---------------------------------------

def test_straight_channel_in_tilted_cell_has_tortuosity_one():
    """T3's cell, (a,0,0), (a,a,0), (0,0,a): the straight channel along y is the lattice vector b - a.
    The raw voxel path is about 18% too long here; smoothing and the closed loop bring it to 1."""
    ch, plds = channel(simple_cubic(cell=((A, 0, 0), (A, A, 0), (0, 0, A))), axis=1)
    print(f"\ntilted cell, along b: winding {ch['winding_vector']}, tortuosity {ch['tortuosity']:.4f} "
          f"(raw voxel path {ch['length_voxel_path'] / ch['period_length']:.4f})")
    assert ch["winding_vector"] == [-1, 1, 0] and ch["off_axis"]
    assert abs(ch["tortuosity"] - 1.0) <= TOL["T9_tortuosity"]
    assert abs(2 * ch["min"] - plds[1]) <= TOL["T9_profile_vs_pld_h"] * H


def test_off_axis_channel_in_input_cell():
    """Columns re-celled with c' = c + a: the z channel is the lattice vector c' - a'. It is followed
    along an axis with |u_i| = 1, for one period (2.6 Å), with tortuosity 1."""
    ch, plds = channel(columns([[1, 0, 0], [0, 1, 0], [1, 0, 1]]))
    print(f"\ncolumns, c' = c + a: {ch['extraction']}, winding {ch['winding_vector']}, period {ch['period_length']}, "
          f"tortuosity {ch['tortuosity']:.4f}, PLD {[round(p, 3) for p in plds]}")
    assert ch["off_axis"] and not ch["recelled"] and sorted(map(abs, ch["winding_vector"])) == [0, 1, 1]
    assert ch["period_length"] == pytest.approx(2.6, abs=1e-6)
    assert abs(ch["tortuosity"] - 1.0) <= TOL["T9_tortuosity"]
    assert abs(2 * ch["min"] - max(plds)) <= TOL["T9_profile_vs_pld_h"] * H


def test_off_axis_channel_other_axis():
    """c' = c + 2a: the z channel is c' - 2a'. Along a (the first of the tied axes) a path one cell long
    would cover half a period, so it is taken along c, where |u_c| = 1."""
    ch, _ = channel(columns([[1, 0, 0], [0, 1, 0], [2, 0, 1]]))
    print(f"\ncolumns, c' = c + 2a: {ch['extraction']} ({ch['extraction_axis']}), winding {ch['winding_vector']}, "
          f"tortuosity {ch['tortuosity']:.4f}")
    assert ch["axis"] == "a" and ch["extraction_axis"] == "c" and not ch["recelled"]
    assert ch["period_length"] == pytest.approx(2.6, abs=1e-6)
    assert abs(ch["tortuosity"] - 1.0) <= TOL["T9_tortuosity"]


def test_off_axis_channel_recelled():
    """a' = 3a - c, c' = c - 2a: the z channel is 2a' + 3c', with no component +-1, so the crystal is
    re-celled along it."""
    ch, plds = channel(columns([[3, 0, -1], [0, 1, 0], [-2, 0, 1]]))
    print(f"\ncolumns, skewed: {ch['extraction']}, winding {ch['winding_vector']}, period {ch['period_length']}, "
          f"tortuosity {ch['tortuosity']:.4f}")
    assert ch["recelled"] and sorted(map(abs, ch["winding_vector"])) == [0, 2, 3]
    assert ch["period_length"] == pytest.approx(2.6, abs=1e-6)
    assert abs(ch["tortuosity"] - 1.0) <= TOL["T9_tortuosity"]
    assert abs(2 * ch["min"] - max(plds)) <= TOL["T9_profile_vs_pld_h"] * H


def test_forced_recell_keeps_the_bottleneck():
    ch, plds = channel(simple_cubic(), axis=0, force_recell=(1, 1, 0))
    assert ch["recelled"] and abs(2 * ch["min"] - plds[0]) <= TOL["T9_profile_vs_pld_h"] * H


def test_lattice_basis():
    B = _lattice_basis([(0, 0, 2), (0, 0, 3), (2, 2, 0), (1, 1, 0), (0, 0, -1)])
    assert sorted(map(tuple, np.abs(B))) == [(0, 0, 1), (1, 1, 0)]
    assert len(_lattice_basis([])) == 0


# describe: smoke tests ---------------------------------------------------------------------------

BULK_KEYS = {"lcd", "pld_a", "pld_b", "pld_c", "pld", "best_axis", "accessible_fraction", "distance_histogram",
             "channel", "provenance"}
SLAB_KEYS = {"lcd_slab", "pld_through", "best_axis", "accessible_fraction", "distance_histogram", "channel",
             "thickness", "vacuum_before", "padded", "provenance"}


def check_common(d):
    assert json.loads(json.dumps(d)) == d  # JSON-serialisable, and a round trip changes nothing
    assert set(d["accessible_fraction"]) == {"1.0", "1.5", "2.0"}
    f = d["accessible_fraction"]
    assert 0 <= f["2.0"] <= f["1.5"] <= f["1.0"] <= 1
    assert sum(d["distance_histogram"]["fractions"]) == pytest.approx(1.0, abs=1e-5)
    p = d["provenance"]
    assert p["config"]["config_sha256"] == CFG.sha256 and p["h_A"] == H and p["radii_A"] == RADII
    assert len(p["structure_sha256"]) == 64


def test_describe_bulk_simple_cubic():
    d = describe(simple_cubic(), "bulk")
    assert BULK_KEYS <= set(d) and d["best_axis"] == "a"
    assert d["pld"] == pytest.approx(PLD_SC, abs=1e-4) and d["lcd"] == pytest.approx(2 * (A * np.sqrt(3) / 2 - 1.35), abs=1e-3)
    assert d["channel"]["check_ok"] and d["flags"] == []
    check_common(d)


def test_describe_slab_simple_cubic():
    c = 2 * A + 2 * 1.35 + 20.0
    at = ase.Atoms("Si3", positions=[[0, 0, k * A] for k in range(3)], cell=[[A, 0, 0], [0, A, 0], [A, 0, c]], pbc=True)
    d = describe(at, "slab")
    print(f"\nslab: pld_through {d['pld_through']}, thickness {d['thickness']}, tortuosity {d['channel']['tortuosity']}")
    assert SLAB_KEYS <= set(d) and d["best_axis"] == "c" and not d["padded"]
    assert d["pld_through"] == pytest.approx(PLD_SC, abs=1e-4) and d["thickness"] == pytest.approx(12.0, abs=1e-6)
    assert d["lcd_slab"] == pytest.approx(2 * (A * np.sqrt(3) / 2 - 1.35), abs=TOL["T4_lcd_slab_exact_A"])
    assert d["lcd_slab_grid"] <= d["lcd_slab"] + 1e-9
    assert abs(d["channel"]["tortuosity"] - 1.0) <= TOL["T9_tortuosity"]
    assert d["channel"]["check_ok"] and d["flags"] == []
    check_common(d)


def test_describe_blocked_structure_reports_none():
    """Simple cubic with a = 1.9 Å: the face windows are shut (1.9/sqrt 2 - 1.35 < 0) but the cube centres
    are open (F = 0.30 Å), so there are pockets and nothing winds. No channel is None, never a number."""
    at = ase.Atoms("Si", positions=[[0, 0, 0]], cell=[[1.9, 0, 0], [0, 1.9, 0], [0, 0, 1.9]], pbc=True)
    d = describe(at, "bulk")
    assert d["pld"] is None and d["best_axis"] is None and d["channel"] is None
    assert d["pld_a"] is None and d["pld_b"] is None and d["pld_c"] is None
    assert d["lcd"] == pytest.approx(2 * (1.9 * np.sqrt(3) / 2 - 1.35), abs=1e-3)
    assert d["accessible_fraction"]["1.0"] == 0.0 and d["flags"] == []
    assert json.loads(json.dumps(d)) == d


def test_describe_flags_the_distance_cap(tmp_path):
    """One atom in a 30 Å cube: F is clamped at r_cut - r = 10.65 Å, so LCD and PLD come out as 21.3 Å. That is a
    lower bound and must be flagged. With r_cut = 40 Å the same structure gives the exact values and no flag."""
    a = 30.0
    at = ase.Atoms("Si", positions=[[0, 0, 0]], cell=[a, a, a], pbc=True)
    cap = CFG.r_cut - RADII["Si"]
    d = describe(at, "bulk", h=0.5)
    assert d["lcd"] == pytest.approx(2 * cap, abs=1e-4) and d["pld"] == pytest.approx(2 * cap, abs=1e-4)
    assert [f for f in d["flags"] if f.startswith("r_cut:")] == d["flags"] and len(d["flags"]) == 1
    assert f"{2 * cap:.2f}" in d["flags"][0]

    text = Path(CFG.path).read_text()
    assert text.count("r_cut_A = 12.0") == 1
    wide = tmp_path / "wide.toml"
    wide.write_text(text.replace("r_cut_A = 12.0", "r_cut_A = 40.0"))
    d = describe(at, "bulk", h=0.5, cfg=ch4_config.load(wide))
    assert d["lcd"] == pytest.approx(2 * (a * np.sqrt(3) / 2 - RADII["Si"]), abs=1e-3)
    assert d["pld"] == pytest.approx(2 * (a / np.sqrt(2) - RADII["Si"]), abs=1e-3)
    assert d["flags"] == []


def test_describe_slab_vacuum_does_not_raise_the_cap_flag():
    """A slab in 40 Å of vacuum: F reaches the cap in the vacuum, but no reported diameter does, so no flag."""
    c = 2 * A + 2 * 1.35 + 40.0
    at = ase.Atoms("Si3", positions=[[0, 0, k * A] for k in range(3)], cell=[A, A, c], pbc=True)
    F, _ = distance_field(at, 0.2, radii=RADII, r_cut=CFG.r_cut)
    assert F.max() == pytest.approx(CFG.r_cut - RADII["Si"], abs=1e-4)  # the cap is reached somewhere in the cell
    d = describe(at, "slab", h=0.2)
    assert d["pld_through"] == pytest.approx(PLD_SC, abs=1e-3) and d["flags"] == []


@pytest.mark.slow
def test_describe_real_bulk_and_slab():
    d = describe(read_iza("MFI"), "bulk", input_path=IZA_DIR / "MFI.cif")
    assert d["best_axis"] == "a" and d["channel"]["check_ok"] and d["flags"] == []
    assert d["provenance"]["input_sha256"] is not None
    check_common(d)
    slabs = sorted(SLAB_DIR.glob("zz_MFIff-*.cif")) if SLAB_DIR.is_dir() else []
    if not slabs:
        pytest.skip(f"no slab CIFs in {SLAB_DIR}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = describe(ase.io.read(slabs[0]), "slab", input_path=slabs[0])
    assert s["channel"] is None or s["channel"]["check_ok"]
    check_common(s)
