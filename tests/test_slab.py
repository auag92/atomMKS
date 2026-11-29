"""Gate 0 test T4 (Ch4 spec §5) and checks of prepare_slab (spec §4.3).

T4: a three-layer slab of the T2 simple cubic crystal (a = 6 Å, r = 1.35 Å) with 20 Å of free
vacuum, in a plain cell and in a cell with c tilted by adding a to c.
  pld_through = 5.785 Å (the square window, as in T2) within T4_slab_known_crystal_A;
  lcd_slab = 7.692 Å (the interior cavity, as in the bulk) within T4_slab_known_crystal_A, and, refined
  off the grid (queue A1c), within T4_lcd_slab_exact_A;
  thickness = 2a = 12 Å within T4_thickness_h * h;
  the plain and tilted cells agree within T4_cells_agree_h * h.
All tolerances, radii and spacings come from config/ch4_validation.toml.
"""

import functools

import ase
import numpy as np
import pytest

from atommks import ch4_config
from atommks.slab import analyse_slab, prepare_slab

CFG = ch4_config.load()
RADII = CFG.radii
H = CFG.h_production
TOL = CFG.tol
R = RADII["Si"]
A = 6.0
LAYERS = 3
VACUUM = 20.0  # free vacuum between sphere surfaces
LCD_SC = 2 * (A * np.sqrt(3) / 2 - R)  # 7.692: cube centre between two layers
PLD_SC = 2 * (A / np.sqrt(2) - R)  # 5.785: centre of the square window
QUANTITIES = ("pld_through", "lcd_slab", "thickness")


def slab_atoms(tilted=False, vacuum=VACUUM, shift=0.0):
    """LAYERS layers of the simple cubic crystal stacked along z, `vacuum` Å of free vacuum.
    `shift` moves every atom up by that many Å (wrapped), so the slab can straddle the boundary."""
    c = (LAYERS - 1) * A + 2 * R + vacuum
    cell = [[A, 0, 0], [0, A, 0], [A if tilted else 0.0, 0, c]]
    atoms = ase.Atoms(f"Si{LAYERS}", positions=[[0, 0, k * A + shift] for k in range(LAYERS)], cell=cell, pbc=True)
    atoms.wrap()
    return atoms


@functools.cache
def analysed(tilted=False, vacuum=VACUUM, shift=0.0):
    return analyse_slab(slab_atoms(tilted, vacuum, shift), H, radii=RADII, r_cut=CFG.r_cut,
                        min_vacuum=CFG.min_vacuum, tol=CFG.bisection_tol, settings=CFG.pld_kwargs()["settings"],
                        lcd_kwargs=CFG.lcd_kwargs())


@pytest.mark.parametrize("tilted", [False, True], ids=["plain", "tilted_c"])
def test_T4_slab_known_crystal(tilted):
    d = analysed(tilted)
    print(f"\nT4 {'tilted' if tilted else 'plain'}: pld_through {d['pld_through']:.4f} (exact {PLD_SC:.4f}), "
          f"lcd_slab {d['lcd_slab']:.4f} (grid {d['lcd_slab_grid']:.4f}; exact {LCD_SC:.4f}), thickness {d['thickness']:.4f}, "
          f"c tilt {d['c_tilt_deg']:.2f} deg, grid {d['grid_n']}")
    assert abs(d["pld_through"] - PLD_SC) <= TOL["T4_slab_known_crystal_A"]
    assert abs(d["thickness"] - (LAYERS - 1) * A) <= TOL["T4_thickness_h"] * H
    assert abs(d["lcd_slab"] - LCD_SC) <= TOL["T4_slab_known_crystal_A"]
    assert abs(d["lcd_slab"] - LCD_SC) <= TOL["T4_lcd_slab_exact_A"]  # refined (A1c): the exact cavity
    assert not d["padded"] and d["free_vacuum_before"] == pytest.approx(VACUUM)


def test_T4_plain_and_tilted_cells_agree():
    plain, tilted = analysed(False), analysed(True)
    assert tilted["c_tilt_deg"] == pytest.approx(np.degrees(np.arctan(A / ((LAYERS - 1) * A + 2 * R + VACUUM))))
    for q in QUANTITIES:
        assert abs(plain[q] - tilted[q]) <= TOL["T4_cells_agree_h"] * H, q


@pytest.mark.parametrize("tilted", [False, True], ids=["plain", "tilted_c"])
def test_slab_across_the_cell_boundary(tilted):
    """The same slab moved so that it straddles the cell boundary: prepare_slab makes it contiguous."""
    base, moved = analysed(tilted), analysed(tilted, shift=25.0)
    for q in QUANTITIES:
        assert abs(base[q] - moved[q]) <= TOL["T4_cells_agree_h"] * H, q


@pytest.mark.parametrize("tilted", [False, True], ids=["plain", "tilted_c"])
def test_thin_vacuum_is_padded_along_the_normal(tilted):
    """5 Å of free vacuum is padded to min_vacuum along the normal; a, b, the slab and its
    descriptors are unchanged."""
    atoms = slab_atoms(tilted, vacuum=5.0)
    slab, info = prepare_slab(atoms, min_vacuum=CFG.min_vacuum, radii=RADII)
    assert info.padded and info.free_vacuum_before == pytest.approx(5.0)
    assert info.padding == pytest.approx(CFG.min_vacuum - 5.0)
    assert info.c_perp == pytest.approx(slab.cell.volume / np.linalg.norm(np.cross(*slab.cell[:2])))
    assert info.c_perp - info.thickness - 2 * R == pytest.approx(CFG.min_vacuum)
    assert np.allclose(slab.cell[:2], atoms.cell[:2])
    assert np.allclose(slab.cell[2] - atoms.cell[2], [0, 0, info.padding])  # added along the normal z
    heights = slab.get_scaled_positions()[:, 2] * info.c_perp
    assert heights.min() == pytest.approx(info.lower_plane) and heights.max() == pytest.approx(info.upper_plane)
    assert info.lower_plane == pytest.approx(info.c_perp - info.upper_plane)  # centred
    d = analysed(tilted, vacuum=5.0)
    for q in QUANTITIES:
        assert abs(d[q] - analysed(tilted)[q]) <= TOL["T4_cells_agree_h"] * H, q


def test_free_vacuum_uses_the_outer_atoms_radii():
    """An H atom (r_H) on top: free vacuum = gap - r_Si - r_H, not gap - 2 r_Si."""
    atoms = ase.Atoms("SiH", positions=[[0, 0, 2.0], [0, 0, 3.0]], cell=[[4, 0, 0], [0, 4, 0], [0, 0, 30.0]], pbc=True)
    _, info = prepare_slab(atoms, min_vacuum=CFG.min_vacuum, radii=RADII)
    assert info.gap == pytest.approx(29.0) and info.thickness == pytest.approx(1.0)
    assert info.free_vacuum_before == pytest.approx(29.0 - RADII["Si"] - RADII["H"])


def test_lcd_slab_refinement_keeps_the_height_bounds():
    """Queue A1c. Restrict the slab region to the 1 Å above the lower atom plane: the largest sphere centred
    there sits 1 Å above the centre of a square of the bottom layer, F = sqrt(a^2/2 + 1) - r, so
    lcd_slab = 2 (sqrt(19) - 1.35) = 6.0178 Å exactly. Without the bound the search would climb to the
    7.692 Å cavity between the layers."""
    import dataclasses

    from atommks.geometry import distance_field
    from atommks.slab import lcd_slab

    slab, info = prepare_slab(slab_atoms(), min_vacuum=CFG.min_vacuum, radii=RADII)
    F, grid = distance_field(slab, H, radii=RADII, r_cut=CFG.r_cut)
    band = dataclasses.replace(info, upper_plane=info.lower_plane + 1.0)
    exact = 2 * (np.sqrt(A ** 2 / 2 + 1.0) - R)
    refined = lcd_slab(F, grid, band, atoms=slab, radii=RADII, r_cut=CFG.r_cut, **CFG.lcd_kwargs())
    print(f"\nlcd_slab in a 1 A band: refined {refined:.4f}, grid {lcd_slab(F, grid, band):.4f}, exact {exact:.4f}")
    assert abs(refined - exact) <= TOL["T4_lcd_slab_exact_A"]
