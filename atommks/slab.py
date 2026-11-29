"""Slabs as fully periodic cells (Ch4 spec §4.3).

A slab CIF is a 3-D periodic cell with vacuum along c; c may be tilted away from the slab
normal. Treat it as the periodic crystal it is. A path that winds along c must then cross
the slab once, because the vacuum above and the vacuum below are the same region, so the
through-thickness pore-limiting diameter is simply PLD_c. No special boundary code.

Heights are measured along the slab normal n = (a x b) / |a x b|. Because a and b lie in
the slab plane, the height of a point with fractional coordinates (f_a, f_b, f_c) is
f_c * c_perp, where c_perp = V / |a x b| = c . n is the cell's height along the normal.
"""

from dataclasses import asdict, dataclass

import numpy as np

from scipy.optimize import Bounds, minimize

from .bottleneck import free_sphere_diameters
from .geometry import RADII, WORKERS, PeriodicField, distance_field, lcd_seeds
from .percolation import limiting_diameters


@dataclass(frozen=True)
class SlabInfo:
    """What `prepare_slab` measured and did. Lengths in Å."""

    c_perp_before: float  # cell height along the normal, as read
    gap: float  # g: largest circular gap between atom-centre heights, as read
    thickness: float  # t = c_perp_before - g: distance between the two outer atom-centre planes
    free_vacuum_before: float  # gap between the outermost sphere surfaces, as read
    padded: bool  # True if c was lengthened
    padding: float  # length added to c along the normal (0 if not padded)
    c_perp: float  # cell height along the normal, as returned
    lower_plane: float  # height of the lower outer atom-centre plane in the returned cell
    upper_plane: float  # height of the upper outer atom-centre plane in the returned cell
    c_tilt_deg: float  # angle between lattice vector c (as read) and the slab normal

    def as_dict(self):
        return asdict(self)


def _normal_and_height(cell):
    """Unit slab normal n (oriented so that c . n > 0) and c_perp = c . n."""
    n = np.cross(cell[0], cell[1])
    n /= np.linalg.norm(n)
    c_perp = float(cell[2] @ n)
    if c_perp < 0:  # left-handed cell: flip n so heights grow along c
        n, c_perp = -n, -c_perp
    return n, c_perp


def prepare_slab(atoms, min_vacuum=15.0, radii=None):
    """Make the slab contiguous, measure it, and pad the vacuum if it is thinner than `min_vacuum`.

    Steps (spec §4.3):
      1. heights s_j = f_c,j * c_perp of every atom, wrapped into [0, c_perp);
      2. the largest circular gap g between sorted heights is the vacuum; the slab runs from the
         atom just above the gap (lower outer plane) up to the atom just below it (upper plane);
      3. thickness t = c_perp - g; free vacuum = c_perp - (top sphere surface - bottom sphere
         surface), i.e. g minus the radii of the atoms that stick out furthest on each side
         (spec: g - 2 x 1.35 Å, which is the same when the outer atoms have r = 1.35 Å);
      4. if the free vacuum is below `min_vacuum`, add n * (min_vacuum - free vacuum) to lattice
         vector c, keeping Cartesian atom positions (a, b and the slab are unchanged).
    Atoms are moved by lattice vectors of the input cell (plus one common shift along c) so the
    slab is contiguous and centred along the normal: the vacuum is split equally above and below
    it. (The spec puts the whole gap at the top; under periodicity the two cells are identical,
    and centring keeps every atom away from the cell boundary.)

    Returns (new_atoms, SlabInfo). The input is not modified.
    """
    radii = RADII if radii is None else radii
    cell = np.array(atoms.cell[:], dtype=float)
    n, c_perp = _normal_and_height(cell)
    frac = atoms.get_scaled_positions(wrap=True)
    s = frac[:, 2] * c_perp
    order = np.argsort(s)
    s_sorted = s[order]
    gaps = np.diff(np.append(s_sorted, s_sorted[0] + c_perp))  # gap above each sorted atom
    k = int(np.argmax(gaps))
    g = float(gaps[k])
    s_low = s_sorted[(k + 1) % len(s)]  # lower outer plane: first atom above the gap
    t = c_perp - g
    u = np.mod(s - s_low, c_perp)  # heights above the lower outer plane, in [0, t]
    u[u > t + 1e-9] -= c_perp  # guards rounding at the wrap
    r = np.array([radii[x] for x in atoms.get_chemical_symbols()])
    free_vacuum = c_perp - (float(np.max(u + r)) - float(np.min(u - r)))

    padding = max(0.0, min_vacuum - free_vacuum)
    new_c_perp = c_perp + padding
    lower = 0.5 * (new_c_perp - t)  # centre the atom-centre planes along the normal
    # Same in-plane fractional coordinates, new height: a lattice translation of each atom
    # along the old c plus one common shift. Then lengthen c along n, keeping Cartesian positions.
    xyz = frac[:, :2] @ cell[:2] + np.outer((u + lower) / c_perp, cell[2])
    new_cell = cell.copy()
    new_cell[2] = cell[2] + padding * n
    out = atoms.copy()
    out.set_cell(new_cell, scale_atoms=False)
    out.set_positions(xyz)
    out.pbc = True
    tilt = float(np.degrees(np.arccos(np.clip(c_perp / np.linalg.norm(cell[2]), -1.0, 1.0))))
    info = SlabInfo(c_perp_before=float(c_perp), gap=g, thickness=float(t), free_vacuum_before=float(free_vacuum),
                    padded=bool(padding > 0), padding=float(padding), c_perp=float(new_c_perp),
                    lower_plane=float(lower), upper_plane=float(lower + t), c_tilt_deg=tilt)
    return out, info


def voxel_heights(grid):
    """Height along the slab normal of each layer of voxels along c (voxel centres)."""
    _, c_perp = _normal_and_height(np.asarray(grid.cell, dtype=float))
    return (np.arange(grid.n[2]) + 0.5) / grid.n[2] * c_perp


def pld_through(F, grid, tol=0.005, atoms=None, radii=None, r_cut=12.0, refine=True, settings=None,
                return_grid=False):
    """Through-thickness free-sphere diameter = PLD_c of the periodic slab cell (None: blocked).

    With `atoms` (the prepared slab F was computed from) and refine=True, PLD_c is refined off the
    grid (bottleneck.free_sphere_diameters, queue A1b); otherwise it is the grid-only value. Only
    direction c is computed. return_grid=True returns (value, grid-only value).
    """
    c_only = [(0, 0, 1)]
    if atoms is None or not refine:
        v = limiting_diameters(F, grid.pbc, tol=tol, directions=c_only)[0]
        return (v, v) if return_grid else v
    out, info = free_sphere_diameters(atoms, F, grid, radii=radii, r_cut=r_cut, tol=tol, directions=c_only,
                                      settings=settings, return_info=True)
    return (out[0], info["grid"][0]) if return_grid else out[0]


def lcd_slab(F, grid, info, atoms=None, radii=None, r_cut=12.0, refine=True, n_starts=5, local_maxima=True,
             max_seeds=64):
    """2 x the largest F at a point whose height lies between the two outer atom-centre planes.

    Grid value: the maximum over voxel centres in those layers (biased low by up to about sqrt(3) h).
    With `atoms` (the prepared slab F was computed from) and refine=True (queue A1c), it is refined
    like geometry.lcd: Nelder-Mead on F_at from the seeds of geometry.lcd_seeds taken inside the slab
    layers, with the height kept between the two planes (bounds on the fractional c coordinate; a and
    b lie in the slab plane, so height = f_c * c_perp).
    """
    z = voxel_heights(grid)
    layers = (z >= info.lower_plane) & (z <= info.upper_plane)
    grid_value = 2.0 * float(F[:, :, layers].max())
    if atoms is None or not refine:
        return grid_value
    field = PeriodicField(atoms, RADII if radii is None else radii, r_cut)
    cell = np.asarray(grid.cell, dtype=float)
    masked = np.where(layers[None, None, :], F, -np.inf).astype(F.dtype)
    lo, hi = info.lower_plane / info.c_perp, info.upper_plane / info.c_perp
    bounds = Bounds([-np.inf, -np.inf, lo], [np.inf, np.inf, hi])
    step = grid.h / np.linalg.norm(cell, axis=1)  # one voxel, in fractional units
    best = grid_value / 2.0
    for flat in lcd_seeds(masked, grid, n_starts, local_maxima, max_seeds):
        f0 = (np.array(np.unravel_index(flat, F.shape)) + 0.5) / np.asarray(grid.n)
        f0[2] = np.clip(f0[2], lo, hi)
        simplex = f0 + np.vstack([np.zeros(3), np.diag(step)])
        simplex[:, 2] = np.clip(simplex[:, 2], lo, hi)
        res = minimize(lambda f: -field.at(f @ cell)[0], f0, method="Nelder-Mead", bounds=bounds,
                       options={"initial_simplex": simplex, "xatol": 1e-6, "fatol": 1e-7})
        best = max(best, -res.fun)
    return 2.0 * best


def analyse_slab(atoms, h=0.1, radii=None, r_cut=12.0, min_vacuum=15.0, tol=0.005, workers=WORKERS,
                 refine=True, settings=None, lcd_kwargs=None):
    """prepare_slab, then the distance field and the two slab descriptors. Returns a dict.

    pld_through and lcd_slab are refined off the grid unless refine=False; pld_through_grid and
    lcd_slab_grid are the grid-only values. `lcd_kwargs`: seeds for lcd_slab (geometry.lcd's
    n_starts, local_maxima, max_seeds; config [refinement] via ch4_config.lcd_kwargs()).
    """
    slab, info = prepare_slab(atoms, min_vacuum=min_vacuum, radii=radii)
    F, grid = distance_field(slab, h, radii=radii, r_cut=r_cut, workers=workers)
    value, grid_value = pld_through(F, grid, tol, atoms=slab, radii=radii, r_cut=r_cut, refine=refine,
                                    settings=settings, return_grid=True)
    lcd_value = lcd_slab(F, grid, info, atoms=slab, radii=radii, r_cut=r_cut, refine=refine, **(lcd_kwargs or {}))
    return {"pld_through": value, "pld_through_grid": grid_value, "lcd_slab": lcd_value,
            "lcd_slab_grid": lcd_slab(F, grid, info), "grid_n": list(grid.n), **info.as_dict()}
