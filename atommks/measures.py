"""Grid measures: volume fraction and surface area, straight from the distance field.

The traditional statistics of pore space, computed from the grid representation itself, as the rest of
atomMKS's descriptors are (MKS work order of 2026-12-05, notes/mks_two_point_work_order.md §5.3). Neither
uses a two-point statistic; `twopoint.surface_area_from_slope` is a cross-check only.

F is the distance field of `atommks.geometry.distance_field`: the distance from each voxel centre to the
nearest atom surface, negative inside atoms. Every voxel of the grid has the same volume, so a mean over
voxels is a mean over the cell.

- **Volume fraction** at level t: `phi_t = mean over voxels of [F >= t]`, the share of the cell where the
  centre of a probe of radius t fits (accessible and non-accessible). At t = 0 it is the void fraction for
  hard-sphere atoms.
- **Surface area per unit cell volume** at level t:
  `sigma_t = (1 / delta) * mean over voxels of max(0, 1 - |F - t| / delta)`, delta = 0.2 Å, in float64.
  It is the area (Å^2 per Å^3) of the surface F = t, the surface the centre of a probe of radius t traces.
  F changes by one unit of length per unit of distance from a surface, so the shell |F - t| < delta has
  volume (area) x 2 delta; the triangular weight turns that into a weighted voxel count, and its two sides
  cancel the first-order effect of curvature. For a sphere of radius R the estimate is high by exactly
  delta^2 / (6 R^2) (0.37% at R = 1.35 Å). **A level with no voxel has area 0** (§5.3), even if voxels
  lie within delta below it.
- **Accessible surface area**: the part of sigma_t on the surface of the components of [F >= t] that wind
  through the periodic crystal (the components `descriptors.accessible_fraction` counts). Method in
  `accessible_surface_area`.

Every level mask is `F >= t` compared in float64 (`level_mask`), the same comparison the two-point module
uses, so `phi_t` is exactly the zero-lag value of that mask's autocorrelation. Depends on numpy and scipy.
"""

import numpy as np
from scipy.spatial import cKDTree

from .geometry import WORKERS
from .percolation import periodic_components

DELTA = 0.2  # Å, the shell half-width of §5.3; config/mks_twopoint.toml [measures] holds the same number


def level_mask(F, t=0.0):
    """The local state [F >= t] as a boolean array. F (float32) is compared with t in float64."""
    return np.asarray(F) >= np.float64(t)


def volume_fraction(F, t=0.0):
    """phi_t = mean over voxels of [F >= t] (§5.3)."""
    F = np.asarray(F)
    return float(np.count_nonzero(level_mask(F, t)) / F.size)


def _shell(F, t, delta):
    """Flat indices and float64 hat weights max(0, 1 - |F - t| / delta) of the voxels with |F - t| < delta."""
    flat = np.asarray(F).ravel()
    t, delta = np.float64(t), np.float64(delta)
    idx = np.flatnonzero((flat > t - delta) & (flat < t + delta))
    w = 1.0 - np.abs(flat[idx].astype(np.float64) - t) / delta
    np.maximum(w, 0.0, out=w)
    return idx, w


def surface_area(F, t=0.0, delta=DELTA):
    """sigma_t: area of the surface F = t per unit cell volume (Å^2 / Å^3), §5.3. Multiply by the cell
    volume for Å^2 per cell. 0 for a level with no voxel."""
    F = np.asarray(F)
    if not np.any(level_mask(F, t)):
        return 0.0
    _, w = _shell(F, t, delta)
    return float(w.sum() / F.size / np.float64(delta))


def grid_measures(F, levels, delta=DELTA):
    """(phi, area): volume fraction and surface area per unit cell volume at each level, as float64 arrays."""
    F = np.asarray(F)
    phi = np.array([volume_fraction(F, t) for t in levels], dtype=np.float64)
    area = np.array([surface_area(F, t, delta) for t in levels], dtype=np.float64)
    return phi, area


def scalar_field(F, cutoff=4.0):
    """The scalar local state g = clip(F, 0, c) / c in float64 (§5.2)."""
    return np.clip(np.asarray(F, dtype=np.float64), 0.0, cutoff) / cutoff


def accessible_mask(F, pbc, t=0.0):
    """Voxels of [F >= t] that lie in a periodic component winding along some lattice direction (the voxels
    `descriptors.accessible_fraction` counts). Returns (accessible, pore): two boolean arrays shaped like F."""
    pore = level_mask(F, t)
    labels, width, comp, _, loops = periodic_components(pore, pbc)
    home = labels[tuple(slice(w, w + k) for w, k in zip(width, pore.shape))]
    winding = [c for c, deltas in loops.items() if deltas]
    return np.isin(comp[home], winding) & (home > 0), pore


def surface_reach(grid, delta=DELTA):
    """Default search radius (Å) of `accessible_surface_area` for solid-side shell voxels: delta + 3 h, with h
    the grid spacing (`grid.h`, or the largest actual spacing |a_i| / n_i if that is larger). For every grid
    `distance_field` builds at spacing h (n_i = ceil(|a_i| / h), so |a_i| / n_i <= h) it is the same Cartesian
    distance, whatever the cell's description: 0.5 Å at h = 0.1, 0.8 Å at h = 0.2.

    Why delta + 3 h: a solid-side shell voxel x has t - delta < F(x) < t, and F is a distance (1-Lipschitz), so
    the surface F = t lies at least t - F(x) < delta from x, exactly that far where the surface is smooth. Every
    point lies within one half-diagonal of some voxel centre, so where the pore side is flat and thicker than a
    voxel's long diagonal on that scale, a pore voxel centre lies within one long diagonal of each surface point;
    and a long diagonal is at most |a_1/n_1| + |a_2/n_2| + |a_3/n_3| <= 3 h. So a voxel's own surface has a pore
    voxel within delta + 3 h of it on any grid of spacing h.
    Why not delta + the voxel's own long diagonal (tried in M1b): that depends on the voxel's shape, so the two
    descriptions of one crystal searched different distances (0.49 Å in h8029631's own cell, 0.39 Å
    Niggli-reduced, h = 0.1), left different shares of the area unreached, and their accessible shares differed
    by up to 0.96% at t = 1.75 Å; with the common 0.5 Å, by at most 0.18% (test GM5c)."""
    C = np.asarray(grid.cell, dtype=np.float64)
    spacing = max(float(grid.h), float(np.max(np.linalg.norm(C, axis=1) / np.asarray(grid.n, dtype=np.float64))))
    return float(delta + 3.0 * spacing)


def _periodic_points(idx, grid, reach):
    """Cartesian centres of the voxels with flat indices `idx`, plus every periodic image of them that can lie
    within `reach` of a point of the home cell.

    An image displaced by s (integers, s_i = 0 on non-periodic axes) has fractional coordinate f_i + s_i along
    axis i; a home-cell point has f_i in [0, 1), so their distance is at least the perpendicular gap
    (f_i + s_i - 1) w_i or -(f_i + s_i) w_i, with w_i the cell's perpendicular width. Images whose gap exceeds
    `reach` along some axis are left out; no image within `reach` of the home cell is. Returns (xyz, source):
    the positions and, for each, its position in `idx`."""
    C = np.asarray(grid.cell, dtype=np.float64)
    n = np.asarray(grid.n)
    volume = abs(np.linalg.det(C))
    widths = np.array([volume / np.linalg.norm(np.cross(C[(i + 1) % 3], C[(i + 2) % 3])) for i in range(3)])
    frac = (np.stack(np.unravel_index(idx, tuple(n)), axis=1) + 0.5) / n
    m = [int(np.ceil(reach / widths[i])) if grid.pbc[i] else 0 for i in range(3)]
    xyz, source = [], []
    for s in np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in m], indexing="ij"), -1).reshape(-1, 3):
        f = frac + s
        gap = np.maximum(np.maximum(f - 1.0, -f), 0.0) * widths
        keep = np.flatnonzero(np.all(gap <= reach, axis=1))
        xyz.append(f[keep] @ C)
        source.append(keep)
    return np.concatenate(xyz), np.concatenate(source)


def accessible_surface_area(F, grid, t=0.0, delta=DELTA, reach=None, parts=False, workers=None):
    """The part of sigma_t (`surface_area`) that bounds a winding component of [F >= t] (§5.3).

    The shell |F - t| < delta has voxels on both sides of the surface F = t. Rule:
      - a shell voxel on the pore side (F >= t) counts if it is accessible (`accessible_mask`: it lies in a
        component of [F >= t] that winds);
      - a shell voxel on the solid side (t - delta < F < t) belongs to no component, so it takes the label of
        **the nearest voxel of [F >= t] in Cartesian distance, periodic** (the nearest over all lattice
        translations of the pore voxels), searched within `reach` Å (default `surface_reach(grid, delta)` =
        delta + 3 h: 0.5 Å at h = 0.1, 0.8 Å at h = 0.2). It counts if that voxel is accessible. If an
        accessible and a non-accessible pore voxel are exactly equally near, it counts as accessible. A
        solid-side voxel with no pore voxel within `reach` belongs to no component ("unreached"; it lies near a
        local maximum of F just below t, where the shell counts weight but no surface F = t exists); it is not
        counted as accessible, and its weight and number are reported with parts=True.
    The search radius is a fixed Cartesian distance (it depends on h, not on the cell's description), so the
    attribution depends on how the cell is described only through where the voxel centres fall
    (discretisation). In the continuum the rule gives a solid-side point to the component of [F >= t] nearest
    to it; for F = max(F_1, F_2) of two distance terms that is the component whose term attains the max (the
    reference of test GM5b). F is 1-Lipschitz, so a pore voxel within `reach` of a solid-side shell voxel has
    F < t + reach: only pore voxels with F < t + reach + 1e-3 Å are searched.
    (This replaces the M1 rule, which grew the accessible label a number of 26-neighbour steps fixed by the
    smallest voxel width: in skewed cells its reach was several Å and it crossed closed windows.)

    Returns the accessible area per unit cell volume (Å^2 / Å^3), or with parts=True a dict: `total`
    (= surface_area), `accessible`, `inaccessible` (= total - accessible, unreached included), `unreached` (the
    weight of unreached solid-side shell voxels, per unit cell volume), `n_unreached` and `n_solid_shell`
    (voxel counts) and `reach` (Å). `workers`: KD-tree query threads (default geometry.WORKERS); the result does
    not depend on it.
    """
    F = np.asarray(F)
    total = surface_area(F, t, delta)
    reach = surface_reach(grid, delta) if reach is None else float(reach)
    if total == 0.0:
        out = {"total": 0.0, "accessible": 0.0, "inaccessible": 0.0, "unreached": 0.0, "n_unreached": 0,
               "n_solid_shell": 0, "reach": reach}
        return out if parts else 0.0
    workers = WORKERS if workers is None else int(workers)
    acc, pore = accessible_mask(F, grid.pbc, t)
    idx, w = _shell(F, t, delta)
    on_pore = pore.ravel()[idx]
    counted = on_pore & acc.ravel()[idx]  # pore-side shell voxels: accessible if their component winds
    q = idx[~on_pore]  # solid-side shell voxels
    near_acc = np.zeros(q.size, dtype=bool)
    unreached = np.zeros(q.size, dtype=bool)
    if q.size:
        flat = F.ravel()
        layer = np.flatnonzero(pore.ravel() & (flat < np.float64(t) + reach + 1e-3))
        xq = ((np.stack(np.unravel_index(q, F.shape), axis=1) + 0.5) / np.asarray(F.shape)) @ np.asarray(
            grid.cell, dtype=np.float64)
        lab = acc.ravel()[layer]
        d = []
        for sel in (lab, ~lab):  # nearest accessible, nearest non-accessible pore voxel
            if not sel.any():
                d.append(np.full(q.size, np.inf))
                continue
            pts, _ = _periodic_points(layer[sel], grid, reach)
            d.append(cKDTree(pts).query(xq, k=1, distance_upper_bound=reach, workers=workers)[0])
        near_acc = np.isfinite(d[0]) & (d[0] <= d[1])
        unreached = ~np.isfinite(d[0]) & ~np.isfinite(d[1])
    counted[~on_pore] = near_acc
    norm = F.size * np.float64(delta)
    accessible = float(w[counted].sum() / norm)
    if not parts:
        return accessible
    w_solid = w[~on_pore]
    return {"total": total, "accessible": accessible, "inaccessible": total - accessible,
            "unreached": float(w_solid[unreached].sum() / norm), "n_unreached": int(unreached.sum()),
            "n_solid_shell": int(q.size), "reach": reach}
