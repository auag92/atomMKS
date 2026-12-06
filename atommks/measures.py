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
from scipy import ndimage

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


def dilation_steps(grid, delta=DELTA):
    """Steps of 26-neighbour dilation that reach every voxel centre within delta plus one voxel half-diagonal
    of a given voxel: ceil(D / s), with s the smallest perpendicular voxel width (one step moves each index by
    at most one, and moving a distance D changes index i by at most D n_i / w_i)."""
    C = np.asarray(grid.cell, dtype=np.float64)
    n = np.asarray(grid.n, dtype=np.float64)
    volume = abs(np.linalg.det(C))
    widths = np.array([volume / np.linalg.norm(np.cross(C[(i + 1) % 3], C[(i + 2) % 3])) for i in range(3)])
    v = C / n[:, None]
    half_diag = 0.5 * max(np.linalg.norm(a * v[0] + b * v[1] + c * v[2])
                          for a in (-1, 1) for b in (-1, 1) for c in (-1, 1))
    return int(np.ceil((delta + half_diag) / np.min(widths / n)))


def accessible_surface_area(F, grid, t=0.0, delta=DELTA, steps=None, parts=False):
    """The part of sigma_t (surface_area) that bounds a winding component of [F >= t].

    The shell |F - t| < delta has voxels on both sides of the surface. Rule:
      - a shell voxel on the pore side (F >= t) counts if it is accessible (`accessible_mask`);
      - a shell voxel on the solid side (t - delta < F < t) belongs to no component, so the accessible label is
        grown into the solid side of the shell by `steps` steps of periodic 26-neighbour dilation (default
        `dilation_steps(grid, delta)`), moving only through solid-side shell voxels; the voxels it reaches count.
    Where an accessible and a non-accessible region lie within about 2 delta of each other (a window just
    narrower than the probe), a solid-side voxel can be reached from both; it counts as accessible.

    Returns the accessible area per unit cell volume (Å^2 / Å^3), or with parts=True a dict with `total`
    (= surface_area), `accessible`, `inaccessible` (= total - accessible) and `unreached` (the weight of
    solid-side shell voxels the dilation reached from no pore region), and `steps`.
    """
    F = np.asarray(F)
    total = surface_area(F, t, delta)
    if total == 0.0:
        out = {"total": 0.0, "accessible": 0.0, "inaccessible": 0.0, "unreached": 0.0, "steps": 0}
        return out if parts else 0.0
    steps = dilation_steps(grid, delta) if steps is None else int(steps)
    acc, pore = accessible_mask(F, grid.pbc, t)
    idx, w = _shell(F, t, delta)
    solid_shell = np.zeros(F.shape, dtype=bool)
    solid_shell.ravel()[idx[~pore.ravel()[idx]]] = True
    modes = ["wrap" if p else "constant" for p in grid.pbc]

    def grow(seed):
        """Solid-side shell voxels within `steps` dilation steps of `seed`, moving through the solid-side shell."""
        region = seed.copy()
        for _ in range(steps):
            grown = ndimage.maximum_filter(region.view(np.uint8), size=3, mode=modes).view(bool)
            new = grown & solid_shell & ~region
            if not new.any():
                break
            region |= new
        return region & solid_shell

    from_acc = grow(acc)
    a_flat = acc.ravel()[idx] | from_acc.ravel()[idx]
    norm = F.size * np.float64(delta)
    accessible = float(w[a_flat].sum() / norm)
    if not parts:
        return accessible
    from_pore = grow(pore)
    unreached = float(w[solid_shell.ravel()[idx] & ~from_pore.ravel()[idx]].sum() / norm)
    return {"total": total, "accessible": accessible, "inaccessible": total - accessible,
            "unreached": unreached, "steps": steps}
