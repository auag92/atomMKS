"""Periodic distance field for crystals in any cell shape (Ch4 spec §3, §4.1).

F(x) is the radius of the largest sphere centred at x that touches no atom:
F(x) = min over atoms j and all their periodic images of |x - x_j| - r_j.
It is negative inside atoms. The included-sphere diameter (LCD) is 2 max F.

The grid lives in fractional coordinates, so any cell shape works without
converting to an orthogonal box. Depends only on numpy, scipy and ase.
"""

import os
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

RADII = {"Si": 1.35, "O": 1.35, "H": 1.20}  # Å. Si and O: the IZA hard-sphere convention
WORKERS = int(os.environ.get("ATOMMKS_WORKERS", 4))  # cKDTree threads; this machine is shared, so not -1


@dataclass(frozen=True)
class Grid:
    """Where the voxels of F sit. Voxel (i, j, k) has fractional centre ((i, j, k) + 0.5) / n."""

    cell: np.ndarray  # 3x3, rows are the lattice vectors a, b, c (Å)
    n: tuple  # voxels along a, b, c
    h: float  # requested spacing (Å); actual spacing along i is |a_i| / n_i <= h
    pbc: tuple  # periodic along a, b, c
    voxel_volume: float  # Å^3

    def cartesian(self, idx):
        """Cartesian centres of voxels with integer indices idx, shape (..., 3)."""
        return ((np.asarray(idx, float) + 0.5) / np.asarray(self.n)) @ self.cell


class PeriodicField:
    """F at arbitrary points: one KD-tree per element over the atoms and their periodic images.

    Images cover every atom within r_cut of the home cell: along periodic axis i the shifts
    run from -m_i to m_i with m_i = ceil(r_cut / w_i), where w_i = V / |a_j x a_k| is the
    cell's perpendicular width. Thin and tilted cells therefore get enough images.
    F is exact wherever F < cap = r_cut - max radius, and is clamped to cap elsewhere.
    """

    def __init__(self, atoms, radii=None, r_cut=12.0, workers=WORKERS):
        radii = RADII if radii is None else radii
        self.cell = np.array(atoms.cell[:], dtype=float)
        self.inv = np.linalg.inv(self.cell)
        self.pbc = tuple(bool(p) for p in atoms.pbc)
        self.r_cut, self.workers = float(r_cut), workers
        frac = self._wrap(atoms.get_positions() @ self.inv)
        volume = abs(np.linalg.det(self.cell))
        m = [
            int(np.ceil(r_cut * np.linalg.norm(np.cross(self.cell[(i + 1) % 3], self.cell[(i + 2) % 3])) / volume))
            if self.pbc[i] else 0
            for i in range(3)
        ]
        shifts = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in m], indexing="ij"), -1).reshape(-1, 3)
        symbols = np.array(atoms.get_chemical_symbols())
        self.trees, self.radii = [], []
        for s in sorted(set(symbols)):
            images = (frac[symbols == s][None, :, :] + shifts[:, None, :]).reshape(-1, 3)
            self.trees.append(cKDTree(images @ self.cell))
            self.radii.append(float(radii[s]))
        self.cap = self.r_cut - max(self.radii)

    def _wrap(self, frac):
        frac = np.array(frac, dtype=float)
        for i in range(3):
            if self.pbc[i]:
                frac[:, i] %= 1.0
        return frac

    def _query(self, xyz):
        """F at Cartesian points that already lie in the home cell."""
        F = np.full(len(xyz), self.cap)
        for tree, r in zip(self.trees, self.radii):
            d, _ = tree.query(xyz, distance_upper_bound=self.r_cut, workers=self.workers)
            np.minimum(F, d - r, out=F)  # d = inf where no atom of this element is within r_cut
        return F

    def at(self, points):
        """F at arbitrary Cartesian points, shape (N, 3) or (3,)."""
        p = np.atleast_2d(np.asarray(points, dtype=float))
        return self._query(self._wrap(p @ self.inv) @ self.cell)


def F_at(atoms, points, radii=None, r_cut=12.0):
    """F at arbitrary Cartesian points (for refinement and tests)."""
    return PeriodicField(atoms, radii, r_cut).at(points)


def distance_field(atoms, h=0.1, radii=None, r_cut=12.0, workers=WORKERS, chunk=1_000_000):
    """F on a grid of voxel centres, n_i = ceil(|a_i| / h) along each lattice vector.

    Returns (F, grid): F is float32 with shape grid.n. Atoms are wrapped into the cell
    along periodic axes. Queries run in chunks of about `chunk` points.
    """
    field = PeriodicField(atoms, radii, r_cut, workers)
    C = field.cell
    n = tuple(int(np.ceil(np.linalg.norm(C[i]) / h)) for i in range(3))
    grid = Grid(C, n, float(h), field.pbc, abs(np.linalg.det(C)) / np.prod(n))
    fb, fc = (np.arange(n[1]) + 0.5) / n[1], (np.arange(n[2]) + 0.5) / n[2]
    F = np.empty(n, dtype=np.float32)
    rows = max(1, chunk // (n[1] * n[2]))
    for i0 in range(0, n[0], rows):
        fa = (np.arange(i0, min(i0 + rows, n[0])) + 0.5) / n[0]
        frac = np.stack(np.meshgrid(fa, fb, fc, indexing="ij"), -1).reshape(-1, 3)
        F[i0 : i0 + len(fa)] = field._query(frac @ C).reshape(len(fa), n[1], n[2])
    return F, grid


def _half_diagonal(grid):
    """Largest distance from a voxel centre to a point of its voxel (Å)."""
    v = np.asarray(grid.cell, float) / np.asarray(grid.n)[:, None]
    return 0.5 * max(np.linalg.norm(s0 * v[0] + s1 * v[1] + v[2]) for s0 in (-1, 1) for s1 in (-1, 1))


def lcd_seeds(F, grid, n_starts=5, local_maxima=True, max_seeds=64):
    """Flat indices of the voxels that start the LCD refinement, highest first.

    The `n_starts` highest voxels (the A1/A2 rule), plus, if `local_maxima`, every voxel that is a
    local maximum of F over its 26 periodic neighbours and lies within one voxel half-diagonal d of
    the grid maximum. F is 1-Lipschitz, so the voxel holding the true maximum has F >= max F - d, and
    the grid local maximum its ascent leads to is in that set too. Capped at `max_seeds`.
    """
    flat_F = F.ravel()
    top = np.argpartition(flat_F, -n_starts)[-n_starts:]
    seeds = set(int(i) for i in top)
    if local_maxima:
        cand = np.flatnonzero(flat_F >= flat_F.max() - _half_diagonal(grid))
        idx = np.stack(np.unravel_index(cand, F.shape), -1)
        n = np.array(F.shape)
        is_max = np.ones(len(cand), bool)
        for e in [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]:
            q = idx + e
            for ax in range(3):
                if grid.pbc[ax]:
                    q[:, ax] %= n[ax]
            inside = np.all((q >= 0) & (q < n), axis=1)
            Fq = np.full(len(cand), -np.inf, dtype=flat_F.dtype)
            Fq[inside] = flat_F[np.ravel_multi_index(tuple(q[inside].T), F.shape)]
            is_max &= flat_F[cand] >= Fq
        seeds |= set(int(i) for i in cand[is_max])
    return sorted(seeds, key=lambda i: -flat_F[i])[:max(max_seeds, n_starts)]


def lcd(atoms, F, grid, radii=None, r_cut=12.0, n_starts=5, local_maxima=True, max_seeds=64):
    """Included-sphere diameter, refined off the grid.

    Voxel centres miss the cone-shaped maxima of F, which biases 2 max F low by up to
    about sqrt(3) h. So: run a Nelder-Mead maximisation of F from every seed voxel and keep the
    best. Seeds (`lcd_seeds`): the `n_starts` highest voxels and, if `local_maxima`, every grid
    local maximum within one voxel half-diagonal of the top (queue A1b: CON's true maximum lies in
    a basin whose best voxel is not among the five highest). `local_maxima=False` gives the A1/A2
    rule. Returns (diameter in Å, Cartesian centre).
    """
    field = PeriodicField(atoms, radii, r_cut)
    best_f, best_x = -np.inf, None
    for flat in lcd_seeds(F, grid, n_starts, local_maxima, max_seeds):
        x0 = grid.cartesian(np.unravel_index(flat, F.shape))
        simplex = x0 + grid.h * np.vstack([np.zeros(3), np.eye(3)])
        res = minimize(lambda x: -field.at(x)[0], x0, method="Nelder-Mead",
                       options={"initial_simplex": simplex, "xatol": 1e-4, "fatol": 1e-6})
        if -res.fun > best_f:
            best_f, best_x = -res.fun, res.x
    return 2.0 * best_f, best_x
