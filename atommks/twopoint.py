"""Two-point statistics of pore space on atomMKS's periodic grid (MKS work order of 2026-12-05, §5.4 to §5.6).

The MKS description of a structure: a local state on every voxel, then the spatial statistics of that field.
Here the local states come from the distance field F of `atommks.geometry.distance_field` (§5.2):

- **levels** `m_t = [F >= t]` for t = 0, 0.25, ..., 4.0 Å (t = 0 is the binary state, pore against
  occupied); `m_t` is the space where the centre of a probe of radius t fits;
- **scalar** `g = clip(F, 0, c) / c`, c = 4.0 Å (secondary).

**The two-point statistic** of a real field m (§5.4): `A[K] = mean over voxels x of m[x] m[x + K]`, indices
wrapping periodically, computed as `irfftn(|rfftn(m)|^2) / N` in float64 (`autocorrelation`). The integer
shift K is the lag vector `r(K) = (k1/n1) a1 + (k2/n2) a2 + (k3/n3) a3`. A is periodic in K, so it is
defined for every integer K. Facts: A[0] = phi, the mean of A is phi^2, A[K] = A[-K].

**Averaging over lags** (§5.5). Cells differ, so the 3-D array A is reduced to forms that are comparable
between structures. Both are hat-weighted means over **every integer K** whose lag vector falls in range,
which counts every periodic image of the lag (`_lag_blocks` enumerates them exactly; lags are never folded
with fftfreq, which is wrong for cells narrower than the range or skewed):

- **radial** (60 values): nodes r_k = 0.2 k Å; weight of a lag for node k: max(0, 1 - | |r| / 0.2 - k |);
- **channel-aligned** (30 x 25 values): with u the unit vector along the channel, p = |r . u| and q the length
  of r - (r . u) u; nodes (0.4 i, 0.4 j) Å; weight: the product of the hat weights in p / 0.4 and q / 0.4.

Node value = (sum of weight x A) / (sum of weight). The node at zero lag is a hat-weighted mean over lags up
to one node spacing, **not** phi; phi is `measures.volume_fraction`. The weight sums depend on the cell and
the nodes only, not on the field.

Engineering: the weights of one structure are built once and applied to all 18 fields at once, block by block
over the enumerated lags (`lag_average`), so neither a dense lag table nor the full sparse operator is held
(the operator alone reaches hundreds of millions of entries for the most skewed Wang cells at h = 0.1 Å).
`lag_operator` builds the explicit sparse operator for small grids and tests; it gives the same numbers.

`two_point_features(F, grid, u, settings)` returns everything §5.6 lists for one structure. Apart from its
`timing_s` entry it is a pure function of (F, grid, u, settings): the same inputs give bit-identical arrays,
which is what lets a stored field be reloaded and every map recomputed.
"""

import hashlib
import math
import os
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse

from .measures import grid_measures, level_mask, scalar_field

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config" / "mks_twopoint.toml"
LAGS_PER_CHUNK = 1 << 20


# --- settings ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TwoPointSettings:
    """The definitions of config/mks_twopoint.toml (work order §5). Load with `TwoPointSettings.load()`."""

    levels: tuple = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0)
    scalar_cutoff: float = 4.0
    delta: float = 0.2
    radial_dr: float = 0.2
    radial_n: int = 60
    axial_d: float = 0.4
    axial_n_par: int = 30
    axial_n_perp: int = 25
    slope_r_fit: float = 1.0
    slope_order: int = 3
    lags_per_chunk: int = LAGS_PER_CHUNK
    path: str = field(default=None, compare=False)
    sha256: str = field(default=None, compare=False)

    @classmethod
    def load(cls, path=None):
        """From config/mks_twopoint.toml, or the file named by ATOMMKS_TWOPOINT_CONFIG, or `path`."""
        path = Path(path or os.environ.get("ATOMMKS_TWOPOINT_CONFIG") or DEFAULT_PATH)
        data = path.read_bytes()
        raw = tomllib.loads(data.decode())
        return cls(levels=tuple(float(t) for t in raw["levels"]["ladder_A"]),
                   scalar_cutoff=float(raw["levels"]["scalar_cutoff_A"]),
                   delta=float(raw["measures"]["shell_half_width_A"]),
                   radial_dr=float(raw["radial"]["node_spacing_A"]), radial_n=int(raw["radial"]["n_nodes"]),
                   axial_d=float(raw["axial"]["node_spacing_A"]), axial_n_par=int(raw["axial"]["n_par"]),
                   axial_n_perp=int(raw["axial"]["n_perp"]),
                   slope_r_fit=float(raw["slope_check"]["fit_range_A"]), slope_order=int(raw["slope_check"]["order"]),
                   lags_per_chunk=int(raw["engineering"]["lags_per_chunk"]),
                   path=str(path), sha256=hashlib.sha256(data).hexdigest())

    def radial_nodes(self):
        return RadialNodes(self.radial_dr, self.radial_n)

    def axial_nodes(self, u):
        return AxialNodes(u, self.axial_d, self.axial_n_par, self.axial_n_perp)


# --- the two-point statistic ------------------------------------------------------------------------------

def autocorrelation(m):
    """A[K] = mean over x of m[x] m[x + K] with periodic wrap, for a real 3-D array m (§5.4), in float64."""
    m = np.asarray(m, dtype=np.float64)
    f = np.fft.rfftn(m, axes=(0, 1, 2))
    power = f.real * f.real + f.imag * f.imag
    del f
    return np.fft.irfftn(power, s=m.shape, axes=(0, 1, 2)) / m.size


def channel_direction(winding_vector, cell):
    """u = w . cell / |w . cell|: the unit vector of the lattice direction w (integers) along which the traced
    channel advances (§5.5; `channel_winding_vector` in the descriptor tables)."""
    v = np.asarray(winding_vector, dtype=np.float64) @ np.asarray(cell, dtype=np.float64)
    return v / np.linalg.norm(v)


# --- lag enumeration --------------------------------------------------------------------------------------

def _quad_interval(a, b, c):
    """Where a x^2 + 2 b x + c < 0 (a > 0), vectorised over b and c: (lo, hi); empty gives lo = inf > hi = -inf."""
    disc = b * b - a * c
    s = np.sqrt(np.maximum(disc, 0.0))
    lo, hi = (-b - s) / a, (-b + s) / a
    empty = disc < 0
    return np.where(empty, np.inf, lo), np.where(empty, -np.inf, hi)


@dataclass(frozen=True)
class _Ball:
    """Lags with |r| < radius."""

    radius: float

    @property
    def bound(self):
        return self.radius

    def f3_interval(self, r1, a3):
        return _quad_interval(a3 @ a3, r1 @ a3, np.einsum("ij,ij->i", r1, r1) - self.radius ** 2)

    def contains(self, r):
        return np.einsum("ij,ij->i", r, r) < self.radius ** 2


@dataclass(frozen=True)
class _Cylinder:
    """Lags with |r . u| < par and |r - (r . u) u| < perp (u a unit vector)."""

    u: tuple
    par: float
    perp: float

    @property
    def bound(self):
        return math.hypot(self.par, self.perp)

    def f3_interval(self, r1, a3):
        u = np.asarray(self.u)
        lo, hi = _quad_interval(a3 @ a3, r1 @ a3, np.einsum("ij,ij->i", r1, r1) - self.bound ** 2)
        au, ru = float(a3 @ u), r1 @ u
        if abs(au) > 1e-12 * np.linalg.norm(a3):
            l1, h1 = (-self.par - ru) / au, (self.par - ru) / au
            lo, hi = np.maximum(lo, np.minimum(l1, h1)), np.minimum(hi, np.maximum(l1, h1))
        else:
            out = np.abs(ru) >= self.par
            lo, hi = np.where(out, np.inf, lo), np.where(out, -np.inf, hi)
        pa3, pr1 = a3 - au * u, r1 - ru[:, None] * u
        a = float(pa3 @ pa3)
        if a > 1e-24 * float(a3 @ a3):
            l2, h2 = _quad_interval(a, pr1 @ pa3, np.einsum("ij,ij->i", pr1, pr1) - self.perp ** 2)
            lo, hi = np.maximum(lo, l2), np.minimum(hi, h2)
        else:
            out = np.einsum("ij,ij->i", pr1, pr1) >= self.perp ** 2
            lo, hi = np.where(out, np.inf, lo), np.where(out, -np.inf, hi)
        return lo, hi

    def contains(self, r):
        u = np.asarray(self.u)
        ru = r @ u
        perp = r - ru[:, None] * u
        return (np.abs(ru) < self.par) & (np.einsum("ij,ij->i", perp, perp) < self.perp ** 2)


def _ragged(lo, count):
    """Concatenation of arange(lo[i], lo[i] + count[i]) over i, and the index i of each element."""
    owner = np.repeat(np.arange(len(count)), count)
    offset = np.arange(int(count.sum()), dtype=np.int64) - np.repeat(np.cumsum(count) - count, count)
    return owner, lo[owner] + offset


def _lag_blocks(grid, region, chunk=LAGS_PER_CHUNK):
    """Every integer lag K whose lag vector r(K) = sum_i (K_i / n_i) a_i lies in `region`, each once.

    Yields blocks (K, r): K (m, 3) int64 and r (m, 3) float64, about `chunk` lags per block, in a fixed order.
    K runs over all integers (not only one cell's worth), so every periodic image of a lag is its own lag.
    Enumeration is exact: k1 over |k1| <= n1 R / w1 (w1 the perpendicular width), k2 over the interval where
    the ball of radius R (the region's bound) can still be reached, k3 over the region's interval for that
    (k1, k2), each widened by one index; then each lag is tested against the region itself.
    """
    C = np.asarray(grid.cell, dtype=np.float64)
    n = np.asarray(grid.n, dtype=np.int64)
    E = C / n[:, None]  # voxel step vectors e_i: r(K) = k1 e1 + k2 e2 + k3 e3
    G = np.linalg.inv(C)  # fractional coordinates f = r @ G
    R = region.bound
    a3 = C[2]
    c3 = a3 / np.linalg.norm(a3)
    pa2 = C[1] - (C[1] @ c3) * c3  # a2 with its a3 component removed
    A2 = float(pa2 @ pa2)
    k1max = int(np.floor(n[0] * R * np.linalg.norm(G[:, 0]))) + 1
    blocks, count = [], 0
    for k1 in range(-k1max, k1max + 1):
        r0 = k1 * E[0]
        pr0 = r0 - (r0 @ c3) * c3
        B = float(pr0 @ pa2)
        disc = B * B - A2 * (float(pr0 @ pr0) - R * R)
        if disc < 0:
            continue
        s = math.sqrt(disc)
        k2 = np.arange(math.floor(n[1] * (-B - s) / A2) - 1, math.ceil(n[1] * (-B + s) / A2) + 2, dtype=np.int64)
        r1 = r0 + k2[:, None] * E[1]
        lo, hi = region.f3_interval(r1, a3)
        ok = lo <= hi
        if not ok.any():
            continue
        k2, r1 = k2[ok], r1[ok]
        k3lo = np.floor(n[2] * lo[ok]).astype(np.int64) - 1
        k3hi = np.ceil(n[2] * hi[ok]).astype(np.int64) + 1
        owner, k3 = _ragged(k3lo, k3hi - k3lo + 1)
        r = r1[owner] + k3[:, None] * E[2]
        keep = region.contains(r)
        K = np.empty((int(keep.sum()), 3), dtype=np.int64)
        K[:, 0], K[:, 1], K[:, 2] = k1, k2[owner[keep]], k3[keep]
        blocks.append((K, r[keep]))
        count += len(K)
        if count >= chunk:
            yield np.concatenate([b[0] for b in blocks]), np.concatenate([b[1] for b in blocks])
            blocks, count = [], 0
    if blocks:
        yield np.concatenate([b[0] for b in blocks]), np.concatenate([b[1] for b in blocks])


def _flat_index(K, n):
    """Flat C-order index of the voxel K mod n in an array of shape n."""
    return (np.mod(K[:, 0], n[0]) * n[1] + np.mod(K[:, 1], n[1])) * n[2] + np.mod(K[:, 2], n[2])


def _hat(x):
    """Hat weights of values x (in node units) on nodes floor(x) and floor(x) + 1."""
    i = np.floor(x).astype(np.int64)
    t = x - i
    return (i, 1.0 - t), (i + 1, t)


# --- node sets --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RadialNodes:
    """Nodes r_k = k dr, k = 0 .. n - 1; a lag's weight for node k is max(0, 1 - | |r| / dr - k |) (§5.5)."""

    dr: float = 0.2
    n: int = 60

    @property
    def shape(self):
        return (self.n,)

    @property
    def region(self):  # weights vanish beyond n dr; one more node spacing keeps the boundary well inside
        return _Ball((self.n + 1) * self.dr)

    def entries(self, r):
        """(node, lag, weight) triples with weight > 0 for lag vectors r (m, 3)."""
        x = np.sqrt(np.einsum("ij,ij->i", r, r)) / self.dr
        lag = np.arange(len(r))
        (i0, w0), (i1, w1) = _hat(x)
        node, lags, w = np.concatenate([i0, i1]), np.concatenate([lag, lag]), np.concatenate([w0, w1])
        keep = (node < self.n) & (w > 0)
        return node[keep], lags[keep], w[keep]


@dataclass(frozen=True)
class AxialNodes:
    """Channel-aligned nodes (d i, d j), i = 0 .. n_par - 1, j = 0 .. n_perp - 1, in (p, q) with p = |r . u| and
    q = |r - (r . u) u|; weight: the product of the hat weights in p / d and q / d (§5.5). u is normalised."""

    u: tuple
    d: float = 0.4
    n_par: int = 30
    n_perp: int = 25

    def __post_init__(self):
        u = np.asarray(self.u, dtype=np.float64).ravel()
        norm = np.linalg.norm(u)
        if u.shape != (3,) or not np.isfinite(norm) or norm == 0:
            raise ValueError(f"the channel direction must be a non-zero 3-vector, not {self.u!r}")
        object.__setattr__(self, "u", tuple(float(x) for x in u / norm))

    @property
    def shape(self):
        return (self.n_par, self.n_perp)

    @property
    def region(self):
        return _Cylinder(self.u, (self.n_par + 1) * self.d, (self.n_perp + 1) * self.d)

    def entries(self, r):
        u = np.asarray(self.u)
        ru = r @ u
        perp = r - ru[:, None] * u
        hp = _hat(np.abs(ru) / self.d)
        hq = _hat(np.sqrt(np.einsum("ij,ij->i", perp, perp)) / self.d)
        lag = np.arange(len(r))
        node, lags, w = [], [], []
        for i, wi in hp:
            for j, wj in hq:
                ok = (i < self.n_par) & (j < self.n_perp)
                ww = wi * wj
                ok &= ww > 0
                node.append(i[ok] * self.n_perp + j[ok])
                lags.append(lag[ok])
                w.append(ww[ok])
        return np.concatenate(node), np.concatenate(lags), np.concatenate(w)


# --- lag averages -----------------------------------------------------------------------------------------

def _divide(num, den):
    """num / den along the last axis, NaN where den == 0 (no warning)."""
    out = np.full(np.broadcast_shapes(num.shape, den.shape), np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def lag_average_stack(stack, grid, nodes, chunk=LAGS_PER_CHUNK):
    """Hat-weighted means over lags of the columns of `stack` (N voxels x L fields, C order).

    Returns (values (L, *nodes.shape), weights nodes.shape). A node with zero weight gives NaN.
    """
    stack = np.ascontiguousarray(stack, dtype=np.float64)
    N = int(np.prod(grid.n))
    if stack.shape[0] != N:
        raise ValueError(f"stack has {stack.shape[0]} rows, the grid {N} voxels")
    n = np.asarray(grid.n, dtype=np.int64)
    nn = int(np.prod(nodes.shape))
    acc = np.zeros((nn, stack.shape[1]))
    wsum = np.zeros(nn)
    for K, r in _lag_blocks(grid, nodes.region, chunk):
        node, lag, w = nodes.entries(r)
        cols = _flat_index(K, n)[lag]
        acc += sparse.coo_matrix((w, (node, cols)), shape=(nn, N)) @ stack
        wsum += np.bincount(node, w, nn)
    values = _divide(acc.T, wsum[None, :])
    return values.reshape((stack.shape[1],) + nodes.shape), wsum.reshape(nodes.shape)


def lag_average(arrays, grid, nodes, chunk=LAGS_PER_CHUNK):
    """`lag_average_stack` for a list of 3-D arrays shaped like the grid."""
    N = int(np.prod(grid.n))
    stack = np.empty((N, len(arrays)))
    for i, A in enumerate(arrays):
        stack[:, i] = np.asarray(A, dtype=np.float64).ravel()
    return lag_average_stack(stack, grid, nodes, chunk)


def lag_operator(grid, nodes, chunk=LAGS_PER_CHUNK):
    """The weights of §5.5 as a sparse matrix W (nodes x voxels, CSR; nodes flattened in C order) and the node
    weight sums. Node values of an array A are `W @ A.ravel() / weights`. Memory grows with the lag count
    (tens of millions of entries for a typical Wang cell at h = 0.1 Å); production uses `lag_average`."""
    n = np.asarray(grid.n, dtype=np.int64)
    N, nn = int(np.prod(n)), int(np.prod(nodes.shape))
    W = sparse.csr_matrix((nn, N))
    for K, r in _lag_blocks(grid, nodes.region, chunk):
        node, lag, w = nodes.entries(r)
        W = W + sparse.csr_matrix((w, (node, _flat_index(K, n)[lag])), shape=(nn, N))
    return W, np.asarray(W.sum(axis=1)).ravel()


def radial_average(A, grid, r_max=12.0, dr=0.2, chunk=LAGS_PER_CHUNK):
    """Radial form of one array: nodes r_k = k dr for k = 0 .. round(r_max / dr) - 1. Returns (values, weights)."""
    v, w = lag_average([A], grid, RadialNodes(dr, int(round(r_max / dr))), chunk)
    return v[0], w


def axial_average(A, grid, u, par_max=12.0, perp_max=10.0, d=0.4, chunk=LAGS_PER_CHUNK):
    """Channel-aligned form of one array: round(par_max / d) x round(perp_max / d) nodes. Returns (values, weights)."""
    v, w = lag_average([A], grid, AxialNodes(u, d, int(round(par_max / d)), int(round(perp_max / d))), chunk)
    return v[0], w


# --- cross-check between the modules ----------------------------------------------------------------------

def surface_area_from_slope(A, grid, r_fit=1.0, order=3, chunk=LAGS_PER_CHUNK):
    """**A cross-check only, never the descriptor** (§3 rule 3). Fit A(r) - A(0) on |r|, |r|^2, ..., |r|^order
    over every lag vector with 0 < |r| <= r_fit (unbinned, each lag once) and return -4 x the linear
    coefficient: for an isotropic average the slope of S2 at zero lag is minus a quarter of the surface area
    per unit volume. Overestimates features smaller than the fit range."""
    a = np.asarray(A, dtype=np.float64).ravel()
    n = np.asarray(grid.n, dtype=np.int64)
    d_all, v_all = [], []
    for K, r in _lag_blocks(grid, _Ball(r_fit * (1 + 1e-9) + 1e-12), chunk):
        d = np.sqrt(np.einsum("ij,ij->i", r, r))
        keep = (d > 0) & (d <= r_fit)
        d_all.append(d[keep])
        v_all.append(a[_flat_index(K[keep], n)] - a[0])
    d, v = np.concatenate(d_all), np.concatenate(v_all)
    X = np.stack([d ** k for k in range(1, order + 1)], axis=1)
    coef = np.linalg.lstsq(X, v, rcond=None)[0]
    return float(-4.0 * coef[0])


# --- everything for one structure -------------------------------------------------------------------------

def two_point_features(F, grid, u, settings=None):
    """Everything §5.6 lists for one structure, from its distance field F on `grid`, and the channel direction u.

    Returns a dict of numpy arrays and numbers:
      levels (17,), phi (17,), area (17,)          grid measures, `measures.grid_measures` (§5.3)
      radial (17, 60), axial (17, 30, 25)          lag averages of each level's autocorrelation (§5.4, §5.5)
      scalar_mean, scalar_radial (60,), scalar_axial (30, 25)   the same for g = clip(F, 0, c) / c
      radial_weight (60,), axial_weight (30, 25)   node weight sums (cell only); and their minima
      empty_levels (17,) bool, n_empty_levels      a level with no voxel has phi 0, area 0 and maps of zeros
      n_voxels, u (unit vector used), settings_sha256
      timing_s                                     wall seconds per stage (the only non-deterministic entry)
    Apart from timing_s, a pure function of (F, grid, u, settings).
    """
    settings = settings or TwoPointSettings.load()
    T = {}
    t0 = time.perf_counter()
    F = np.asarray(F)
    if tuple(F.shape) != tuple(grid.n):
        raise ValueError(f"F has shape {F.shape}, the grid {tuple(grid.n)}")
    levels = np.asarray(settings.levels, dtype=np.float64)
    phi, area = grid_measures(F, levels, settings.delta)
    g = scalar_field(F, settings.scalar_cutoff)
    scalar_mean = float(g.mean())
    T["measures"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    filled = [i for i in range(len(levels)) if phi[i] > 0]
    N = F.size
    stack = np.empty((N, len(filled) + 1))
    for col, i in enumerate(filled):
        stack[:, col] = autocorrelation(level_mask(F, levels[i])).ravel()
    stack[:, -1] = autocorrelation(g).ravel()
    del g
    T["autocorrelation"] = time.perf_counter() - t0

    radial_nodes, axial_nodes = settings.radial_nodes(), settings.axial_nodes(u)
    t0 = time.perf_counter()
    rv, rw = lag_average_stack(stack, grid, radial_nodes, settings.lags_per_chunk)
    T["radial"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    av, aw = lag_average_stack(stack, grid, axial_nodes, settings.lags_per_chunk)
    T["axial"] = time.perf_counter() - t0
    del stack

    radial = np.zeros((len(levels),) + radial_nodes.shape)
    axial = np.zeros((len(levels),) + axial_nodes.shape)
    radial[filled], axial[filled] = rv[:-1], av[:-1]
    empty = phi == 0
    return {"levels": levels, "phi": phi, "area": area, "radial": radial, "axial": axial,
            "scalar_mean": scalar_mean, "scalar_radial": rv[-1], "scalar_axial": av[-1],
            "radial_weight": rw, "axial_weight": aw,
            "radial_weight_min": float(rw.min()), "axial_weight_min": float(aw.min()),
            "empty_levels": empty, "n_empty_levels": int(empty.sum()), "n_voxels": int(N),
            "u": np.asarray(axial_nodes.u), "settings_sha256": settings.sha256,
            "timing_s": {k: round(v, 4) for k, v in T.items()}}
