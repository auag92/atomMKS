"""One channel per structure and direction: the widest, most central path, and its radius profile
(Ch4 spec §4.4; queue item A3).

Definition. The channel along lattice direction i is a path through {F >= r* - h}, with r* = PLD_i / 2,
that crosses one full period along i (bulk) or the slab (slab) and minimises the sum over steps of
(step length) x (F_u^-2 + F_v^-2) / 2. The constraint makes it pass the true bottleneck to within h;
the cost keeps it near the middle of the pore.

`widest_path` computes it on the voxel grid of F:
  1. Cut layer along `axis`: bulk, the layer holding the highest voxel of the components that wind
     along `axis` (so the path starts and ends in a wide region, not at a window); slab, the middle of
     the vacuum. The arrays are rolled so the cut layer is index 0.
  2. Kept layers: bulk, the full period plus a copy of layer 0 at the end (so the path crosses exactly
     one period, from layer 0 to its image); slab, the outer atom-centre planes widened by
     m = min(half the vacuum, r* + margin_radius + margin_extra).
  3. Nodes: kept voxels with F >= r* - h (bulk: only those in components that wind along `axis`).
     F is floored at `cost_floor` in the cost.
  4. Edges join 26-neighbours (13 index offsets, each with a fixed Cartesian length from the cell),
     wrapping around the two transverse axes when they are periodic and never along `axis`; one
     scipy.sparse matrix.
  5. A virtual source joined at zero cost to every first-layer node and a virtual target joined to
     every last-layer node: implemented as multi-source Dijkstra (`min_only=True`, the same
     shortest-path problem) and the cheapest last-layer node; walk back along the predecessors.
  6. Bulk only, **closed loop** (config `closed_loop`; not in the spec): the step-5 path is an open
     segment whose ends lie at different in-plane positions, so in a tilted cell its length is not one
     period (+-15% seen). So the loop is closed: Dijkstra from one layer-0 voxel to the voxel with the
     same transverse indices in the image layer. Sources tried: the highest voxel of layer 0 (the
     channel system's widest point) and the open path's first voxel; then (`recut_passes`) the cut is
     moved to the loop's midpoint and a loop closed from there, while the cost drops. The cheapest
     closed loop is kept. Its displacement is an exact lattice vector (`frac_displacement`).
  7. The path is returned in unwrapped Cartesian coordinates: minimum-image steps between consecutive
     voxels are accumulated, so a path that crosses a transverse boundary stays continuous.
Where a closed loop is not found (it must stay between the cut plane and its image), the open
segment is kept and the record says so (`closed_loop` false, `transverse_mismatch_frac` > 0).

Off-axis channels. A channel can follow a lattice vector u that is not a cell axis (Wang et al.'s
hypothetical zeolites include channels along a + c, 2a + c, a + b + c, ...). A path that crosses one
period along axis i covers one full period of such a channel when |u_i| = 1, and only part of it when
|u_i| > 1. `bulk_channel` therefore reads the loop vectors of the widest channel from the exact
percolation graph at its grid bottleneck level and (a) extracts along axis i in the input cell when a
loop vector with |u_i| = 1 exists, (b) otherwise along another axis with the same PLD and |u_j| = 1,
(c) otherwise re-cells the crystal so that u becomes the first lattice vector (`recell_along`) and
extracts along it. The record gives the lattice vector the loop advanced by (`winding_vector`, input
basis) and `off_axis` when it has more than one non-zero component. Tortuosity is the path length over
the length of that vector (one period of the channel); for an on-axis channel this is l / |a_i|, the
spec's definition, which is also kept as `tortuosity_axis`.

`path_size_vector` gives F along the path against cumulative arc length, resampled by linear
interpolation at a fixed spacing; for slabs, cropped to the heights between the two outer atom-centre
planes. Arc length is measured after a light moving-average smoothing of the voxel path (config
`smooth_half_width_voxels`, `smooth_passes`; not in the spec): the 26-neighbour staircase overstates the
length of a straight channel by up to 18% in a skewed grid. F values stay the grid's at the voxels.

The idea is the protein-channel radius profile (HOLE, CAVER, MOLE) applied to crystalline frameworks;
mofography (ChemRxiv 2026) can return the wall distance along its own paths. Nothing here is a new way
to compute the geometry. Depends only on numpy, scipy and ase.
"""

from dataclasses import dataclass
from itertools import product
from math import gcd

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .geometry import distance_field
from .percolation import percolation_brackets, periodic_components

AXES = "abc"
# The 13 unique 26-neighbour offsets (first non-zero component positive).
_OFFSETS = np.array([e for e in product((-1, 0, 1), repeat=3) if e > (0, 0, 0)], dtype=np.int64)


@dataclass(frozen=True)
class ChannelSettings:
    """Parameters of the channel; Chapter 4 runs take them from config [channel]."""

    floor_offset_h: float = 1.0  # nodes have F >= r* - floor_offset_h * h (spec: r* - h)
    cost_floor_A: float = 0.05  # F is floored at this in the cost (spec)
    margin_radius_A: float = 1.35  # slab margin m = min(half vacuum, r* + margin_radius + margin_extra)
    margin_extra_A: float = 2.0
    slab_trim_open_layer: bool = False  # slab: start at the fully open layer nearest the slab (saves memory)
    profile_spacing_A: float = 0.1  # resampling step of the radius profile
    closed_loop: bool = True  # bulk: close the path on the image of its first voxel (one exact period)
    recut_passes: int = 2  # bulk: re-cut at the loop's midpoint up to this many times while the cost drops
    smooth_half_width: int = 5  # arc length measured after a moving average over 2 k + 1 voxels ...
    smooth_passes: int = 2  # ... applied this many times (0: raw voxel polyline)
    recell_search: int = 2  # |coefficients| searched to complete a lattice basis when re-celling
    loop_search: int = 3  # |coefficients| searched over the loop lattice for the channel's period

    @classmethod
    def from_config(cls, cfg):
        c = cfg.raw["channel"]
        return cls(floor_offset_h=float(c["floor_offset_h"]), cost_floor_A=float(c["cost_floor_A"]),
                   margin_radius_A=float(c["slab_margin_radius_A"]), margin_extra_A=float(c["slab_margin_extra_A"]),
                   slab_trim_open_layer=bool(c.get("slab_trim_open_layer", False)),
                   profile_spacing_A=float(c["profile_spacing_A"]), closed_loop=bool(c["closed_loop"]),
                   recut_passes=int(c["recut_passes"]),
                   smooth_half_width=int(c["smooth_half_width_voxels"]), smooth_passes=int(c["smooth_passes"]),
                   recell_search=int(c["recell_search"]), loop_search=int(c["loop_search"]))


@dataclass
class ChannelPath:
    """A widest path. Coordinates refer to the cell of the grid it was computed on."""

    axis: int  # lattice axis the path crosses
    idx: np.ndarray  # (N, 3) voxel indices in the grid (wrapped)
    xyz: np.ndarray  # (N, 3) unwrapped Cartesian coordinates of the voxel centres (Å)
    F: np.ndarray  # (N,) grid F at those voxels (Å)
    frac_displacement: np.ndarray  # (3,) last minus first point, in fractional coordinates of the cell
    threshold: float  # node floor actually used (Å)
    r_star: float  # PLD / 2 (Å)
    fallback: bool  # True if r* - h did not connect and the grid's winding level was used instead
    cost: float
    n_nodes: int
    n_edges: int
    closed: bool = False  # bulk: the path ends at the image of its first voxel
    height: np.ndarray | None = None  # slab: height along the normal of each point (rolled frame)
    planes: tuple | None = None  # slab: (lower, upper) outer atom-centre planes in the same frame

    @property
    def length(self):
        return float(np.linalg.norm(np.diff(self.xyz, axis=0), axis=1).sum())


def _step_vectors(grid, perm):
    """Cartesian vector of a one-voxel step along each work axis (rows), for work axes = perm."""
    C, n = np.asarray(grid.cell, float), np.asarray(grid.n)
    return np.array([C[p] / n[p] for p in perm])


def _slab_normal(cell):
    nrm = np.cross(cell[0], cell[1])
    nrm /= np.linalg.norm(nrm)
    c_perp = float(cell[2] @ nrm)
    return (nrm, c_perp) if c_perp > 0 else (-nrm, -c_perp)


def _end_to_end(M, pbc_t):
    """M restricted to its components (26-connected, wrapped on periodic transverse axes) that touch both
    layer 0 and layer L-1: pockets and side channels cannot be on the path, so they need no nodes."""
    labels, width, comp, _, _ = periodic_components(M, (False,) + tuple(pbc_t))
    home = comp[labels[tuple(slice(w, w + k) for w, k in zip(width, M.shape))]]
    both = np.intersect1d(np.unique(home[0][home[0] > 0]), np.unique(home[-1][home[-1] > 0]))
    return np.isin(home, both) & M


def _build_graph(W, M, steps, pbc_t, cost_floor):
    """Sparse graph over the nodes M of the work array W (axis 0 = path axis, never wrapped).

    Returns (G, pts, node): G is the (N, N) csr matrix of step costs, pts the work indices of the nodes,
    node the work array of node numbers (-1 where no node). Indices are int32 to halve the memory.
    """
    L = W.shape[0]
    pts = np.argwhere(M).astype(np.int32)
    N = len(pts)
    node = np.full(W.shape, -1, dtype=np.int32)
    node[tuple(pts.T)] = np.arange(N, dtype=np.int32)
    inv2 = 1.0 / np.maximum(W[tuple(pts.T)].astype(np.float64), cost_floor) ** 2
    rows, cols, vals = [], [], []
    shape = np.array(W.shape, dtype=np.int32)
    for e in _OFFSETS.astype(np.int32):
        q = pts + e
        ok = (q[:, 0] >= 0) & (q[:, 0] < L)
        for t, per in ((1, pbc_t[0]), (2, pbc_t[1])):
            if per:
                q[:, t] %= shape[t]
            else:
                ok &= (q[:, t] >= 0) & (q[:, t] < shape[t])
        src = np.flatnonzero(ok).astype(np.int32)
        dst = node[tuple(q[src].T)]
        del q, ok
        keep = dst >= 0
        src, dst = src[keep], dst[keep]
        length = float(np.linalg.norm(e @ steps))
        rows.append(src)
        cols.append(dst)
        vals.append(length * 0.5 * (inv2[src] + inv2[dst]))
    rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    G = csr_matrix((vals, (rows, cols)), shape=(N, N))
    return G, pts, node


def _route(G, sources, targets):
    """Cheapest path from any source to any target node (multi-source Dijkstra = a virtual source
    joined at zero cost to every source). Returns (node chain, cost) or None."""
    if not len(sources) or not len(targets):
        return None
    if len(sources) == 1:
        dist, pred = dijkstra(G, directed=False, indices=int(sources[0]), return_predecessors=True)
    else:
        dist, pred, _ = dijkstra(G, directed=False, indices=sources, min_only=True, return_predecessors=True)
    t = targets[np.argmin(dist[targets])]
    if not np.isfinite(dist[t]):
        return None
    chain = [t]
    while pred[chain[-1]] >= 0:
        chain.append(pred[chain[-1]])
    return np.array(chain[::-1]), float(dist[t])


def _shortest_path(W, M, steps, pbc_t, cost_floor, close=False, loop_sources=None):
    """Cheapest path from layer 0 to layer L-1 of the work array (the open path). With `close`, then the
    cheapest closed loop: a path from a layer-0 voxel to the voxel with the same transverse indices in
    layer L-1 (its image one period on). Loop sources tried: `loop_sources` (work indices) if given,
    else the highest voxel of layer 0 and the open path's first voxel; the cheapest loop is kept.

    Returns (work indices (N, 3), cost, n_nodes, n_edges, closed) or None if layer L-1 is unreachable.
    """
    M = _end_to_end(M, pbc_t)
    if not M.any():
        return None
    G, pts, node = _build_graph(W, M, steps, pbc_t, cost_floor)
    L = W.shape[0]
    res = _route(G, np.flatnonzero(pts[:, 0] == 0), np.flatnonzero(pts[:, 0] == L - 1))
    if res is None:
        return None
    chain, cost = res
    closed = False
    if close:
        if loop_sources is None:
            first = np.flatnonzero(pts[:, 0] == 0)
            cand = [first[np.argmax(W[tuple(pts[first].T)])], chain[0]]
        else:
            cand = [node[tuple(q)] for q in loop_sources]
        best = None
        for s_node in dict.fromkeys(int(c) for c in cand if c >= 0):
            s = pts[s_node]
            tgt = node[L - 1, s[1], s[2]]
            loop = _route(G, np.array([s_node]), np.array([tgt])) if tgt >= 0 else None
            if loop is not None and (best is None or loop[1] < best[1]):
                best = loop
        if best is not None:
            (chain, cost), closed = best, True
    return pts[chain], cost, len(pts), G.nnz, closed


def smooth_polyline(x, half_width, passes):
    """Moving average of the points x (N, 3) over 2 half_width + 1 points, `passes` times. The ends are
    extended by point reflection (x[-j] = 2 x[0] - x[j]), so end points stay fixed and straight lines
    are unchanged. Removes the 26-neighbour staircase of a voxel path before arc length is measured."""
    x = np.asarray(x, float)
    k = int(half_width)
    for _ in range(int(passes)):
        if k <= 0 or len(x) < k + 2:
            break
        xp = np.vstack([2 * x[0] - x[1:k + 1][::-1], x, 2 * x[-1] - x[-k - 1:-1][::-1]])
        c = np.cumsum(np.vstack([np.zeros((1, 3)), xp]), axis=0)
        x = (c[2 * k + 1:] - c[:-2 * k - 1]) / (2 * k + 1)
    return x


def widest_path(F, grid, axis, pld, slab=None, settings=None):
    """The channel along lattice `axis` (0, 1, 2) of a structure with free-sphere diameter `pld` (Å).

    `slab`: for a slab cell (prepare_slab output), its SlabInfo; the path then runs through the slab
    along c (`axis` must be 2). Returns a ChannelPath, or None if pld is None or no path exists.
    See the module docstring for the method. A bulk path is one period long; with settings.closed_loop
    (default) it is also closed: it ends at the image of its own first voxel.
    """
    if pld is None:
        return None
    st = settings or ChannelSettings()
    F = np.asarray(F)
    n = np.array(grid.n)
    perm = [axis] + [i for i in range(3) if i != axis]
    pbc_t = (bool(grid.pbc[perm[1]]), bool(grid.pbc[perm[2]]))
    if not all(pbc_t) and slab is None:
        raise ValueError("bulk channel needs periodic transverse axes")
    r_star = 0.5 * float(pld)
    floor = r_star - st.floor_offset_h * float(grid.h)
    steps = _step_vectors(grid, perm)
    e_axis = np.eye(3, dtype=int)[axis]

    def grid_level():
        b = percolation_brackets(F, grid.pbc, directions=[e_axis])[0]
        return None if b is None else b[0] - 1e-6

    if slab is None:
        if not grid.pbc[axis]:
            raise ValueError("bulk channel axis must be periodic")

        def nodes_at(level):
            labels, width, comp, _, loops = periodic_components(F >= level, grid.pbc)
            wind = [c for c, ds in loops.items() if any(d[axis] != 0 for d in ds)]
            home = labels[tuple(slice(w, w + k) for w, k in zip(width, n))]
            return np.isin(comp[home], wind) & (home > 0)

        def attempt(level, cut=None, loop_sources=None):
            Mf = nodes_at(level)
            if not Mf.any():
                return None, cut
            if cut is None:  # the layer holding the highest voxel of the winding components
                cut = int(np.unravel_index(np.argmax(np.where(Mf, F, -np.inf)), F.shape)[axis])
            Wf = np.moveaxis(np.roll(F, -cut, axis=axis), axis, 0)
            Wm = np.moveaxis(np.roll(Mf, -cut, axis=axis), axis, 0)
            W, M = np.concatenate([Wf, Wf[:1]]), np.concatenate([Wm, Wm[:1]])  # layer n = image of layer 0
            return _shortest_path(W, M, steps, pbc_t, st.cost_floor_A, close=st.closed_loop,
                                  loop_sources=loop_sources), cut

        res, cut = attempt(floor)
        fallback = False
        if res is None:
            level = grid_level()
            if level is not None and level < floor:
                floor, fallback = level, True
                res, cut = attempt(floor, cut)
        if res is not None and res[4] and st.recut_passes > 0:
            # Re-cut at the loop's midpoint and close a loop from there: the first loop's start, fixed by
            # the first cut, becomes an interior point that the search can move. Keep the cheapest loop.
            for _ in range(st.recut_passes):
                mid = res[0][len(res[0]) // 2]
                cut2 = (int(mid[0]) + cut) % n[axis]
                res2, _ = attempt(floor, cut2, loop_sources=[(0, int(mid[1]), int(mid[2]))])
                if res2 is None or not res2[4] or res2[1] >= res[1] - 1e-12:
                    break
                res, cut = res2, cut2
        lo_layer, planes = 0, None
    else:
        if axis != 2:
            raise ValueError("slab channels run along c")
        nrm, c_perp = _slab_normal(np.asarray(grid.cell, float))
        t = slab.upper_plane - slab.lower_plane
        vac = c_perp - t  # gap between the outer atom-centre planes
        cut = int(np.floor(((slab.upper_plane + 0.5 * vac) % c_perp) / c_perp * n[2])) % n[2]  # mid-vacuum
        lower = (slab.lower_plane - cut * c_perp / n[2]) % c_perp  # planes in the rolled frame
        upper = lower + t
        m = min(0.5 * vac, r_star + st.margin_radius_A + st.margin_extra_A)
        z = (np.arange(n[2]) + 0.5) / n[2] * c_perp  # rolled-frame heights of the layers
        keep = np.flatnonzero((z >= lower - m) & (z <= upper + m))
        Wall = np.moveaxis(np.roll(F, -cut, axis=2), 2, 0)

        def trimmed(level):
            # Optional (slab_trim_open_layer): start and end at the fully open vacuum layer nearest the slab,
            # within the margin. Halves the graph of large slabs, but can change which pore mouth a near-tie
            # path takes (SOF [1,1,1]: tortuosity 1.118 -> 1.155), so the spec's margin is the default.
            lo_k, hi_k = int(keep[0]), int(keep[-1])
            if not st.slab_trim_open_layer:
                return lo_k, hi_k
            open_layer = Wall.reshape(Wall.shape[0], -1).min(axis=1) >= level
            below = [k for k in range(lo_k, hi_k + 1) if z[k] < lower and open_layer[k]]
            above = [k for k in range(lo_k, hi_k + 1) if z[k] > upper and open_layer[k]]
            return (below[-1] if below else lo_k), (above[0] if above else hi_k)

        def attempt(level):
            k0, k1 = trimmed(level)
            W = Wall[k0:k1 + 1]
            return _shortest_path(W, W >= level, steps, pbc_t, st.cost_floor_A), k0

        res, lo_layer = attempt(floor)
        fallback = False
        if res is None:
            level = grid_level()
            if level is not None and level < floor:
                floor, fallback = level, True
                res, lo_layer = attempt(floor)
        planes = (lower, upper)
    if res is None:
        return None
    wpts, cost, n_nodes, n_edges, closed = res
    # Back to grid indices: work axis 0 is `axis` (rolled by `cut`, offset by lo_layer), then perm[1:].
    layer = wpts[:, 0] + lo_layer
    idx = np.empty_like(wpts)
    idx[:, perm[0]] = (layer + cut) % n[axis]
    idx[:, perm[1]], idx[:, perm[2]] = wpts[:, 1], wpts[:, 2]
    d = np.diff(wpts, axis=0)
    for t_ax in (1, 2):  # minimum-image steps across the transverse boundaries
        k = n[perm[t_ax]]
        d[:, t_ax] = d[:, t_ax] - k * np.round(d[:, t_ax] / k).astype(np.int64)
    xyz0 = grid.cartesian(idx[0])
    xyz = np.vstack([xyz0, xyz0 + np.cumsum(d @ steps, axis=0)])
    frac_disp = np.zeros(3)
    for j, p in enumerate(perm):
        frac_disp[p] = d[:, j].sum() / n[p]
    height = None
    if slab is not None:
        nrm, c_perp = _slab_normal(np.asarray(grid.cell, float))
        height = (layer[0] + 0.5) / n[2] * c_perp + (xyz - xyz[0]) @ nrm
    return ChannelPath(axis=axis, idx=idx, xyz=xyz, F=F[tuple(idx.T)].astype(np.float64),
                       frac_displacement=frac_disp, threshold=float(floor), r_star=r_star, fallback=fallback,
                       cost=cost, n_nodes=n_nodes, n_edges=n_edges, closed=closed, height=height, planes=planes)


def _crop(x, z, f, lo, hi):
    """Points of a slab path between heights lo and hi, end points interpolated onto the planes."""
    inside = np.flatnonzero((z >= lo) & (z <= hi))
    if not len(inside):
        return x[:0], f[:0]
    i0, i1 = inside[0], inside[-1]
    xs, fs = [x[i0:i1 + 1]], [f[i0:i1 + 1]]
    if i0 > 0 and z[i0 - 1] < lo < z[i0]:
        w = (lo - z[i0 - 1]) / (z[i0] - z[i0 - 1])
        xs.insert(0, (x[i0 - 1] + w * (x[i0] - x[i0 - 1]))[None])
        fs.insert(0, np.array([f[i0 - 1] + w * (f[i0] - f[i0 - 1])]))
    if i1 + 1 < len(z) and z[i1] < hi < z[i1 + 1]:
        w = (hi - z[i1]) / (z[i1 + 1] - z[i1])
        xs.append((x[i1] + w * (x[i1 + 1] - x[i1]))[None])
        fs.append(np.array([f[i1] + w * (f[i1 + 1] - f[i1])]))
    return np.vstack(xs), np.concatenate(fs)


def path_size_vector(F, path, spacing=0.1, smooth=(5, 2), normal=None, return_xyz=False):
    """F along `path` against cumulative arc length, resampled at `spacing` (Å) by linear interpolation.

    F values are the grid's at the path voxels. Arc length is measured along the path after
    `smooth_polyline(*smooth)` (half-width in voxels, passes; (0, 0) = the raw voxel polyline): the raw
    26-neighbour staircase overstates length by up to ~15% in skewed cells. For a slab path (normal =
    the slab's unit normal), the smoothed path is cropped to the heights between the two outer
    atom-centre planes first. Returns (profile, length): profile[k] = F at arc length k * spacing, and
    with return_xyz=True also the (smoothed, cropped) polyline the length was measured on.
    """
    if path is None:
        return (None, None, None) if return_xyz else (None, None)
    f = np.asarray(F)[tuple(path.idx.T)].astype(np.float64)
    xyz = smooth_polyline(path.xyz, *smooth)
    if path.planes is not None:
        z = path.height[0] + (xyz - xyz[0]) @ np.asarray(normal, float)
        xyz, f = _crop(xyz, z, f, *path.planes)
    if len(f) < 2:
        return (np.asarray(f, float), 0.0, xyz) if return_xyz else (np.asarray(f, float), 0.0)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))])
    prof = np.interp(np.arange(0.0, s[-1] + 1e-9, spacing), s, f)
    return (prof, float(s[-1]), xyz) if return_xyz else (prof, float(s[-1]))


# --- off-axis channels ------------------------------------------------------------------------------

def _lattice_basis(vectors):
    """Echelon basis (integer rows) of the lattice the integer `vectors` generate."""
    rows = [list(map(int, v)) for v in vectors if any(v)]
    basis = []
    for col in range(3):
        active = [r for r in rows if r[col] != 0]
        rest = [r for r in rows if r[col] == 0]
        while len(active) > 1:
            active.sort(key=lambda r: abs(r[col]))
            p, nxt = active[0], [active[0]]
            for r in active[1:]:
                q = r[col] // p[col]
                r2 = [a - q * b for a, b in zip(r, p)]  # |r2[col]| < |p[col]| (Euclid's step)
                if r2[col] != 0:
                    nxt.append(r2)
                elif any(r2):
                    rest.append(r2)
            active = nxt
        if active:
            basis.append(active[0])
        rows = [r for r in rest if any(r)]
    return np.array(basis, dtype=int).reshape(-1, 3)


def loop_vectors(F, grid, level, axis, search=3):
    """Lattice vectors u (rows) of the loops of {F >= level} with u[axis] != 0, shortest first.

    Searched as integer combinations (|coefficient| <= `search`) of a basis of each periodic
    component's loop lattice (percolation.periodic_components), so u is a displacement a path in
    that component can achieve: one period of a channel, or a loop through a junction.
    """
    _, _, _, _, loops = periodic_components(F >= level, grid.pbc)
    C = np.asarray(grid.cell, float)
    found = set()
    for ds in loops.values():
        B = _lattice_basis(sorted(ds))
        for coef in product(range(-search, search + 1), repeat=len(B)):
            u = np.asarray(coef) @ B
            if u[axis] != 0:
                u = -u if u[axis] < 0 else u
                found.add(tuple(int(x) for x in u))
    return sorted(found, key=lambda u: (float(np.linalg.norm(np.asarray(u) @ C)), abs(u[axis]), u))


def recell_along(atoms, u, search=2):
    """A copy of `atoms` re-celled so that lattice vector u (integer, in the input basis) is the first
    lattice vector. The other two are the shortest integer vectors completing the basis with
    det = gcd(u) (a supercell when u is not primitive). Returns (new_atoms, P) with new cell = P @ cell.
    """
    from ase.build import make_supercell

    u = np.asarray(u, dtype=int)
    g = gcd(gcd(abs(int(u[0])), abs(int(u[1]))), abs(int(u[2])))
    C = np.array(atoms.cell[:], float)
    cand = np.array([v for v in product(range(-search, search + 1), repeat=3) if any(v)], dtype=int)
    lengths = np.linalg.norm(cand @ C, axis=1)
    best = None
    for i, v in enumerate(cand):
        dets = np.linalg.det(np.stack([np.broadcast_to(u, cand.shape), np.broadcast_to(v, cand.shape), cand], 1))
        for j in np.flatnonzero(np.abs(np.abs(np.rint(dets)) - g) < 1e-6):
            score = lengths[i] ** 2 + lengths[j] ** 2
            if best is None or score < best[0]:
                w = cand[j] if np.rint(dets[j]) > 0 else -cand[j]
                best = (score, v, w)
    if best is None:
        raise ValueError(f"no basis completion for u = {u.tolist()} within |coefficient| <= {search}")
    P = np.array([u, best[1], best[2]], dtype=int)
    return make_supercell(atoms, P, wrap=True), P


def _profile_record(prof, length, period_length, spacing, extra):
    out = {"length": round(length, 4), "period_length": None if period_length is None else round(period_length, 4),
           "profile": [round(float(x), 4) for x in prof], "spacing": spacing,
           "min": round(float(np.min(prof)), 5), "max": round(float(np.max(prof)), 5),
           "mean": round(float(np.mean(prof)), 5), "std": round(float(np.std(prof)), 5)}
    out.update(extra)
    return out


def bulk_channel(atoms, F, grid, plds, grid_plds, axis, radii=None, r_cut=12.0, settings=None, workers=None,
                 force_recell=None):
    """Channel descriptors along `axis` for a bulk crystal (Ch4 spec §4.4, §4.5).

    plds: the three refined PLD_i (Å or None); grid_plds: the grid-only PLD_i from the same field (used
    for the grid level of the bottleneck). Returns a JSON-ready dict, or None if PLD_axis is None.
    Handles off-axis channels (module docstring): records the loop vector the path advanced by
    (`winding_vector`, input basis), whether it is off-axis, and how it was extracted.
    `force_recell`: an integer vector to re-cell along regardless (for tests).
    """
    st = settings or ChannelSettings()
    pld = plds[axis]
    if pld is None:
        return None
    C = np.asarray(grid.cell, float)
    level = 0.5 * grid_plds[axis] if grid_plds[axis] is not None else 0.5 * pld - grid.h
    cands = loop_vectors(F, grid, level, axis, st.loop_search)
    unit = [u for u in cands if abs(u[axis]) == 1]
    how, ext_axis, P = None, axis, None
    if force_recell is None and unit:
        how = "input cell"
    elif force_recell is None:
        for j in range(3):  # another axis with the same PLD along which the channel's period is one cell
            if j != axis and plds[j] is not None and abs(plds[j] - pld) < 1e-6 and grid_plds[j] is not None:
                if any(abs(u[j]) == 1 for u in loop_vectors(F, grid, 0.5 * grid_plds[j], j, st.loop_search)):
                    how, ext_axis = "input cell, other axis with the same PLD", j
                    break
    if how is None:
        u = np.asarray(force_recell if force_recell is not None else cands[0], dtype=int)
        new_atoms, P = recell_along(atoms, u, st.recell_search)
        F2, grid2 = distance_field(new_atoms, grid.h, radii=radii, r_cut=r_cut,
                                   **({} if workers is None else {"workers": workers}))
        path = widest_path(F2, grid2, 0, pld, settings=st)
        how = f"re-celled: a' = {u.tolist()}"
        Fp, cellp = F2, np.asarray(grid2.cell, float)
    else:
        path = widest_path(F, grid, ext_axis, pld, settings=st)
        Fp, cellp = F, C
    if path is None:
        return {"axis": AXES[axis], "extraction": how, "failed": "no path through {F >= r* - h}"}
    prof, length = path_size_vector(Fp, path, st.profile_spacing_A, (st.smooth_half_width, st.smooth_passes))
    disp = path.frac_displacement  # in the basis of the cell the path was computed in
    w = np.rint(disp).astype(int)
    mismatch = float(np.max(np.abs(disp - w)))
    if P is not None:
        w = w @ P  # back to the input basis
    period = float(np.linalg.norm(w @ C))
    two_min = 2.0 * float(np.min(prof))
    return _profile_record(prof, length, period, st.profile_spacing_A, {
        "axis": AXES[axis], "extraction_axis": AXES[ext_axis] if P is None else "a'", "extraction": how,
        "winding_vector": w.tolist(), "off_axis": int(np.count_nonzero(w)) > 1, "recelled": P is not None,
        "recell_matrix": None if P is None else P.tolist(),
        "closed_loop": path.closed, "transverse_mismatch_frac": round(mismatch, 4),
        "length_voxel_path": round(path.length, 4),
        "tortuosity": round(length / period, 5) if period > 0 else None,
        "tortuosity_axis": round(length / float(np.linalg.norm(C[axis])), 5),
        "threshold": round(path.threshold, 5), "fallback_threshold": path.fallback,
        "check_2min_minus_pld": round(two_min - pld, 5), "check_ok": bool(abs(two_min - pld) <= 2 * grid.h + 1e-9),
        "n_nodes": path.n_nodes, "cost": round(path.cost, 4),
        "loop_vectors_at_bottleneck": [list(u) for u in cands[:4]],
        "cell_lengths_used": [round(float(x), 4) for x in np.linalg.norm(cellp, axis=1)]})


def slab_channel(F, grid, pld_through, info, settings=None):
    """Channel through a prepared slab (along c), cropped to the slab. Returns a JSON-ready dict or None."""
    st = settings or ChannelSettings()
    if pld_through is None:
        return None
    path = widest_path(F, grid, 2, pld_through, slab=info, settings=st)
    if path is None:
        return {"axis": "c", "failed": "no path through {F >= r* - h}"}
    nrm, _ = _slab_normal(np.asarray(grid.cell, float))
    prof, length, xyz = path_size_vector(F, path, st.profile_spacing_A, (st.smooth_half_width, st.smooth_passes),
                                         nrm, return_xyz=True)
    if len(prof) < 2:
        return {"axis": "c", "failed": "path has no points between the outer planes"}
    t = info.upper_plane - info.lower_plane
    two_min = 2.0 * float(np.min(prof))
    lateral = xyz[-1] - xyz[0]  # entry to exit, within the slab, projected on the slab plane
    lateral = lateral - (lateral @ nrm) * nrm
    return _profile_record(prof, length, None, st.profile_spacing_A, {
        "axis": "c", "tortuosity": round(length / t, 5) if t > 0 else None,
        "lateral_offset_A": round(float(np.linalg.norm(lateral)), 4),
        "threshold": round(path.threshold, 5), "fallback_threshold": path.fallback,
        "check_2min_minus_pld": round(two_min - pld_through, 5),
        "check_ok": bool(abs(two_min - pld_through) <= 2 * grid.h + 1e-9),
        "n_nodes": path.n_nodes, "cost": round(path.cost, 4)})
