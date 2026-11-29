"""Free-sphere (limiting) diameters refined off the voxel grid (Ch4 spec §3, §4.2; queue item A1b).

PLD_i is 2 x the largest r for which {F >= r} winds along lattice vector i. On a grid of voxel
centres this is biased low (by up to about 1.7 h in diameter), because the narrowest point of a
window, a saddle of F, almost never sits on a voxel centre. This module keeps the exact periodic
winding test on the grid as the arbiter of *which* thresholds connect, and then replaces the
grid's value at each window by the exact saddle of F.

Method, in five steps (all lengths in Å, F as in geometry.py):

1. **Grid bracket.** `percolation_brackets` bisects on `winding(F >= r)`: the grid threshold lies
   in [lo, hi), hi - lo <= tol. Because F is 1-Lipschitz, the true threshold r* lies in
   [lo - c, hi + d], where d is half the longest voxel diagonal and c the most a straight step
   between neighbouring voxel centres can dip below its ends (c = (2d)^2 / (8 (r + r_atom))).
   Only saddles whose grid value lies in the band [lo - d - 2c, hi + d + 2c] can change the answer.

2. **Basin graph over the band.** The periodic components of {F >= band top} are seeds (with lattice
   potentials, from `percolation.periodic_components`). Every voxel in the band follows steepest
   ascent on the grid (26 neighbours, periodic) to a seed or to a local maximum inside the band.
   That partitions the band into basins, each connected to its seed at its own level. Neighbouring
   voxels in different basins (or in different periodic images of one basin) are boundary pairs;
   the pair value is min(F) of the two voxels. Grouped by (basin, basin, lattice offset) they are
   the edges of a graph whose max-bottleneck winding equals the grid threshold exactly (checked at
   run time against step 1: `consistent` in the diagnostics).

3. **Grid artefacts removed.** Local maxima of the sampled field along flat ridges are not maxima
   of F. From each band maximum, a steepest ascent of the continuous F (active-set direction: the
   min-norm point of the convex hull of the gradients of the nearest spheres, which follows the
   ridges of F) either stops at a true maximum inside its own basin (kept) or climbs into another
   basin (merged into it).

4. **Exact saddles, witnessed.** A window's saddle of F is the point, in the plane of three spheres,
   at equal surface distance from all three, with the origin inside the hull of the three unit vectors
   (the index-2 critical points of a distance function). Near a boundary pair, all such points among
   the K nearest spheres are computed in closed form; kept are those within R = max(3h, 0.6 Å) of the
   pair (the grid pass drifts along flat channels), with no nearer sphere, rising along the plane
   normal (a fourth sphere at the same distance can make the point a maximum, as in FAU's puckered
   12-ring), and valued in the pair's Lipschitz interval [s - c, s + d + c]. From both sides of each,
   a continuous ascent runs until F >= t_high + d, where the end voxel is a labelled seed voxel (its
   basin and lattice offset are exact), or to a maximum of F. Each saddle becomes an edge, at its
   exact value, between whatever its two ends reached. A maximum below the seed level becomes a pocket
   node: tiny pockets the grid cannot resolve sit between two saddles in series (TON, ITN, CON), and
   the path's value is then the lower saddle. A pocket is attached to its voxel's basin at that
   voxel's grid value - c, and its own saddles are explored when the search needs them.

5. **Branch and bound.** Grid edges start at their upper bound s + d + c. Kruskal's algorithm with
   lattice offsets finds, per direction, the first loop that winds and its edges; open edges on it
   whose lower bound is below the answer are refined (a grid edge adds the saddles of its windows and
   drops to its witnessed lower bound s - c; a pocket is explored); repeat until the winding loop
   consists of closed edges. Every edge is then a witnessed connection at its value, so the answer is
   a certified lower bound on the largest r for which {F >= r} winds, and equals it when the saddles
   of the limiting windows were found. Competing bottlenecks, in series or in parallel, are handled
   by the graph, not by choosing one window.

Depends only on numpy and scipy (and geometry.PeriodicField). `refine=False` in
`free_sphere_diameters` gives the grid-only value of A1/A2 (`percolation.limiting_diameters`).
"""

import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import nnls

from .geometry import RADII, WORKERS, PeriodicField
from .percolation import limiting_diameters, percolation_brackets, periodic_components

AXES = np.eye(3, dtype=int)
_NEIGHBOURS = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
                        if (a, b, c) != (0, 0, 0)], dtype=np.int64)
_CHUNK = 2_000_000  # band voxels processed at a time (memory)


@dataclass(frozen=True)
class RefineSettings:
    """Parameters of the refinement. Chapter 4 runs take them from config [refinement]."""

    k_spheres: int = 16  # nearest atoms searched for the exact saddle of a window
    search_radius_h: float = 3.0  # exact saddles farther than max(this x h, search_radius_min_A) from the
    search_radius_min_A: float = 0.6  # grid pass are ignored (the pass drifts along flat channels)
    window_exclusion_h: float = 4.0  # boundary pairs within this (x h) of a visited window: same window
    max_windows: int = 20000  # per structure; past this, edges keep their grid value (flagged)

    @classmethod
    def from_config(cls, cfg):
        r = cfg.refinement
        return cls(k_spheres=int(r["pld_k_spheres"]), search_radius_h=float(r["pld_search_radius_h"]),
                   search_radius_min_A=float(r["pld_search_radius_min_A"]),
                   window_exclusion_h=float(r["pld_window_exclusion_h"]), max_windows=int(r["pld_max_windows"]))


def voxel_half_diagonal(grid):
    """Largest distance from a voxel centre to a point of its voxel (Å)."""
    v = np.asarray(grid.cell, float) / np.asarray(grid.n)[:, None]
    return 0.5 * max(np.linalg.norm(s0 * v[0] + s1 * v[1] + v[2]) for s0 in (-1, 1) for s1 in (-1, 1))


def _corner_cut(d, r_level, r_atom):
    """Most F can dip below the ends of a step of length 2d at clearance r_level (Å)."""
    return (2 * d) ** 2 / (8 * max(r_level + r_atom, 0.5))


# --- union-find with lattice offsets, and Kruskal ---------------------------------------------------

class _OffsetUnionFind:
    """disp[x] = where x's reference copy sits in its parent's (after find: its root's) frame."""

    def __init__(self, n):
        self.parent = list(range(n))
        self.disp = [(0, 0, 0)] * n

    def find(self, x):
        path = []
        while self.parent[x] != x:
            path.append(x)
            x = self.parent[x]
        acc = (0, 0, 0)
        for y in reversed(path):
            p = self.disp[y]
            acc = (acc[0] + p[0], acc[1] + p[1], acc[2] + p[2])
            self.disp[y], self.parent[y] = acc, x
        return x

    def pos(self, x):
        r = self.find(x)
        return r, (self.disp[x] if x != r else (0, 0, 0))

    def join(self, a, b, d):
        """Edge: b's copy displaced by d touches a's copy. Returns None (merged) or the loop vector."""
        ra, pa = self.pos(a)
        rb, pb = self.pos(b)
        x = (pa[0] + d[0] - pb[0], pa[1] + d[1] - pb[1], pa[2] + d[2] - pb[2])
        if ra != rb:
            self.parent[rb], self.disp[rb] = ra, x
            return None
        return x


def _tree_path(tree, a, b):
    if a == b:
        return []
    prev, queue = {a: None}, deque([a])
    while queue:
        u = queue.popleft()
        if u == b:
            break
        for v, ei in tree[u]:
            if v not in prev:
                prev[v] = (u, ei)
                queue.append(v)
    path, u = [], b
    while prev.get(u) is not None:
        u, ei = prev[u]
        path.append(ei)
    return path


def _kruskal(n_nodes, edges, values, loops, D):
    """Per direction u (rows of D): (value, edges of the loop) of the first loop with u.delta != 0,
    adding edges in decreasing value; loops of the seed components count at +inf. None: never winds."""
    k = len(D)
    res = [None] * k
    for delta in loops:
        for j in range(k):
            if res[j] is None and int(np.dot(D[j], delta)) != 0:
                res[j] = (np.inf, [])
    uf, tree = _OffsetUnionFind(n_nodes), defaultdict(list)
    for ei in np.argsort(-np.asarray(values), kind="stable"):
        if all(r is not None for r in res):
            break
        a, b, d = edges[ei]["a"], edges[ei]["b"], edges[ei]["d"]
        loop = uf.join(a, b, d)
        if loop is None:
            tree[a].append((b, int(ei)))
            tree[b].append((a, int(ei)))
        elif loop != (0, 0, 0):
            hit = [j for j in range(k) if res[j] is None and int(np.dot(D[j], loop)) != 0]
            if hit:
                path = _tree_path(tree, a, b) + [int(ei)]
                for j in hit:
                    res[j] = (float(values[ei]), path)
    return res


# --- step 2: basin graph over the band ----------------------------------------------------------------

class BasinGraph:
    """Steepest-ascent basins of the voxels with t_low <= F < t_high (see the module docstring, step 2).

    Node ids: components of {F >= t_high} keep their representative label; band maxima get ids above.
    A voxel's identity (node, P) means it belongs to that node's reference copy displaced by P.
    """

    def __init__(self, F, pbc, t_low, t_high):
        self.F, self.shape, self.n = F, F.shape, np.array(F.shape, dtype=np.int64)
        self.pbc = np.array([bool(p) for p in pbc])
        self.t_low, self.t_high = np.float32(t_low), np.float32(t_high)
        self.labels, self.width, self.comp, self.pot, self.comp_loops = periodic_components(F >= self.t_high, pbc)
        self.loops = sorted(set().union(*self.comp_loops.values())) if self.comp_loops else []
        self.flat_F = F.ravel()
        self.strides = np.array([self.n[1] * self.n[2], self.n[2], 1], dtype=np.int64)
        self.band = np.flatnonzero((self.flat_F >= self.t_low) & (self.flat_F < self.t_high))
        nb = len(self.band)
        best_flat = self.band.copy()
        best_o = np.zeros((nb, 3), dtype=np.int8)
        for c0 in range(0, nb, _CHUNK):
            sl = slice(c0, min(c0 + _CHUNK, nb))
            idx = np.stack(np.unravel_index(self.band[sl], self.shape), -1).astype(np.int64)
            bF, bflat, bo = self.flat_F[self.band[sl]].copy(), best_flat[sl], best_o[sl]
            for e in _NEIGHBOURS:
                qf, o, valid = self._step(idx, e)
                Fq = self.flat_F[qf]
                better = valid & ((Fq > bF) | ((Fq == bF) & (qf > bflat)))
                bF[better], bflat[better], bo[better] = Fq[better], qf[better], o[better]
        is_max = best_flat == self.band
        to_seed = ~is_max & (self.flat_F[best_flat] >= self.t_high)
        nxt = np.full(nb, -1, dtype=np.int64)
        inner = ~is_max & ~to_seed
        nxt[inner] = np.searchsorted(self.band, best_flat[inner])
        acc = np.where(is_max[:, None], 0, best_o).astype(np.int64)
        term = np.where(is_max, self.band, best_flat)
        del best_flat, best_o
        while True:  # pointer jumping: every band voxel reaches the end of its ascent chain
            act = np.flatnonzero(nxt >= 0)
            if not len(act):
                break
            j = nxt[act]
            new_acc, new_term, new_nxt = acc[act] + acc[j], term[j], nxt[j]
            acc[act], term[act], nxt[act] = new_acc, new_term, new_nxt
        count = len(self.comp) - 1
        self.max_flat = self.band[is_max]
        self.node = np.empty(nb, dtype=np.int64)
        self.P = acc
        seed = self.flat_F[term] >= self.t_high
        L = self._label(term[seed])
        self.node[seed] = self.comp[L]
        self.P[seed] += self.pot[L]
        self.node[~seed] = count + 1 + np.searchsorted(self.max_flat, term[~seed])
        self.first_max_node = count + 1
        self.n_nodes = count + 1 + len(self.max_flat)
        self._pairs()

    def _step(self, idx, e):
        q = idx + e
        o = np.floor_divide(q, self.n)
        valid = np.all(self.pbc | (o == 0), axis=1)
        qh = q - o * self.n
        qh[~valid] = 0
        return qh @ self.strides, o, valid

    def _label(self, flat):
        idx = np.stack(np.unravel_index(flat, self.shape), -1)
        return self.labels[tuple((idx + self.width).T)]

    def identity_flat(self, flat):
        """(node, P) of home voxels by flat index; node -1 below t_low."""
        node = np.full(len(flat), -1, dtype=np.int64)
        P = np.zeros((len(flat), 3), dtype=np.int64)
        Fv = self.flat_F[flat]
        seed = Fv >= self.t_high
        L = self._label(flat[seed])
        node[seed], P[seed] = self.comp[L], self.pot[L]
        mid = ~seed & (Fv >= self.t_low)
        pos = np.searchsorted(self.band, flat[mid])
        node[mid], P[mid] = self.node[pos], self.P[pos]
        return node, P

    def identity(self, q):
        """(node, P) of unwrapped voxel indices q (m, 3)."""
        q = np.atleast_2d(np.asarray(q, dtype=np.int64))
        o = np.floor_divide(q, self.n)
        qh = q - o * self.n
        node, P = self.identity_flat(qh @ self.strides)
        return node, P + o

    def _pairs(self):
        """Boundary pairs, sorted by (a, b, d) and decreasing value: arrays a, b, d, s, xa, xb, pa."""
        out = defaultdict(list)
        nb = len(self.band)
        for c0 in range(0, nb, _CHUNK):
            sl = slice(c0, min(c0 + _CHUNK, nb))
            idx = np.stack(np.unravel_index(self.band[sl], self.shape), -1).astype(np.int64)
            Fx, nx, px = self.flat_F[self.band[sl]], self.node[sl], self.P[sl]
            for e in _NEIGHBOURS:
                qf, o, valid = self._step(idx, e)
                Fq = self.flat_F[qf]
                sel = np.flatnonzero(valid & (Fq >= self.t_low))
                if not len(sel):
                    continue
                ny, py = self.identity_flat(qf[sel])
                d = py + o[sel] - px[sel]
                diff = (nx[sel] != ny) | np.any(d != 0, axis=1)
                sel, ny, d = sel[diff], ny[diff], d[diff]
                a0, s = nx[sel], np.minimum(Fx[sel], Fq[sel]).astype(np.float64)
                swap = (a0 > ny) | ((a0 == ny) & ((np.sign(d) @ np.array([9, 3, 1])) < 0))
                xa = np.where(swap[:, None], idx[sel] + e, idx[sel])
                pa = np.where(swap[:, None], px[sel] + d, px[sel])
                out["a"].append(np.where(swap, ny, a0))
                out["b"].append(np.where(swap, a0, ny))
                out["d"].append(np.where(swap[:, None], -d, d))
                out["s"].append(s)
                out["xa"].append(xa)
                out["xb"].append(np.where(swap[:, None], idx[sel], idx[sel] + e))
                out["pa"].append(pa)
        self.pairs = {k: (np.concatenate(v) if v else np.zeros((0, 3) if k in ("d", "xa", "xb", "pa") else 0))
                      for k, v in out.items()} if out else {k: np.zeros((0, 3) if k in ("d", "xa", "xb", "pa") else 0)
                                                           for k in ("a", "b", "d", "s", "xa", "xb", "pa")}


class _GraphView:
    """The basin graph after merging artefact maxima: edges keyed by roots, identities mapped to roots."""

    def __init__(self, bg, root, disp, extra_loops):
        self.bg, self.root, self.disp = bg, root, disp
        self.n_nodes = bg.n_nodes
        p = bg.pairs
        a, b, d, pa = p["a"].astype(np.int64), p["b"].astype(np.int64), p["d"].astype(np.int64), p["pa"].astype(np.int64)
        # disp[x]: where x's reference copy sits in its root's frame (x's copy displaced by disp[x] is part
        # of the root's copy). So a voxel of x's copy displaced by P is in the root's copy displaced by
        # P - disp[x]; an edge "b's copy displaced by d touches a's" becomes d + disp[a] - disp[b].
        a2, b2 = root[a], root[b]
        d2 = disp[a] + d - disp[b]
        pa2 = pa - disp[a]
        keep = (a2 != b2) | np.any(d2 != 0, axis=1)
        a2, b2, d2, pa2 = a2[keep], b2[keep], d2[keep], pa2[keep]
        s, xa, xb = p["s"][keep], p["xa"][keep], p["xb"][keep]
        swap = (a2 > b2) | ((a2 == b2) & ((np.sign(d2) @ np.array([9, 3, 1])) < 0))
        A, B = np.where(swap, b2, a2), np.where(swap, a2, b2)
        Dd = np.where(swap[:, None], -d2, d2)
        XA, XB = np.where(swap[:, None], xb, xa), np.where(swap[:, None], xa, xb)
        PA = np.where(swap[:, None], pa2 + d2, pa2)
        order = np.lexsort((-s, Dd[:, 2], Dd[:, 1], Dd[:, 0], B, A))
        A, B, Dd, s, XA, XB, PA = A[order], B[order], Dd[order], s[order], XA[order], XB[order], PA[order]
        key = np.column_stack([A, B, Dd])
        start = np.ones(len(A), bool)
        start[1:] = np.any(key[1:] != key[:-1], axis=1)
        bounds = np.append(np.flatnonzero(start), len(A))
        self.edges = [{"a": int(A[i]), "b": int(B[i]), "d": tuple(int(x) for x in Dd[i]), "s": float(s[i]),
                       "rows": (XA[i:j], XB[i:j], PA[i:j], s[i:j])} for i, j in zip(bounds[:-1], bounds[1:])]
        for r, x, f in extra_loops:  # merges that closed a loop: an edge at the level of the merged maximum
            self.edges.append({"a": int(r), "b": int(r), "d": x, "s": float(f), "rows": None, "fixed": True})
    def identity(self, q):
        node, P = self.bg.identity(q)
        ok = node >= 0
        out = node.copy()
        out[ok] = self.root[node[ok]]
        P = P.copy()
        P[ok] -= self.disp[node[ok]]
        return out, P


# --- step 3: continuous ascent and the merge of artefact maxima ------------------------------------------

def _nearest_spheres(field, x, k):
    """The k atoms (periodic images) nearest to x by surface distance: positions near x, radii."""
    p = field._wrap(np.atleast_2d(x) @ field.inv) @ field.cell
    shift = np.atleast_2d(x)[0] - p[0]
    pos, rad, sd = [], [], []
    for tree, r in zip(field.trees, field.radii):
        dist, ii = tree.query(p, k=min(k, tree.n), workers=1)
        dist, ii = np.atleast_1d(dist[0]), np.atleast_1d(ii[0])
        ok = np.isfinite(dist)
        pos.append(tree.data[ii[ok]] + shift)
        rad.append(np.full(ok.sum(), r))
        sd.append(dist[ok] - r)
    pos, rad, sd = np.concatenate(pos), np.concatenate(rad), np.concatenate(sd)
    o = np.argsort(sd)[:k]
    return pos[o], rad[o]


def _minnorm_hull(G):
    """Min-norm point of the convex hull of the rows of G (NNLS with a heavy sum-to-one row)."""
    if len(G) == 1:
        return G[0]
    big = 1e3
    lam, _ = nnls(np.vstack([G.T, big * np.ones((1, len(G)))]), np.concatenate([np.zeros(3), [big]]))
    s = lam.sum()
    return (lam / s) @ G if s > 0 else G[0]


def ascend(field, x, t_stop, h, k=16, max_steps=600):
    """Steepest ascent of the continuous F from x until F >= t_stop or a critical point.

    F = min_j (|x - p_j| - r_j) is not smooth on the Voronoi faces and edges where its ridges run.
    The direction is the min-norm point of the convex hull of the gradients of the spheres within
    eps of the minimum (eps shrinks with the step), so the ascent follows ridges instead of stalling
    on them. Returns (x, F, how) with how = "high", "critical" or "steps".
    """
    x = np.array(x, dtype=float)
    sigma, sig_min = 0.5 * h, 1e-5
    P, R = _nearest_spheres(field, x, k)
    anchor = x.copy()
    for _ in range(max_steps):
        if np.linalg.norm(x - anchor) > 0.5 * h:
            P, R = _nearest_spheres(field, x, k)
            anchor = x.copy()
        dist = np.linalg.norm(x - P, axis=1)
        f = dist - R
        Fx = f.min()
        if Fx >= t_stop:
            return x, Fx, "high"
        act = f <= Fx + max(1e-6, 0.2 * sigma)
        w = _minnorm_hull((x - P[act]) / dist[act][:, None])
        nw = np.linalg.norm(w)
        if nw < 1e-7:
            if sigma <= sig_min:
                return x, Fx, "critical"
            sigma *= 0.5
            continue
        u = w / nw
        while sigma >= sig_min:
            y = x + sigma * u
            if (np.linalg.norm(y - P, axis=1) - R).min() > Fx + 1e-13:
                x, sigma = y, min(2.0 * sigma, h)
                break
            sigma *= 0.5
        else:
            return x, Fx, "critical"
    return x, Fx, "steps"


def _voxel_of(grid, y):
    return np.floor(np.asarray(y) @ np.linalg.inv(np.asarray(grid.cell, float)) * np.asarray(grid.n)).astype(np.int64)


def _merge_artefacts(bg, field, grid, t_stop, k):
    """Step 3: merge each band maximum whose continuous ascent leaves its own basin into the basin
    it reaches. Returns (root, disp, extra_loops, stats)."""
    uf = _OffsetUnionFind(bg.n_nodes)
    cell, nvec = np.asarray(grid.cell, float), np.asarray(grid.n)
    stats = {"band_maxima": len(bg.max_flat), "merged": 0, "kept": 0}
    loops = []
    order = np.argsort(-bg.flat_F[bg.max_flat], kind="stable")
    for m in order:
        nd = bg.first_max_node + int(m)
        flat = int(bg.max_flat[m])
        v = np.array(np.unravel_index(flat, bg.shape))
        y, _, _ = ascend(field, (v + 0.5) / nvec @ cell, t_stop, grid.h, k=k)
        nn, pp = bg.identity(_voxel_of(grid, y)[None])
        x_node, x_P = int(nn[0]), tuple(int(t) for t in pp[0])
        if x_node < 0 or (x_node == nd and x_P == (0, 0, 0)):
            stats["kept"] += 1
            continue
        # nd's reference copy touches x_node's copy displaced by x_P: an edge (x_node, nd, -x_P)
        loop = uf.join(x_node, nd, (-x_P[0], -x_P[1], -x_P[2]))
        if loop is None:
            stats["merged"] += 1
        elif loop != (0, 0, 0):
            loops.append((uf.find(nd), loop, float(bg.flat_F[flat])))
    root = np.empty(bg.n_nodes, dtype=np.int64)
    disp = np.zeros((bg.n_nodes, 3), dtype=np.int64)
    for x in range(bg.n_nodes):
        r, p = uf.pos(x)
        root[x], disp[x] = r, p
    stats["loop_merges"] = len(loops)
    return root, disp, loops, stats


# --- step 4: exact saddles ----------------------------------------------------------------------------

def triple_saddles(p, r):
    """Every three-sphere saddle of F = min_j |x - p_j| - r_j among the spheres (p, r).

    For each triple: the point x in the plane of the three centres with |x - p_j| - r_j = t for all
    three, kept if t > 0 and the origin lies inside the triangle of the unit vectors (x - p_j)/|x - p_j|,
    i.e. x is an index-2 critical point of F restricted to these three spheres. Returns
    (x (m, 3), t (m,), unit normal of the triple's plane (m, 3)). Whether another sphere is nearer
    is checked by the caller.
    """
    if len(p) < 3:
        return np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3))
    T = np.array(list(combinations(range(len(p)), 3)))
    P0, P1, P2 = p[T[:, 0]], p[T[:, 1]], p[T[:, 2]]
    r0, r1, r2 = r[T[:, 0]], r[T[:, 1]], r[T[:, 2]]
    u, v = P1 - P0, P2 - P0
    nrm = np.cross(u, v)
    nn = np.linalg.norm(nrm, axis=1)
    ok = nn > 1e-9
    nrm = nrm / np.where(ok, nn, 1.0)[:, None]
    lu = np.linalg.norm(u, axis=1)
    e1 = u / lu[:, None]
    e2 = np.cross(nrm, e1)
    q1 = np.stack([lu, np.zeros_like(lu)], -1)
    q2 = np.stack([(v * e1).sum(1), (v * e2).sum(1)], -1)
    # in-plane coordinates, q0 = 0: -2 x.q_j + |q_j|^2 = 2 t (r_j - r0) + r_j^2 - r0^2 (j = 1, 2)
    A = -2.0 * np.stack([q1, q2], 1)
    rhs0 = np.stack([r1 ** 2 - r0 ** 2 - (q1 ** 2).sum(1), r2 ** 2 - r0 ** 2 - (q2 ** 2).sum(1)], -1)
    rhs1 = np.stack([2 * (r1 - r0), 2 * (r2 - r0)], -1)
    det = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
    ok &= np.abs(det) > 1e-12
    det = np.where(ok, det, 1.0)
    inv = np.stack([np.stack([A[:, 1, 1], -A[:, 0, 1]], -1), np.stack([-A[:, 1, 0], A[:, 0, 0]], -1)], 1) / det[:, None, None]
    x0, x1 = np.einsum("tij,tj->ti", inv, rhs0), np.einsum("tij,tj->ti", inv, rhs1)  # x = x0 + t x1
    a = (x1 ** 2).sum(1) - 1.0  # |x|^2 = (t + r0)^2
    b = 2 * (x0 * x1).sum(1) - 2 * r0
    c = (x0 ** 2).sum(1) - r0 ** 2
    lin = np.abs(a) < 1e-12
    disc = b * b - 4 * a * c
    out_x, out_t, out_n = [], [], []
    for sgn in (1.0, -1.0):
        with np.errstate(invalid="ignore", divide="ignore"):
            t = np.where(lin, -c / np.where(np.abs(b) > 1e-12, b, 1.0),
                         (-b + sgn * np.sqrt(np.maximum(disc, 0.0))) / np.where(lin, 1.0, 2 * a))
        good = ok & (t > 0) & (lin | (disc >= 0)) & ~(lin & (sgn < 0))
        x2 = x0 + t[:, None] * x1
        w = [(x2 - q) / np.linalg.norm(x2 - q, axis=1)[:, None] for q in (np.zeros_like(q1), q1, q2)]

        def cross2(m, n):
            return m[:, 0] * n[:, 1] - m[:, 1] * n[:, 0]

        cs = [cross2(w[1] - w[0], -w[0]), cross2(w[2] - w[1], -w[1]), cross2(w[0] - w[2], -w[2])]
        inside = ((cs[0] >= -1e-12) & (cs[1] >= -1e-12) & (cs[2] >= -1e-12)) | \
                 ((cs[0] <= 1e-12) & (cs[1] <= 1e-12) & (cs[2] <= 1e-12))
        good &= inside
        out_x.append((P0 + x2[:, :1] * e1 + x2[:, 1:] * e2)[good])
        out_t.append(t[good])
        out_n.append(nrm[good])
    return np.concatenate(out_x), np.concatenate(out_t), np.concatenate(out_n)


def _critical_saddles(field, centre, radius, lo, hi, k):
    """Exact three-sphere saddles of F within `radius` of `centre`, valued in [lo, hi]: no other sphere
    nearer, and a minimum along the plane normal. Returns (X, T, N), highest first."""
    p, r = _nearest_spheres(field, centre, k)
    X, T, N = triple_saddles(p, r)
    keep = (np.linalg.norm(X - centre, axis=1) <= radius) & (T >= lo) & (T <= hi)
    X, T, N = X[keep], T[keep], N[keep]
    if len(X):
        crit = field.at(X) >= T - 1e-7  # no other sphere is nearer
        X, T, N = X[crit], T[crit], N[crit]
    if len(X):
        # A saddle is a minimum along the plane normal. A fourth sphere at the same distance (FAU's
        # puckered 12-ring) can make the point a maximum instead: F then falls linearly along the
        # normal, while at a saddle it rises by about delta^2 / (2 R) ~ 1e-9 Å at delta = 1e-4 Å.
        delta = 1e-4
        up = field.at(np.vstack([X + delta * N, X - delta * N])).reshape(2, -1)
        ok = np.all(up >= T - 1e-11, axis=0)
        X, T, N = X[ok], T[ok], N[ok]
    if len(X):
        _, ui = np.unique(np.round(X, 5), axis=0, return_index=True)
        X, T, N = X[ui], T[ui], N[ui]
        o = np.argsort(-T, kind="stable")
        X, T, N = X[o], T[o], N[o]
    return X, T, N


def _side(field, view, grid, x, t_stop, k):
    """Continuous ascent from x: (how, end point, basin identity of the end voxel, F at the end)."""
    y, f, how = ascend(field, x, t_stop, grid.h, k=k)
    nn, pp = view.identity(_voxel_of(grid, y)[None])
    return how, y, (int(nn[0]), tuple(int(v) for v in pp[0])), float(f)


class _WitnessGraph:
    """Steps 4-5: a graph in which every edge, at its value, is a witnessed connection.

    Edges: grid edges (bounds [s - c, s + d + c] until refined, then s - c: the grid pair and the ascent
    chains of its two voxels witness that level); exact saddle edges (value t; witnessed by the two
    continuous ascents from the saddle); pocket attachment edges (a maximum of F reached by an ascent
    below the seed level is a node of its own, attached to the basin of its voxel at that voxel's grid
    value - c; bounds up to F at the maximum until the pocket's own saddles are explored); and merges
    that closed a loop (fixed). Refining a grid edge adds every exact saddle near its windows, between
    whatever basins or pockets its two ascents reach, and lowers the grid edge to its lower bound.
    """

    def __init__(self, field, view, grid, st, d, c, t_low, t_stop):
        self.field, self.view, self.grid, self.st = field, view, grid, st
        self.d, self.c, self.t_low, self.t_stop = d, c, float(t_low), t_stop
        self.inv = np.linalg.inv(np.asarray(grid.cell, float))
        self.edges, self.lo, self.hi, self.open = [], [], [], []
        self.n_nodes = view.n_nodes
        self.pockets = []  # (node, home position, F)
        self.saddle_keys = set()
        self.stats = {"windows": 0, "saddles": 0, "pockets": 0, "pockets_explored": 0, "edges_refined": 0,
                      "ascents_failed": 0}
        for e in view.edges:
            if e.get("fixed"):
                self._add(e["a"], e["b"], e["d"], e["s"], e["s"], kind="loop")
            else:
                self._add(e["a"], e["b"], e["d"], e["s"] - c, e["s"] + d + c, kind="grid", rows=e["rows"], s=e["s"])

    def _add(self, a, b, d, lo, hi, kind, **kw):
        self.edges.append({"a": int(a), "b": int(b), "d": tuple(int(x) for x in d), "kind": kind, **kw})
        self.lo.append(float(lo))
        self.hi.append(float(hi))
        self.open.append(hi > lo)

    def values(self):
        return np.array([h if o else lo for lo, h, o in zip(self.lo, self.hi, self.open)])

    def closed_values(self):
        return np.array(self.lo)

    def _home(self, y):
        frac = np.asarray(y, float) @ self.inv
        off = np.where(self.grid.pbc, np.floor(frac), 0.0).astype(np.int64)
        return (frac - off) @ np.asarray(self.grid.cell, float), off

    def _pocket(self, y, f):
        """Node and lattice offset of the maximum of F at y (a new node the first time it is reached)."""
        yh, off = self._home(y)
        for node, pos, _ in self.pockets:
            dv = (yh - pos) @ self.inv
            dv -= np.where(self.grid.pbc, np.round(dv), 0.0)
            if np.linalg.norm(dv @ np.asarray(self.grid.cell, float)) < 0.01:
                frac_shift = np.round((yh - pos) @ self.inv).astype(np.int64)
                return node, tuple(int(x) for x in off + frac_shift)
        node = self.n_nodes
        self.n_nodes += 1
        self.pockets.append((node, yh, float(f)))
        self.stats["pockets"] += 1
        v = _voxel_of(self.grid, yh)
        nn, pp = self.view.identity(v[None])
        if nn[0] >= 0:
            fv = float(self.view.bg.F[tuple(np.mod(v, self.grid.n))])
            self._add(node, nn[0], pp[0], fv - self.c, f, kind="attach", pocket=node)
        return node, tuple(int(x) for x in off)

    def _end(self, x):
        y, f, how = ascend(self.field, x, self.t_stop, self.grid.h, k=self.st.k_spheres)
        if how == "high":
            nn, pp = self.view.identity(_voxel_of(self.grid, y)[None])
            if nn[0] < 0:
                return None
            return int(nn[0]), tuple(int(v) for v in pp[0])
        if how == "critical":
            return self._pocket(y, f)
        return None

    def add_saddles_near(self, centre, radius, lo, hi):
        X, T, N = _critical_saddles(self.field, centre, radius, lo, hi, self.st.k_spheres)
        for x, t, nh in zip(X, T, N):
            xh, _ = self._home(x)
            key = tuple(np.round(xh, 4))
            if key in self.saddle_keys:
                continue
            self.saddle_keys.add(key)
            ends = [self._end(x + sgn * 1e-3 * nh) for sgn in (1, -1)]
            if ends[0] is None or ends[1] is None:
                self.stats["ascents_failed"] += 1
                continue
            (n1, p1), (n2, p2) = ends
            self._add(n1, n2, np.subtract(p2, p1), t, t, kind="saddle", x=x)
            self.stats["saddles"] += 1

    def refine(self, i, floor):
        """Close edge i: a grid edge adds the saddles near its windows that could reach `floor`; an
        attachment edge explores its pocket's saddles. The edge keeps its witnessed lower bound."""
        e = self.edges[i]
        h = self.grid.h
        radius = max(self.st.search_radius_h * h, self.st.search_radius_min_A)
        if e["kind"] == "grid":
            cell, nvec = np.asarray(self.grid.cell, float), np.asarray(self.grid.n)
            XA, XB, PA, S = e["rows"]
            visited = []
            for xa, xb, pa, s in zip(XA, XB, PA, S):
                if s + self.d + self.c < floor or self.stats["windows"] >= self.st.max_windows:
                    break
                x_pass = (0.5 * (xa + xb) + 0.5) / nvec @ cell
                x_ref = x_pass - pa @ cell  # position in the reference frame of node a
                if any(np.linalg.norm(x_ref - v) < self.st.window_exclusion_h * h for v in visited):
                    continue
                visited.append(x_ref)
                self.stats["windows"] += 1
                self.add_saddles_near(x_pass, radius, s - self.c - 1e-6, s + self.d + self.c + 1e-6)
        elif e["kind"] == "attach":
            node = e["pocket"]
            pos, f = next((p, fp) for n, p, fp in self.pockets if n == node)
            self.add_saddles_near(pos, max(radius, 1.0), self.t_low, f + 1e-9)
            self.stats["pockets_explored"] += 1
        self.open[i] = False
        self.stats["edges_refined"] += 1


# --- step 5 and the entry points ----------------------------------------------------------------------

def limiting_diameters_refined(field, F, grid, tol=0.005, directions=None, settings=None):
    """Refined [PLD_a, PLD_b, PLD_c] (or one per direction row) in Å, and diagnostics.

    `field` is a geometry.PeriodicField of the same crystal as F; `grid` is F's Grid. None means no
    channel (as in percolation.limiting_diameters). Diagnostics: the grid-only values, and per band
    group the graph size, windows examined, exact saddles and pockets added, the run-time check
    `consistent` (the basin graph reproduces the grid bracket), and timings.
    """
    st = settings or RefineSettings()
    D = AXES if directions is None else np.atleast_2d(np.asarray(directions, dtype=int))
    brackets = percolation_brackets(F, grid.pbc, tol, D)
    out = [None if b is None else 2.0 * b[0] for b in brackets]
    info = {"grid": list(out), "groups": [], "flags": []}
    d = voxel_half_diagonal(grid)
    r_atom = min(field.radii)
    # Directions share one basin graph only when their grid brackets overlap (the same grid threshold,
    # e.g. the three axes of a cubic cell); otherwise each gets its own band, as narrow as possible.
    groups = []
    for j in sorted((j for j, b in enumerate(brackets) if b is not None and b[1] > b[0]), key=lambda j: brackets[j]):
        lo, hi = brackets[j]  # (no channel, or winding even at max F: nothing to refine)
        if groups and lo < groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], hi)
            groups[-1][2].append(j)
        else:
            groups.append([lo, hi, [j]])
    for g in groups:
        c = _corner_cut(d, g[0] - d, r_atom)
        g[0], g[1] = g[0] - d - 2 * c - 1e-4, g[1] + d + 2 * c + 1e-4
    for t_low, t_high, js in groups:
        t0 = time.perf_counter()
        Dg = D[js]
        bg = BasinGraph(F, grid.pbc, t_low, t_high)
        raw_edges = _edges_of(bg)
        grid_res = _kruskal(bg.n_nodes, raw_edges, np.array([e["s"] for e in raw_edges]), bg.loops, Dg)
        consistent = all(r is not None and brackets[j][0] - 1e-6 <= r[0] < brackets[j][1] + 1e-6
                         for r, j in zip(grid_res, js))
        t1 = time.perf_counter()
        t_stop = float(bg.t_high) + d + 1e-6
        root, disp, extra, mst = _merge_artefacts(bg, field, grid, t_stop, st.k_spheres)
        view = _GraphView(bg, root, disp, extra)
        c = _corner_cut(d, float(t_low), r_atom)
        W = _WitnessGraph(field, view, grid, st, d, c, t_low, t_stop)
        capped = False
        while True:
            res = _kruskal(W.n_nodes, W.edges, W.values(), bg.loops, Dg)
            todo = {}
            for r in res:
                if r is None:
                    continue
                for ei in r[1]:
                    if W.open[ei] and W.lo[ei] < r[0]:
                        todo[ei] = min(todo.get(ei, np.inf), r[0])
            if not todo:
                break
            if W.stats["windows"] >= st.max_windows:
                capped = True
                res = _kruskal(W.n_nodes, W.edges, W.closed_values(), bg.loops, Dg)
                break
            for ei, floor in sorted(todo.items()):
                W.refine(ei, floor)
        stats = W.stats
        t2 = time.perf_counter()
        for r, j in zip(res, js):
            out[j] = None if r is None else 2.0 * r[0]
        if not consistent:
            info["flags"].append(f"basin graph inconsistent with the grid bracket for directions {js}")
        if capped:
            info["flags"].append("max_windows reached: open edges taken at their lower bounds")
        info["groups"].append({"band": (round(float(t_low), 5), round(float(t_high), 5)), "directions": js,
                               "band_voxels": int(len(bg.band)), "nodes": bg.n_nodes, "edges": len(W.edges),
                               "consistent": consistent, **mst, **stats,
                               "time_graph_s": round(t1 - t0, 3), "time_refine_s": round(t2 - t1, 3)})
    return out, info


def _edges_of(bg):
    """Raw basin-graph edges (no merging), for the consistency check against the grid bracket."""
    p = bg.pairs
    if not len(p["s"]):
        return []
    key = np.column_stack([p["a"], p["b"], p["d"]]).astype(np.int64)
    order = np.lexsort((-p["s"],) + tuple(key[:, k] for k in range(4, -1, -1)))
    key, s = key[order], p["s"][order]
    start = np.ones(len(s), bool)
    start[1:] = np.any(key[1:] != key[:-1], axis=1)
    return [{"a": int(key[i, 0]), "b": int(key[i, 1]), "d": tuple(int(x) for x in key[i, 2:]), "s": float(s[i])}
            for i in np.flatnonzero(start)]


def free_sphere_diameters(atoms, F, grid, radii=None, r_cut=12.0, tol=0.005, directions=None, refine=True,
                          settings=None, return_info=False, workers=WORKERS):
    """[PLD_a, PLD_b, PLD_c] in Å (None: no channel). refine=False: the grid-only value of A1/A2."""
    if not refine:
        out = limiting_diameters(F, grid.pbc, tol=tol, directions=directions)
        return (out, {"grid": list(out), "groups": [], "flags": [], "refined": False}) if return_info else out
    field = PeriodicField(atoms, RADII if radii is None else radii, r_cut, workers=workers)
    out, info = limiting_diameters_refined(field, F, grid, tol=tol, directions=directions, settings=settings)
    info["refined"] = True
    info["settings"] = asdict(settings or RefineSettings())
    return (out, info) if return_info else out
