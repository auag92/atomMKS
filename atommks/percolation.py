"""Exact periodic percolation on voxel masks (Ch4 spec §3, §4.2).

A mask "winds" along lattice vector i if, in the infinite periodic crystal, it contains
a path from a voxel to one of its own images displaced by a lattice vector with a
non-zero component along i. Connectivity is the 26-neighbourhood in grid-index space.

Free-sphere diameter along i (PLD_i) = 2 x the largest r for which {F >= r} winds along i.
"""

from collections import defaultdict, deque

import numpy as np
from scipy import ndimage

AXES = np.eye(3, dtype=int)


def _label_graph(mask, pbc):
    """Steps 1-3 of `winding_vectors`: padded labels and the graph of periodic images between them.

    Returns (labels, width, count, adjacency). `labels` is the padded label array (padding `width` on
    periodic axes), and adjacency[u] lists (v, o): padded label v holds the image of a voxel of label u
    displaced by the lattice vector o (entries in {-1, 0, 1}).
    """
    mask = np.asarray(mask, dtype=bool)
    n = np.array(mask.shape)
    pbc = np.array([bool(p) for p in pbc])
    width = pbc.astype(int)
    labels, count = ndimage.label(np.pad(mask, [(w, w) for w in width], mode="wrap"),
                                  structure=np.ones((3, 3, 3), dtype=int))
    keys = []
    for ax in np.flatnonzero(pbc):
        for side in (0, labels.shape[ax] - 1):
            sl = [slice(None)] * 3
            sl[ax] = slice(side, side + 1)
            q = np.argwhere(labels[tuple(sl)] > 0)
            q[:, ax] = side
            home = np.where(pbc, (q - width) % n, q - width)
            offset = (q - width - home) // n  # entries in {-1, 0, 1}
            u = labels[tuple((home + width).T)].astype(np.int64)
            v = labels[tuple(q.T)].astype(np.int64)
            code = (offset + 1) @ np.array([9, 3, 1])
            keys.append((u * (count + 1) + v) * 27 + code)
    adjacency = defaultdict(list)
    if keys:
        for key in np.unique(np.concatenate(keys)).tolist():
            pair, code = divmod(key, 27)
            u, v = divmod(pair, count + 1)
            o = (code // 9 - 1, code // 3 % 3 - 1, code % 3 - 1)
            adjacency[u].append((v, o))
            adjacency[v].append((u, (-o[0], -o[1], -o[2])))
    return labels, width, count, adjacency


def _walk(adjacency, count):
    """Step 4: breadth-first potentials. Returns (component, potential, loop deltas per component)."""
    comp = np.arange(count + 1)
    pot = np.zeros((count + 1, 3), dtype=np.int64)
    loops = defaultdict(set)
    seen = set()
    for start in adjacency:
        if start in seen:
            continue
        seen.add(start)
        queue = deque([start])
        while queue:
            u = queue.popleft()
            pu = pot[u]
            for v, o in adjacency[u]:
                want = (int(pu[0]) + o[0], int(pu[1]) + o[1], int(pu[2]) + o[2])
                if v not in seen:
                    seen.add(v)
                    comp[v] = start
                    pot[v] = want
                    queue.append(v)
                else:
                    pv = pot[v]
                    delta = (want[0] - int(pv[0]), want[1] - int(pv[1]), want[2] - int(pv[2]))
                    if delta != (0, 0, 0):
                        loops[start].add(delta)
    return comp, pot, loops


def winding_vectors(mask, pbc):
    """Lattice displacements of the closed loops in the periodic pore graph of `mask`.

    Returns an (m, 3) int array of displacements delta (in units of a, b, c), which together
    generate every displacement a path can achieve. Empty means nothing winds. Algorithm:
      1. pad each periodic axis by one voxel on both sides (wrap); leave others unpadded;
      2. label the padded mask with the full 3x3x3 structure;
      3. every padded voxel q outside the home range is the image of home voxel q' = q mod n,
         displaced by o = (q - q') / n; each gives a graph edge label(q') -> label(q) carrying o;
      4. walk each component of that label graph breadth-first, giving every label an integer
         potential p with p[v] = p[u] + o on every edge; an edge that reaches a visited label
         with p[v] != p[u] + o closes a loop with displacement delta = p[u] + o - p[v].
    """
    labels, width, count, adjacency = _label_graph(mask, pbc)
    if not adjacency:
        return np.zeros((0, 3), dtype=int)
    _, _, loops = _walk(adjacency, count)
    deltas = set().union(*loops.values()) if loops else set()
    return np.array(sorted(deltas), dtype=int).reshape(-1, 3)


def periodic_components(mask, pbc):
    """The periodic components of `mask`, with a lattice potential for every padded label.

    Returns (labels, width, comp, pot, loops):
      labels  padded label array, as in `winding_vectors` (padding `width` on periodic axes);
      comp    comp[L] = the component (a representative label) of padded label L;
      pot     pot[L] = integer lattice vector such that the home voxels of label L belong to the
              copy of component comp[L] displaced by pot[L] (a voxel x of L is the image, displaced
              by pot[L], of the component's reference copy);
      loops   {component: set of loop deltas}: the lattice vectors along which it winds. A
              component's potentials are defined modulo the lattice its loops generate.
    """
    labels, width, count, adjacency = _label_graph(mask, pbc)
    comp, pot, loops = _walk(adjacency, count)
    return labels, width, comp, pot, dict(loops)


def winding(mask, pbc):
    """(winds along a, winds along b, winds along c): some loop has delta_i != 0."""
    d = winding_vectors(mask, pbc)
    return tuple(bool(np.any(d[:, i] != 0)) for i in range(3))


def percolation_brackets(F, pbc, tol=0.005, directions=None):
    """Bracket the largest radius r at which {F >= r} winds, per direction.

    `directions` are integer rows u (default: the three axes); "winds along u" means some
    loop has u . delta != 0. Use u = (-1, 1, 0) for the lattice vector b' of a re-celled
    crystal with a' = a + b. Returns, per direction, (lo, hi) with hi - lo <= tol, where
    {F >= lo} winds (lo = 0 means {F > 0} winds) and {F >= hi} does not (hi = lo = max F
    if even the maximum winds), or None if {F > 0} does not wind or u uses a
    non-periodic axis. Winding is monotone in r, so one mask answers every direction:
    each step bisects the widest open bracket and updates all of them.
    """
    D = AXES if directions is None else np.atleast_2d(np.asarray(directions, dtype=int))
    k = len(D)
    usable = [all(pbc[i] or d[i] == 0 for i in range(3)) for d in D]
    F_max = float(F.max())
    if F_max <= 0:
        return [None] * k

    def winds(mask):
        delta = winding_vectors(mask, pbc)
        return [bool(np.any(delta @ d != 0)) for d in D]

    open0, at_top = winds(F > 0), winds(F >= F_max)
    lo = [F_max if at_top[j] else 0.0 for j in range(k)]
    hi = [F_max] * k
    while True:
        wide = [j for j in range(k) if usable[j] and open0[j] and hi[j] - lo[j] > tol]
        if not wide:
            break
        j = max(wide, key=lambda j: hi[j] - lo[j])
        r = 0.5 * (lo[j] + hi[j])
        w = winds(F >= r)
        for j in wide:
            if lo[j] < r < hi[j]:
                if w[j]:
                    lo[j] = r
                else:
                    hi[j] = r
    return [(lo[j], hi[j]) if usable[j] and open0[j] else None for j in range(k)]


def limiting_diameters(F, pbc, tol=0.005, directions=None):
    """[PLD_a, PLD_b, PLD_c] in Å (or one per direction): 2 x the largest r verified to wind.

    None means no channel along that axis (or the axis is not periodic). `tol` is the final
    bracket width in r, so diameters are resolved to 2 tol. The voxel-centre sampling of F
    biases the result low by up to about sqrt(3) h; this function does not correct for it.
    """
    return [None if b is None else 2.0 * b[0] for b in percolation_brackets(F, pbc, tol, directions)]
