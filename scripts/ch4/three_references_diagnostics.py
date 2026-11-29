"""Queue item A2b: brute-force checks behind the PoreBlazer and mofography comparisons (spec §6.2).

Run from code/atomMKS (after poreblazer_reference.py and mofography_reference.py):
    uv run python scripts/ch4/three_references_diagnostics.py [OUT_DIR] [--allow-dirty]
                                                               [--only=LTA,AFI] [--procs=4]
Default OUT_DIR: <workspace>/data/derived/gate0_three_references_v1 (writes diagnostics.csv there).

Each tool samples the distance field F on its own grid. For every framework this script rebuilds
that grid exactly, evaluates the exact 1.35 Å field there with atomMKS (PeriodicField, all
periodic images), and repeats the tool's calculation on it. A tool's difference from atomMKS
then splits into
    grid sampling   = (exact calculation on the tool's grid) - atomMKS
    tool algorithm  = tool - (exact calculation on the tool's grid).

PoreBlazer grid (poreblazer.f90:361-365, :490): cube centres at slanted coordinates
(k + 0.5) cs + m_i, where cs = a / int(a / cube), n_i = int(L_i / cs) and m_i is the smallest
slanted coordinate of any atom (PoreBlazer shifts the atoms by it, :325-345); fractional = s / L.
  pbg_lcd_exact   2 max F over the cubes (exact minimum image)
  pbg_lcd_naive   2 max F with PoreBlazer's minimum image: per atom only the nearest fractional
                  image (Anint per slanted axis, fundcell.f90:624-689), exact on orthogonal cells
  pbg_pld26_*     atomMKS limiting_diameters on the exact F of PoreBlazer's grid (26 neighbours,
                  winding), per axis and max
  pbg_pld6        the same with 6 neighbours (winding), max over axes
  pbc_pld         2 x the largest r at which PoreBlazer's criterion (below) holds on its F, to
                  bisection_tol (pbc_exactF_pld: on the exact F)
  pbe_*           emulation of PoreBlazer's limiting_diameter (poreblazer.f90:1131-1229) on its
                  F: bisection over the sorted r^2 values, stop when r_high^2 - r_low^2 < 0.25 Å^2
                  or the bracket stops changing; clusters with 6 neighbours and periodic wrap
                  (percolation.f90 scenario); a cluster "spans" an axis when it has a cube in
                  every plane across it (span_simple). pbe_pld = 2 sqrt(r_high) (what PoreBlazer
                  prints), pbe_pld_low = 2 sqrt(r_low), pbe_D = number of spanning axes. Cluster
                  labels use a correct union-find (scipy), not PoreBlazer's own merge rule.
mofography grid (mgr_rust dgrid_exp.rs:396-410): fractional i / (n - 1), i = 0..n-1, both
end points included; the last plane repeats the first, so the periodic grid is i = 0..n-2.
  mgg_lcd         2 max F on that grid
  mgg_pld_*       atomMKS limiting_diameters on it (26 neighbours, winding), per axis
  mgg_channel_*   whether {F > 0} winds along the axis on that grid
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from collections import defaultdict, deque  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import ase.io  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from atommks import ch4_config  # noqa: E402
from atommks.geometry import PeriodicField  # noqa: E402
from atommks.percolation import limiting_diameters  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402
from poreblazer_reference import as_input, pb_grid  # noqa: E402

CFG = ch4_config.load()
P1_DIR = provenance.DERIVED / "zeopp_reference_v1" / "p1_cifs"
MG_CSV = provenance.DERIVED / "mofography_reference_v1" / "mofography.csv"
FLAGS = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True) for a in sys.argv[1:] if a.startswith("--")}
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = Path(ARGS[0]) if ARGS else provenance.DERIVED / "gate0_three_references_v1"
PROCS = int(FLAGS.get("--procs", 4))
AX = "abc"
S6 = ndimage.generate_binary_structure(3, 1)
S26 = np.ones((3, 3, 3), dtype=int)
CHUNK = 400_000


def read(fw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ase.io.read(P1_DIR / f"{fw}.cif")


def field_on_grid(field, frac_axes):
    """Exact F on the outer product of three 1-D fractional coordinate arrays."""
    fa, fb, fc = frac_axes
    F = np.empty((len(fa), len(fb), len(fc)), dtype=np.float64)
    rows = max(1, CHUNK // (len(fb) * len(fc)))
    for i0 in range(0, len(fa), rows):
        sub = fa[i0:i0 + rows]
        frac = np.stack(np.meshgrid(sub, fb, fc, indexing="ij"), -1).reshape(-1, 3)
        F[i0:i0 + len(sub)] = field.at(frac @ field.cell).reshape(len(sub), len(fb), len(fc))
    return F


def naive_field_on_grid(atoms, radii, frac_axes, k=48):
    """F with PoreBlazer's minimum image: for each atom only the image whose fractional
    separation from the point lies in [-1/2, 1/2] on every axis (nearest fractional image)."""
    cell = np.array(atoms.cell[:])
    frac_at = atoms.get_scaled_positions(wrap=True)
    sym = np.array(atoms.get_chemical_symbols())
    shifts = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), -1).reshape(-1, 3)
    trees = []
    for s in sorted(set(sym)):
        img = (frac_at[sym == s][None] + shifts[:, None]).reshape(-1, 3)
        trees.append((cKDTree(img @ cell), img, float(radii[s])))
    fa, fb, fc = frac_axes
    F = np.empty((len(fa), len(fb), len(fc)))
    rows = max(1, (CHUNK // 4) // (len(fb) * len(fc)))
    for i0 in range(0, len(fa), rows):
        sub = fa[i0:i0 + rows]
        fp = np.stack(np.meshgrid(sub, fb, fc, indexing="ij"), -1).reshape(-1, 3) % 1.0
        best = np.full(len(fp), np.inf)
        for tree, img, r in trees:
            kk = min(k, len(img))
            d, idx = tree.query(fp @ cell, k=kk, workers=1)
            inbox = np.all(np.abs(img[idx] - fp[:, None, :]) <= 0.5 + 1e-12, axis=2)
            first = np.argmax(inbox, axis=1)
            got = inbox[np.arange(len(fp)), first]
            val = np.where(got, d[np.arange(len(fp)), first] - r, np.inf)
            miss = np.flatnonzero(~got)
            if len(miss):  # brute force for points whose in-box image is not among the k nearest
                at = img[np.all((img >= 0) & (img < 1), axis=1)]
                dd = fp[miss][:, None, :] - at[None]
                dd -= np.round(dd)
                val[miss] = np.sqrt(((dd @ cell) ** 2).sum(-1)).min(1) - r
            np.minimum(best, val, out=best)
        F[i0:i0 + len(sub)] = best.reshape(len(sub), len(fb), len(fc))
    return F


def winding_vectors_s(mask, structure):
    """atomMKS percolation.winding_vectors (all axes periodic) with a chosen neighbour structure."""
    n = np.array(mask.shape)
    labels, count = ndimage.label(np.pad(mask, 1, mode="wrap"), structure=structure)
    keys = []
    for ax in range(3):
        for side in (0, labels.shape[ax] - 1):
            sl = [slice(None)] * 3
            sl[ax] = slice(side, side + 1)
            q = np.argwhere(labels[tuple(sl)] > 0)
            q[:, ax] = side
            home = (q - 1) % n
            offset = (q - 1 - home) // n
            u = labels[tuple((home + 1).T)].astype(np.int64)
            v = labels[tuple(q.T)].astype(np.int64)
            keys.append((u * (count + 1) + v) * 27 + (offset + 1) @ np.array([9, 3, 1]))
    adjacency = defaultdict(list)
    for key in np.unique(np.concatenate(keys)).tolist():
        pair, code = divmod(key, 27)
        u, v = divmod(pair, count + 1)
        o = (code // 9 - 1, code // 3 % 3 - 1, code % 3 - 1)
        adjacency[u].append((v, o))
        adjacency[v].append((u, (-o[0], -o[1], -o[2])))
    potential, deltas = {}, set()
    for start in adjacency:
        if start in potential:
            continue
        potential[start] = (0, 0, 0)
        queue = deque([start])
        while queue:
            u = queue.popleft()
            pu = potential[u]
            for v, o in adjacency[u]:
                want = (pu[0] + o[0], pu[1] + o[1], pu[2] + o[2])
                if v not in potential:
                    potential[v] = want
                    queue.append(v)
                elif want != potential[v]:
                    deltas.add(tuple(w - p for w, p in zip(want, potential[v])))
    return np.array(sorted(deltas), dtype=int).reshape(-1, 3)


def pld_any_axis(F, structure, tol):
    """2 x the largest r at which {F >= r} winds along some axis (bisection to tol in r)."""
    def winds(r):
        return len(winding_vectors_s(F >= r, structure)) > 0
    if not winds(1e-9):
        return None
    lo, hi = 0.0, float(F.max())
    if winds(hi):
        return 2 * hi
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if winds(mid) else (lo, mid)
    return 2 * lo


def pb_span(mask):
    """PoreBlazer's span_simple on 6-neighbour periodic clusters: the number of axes spanned by
    the first cluster (in raster order, x fastest) that is at least min(LX, LY, LZ) cubes in size
    and spans one or more axes; 0 if none."""
    lab, n = ndimage.label(mask, structure=S6)
    if n == 0:
        return 0
    pairs = []
    for ax in range(3):
        a, b = np.take(lab, 0, axis=ax), np.take(lab, -1, axis=ax)
        sel = (a > 0) & (b > 0)
        pairs.append(np.stack([a[sel], b[sel]], 1))
    p = np.concatenate(pairs) if pairs else np.zeros((0, 2), int)
    g = coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(n + 1, n + 1))
    _, comp = connected_components(g, directed=False)
    cl = np.where(lab > 0, comp[lab] + 1, 0)
    flat = cl.transpose(2, 1, 0).ravel()  # PoreBlazer loops z, y, x with x fastest
    sizes = np.bincount(flat)
    L = mask.shape
    big = np.flatnonzero(sizes >= min(L))
    big = big[big != 0]
    if not len(big):
        return 0
    ids, first = np.unique(flat, return_index=True)
    first_of = dict(zip(ids.tolist(), first.tolist()))
    order = sorted(big.tolist(), key=lambda c: first_of[c])
    remap = np.zeros(sizes.size, dtype=np.int64)
    remap[big] = np.arange(1, len(big) + 1)
    sel = remap[cl]  # 0 for voxels outside the large clusters
    where = np.nonzero(sel)
    lab_big = sel[where]
    covered = []
    for ax in range(3):
        planes = np.zeros((len(big) + 1, L[ax]), dtype=bool)
        planes[lab_big, where[ax]] = True
        covered.append(planes.sum(axis=1))
    for c in order:
        k = remap[c]
        span = sum(int(covered[ax][k] == L[ax]) for ax in range(3))
        if span > 0:
            return span
    return 0


def pb_emulate(F):
    """poreblazer.f90:1131-1229 on the field F (cubes with F < 0 are inside atoms)."""
    occ = F >= 0
    F2 = np.where(occ, F * F, -1.0)  # PA1 = squared surface distance; -1 marks cubes inside atoms
    vals = np.sort(F2[occ])
    rmax = rhigh = vals[-1]
    rlow = vals[0]
    rdiff, ptype, steps = 0.0, 0, 0
    for _ in range(100000):
        rdiff_old, rdiff = rdiff, rhigh - rlow
        if abs(rdiff) < 0.25 or rdiff == rdiff_old:
            break
        rmid = 0.5 * (rhigh + rlow)
        j = int(np.searchsorted(vals, rmid, side="left"))  # 1-based index of the last value < rmid
        span = pb_span(occ & (F2 >= rmid))
        steps += 1
        if span > 0:
            rlow, ptype = vals[max(j - 2, 0)], span  # rlow = PA1(j-1)
        else:
            rhigh = vals[j]  # rhigh = PA1(j+1)
    return 2 * math.sqrt(rhigh), 2 * math.sqrt(max(rlow, 0.0)), 2 * math.sqrt(rmax), ptype, steps


def pb_criterion_pld(F, tol):
    """2 x the largest r at which PoreBlazer's criterion (pb_span > 0 on {F >= r}) holds,
    bisected to tol in r: the value PoreBlazer's routine would converge to without its
    0.25 Å^2 stop."""
    occ = F >= 0

    def spans(r):
        return pb_span(occ & (F >= r)) > 0
    lo, hi = 0.0, float(F.max())
    if not spans(lo):
        return None
    if spans(hi):
        return 2 * hi
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if spans(mid) else (lo, mid)
    return 2 * lo


def one(fw, mg_shape):
    t0 = time.perf_counter()
    atoms = read(fw)
    field = PeriodicField(atoms, CFG.radii, CFG.r_cut, workers=1)
    cellpar = atoms.cell.cellpar()
    ortho = bool(np.all(np.abs(cellpar[3:] - 90) <= CFG.orthogonal_angle_tol))
    tol = CFG.bisection_tol
    row = {"framework": fw, "cell": "orthogonal" if ortho else "non-orthogonal"}

    # PoreBlazer grid
    cp6 = as_input(cellpar)  # what PoreBlazer read from input.dat
    L = cp6[:3]
    frac = atoms.get_scaled_positions(wrap=True)
    m = (frac * L).min(axis=0)  # smallest slanted coordinate along each axis
    cs, n, _ = pb_grid(cp6, CFG.raw["poreblazer"]["cube_size_A"])
    row["pbg_grid_n"] = "x".join(map(str, n))
    axes = [((np.arange(n[i]) + 0.5) * cs + m[i]) / L[i] for i in range(3)]
    Fe = field_on_grid(field, axes)
    Fn = Fe if ortho else naive_field_on_grid(atoms, CFG.radii, axes)
    row["pbg_lcd_exact"] = round(2 * float(Fe.max()), 5)
    row["pbg_lcd_naive"] = round(2 * float(Fn.max()), 5)
    row["pbg_naive_max_excess_A"] = round(float((Fn - Fe).max()), 5)
    p26 = limiting_diameters(Fe.astype(np.float32), (True, True, True), tol=tol)
    for a, v in zip(AX, p26):
        row[f"pbg_pld26_{a}"] = None if v is None else round(v, 5)
    row["pbg_pld26"] = max((v for v in p26 if v is not None), default=None)
    row["pbg_pld6"] = pld_any_axis(Fe, S6, tol)
    e_hi, e_lo, e_lcd, e_D, e_steps = pb_emulate(Fn)
    row.update(pbe_pld=round(e_hi, 5), pbe_pld_low=round(e_lo, 5), pbe_lcd=round(e_lcd, 5), pbe_D=e_D,
               pbe_steps=e_steps)
    row["pbc_pld"] = pb_criterion_pld(Fn, tol)
    row["pbc_exactF_pld"] = row["pbc_pld"] if ortho else pb_criterion_pld(Fe, tol)
    if not ortho:
        x_hi, x_lo, _, x_D, _ = pb_emulate(Fe)
        row.update(pbe_exactF_pld=round(x_hi, 5), pbe_exactF_pld_low=round(x_lo, 5), pbe_exactF_D=x_D)
    del Fe, Fn

    # mofography grid: n = int(L / spacing) + 1 per axis (rust_fun.py:80); checked against the
    # grid_shape mofography itself recorded, when its run has finished.
    own = tuple(int(k) for k in (cellpar[:3] / CFG.raw["mofography"]["spacing_A"]).astype(int) + 1)
    row["mgg_shape_matches_mofography"] = None if not mg_shape else (tuple(mg_shape) == own)
    mg_shape = own
    if mg_shape:
        axes = [np.arange(k - 1) / (k - 1) for k in mg_shape]
        Fm = field_on_grid(field, axes).astype(np.float32)
        row["mgg_shape"] = "x".join(str(k - 1) for k in mg_shape)
        row["mgg_lcd"] = round(2 * float(Fm.max()), 5)
        pm = limiting_diameters(Fm, (True, True, True), tol=tol)
        for a, v in zip(AX, pm):
            row[f"mgg_pld_{a}"] = None if v is None else round(v, 5)
            row[f"mgg_channel_{a}"] = v is not None
        row["mgg_pld"] = max((v for v in pm if v is not None), default=None)
        del Fm
    row["time_s"] = round(time.perf_counter() - t0, 1)
    return fw, row


def main():
    head, state = provenance.check_tree(OUT, "--allow-dirty" in FLAGS)
    OUT.mkdir(parents=True, exist_ok=True)
    mg = {r["framework"]: r for r in csv.DictReader(open(MG_CSV))} if MG_CSV.exists() else {}
    fws = sorted(c.stem for c in P1_DIR.glob("*.cif"))
    if "--only" in FLAGS:
        keep = set(FLAGS["--only"].split(","))
        fws = [f for f in fws if f in keep]

    def shape(fw):
        s = mg.get(fw, {}).get("grid_shape") or ""
        return tuple(int(x) for x in s.split()) if s else None

    cost = {}
    for fw in fws:
        txt = (P1_DIR / f"{fw}.cif").read_text()
        par = [float(next(l.split()[1] for l in txt.splitlines() if l.startswith(k)))
               for k in ("_cell_length_a", "_cell_length_b", "_cell_length_c")]
        cost[fw] = np.prod(par)
    rows = {}
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=PROCS) as pool:
        futs = [pool.submit(one, fw, shape(fw)) for fw in sorted(fws, key=lambda f: -cost[f])]
        for k, fut in enumerate(as_completed(futs), 1):
            fw, row = fut.result()
            rows[fw] = row
            print(f"[{k}/{len(fws)} {time.perf_counter() - t_start:.0f}s] {fw}: PB grid LCD {row['pbg_lcd_naive']} "
                  f"PLD26 {row['pbg_pld26']} emul {row['pbe_pld']} | MG grid LCD {row.get('mgg_lcd')} "
                  f"PLD {row.get('mgg_pld')} ({row['time_s']} s)", flush=True)
    table = [rows[fw] for fw in sorted(rows)]
    keys = list(dict.fromkeys(k for r in table for k in r))
    with open(OUT / "diagnostics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(table)
    prov = provenance.record(
        __file__, CFG, head, state,
        inputs={"p1_cifs": "data/derived/zeopp_reference_v1/p1_cifs", "n": len(fws),
                "mofography_csv_sha256": provenance.sha256(MG_CSV) if MG_CSV.exists() else None},
        parameters={"poreblazer_cube_size_A": CFG.raw["poreblazer"]["cube_size_A"], "radii_A": CFG.radii,
                    "r_cut_A": CFG.r_cut, "bisection_tol_r_A": CFG.bisection_tol, "processes": PROCS},
        sha256={p: provenance.sha256(provenance.PKG / p) for p in
                ("config/ch4_validation.toml", "scripts/ch4/three_references_diagnostics.py")},
        wall_time_s=round(time.perf_counter() - t_start, 1))
    (OUT / "diagnostics_provenance.json").write_text(json.dumps(prov, indent=2, default=str) + "\n")
    print(f"wrote {OUT / 'diagnostics.csv'} ({len(table)} rows)")


if __name__ == "__main__":
    main()
