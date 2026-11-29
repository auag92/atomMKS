"""Queue item A2: find the cause of every miss in data/derived/zeopp_reference_v1/misses.csv.

Run from code/atomMKS, after scripts/ch4/zeopp_reference.py:
    uv run python scripts/ch4/zeopp_miss_analysis.py [OUT_DIR] [--allow-dirty] [--ref=DIR] [--extra=LTA,MFI]
Default OUT_DIR: <workspace>/data/derived/zeopp_miss_analysis_v1 (needs a clean commit).
--extra adds frameworks without a miss (e.g. LTA, the known Zeo++ per-axis quirk) as controls.

For each framework with a miss, three independent checks, all grid-free except (3):
  1. Zeo++ Voronoi network (network -ha <setting> -r radii.rad -nt2): every node radius is compared
     with F_at at the node (they must agree: a node's radius is its clearance), and the largest
     node gives a grid-free included sphere.
  2. Our own max-bottleneck search on that network: edges added in decreasing radius to a
     union-find that carries lattice offsets; a closed loop with displacement delta_i != 0 makes
     axis i wind. Every edge at or above the bottleneck is then re-measured by sampling F_at along
     the segment (spacing 0.005 Å), and the search is repeated on the re-measured radii. The
     result is a concrete winding path whose clearance is checked point by point: a grid-free
     lower bound on the true PLD_i. With equal radii (pure-silica frameworks) the Voronoi network
     is exact, so it is also the true value.
  3. atomMKS at h_validation on the 8 grids shifted by half a voxel along any subset of axes
     (atoms translated by (s_a/n_a, s_b/n_b, s_c/n_c)/2, s in {0,1}). The spread over shifts is
     the grid-alignment part of the sampling bias (logbook A1, T7).
Then a rule assigns a cause; the README gives the final reading.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import ase.io  # noqa: E402
import numpy as np  # noqa: E402

from atommks import ch4_config  # noqa: E402
from atommks.geometry import PeriodicField, distance_field, lcd  # noqa: E402
from atommks.percolation import limiting_diameters  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402

CFG = ch4_config.load()
W = provenance.WORKSPACE
FLAGS = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True) for a in sys.argv[1:] if a.startswith("--")}
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = Path(ARGS[0]) if ARGS else provenance.DERIVED / "zeopp_miss_analysis_v1"
REF = Path(FLAGS.get("--ref", W / "data" / "derived" / "zeopp_reference_v1"))
ZEOPP = W / "code" / "third_party" / "zeo++-0.3" / "network"
AXES = "abc"
SAMPLE_STEP = 0.005  # Å between F_at samples along a Voronoi edge
PROCS = int(FLAGS.get("--procs", 4))


def to_json(obj):
    return json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n"


def read_atoms(p):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ase.io.read(p)


def read_nt2(path):
    nodes, edges, part = {}, [], None
    for line in Path(path).read_text().splitlines():
        if line.startswith("Vertex table"):
            part = "v"
        elif line.startswith("Edge table"):
            part = "e"
        elif line.strip():
            t = line.split()
            if part == "v":
                nodes[int(t[0])] = (np.array([float(x) for x in t[1:4]]), float(t[4]))
            else:
                edges.append((int(t[0]), int(t[2]), float(t[3]), (int(t[4]), int(t[5]), int(t[6]))))
    return nodes, edges


def bottlenecks(nodes, edges, radius):
    """Max-bottleneck winding radius per axis: add edges in decreasing radius; the first edge that
    closes a loop with delta_i != 0 sets axis i. Returns ([r_a, r_b, r_c] or None, [edge index])."""
    parent, off = {}, {}

    def find(v):
        path = []
        while parent.setdefault(v, v) != v:
            path.append(v)
            v = parent[v]
        root, acc = v, np.zeros(3, int)
        for u in reversed(path):  # compress, offsets relative to root
            acc = acc + off[u]
            off[u], parent[u] = acc.copy(), root
        return root

    def pot(v):
        r = find(v)
        return r, (off[v] if v != r else np.zeros(3, int))

    found, which = [None] * 3, [None] * 3
    for k in sorted(range(len(edges)), key=lambda k: -radius[k]):
        u, v, _, o = edges[k]
        if u not in nodes or v not in nodes:
            continue
        ru, pu = pot(u)
        rv, pv = pot(v)
        if ru != rv:
            parent[rv], off[rv] = ru, pu + np.array(o) - pv
            continue
        delta = pu + np.array(o) - pv
        for i in range(3):
            if found[i] is None and delta[i] != 0:
                found[i], which[i] = radius[k], k
        if all(f is not None for f in found):
            break
    return found, which


def edge_min_clearance(field, cell, nodes, edge):
    u, v, _, o = edge
    a, b = nodes[u][0], nodes[v][0] + np.array(o) @ cell
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / SAMPLE_STEP)) + 1)
    pts = a + np.linspace(0, 1, n)[:, None] * (b - a)
    return float(field.at(pts).min())


def network_check(fw):
    p1 = REF / "p1_cifs" / f"{fw}.cif"
    nt2 = OUT / "nt2" / f"{fw}.nt2"
    subprocess.run([str(ZEOPP), "-ha", CFG.zeopp_high_accuracy, "-r", str(REF / "radii.rad"), "-nt2", str(nt2), str(p1)],
                   capture_output=True, text=True, check=True)
    atoms = read_atoms(p1)
    cell = np.array(atoms.cell[:])
    field = PeriodicField(atoms, CFG.radii, CFG.r_cut)
    nodes, edges = read_nt2(nt2)
    ids = sorted(nodes)
    xyz = np.array([nodes[i][0] for i in ids])
    node_r = np.array([nodes[i][1] for i in ids])
    node_F = field.at(xyz)
    best = int(np.argmax(node_r))
    stated = [e[2] for e in edges]
    r_net, _ = bottlenecks(nodes, edges, stated)
    floor = min(r for r in r_net if r is not None) - 0.25 if any(r is not None for r in r_net) else 0.0
    measured = list(stated)
    remeasured = 0
    for k, e in enumerate(edges):
        if e[2] >= floor and e[0] in nodes and e[1] in nodes:
            measured[k] = min(e[2], edge_min_clearance(field, cell, nodes, e))
            remeasured += 1
    r_ver, which = bottlenecks(nodes, edges, measured)
    # Only edges at or above `floor` were re-measured, so a verified value below it is not verified.
    r_ver = [None if (r is None or r < floor) else r for r in r_ver]
    gap = [None if (k is None or r is None) else round(stated[k] - measured[k], 5) for k, r in zip(which, r_ver)]
    return {"nodes": len(nodes), "edges": len(edges),
            "node_radius_vs_F_max_abs": round(float(np.abs(node_r - node_F).max()), 6),
            "net_di": round(2 * node_r[best], 5), "net_di_F_at_node": round(2 * float(node_F[best]), 5),
            **{f"net_df_{a}": (None if r is None else round(2 * r, 5)) for a, r in zip(AXES, r_net)},
            **{f"verified_df_{a}": (None if r is None else round(2 * r, 5)) for a, r in zip(AXES, r_ver)},
            **{f"bottleneck_stated_minus_sampled_{a}": g for a, g in zip(AXES, gap)},
            "edges_remeasured": remeasured}


def shifted_plds(fw):
    """atomMKS LCD and PLD on the 8 half-voxel-shifted grids at h_validation. Worker process."""
    atoms = read_atoms(REF / "p1_cifs" / f"{fw}.cif")
    h = CFG.h_validation
    n = np.array([int(np.ceil(np.linalg.norm(v) / h)) for v in atoms.cell[:]])
    out = []
    for s in np.array(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij")).reshape(3, -1).T:
        moved = atoms.copy()
        moved.translate((0.5 * s / n) @ atoms.cell[:])
        F, grid = distance_field(moved, h, radii=CFG.radii, r_cut=CFG.r_cut, workers=1)
        pld = limiting_diameters(F, grid.pbc, tol=CFG.bisection_tol)
        out.append({"shift": "".join(map(str, s)), "lcd_grid": round(2 * float(F.max()), 5),
                    "lcd": round(float(lcd(moved, F, grid, radii=CFG.radii, r_cut=CFG.r_cut)[0]), 5),
                    **{f"pld_{a}": (None if p is None else round(float(p), 5)) for a, p in zip(AXES, pld)}})
        del F
    return fw, out


def classify(q, row, net, shifts, tol):
    """A first reading of the cause; the README states the final one."""
    if q == "lcd":
        z, m = float(row["zeopp_di"]), float(row["atommks_lcd"])
        f_node = net["net_di_F_at_node"]
        if abs(f_node - z) > tol and abs(f_node - m) <= tol:
            return "Zeo++ quirk: its largest node's radius differs from the clearance F there (high-accuracy sphere clusters)"
        return "unresolved"
    a = q[-1]
    if q.startswith("channel"):
        return "channel disagreement: see network check"
    z, m = float(row[f"zeopp_df_{a}"]), float(row[f"atommks_pld_{a}"])
    ver, own = net[f"verified_df_{a}"], net[f"net_df_{a}"]
    best_shift = max(s[f"pld_{a}"] for s in shifts if s[f"pld_{a}"] is not None)
    if own is not None and abs(own - z) > 0.005:
        zeo_note = f"Zeo++ -resex {z:.4f} differs from the max-bottleneck path on its own network {own:.4f}; "
    else:
        zeo_note = ""
    if ver is not None and m < ver - tol:
        if best_shift >= ver - tol:
            return zeo_note + "grid bias: voxel centres miss the window; a half-voxel shift recovers it"
        return zeo_note + "atomMKS low beyond grid alignment: investigate"
    if ver is not None and m > ver + tol:
        return zeo_note + "atomMKS above a verified path value: investigate (Zeo++ network may miss a path, or grid corner-cutting)"
    if ver is not None and abs(m - ver) <= tol:
        return zeo_note + "Zeo++ quirk: atomMKS agrees with the verified network path, Zeo++'s reported value does not"
    return zeo_note + "unresolved"


def main():
    head, state = provenance.check_tree(OUT, "--allow-dirty" in FLAGS)
    (OUT / "nt2").mkdir(parents=True, exist_ok=True)
    with open(REF / "iza.csv") as fh:
        table = {r["framework"]: r for r in csv.DictReader(fh)}
    miss_rows = []
    if (REF / "misses.csv").exists():
        with open(REF / "misses.csv") as fh:
            miss_rows = list(csv.DictReader(fh))
    extra = [x for x in str(FLAGS.get("--extra", "")).split(",") if x]
    fws = sorted({r["framework"] for r in miss_rows} | set(extra))
    t0 = time.perf_counter()
    nets = {fw: network_check(fw) for fw in fws}
    with ProcessPoolExecutor(max_workers=PROCS) as pool:
        shifts = dict(pool.map(shifted_plds, fws))
    tol = CFG.tol["zeopp_diameter_A"]
    analysed = []
    for r in miss_rows:
        fw, q = r["framework"], r["quantity"]
        a = q[-1]
        sh = shifts[fw]
        rec = {**r, **{k: v for k, v in nets[fw].items()}}
        if q.startswith("pld") or q.startswith("channel"):
            vals = [s[f"pld_{a}"] for s in sh if s[f"pld_{a}"] is not None]
            rec |= {"atommks_shift_min": min(vals) if vals else None, "atommks_shift_max": max(vals) if vals else None}
        else:
            rec |= {"atommks_shift_min": min(s["lcd"] for s in sh), "atommks_shift_max": max(s["lcd"] for s in sh)}
        rec["cause_rule"] = classify(q, table[fw], nets[fw], sh, tol)
        analysed.append(rec)
    if analysed:
        keys = list(dict.fromkeys(k for rec in analysed for k in rec))
        with open(OUT / "misses_analysed.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(analysed)
    (OUT / "per_framework.json").write_text(to_json({fw: {"zeopp_resex": {k: table[fw][k] for k in table[fw] if k.startswith("zeopp_d")},
                                                            "atommks": {k: table[fw][k] for k in table[fw] if k.startswith("atommks_")},
                                                            "network": nets[fw], "shifted_grids": shifts[fw]} for fw in fws}))
    prov = provenance.record(__file__, CFG, head, state,
                             inputs={"misses": str((REF / "misses.csv").relative_to(W)) if miss_rows else None,
                                     "iza_csv_sha256": provenance.sha256(REF / "iza.csv")},
                             frameworks=fws, extra_controls=extra, sample_step_A=SAMPLE_STEP,
                             zeopp_binary_sha256=provenance.sha256(ZEOPP), wall_time_s=round(time.perf_counter() - t0, 1))
    (OUT / "provenance.json").write_text(to_json(prov))
    for rec in analysed:
        print(rec["framework"], rec["quantity"], rec["zeopp"], rec["atommks"], "->", rec["cause_rule"])


if __name__ == "__main__":
    main()
