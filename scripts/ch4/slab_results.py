"""Queue A4 (Ch4 spec §6.3b, experiment E-slab): Tables S1-S4 for the 845 slabs.

Inputs (workspace):
  data/derived/slab_descriptors_v1/summary.csv            describe(kind="slab"), h = 0.1 Å (A3)
  data/derived/relaxed_bulk_descriptors_v1/summary.csv    describe(kind="bulk") of the 217 relaxed parents (A4)
  data/derived/slab_zeopp_check_v1/slabs.csv              20-slab sample with H and with H removed (A3)
  data/raw/slabs_likely_min_energy/, data/raw/relaxed_bulk_structures/   for the in-plane lattice check
                                                          and the limiting window of the ten largest |Δ|

Run from code/atomMKS:  uv run python scripts/ch4/slab_results.py [OUT] [--procs=3]
Default OUT: data/derived/slab_results_v1 (needs a clean tree). Writes S1_*.csv … S4_*.csv, s3_pairs.csv,
s3_lattice_check.csv, s3_top10.csv, summary.json and README.md.

Pre-registered (logbook 2026-11-29_A4-old-new-slab-similarity.md, root commit a2fc9f5):
  S2  admits d  <=>  pld_through >= d, d in {2.9, 3.3, 3.64, 3.8} Å
  S3  Miller index [1,0,0] / [0,1,0] / [0,0,1] -> parent pld_a / pld_b / pld_c; Δ = pld_through - parent;
      shares Δ > +0.3 and Δ < -0.3 Å; parent axis None counted apart. The index must refer to the relaxed
      parent's cell: the slab's two in-plane lattice vectors must be lattice vectors of the parent in
      that plane (checked here on every compared slab).
  Top 10 |Δ|: Δ > 0 -> "cage cut open"; Δ < 0 and a limiting-window atom is H or an O bonded to H ->
      "channel narrowed by surface terminations"; Δ < 0 otherwise -> "the bulk channel does not cross the
      slab". Limiting window: atoms whose surfaces lie within 0.3 Å of the nearest surface at the profile
      minimum of the slab's channel path, recomputed with the production settings.
"""

import json
import re
import sys
import warnings
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402

from atommks import ch4_config  # noqa: E402

W = provenance.WORKSPACE
DER = provenance.DERIVED
SLAB_DIR = W / "data" / "raw" / "slabs_likely_min_energy"
PARENT_DIR = W / "data" / "raw" / "relaxed_bulk_structures"
THRESHOLDS = (2.9, 3.3, 3.64, 3.8)  # Å: kinetic diameters of H2, CO2, N2, CH4 (spec §6.3b)
GAS = {2.9: "H2", 3.3: "CO2", 3.64: "N2", 3.8: "CH4"}
AXIS_OF = {"[1,0,0]": "a", "[0,1,0]": "b", "[0,0,1]": "c"}
DIFF = 0.3  # Å, spec §6.3b
WINDOW_TOL = 0.3  # Å, pre-registered


def parse(sid):
    m = re.match(r"zz_(.+?)ff-(\[[-0-9,]+\])", sid)
    return m.group(1), m.group(2)


def read(path):
    import ase.io

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = ase.io.read(path)
    a.pbc = True
    return a


def dist_row(x, name):
    x = pd.Series(x, dtype=float)
    n_missing = int(x.isna().sum())
    x = x.dropna()
    q = np.percentile(x, [0, 5, 25, 50, 75, 95, 100]) if len(x) else [np.nan] * 7
    return {"quantity": name, "n": int(len(x)), "missing": n_missing, "mean": round(float(x.mean()), 4),
            "sd": round(float(x.std(ddof=1)), 4), "min": round(q[0], 4), "p5": round(q[1], 4),
            "p25": round(q[2], 4), "median": round(q[3], 4), "p75": round(q[4], 4), "p95": round(q[5], 4),
            "max": round(q[6], 4)}


# --- S3 lattice check: are the slab's in-plane vectors lattice vectors of the parent in that plane? -------

def inplane_check(task):
    sid, fw, idx = task
    slab, par = read(SLAB_DIR / f"{sid}.cif"), read(PARENT_DIR / f"zz_{fw}ff.cif")
    Cs, Cp = np.asarray(slab.cell[:], float), np.asarray(par.cell[:], float)
    i = "abc".index(AXIS_OF[idx])
    j, k = [t for t in range(3) if t != i]
    # Gram matrices: slab in-plane (a_s, b_s) and the parent's in-plane lattice (a_j, a_k)
    Gs = Cs[:2] @ Cs[:2].T
    P = Cp[[j, k]]
    Gp = P @ P.T
    best = None
    for m in product(range(-3, 4), repeat=4):
        M = np.array(m, float).reshape(2, 2)
        d = abs(np.linalg.det(M))
        if d < 0.5:
            continue
        err = np.max(np.abs(M @ Gp @ M.T - Gs)) / np.max(np.abs(Gs))
        if best is None or err < best[0] - 1e-12 or (abs(err - best[0]) < 1e-12 and d < best[2]):
            best = (err, m, d)
    # Si areal density against the parent's: (n_Si per in-plane area) / (parent n_Si per volume) ~ thickness
    return {"id": sid, "framework": fw, "index": idx, "gram_rel_err": float(best[0]), "M": " ".join(map(str, best[1])),
            "supercell_det": int(round(best[2])), "in_plane_ok": bool(best[0] < 2e-3),
            "slab_a": round(float(np.linalg.norm(Cs[0])), 4), "slab_b": round(float(np.linalg.norm(Cs[1])), 4),
            "parent_inplane": f"{np.linalg.norm(P[0]):.4f} {np.linalg.norm(P[1]):.4f}"}


# --- Top-10: limiting window of the slab's channel ----------------------------------------------------

def window(task):
    """Recompute the slab's channel (production settings) and name the atoms at its narrowest point."""
    sid = task
    from ase.geometry import get_distances

    from atommks.bottleneck import RefineSettings, free_sphere_diameters
    from atommks.channel import widest_path
    from atommks.geometry import distance_field
    from atommks.slab import prepare_slab

    cfg = ch4_config.load()
    radii = cfg.radii
    atoms = read(SLAB_DIR / f"{sid}.cif")
    slab, info = prepare_slab(atoms, min_vacuum=cfg.min_vacuum, radii=radii)
    F, grid = distance_field(slab, cfg.h_production, radii=radii, r_cut=cfg.r_cut)
    p = free_sphere_diameters(slab, F, grid, radii=radii, r_cut=cfg.r_cut, tol=cfg.bisection_tol,
                              directions=[(0, 0, 1)], refine=cfg.pld_refine,
                              settings=RefineSettings.from_config(cfg))[0]
    path = widest_path(F, grid, 2, p, slab=info, settings=cfg.channel_settings())
    f = np.asarray(F)[tuple(path.idx.T)].astype(float)
    z = np.asarray(path.height, float)  # height of each path voxel along the normal, in the path's frame
    lo, hi = path.planes  # outer atom-centre planes in the same frame
    inside = (z >= lo) & (z <= hi)
    k = int(np.flatnonzero(inside)[np.argmin(f[inside])])
    x = path.xyz[k]
    sym = np.array(slab.get_chemical_symbols())
    _, d = get_distances(x[None, :], slab.positions, cell=slab.cell, pbc=True)
    surf = d[0] - np.array([radii[s] for s in sym])
    near = np.flatnonzero(surf <= surf.min() + WINDOW_TOL)
    # which O atoms carry an H (silanol): O-H distance below 1.2 Å
    o_h = set()
    hs = np.flatnonzero(sym == "H")
    if len(hs):
        _, dd = get_distances(slab.positions[hs], slab.positions, cell=slab.cell, pbc=True)
        for r in dd:
            o_h.update(int(j) for j in np.flatnonzero((r < 1.2) & (sym == "O")))
    term = [int(j) for j in near if sym[j] == "H" or int(j) in o_h]
    zmin = float(z[k])
    return {"id": sid, "pld_through_recomputed": round(float(p), 5), "F_min_path": round(float(f[k]), 4),
            "surface_distance_min_check": round(float(surf.min()), 4),
            "height_of_min_A": round(zmin - lo, 3), "thickness": round(info.thickness, 3),
            "dist_to_nearest_surface_plane_A": round(min(zmin - lo, hi - zmin), 3),
            "window_atoms": " ".join(f"{sym[j]}{j}" for j in near), "n_window_atoms": int(len(near)),
            "window_has_termination": bool(term), "termination_atoms": " ".join(f"{sym[j]}{j}" for j in term),
            "n_H_slab": int(len(hs)), "n_silanol_O": len(o_h)}


def component_extent(task):
    """Evidence for a positive Δ: in the PARENT, the components of {F >= r} at the slab's channel floor
    r = pld_through/2 - h (grid, production h). For components that do not wind along the slab's axis,
    the largest height extent along the slab normal (unwrapped through the periodic images). If it
    exceeds the slab thickness, a pore region that is finite along the axis in the bulk is taller than
    the slab, so both surfaces cut it open."""
    sid, fw, axis, pld_through = task
    from atommks.geometry import distance_field
    from atommks.percolation import periodic_components

    cfg = ch4_config.load()
    par = read(PARENT_DIR / f"zz_{fw}ff.cif")
    F, grid = distance_field(par, cfg.h_production, radii=cfg.radii, r_cut=cfg.r_cut)
    r = pld_through / 2 - grid.h
    labels, width, comp, pot, loops = periodic_components(F >= r, (True, True, True))
    i = "abc".index(axis)
    C = np.asarray(grid.cell, float)
    j, k = [t for t in range(3) if t != i]
    nrm = np.cross(C[j], C[k])
    nrm /= np.linalg.norm(nrm)
    n = np.array(F.shape)
    home = labels[1:-1, 1:-1, 1:-1]
    idx = np.argwhere(home > 0)
    L = home[tuple(idx.T)]
    frac = (idx + 0.5) / n - pot[L]  # a voxel of label L is the image, displaced by pot[L], of the reference copy
    z = (frac @ C) @ nrm
    cm = comp[L]
    winds = {int(c) for c, ds in loops.items() if any(d[i] != 0 for d in ds)}
    ext = pd.DataFrame({"c": cm, "z": z}).groupby("c")["z"].agg(lambda v: v.max() - v.min())
    nonw = ext[[c not in winds for c in ext.index]]
    return {"id": sid, "floor_r_A": round(r, 4), "parent_winds_along_axis_at_floor": bool(winds),
            "max_height_extent_nonwinding_A": round(float(nonw.max()), 3) if len(nonw) else None,
            "parent_period_normal_A": round(float(abs(C[i] @ nrm)), 3)}


def main():
    flags = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True) for a in sys.argv[1:] if a.startswith("--")}
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(args[0]) if args else DER / "slab_results_v1"
    out.mkdir(parents=True, exist_ok=True)
    head, state = provenance.check_tree(out, allow_dirty=bool(flags.get("--allow-dirty")))
    cfg = ch4_config.load()
    procs = int(flags.get("--procs", 3))

    s = pd.read_csv(DER / "slab_descriptors_v1" / "summary.csv")
    s["framework"], s["index"] = zip(*s["id"].map(parse))
    par = pd.read_csv(DER / "relaxed_bulk_descriptors_v1" / "summary.csv").set_index("id")
    n_fw = s["framework"].nunique()

    # S1 ------------------------------------------------------------------------------------------------
    s1 = pd.DataFrame([dist_row(s["thickness"], "thickness_A"), dist_row(s["pld_through"], "pld_through_A"),
                       dist_row(s["lcd_slab"], "lcd_slab_A"), dist_row(s["channel_length"], "channel_length_A"),
                       dist_row(s["channel_tortuosity"], "channel_tortuosity")])
    no_channel = int(s["pld_through"].isna().sum())
    s1.to_csv(out / "S1_distributions.csv", index=False)

    # S2 ------------------------------------------------------------------------------------------------
    s2 = []
    for d in THRESHOLDS:
        ok = s["pld_through"].fillna(0) >= d
        s2.append({"diameter_A": d, "molecule": GAS[d], "slabs_admitting": int(ok.sum()), "slabs": int(len(s)),
                   "share_slabs": round(float(ok.mean()), 4),
                   "frameworks_with_at_least_one": int(s.loc[ok, "framework"].nunique()), "frameworks": n_fw,
                   "frameworks_all_slabs_admit": int(s.assign(ok=ok).groupby("framework")["ok"].all().sum())})
    s2 = pd.DataFrame(s2)
    s2.to_csv(out / "S2_thresholds.csv", index=False)

    # S3 ------------------------------------------------------------------------------------------------
    comp = s[s["index"].isin(AXIS_OF)].copy()
    other = s[~s["index"].isin(AXIS_OF)]
    comp["parent_axis"] = comp["index"].map(AXIS_OF)
    comp["parent_pld_axis"] = [par.loc[f, f"pld_{a}"] for f, a in zip(comp["framework"], comp["parent_axis"])]
    comp["parent_pld"] = [par.loc[f, "pld"] for f in comp["framework"]]
    comp["parent_cell_length_axis"] = [float(par.loc[f, "cellpar"].split()["abc".index(a)])
                                       for f, a in zip(comp["framework"], comp["parent_axis"])]
    comp["delta"] = comp["pld_through"] - comp["parent_pld_axis"]
    with get_context("spawn").Pool(procs) as pool:
        lat = pd.DataFrame(pool.map(inplane_check, list(zip(comp["id"], comp["framework"], comp["index"]))))
    lat.to_csv(out / "s3_lattice_check.csv", index=False)
    comp = comp.merge(lat[["id", "in_plane_ok", "gram_rel_err", "supercell_det"]], on="id")
    cols = ["id", "framework", "index", "parent_axis", "pld_through", "parent_pld_axis", "parent_pld", "delta",
            "thickness", "parent_cell_length_axis", "channel_tortuosity", "padded", "c_tilt_deg", "in_plane_ok",
            "gram_rel_err", "supercell_det"]
    comp[cols].sort_values("delta").to_csv(out / "s3_pairs.csv", index=False)
    valid = comp[comp["in_plane_ok"] & comp["parent_pld_axis"].notna()]
    dd = valid["delta"]
    s3 = []
    for g, sub in [("all", valid)] + [(k, valid[valid["index"] == k]) for k in AXIS_OF]:
        x = sub["delta"]
        s3.append({"group": g, "compared": int(len(sub)), "frameworks": int(sub["framework"].nunique()),
                   "share_gt_+0.3": round(float((x > DIFF).mean()), 4), "n_gt_+0.3": int((x > DIFF).sum()),
                   "share_lt_-0.3": round(float((x < -DIFF).mean()), 4), "n_lt_-0.3": int((x < -DIFF).sum()),
                   "share_abs_gt_0.3": round(float((x.abs() > DIFF).mean()), 4),
                   **{k: v for k, v in dist_row(x, "delta").items() if k not in ("quantity", "n", "missing")}})
    s3 = pd.DataFrame(s3)
    s3.to_csv(out / "S3_slab_vs_parent.csv", index=False)
    s3_counts = {"axis_cut_slabs": int(len(comp)), "in_plane_check_failed": int((~comp["in_plane_ok"]).sum()),
                 "parent_axis_no_channel": int(comp["parent_pld_axis"].isna().sum()),
                 "parent_axis_no_channel_ids": list(comp.loc[comp["parent_pld_axis"].isna(), "id"]),
                 "compared": int(len(valid)), "other_normals": int(len(other)),
                 "other_normal_indices": other["index"].value_counts().to_dict()}

    # Top 10 |Δ| -----------------------------------------------------------------------------------------
    top = valid.reindex(dd.abs().sort_values(ascending=False).index[:10])
    with get_context("spawn").Pool(procs) as pool:
        win = pd.DataFrame(pool.map(window, list(top["id"])))
    top = top.merge(win, on="id")
    pos = top[top["delta"] > 0]
    with get_context("spawn").Pool(procs) as pool:
        ext = pd.DataFrame(pool.map(component_extent, list(zip(pos["id"], pos["framework"], pos["parent_axis"],
                                                                pos["pld_through"]))))
    top = top.merge(ext, on="id", how="left") if len(ext) else top
    top["cause"] = np.where(top["delta"] > 0, "cage cut open",
                            np.where(top["window_has_termination"], "channel narrowed by surface terminations",
                                     "the bulk channel does not cross the slab"))
    top[["id", "framework", "index", "pld_through", "pld_through_recomputed", "parent_pld_axis", "delta", "cause",
         "thickness_x", "parent_cell_length_axis", "height_of_min_A", "dist_to_nearest_surface_plane_A",
         "window_atoms", "window_has_termination", "termination_atoms", "F_min_path", "surface_distance_min_check",
         "floor_r_A", "parent_winds_along_axis_at_floor", "max_height_extent_nonwinding_A",
         "parent_period_normal_A"]].rename(
        columns={"thickness_x": "thickness"}).to_csv(out / "s3_top10.csv", index=False)

    # S4 ------------------------------------------------------------------------------------------------
    z = pd.read_csv(DER / "slab_zeopp_check_v1" / "slabs.csv")
    s4 = z.pivot(index="slab", columns="variant", values="pld_through").rename(
        columns={"H": "pld_through_H_1.20", "noH": "pld_through_H_removed"})
    s4["difference"] = s4["pld_through_H_removed"] - s4["pld_through_H_1.20"]
    s4 = s4.join(z[z["variant"] == "H"].set_index("slab")[["n_h", "tilted"]])
    s4.to_csv(out / "S4_hydrogen.csv")

    summary = {"S1": {"slabs": int(len(s)), "frameworks": int(n_fw), "no_through_channel": no_channel,
                      "padded": int(s["padded"].sum())},
               "S2": s2.to_dict("records"), "S3": s3.to_dict("records"), "S3_counts": s3_counts,
               "S3_top10_causes": top["cause"].value_counts().to_dict(),
               "S4": {"n": int(len(s4)), "max_abs_difference": float(s4["difference"].abs().max()),
                      "identical_1e-5": int((s4["difference"].abs() < 1e-5).sum())}}
    prov = provenance.record(__file__, cfg, head, state, git_describe=provenance.git("describe", "--tags", head),
                             command=" ".join(["uv run python", *sys.argv]),
                             inputs={k: provenance.sha256(DER / k) for k in
                                     ("slab_descriptors_v1/summary.csv", "relaxed_bulk_descriptors_v1/summary.csv",
                                      "slab_zeopp_check_v1/slabs.csv")})
    (out / "summary.json").write_text(json.dumps({"summary": summary, "provenance": prov}, indent=1, default=str) + "\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for name, t in (("S1", s1), ("S2", s2), ("S3", s3), ("S4", s4)):
        print(f"--- {name}\n{t.to_string()}")
    print(json.dumps(s3_counts, indent=1))
    print(top[["id", "delta", "cause", "height_of_min_A", "thickness_x", "window_atoms", "termination_atoms",
               "parent_winds_along_axis_at_floor", "max_height_extent_nonwinding_A", "parent_period_normal_A",
               "F_min_path", "surface_distance_min_check"]].to_string())


if __name__ == "__main__":
    main()
