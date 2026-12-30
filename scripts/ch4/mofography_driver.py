"""Runs INSIDE the mofography container (code/third_party/mofography/Dockerfile); started by
scripts/ch4/mofography_reference.py, one framework per call:

    python /drv/mofography_driver.py /in/<FW>.cif /out/<FW>.json '<settings JSON>'

Settings (all from config/ch4_validation.toml, passed by the host script): radii per element,
[mofography] spacing and segmentation arguments.

Steps, using only mofography's documented default path (docs/choosing_functions.qmd:23,
"dgrid_from_atoms_rust -> do_periodic_segmentation_rust -> get_pore_dia_mgr_winding"):
  1. dgrid = dgrid_from_atoms_rust(atoms, spacing, radii=<per-atom array from the config>).
     docs/dgrid_methods.qmd:262: "Use the Rust backend (`dgrid_from_atoms_rust`) instead. Its MIC
     path uses a 7-image rule on skewed cells plus an exact 27-image refinement of the voxels it
     cannot certify, so it is correct for all cell types."
  2. results = do_periodic_segmentation_rust(dgrid, atoms, ...) with exactly the arguments that
     get_pore_dia_mgr_winding uses when it segments by itself (winding_percolation.py:1344-1355).
  3. lcd, pld, lis = get_pore_dia_mgr_winding(atoms, dgrid, kwargs, results=results).
  4. Per axis (x, y, z = lattice a, b, c: the grid is in fractional coordinates): the largest
     candidate radius at which percolation_all_axes_winding reports a winding cluster along that
     axis (binary search over the same candidate radii find_pore_limiting_radius_winding uses,
     which are the pocket and window radii of the pore graph), and whether the axis winds at the
     smallest threshold (mask_thickness): the channel / no-channel verdict.
"""

import json
import sys
import time
import traceback

import numpy as np


def axis_limits(results, mask_thickness, include_dangling, expand_components):
    from mofography.winding_percolation import (
        _gather_threshold_candidates,
        build_base_region_labels_from_results,
        make_directed_graph_from_segmentation_results,
        percolation_all_axes_winding,
    )

    graph = make_directed_graph_from_segmentation_results(results)
    base = build_base_region_labels_from_results(results)
    cands = [c for c in _gather_threshold_candidates(graph) if c >= mask_thickness]

    def winds(t):
        clusters, _, _ = percolation_all_axes_winding(results, t, graph=graph, base_region_labels=base,
                                                      include_dangling=include_dangling,
                                                      expand_components=expand_components)
        return {ax: bool(clusters[ax]) for ax in "xyz"}

    at_min = winds(mask_thickness)
    plr = {}
    for ax in "xyz":
        lo, hi, best = 0, len(cands) - 1, None
        while lo <= hi:  # percolation along an axis can only be lost as the threshold rises
            mid = (lo + hi) // 2
            if winds(cands[mid])[ax]:
                best, lo = cands[mid], mid + 1
            else:
                hi = mid - 1
        plr[ax] = best
    return at_min, plr, len(cands), graph.number_of_nodes(), graph.number_of_edges()


def main():
    cif, out, settings = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
    import ase.io
    import mofography as mgr

    rec = {"cif": cif, "settings": settings}
    t0 = time.perf_counter()
    try:
        atoms = ase.io.read(cif)
        sym = atoms.get_chemical_symbols()
        radii = np.array([settings["radii_A"][s] for s in sym], dtype=float)  # KeyError: no default
        rec.update(n_atoms=len(atoms), cellpar=[round(float(x), 6) for x in atoms.cell.cellpar()],
                   radii_used={s: settings["radii_A"][s] for s in sorted(set(sym))})
        sp = settings["spacing_A"]
        dgrid = mgr.dgrid_from_atoms_rust(atoms, spacing=sp, radii=radii).astype(np.float32)
        t1 = time.perf_counter()
        imax = np.unravel_index(int(np.argmax(dgrid)), dgrid.shape)
        rec.update(grid_shape=list(dgrid.shape),
                   grid_step_A=[round(float(L) / (n - 1), 6) for L, n in zip(atoms.cell.cellpar()[:3], dgrid.shape)],
                   dgrid_max=float(dgrid.max()), dgrid_argmax_frac=[round(-0.5 + i / (n - 1), 6) for i, n in zip(imax, dgrid.shape)],
                   time_dgrid_s=round(t1 - t0, 2))
        kw = dict(spacing=sp, mask_thickness=settings["mask_thickness_A"], h=settings["h_A"],
                  threshold_abs=settings["threshold_abs_A"], min_distance=settings["min_distance_A"],
                  extra_padding=settings["extra_padding_A"])
        results = mgr.do_periodic_segmentation_rust(
            dgrid, atoms, mask_thickness=kw["mask_thickness"], h=kw["h"], spacing=sp, return_dgrid=True,
            threshold_abs=kw["threshold_abs"], min_distance=kw["min_distance"], return_padded_regions=True,
            extra_padding=kw["extra_padding"])
        t2 = time.perf_counter()
        lcd, pld, lis, _ = mgr.get_pore_dia_mgr_winding(
            atoms, dgrid=dgrid, kwargs=kw, results=results,
            include_dangling=settings["include_dangling"], expand_components=settings["expand_components"])
        t3 = time.perf_counter()
        at_min, plr, n_cand, n_nodes, n_edges = axis_limits(
            results, settings["mask_thickness_A"], settings["include_dangling"], settings["expand_components"])
        t4 = time.perf_counter()
        rec.update(lcd=float(lcd), pld=float(pld), lis=float(lis),
                   pld_axis={ax: (None if v is None else 2.0 * float(v)) for ax, v in plr.items()},
                   winds_at_mask_thickness=at_min, n_threshold_candidates=n_cand,
                   graph_nodes=n_nodes, graph_edges=n_edges,
                   time_segmentation_s=round(t2 - t1, 2), time_pore_dia_s=round(t3 - t2, 2),
                   time_axes_s=round(t4 - t3, 2), error="")
    except Exception as exc:  # recorded, not hidden: the host script counts these as failures
        rec.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-3000:])
    rec["time_total_s"] = round(time.perf_counter() - t0, 2)
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)


if __name__ == "__main__":
    main()
