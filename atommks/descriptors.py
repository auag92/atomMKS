"""One entry point for the Chapter 4 pore descriptors (Ch4 spec §4.5; queue item A3).

`describe(atoms, kind, h)` returns a JSON-serialisable dict. Every setting (radii, cut-off, grid
spacing, refinement, channel, probe radii, histogram bins) comes from config/ch4_validation.toml
(or the file named by ATOMMKS_CH4_CONFIG) unless passed in.

Keys (spec §4.5 table):

| Key | bulk | slab |
|---|---|---|
| `lcd` / `lcd_slab` | included-sphere diameter, refined off the grid (geometry.lcd) | 2 max F at a point between the outer atom-centre planes, refined (slab.lcd_slab, queue A1c); grid value in `lcd_slab_grid` |
| `pld_a`, `pld_b`, `pld_c`, `pld` | free-sphere diameters per axis, refined (bottleneck); `pld` = max | `pld_through` = PLD_c of the prepared slab cell, refined |
| `best_axis` | axis of the largest PLD_i (first of a tie within 1e-6 Å) | "c" |
| `accessible_fraction` | {"1.0", "1.5", "2.0"}: share of voxels with F >= r_probe in a component of {F >= r_probe} that winds | same, counted over the voxels between the outer planes |
| `distance_histogram` | histogram of 2F over voxels with F > 0, 0-20 Å in 0.2 Å, normalised to sum 1. **Not a pore-size distribution** (spec §3) | same, within the slab |
| `channel` | atommks.channel.bulk_channel along `best_axis` | atommks.channel.slab_channel (through c) |
| `thickness`, `vacuum_before`, `padded` | - | from slab.prepare_slab |
| `provenance` | h, radii, r_cut, package commit, config summary (with its SHA-256), input file SHA-256, structure SHA-256, library versions | same |

"No channel" is None (JSON null), never a number. Diameters and radii are in Å; profile values are
radii F (Å), not diameters. Surface area is left out (spec §4.5). Grid-only diameters, refinement
flags and per-stage timings are recorded beside the descriptors for diagnosis.

`flags` lists anything that makes a value suspect; it is empty for a clean run. One of them, "r_cut: ...",
means the distance field reached its cap (r_cut minus the largest radius, 10.65 Å by default), so the pore
is wider than the code can see and the diameters equal to twice the cap are lower bounds (`cap_flag`).
"""

import functools
import hashlib
import subprocess
import sys
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import ch4_config
from .bottleneck import RefineSettings, free_sphere_diameters
from .channel import AXES, bulk_channel, slab_channel
from .geometry import distance_field, lcd
from .percolation import periodic_components
from .slab import lcd_slab, prepare_slab, voxel_heights

PKG = Path(__file__).resolve().parents[1]
DIGITS = 5  # decimals kept for diameters (Å)
CAP_TOL = 1e-4  # Å: a diameter this close to twice the field's cap counts as capped (F is stored as float32)


@functools.cache
def package_commit():
    """(commit, dirty) of the atomMKS checkout this module was imported from, or (None, None)."""
    try:
        head = subprocess.run(["git", "-C", str(PKG), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=20).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(PKG), "status", "--porcelain"], capture_output=True, text=True,
                               timeout=20).stdout.strip()
        return (head or None), (bool(dirty) if head else None)
    except (OSError, subprocess.SubprocessError):
        return None, None


def structure_sha256(atoms):
    """SHA-256 of the parsed structure: symbols, cell (1e-6 Å) and wrapped fractional coordinates (1e-6)."""
    frac = np.round(atoms.get_scaled_positions(wrap=True) % 1.0, 6) % 1.0
    text = "|".join([" ".join(atoms.get_chemical_symbols()),
                     " ".join(f"{x:.6f}" for x in np.asarray(atoms.cell[:], float).ravel()),
                     " ".join(f"{x:.6f}" for x in frac.ravel())])
    return hashlib.sha256(text.encode()).hexdigest()


def accessible_fraction(F, pbc, r_probe, layers=None):
    """Share of voxels with F >= r_probe that lie in a periodic component of {F >= r_probe} that winds
    (along any lattice direction). `layers`: boolean mask over the third grid axis; count only there."""
    labels, width, comp, _, loops = periodic_components(F >= r_probe, pbc)
    home = labels[tuple(slice(w, w + k) for w, k in zip(width, F.shape))]
    wind = [c for c, ds in loops.items() if ds]
    acc = np.isin(comp[home], wind) & (home > 0)
    if layers is None:
        return float(acc.mean())
    return float(acc[:, :, layers].sum() / (F.shape[0] * F.shape[1] * int(np.count_nonzero(layers))))


def distance_histogram(F, edges, layers=None):
    """Histogram of 2F over voxels with F > 0 (in `layers` of the third axis, if given), normalised to sum 1
    over the bins; values beyond the last edge are counted in `overflow_fraction` (of all F > 0 voxels).
    This is the distance-value histogram of spec §3, not a pore-size distribution."""
    G = F if layers is None else F[:, :, layers]
    vals = 2.0 * G[G > 0].astype(np.float64)
    counts, _ = np.histogram(vals, bins=edges)
    total = int(counts.sum())
    frac = counts / total if total else counts.astype(float)
    return {"edges_A": [float(edges[0]), float(edges[-1])], "bin_A": float(edges[1] - edges[0]),
            "fractions": [float(f"{x:.6g}") for x in frac], "n_voxels": int(vals.size),
            "overflow_fraction": float(f"{(vals >= edges[-1]).sum() / max(vals.size, 1):.6g}")}


def cap_flag(atoms, radii, r_cut, largest):
    """The flag to raise when `largest`, the largest included-sphere diameter (Å), sits at the field's cap, else None.

    F is clamped at r_cut - max radius (geometry.PeriodicField.cap). A free-sphere diameter never exceeds the
    included-sphere diameter, so checking that one covers both, and a free-sphere diameter below the cap is
    still exact. In a slab, `largest` is lcd_slab: the vacuum may reach the cap without affecting any result.
    """
    cap = 2.0 * (r_cut - max(radii[s] for s in set(atoms.get_chemical_symbols())))
    if largest < cap - CAP_TOL:
        return None
    return (f"r_cut: distance field capped, diameters of {cap:.2f} Å are lower bounds "
            f"(r_cut_A = {r_cut:g}, raise it in the config)")


class _Timer:
    def __init__(self):
        self.cpu, self.wall = {}, {}

    @contextmanager
    def __call__(self, name):
        c, w = time.process_time(), time.perf_counter()
        yield
        self.cpu[name] = round(self.cpu.get(name, 0.0) + time.process_time() - c, 3)
        self.wall[name] = round(self.wall.get(name, 0.0) + time.perf_counter() - w, 3)


def _r(x, d=DIGITS):
    return None if x is None else round(float(x), d)


def _best_axis(plds):
    vals = [p for p in plds if p is not None]
    if not vals:
        return None
    top = max(vals)
    return next(i for i, p in enumerate(plds) if p is not None and p >= top - 1e-6)


def _clean(obj):
    """numpy scalars and arrays to plain Python, recursively."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def describe(atoms, kind="bulk", h=None, cfg=None, input_path=None, workers=None):
    """Pore descriptors of one structure (spec §4.5). kind: "bulk" or "slab". h: grid spacing (Å;
    default config h_production). input_path: the file `atoms` was read from (its SHA-256 is recorded).
    workers: KD-tree threads (default geometry.WORKERS, from ATOMMKS_WORKERS). Returns a JSON-ready dict.
    """
    if kind not in ("bulk", "slab"):
        raise ValueError(f"kind must be 'bulk' or 'slab', not {kind!r}")
    cfg = cfg or ch4_config.load()
    h = cfg.h_production if h is None else float(h)
    radii, r_cut = cfg.radii, cfg.r_cut
    wk = {} if workers is None else {"workers": workers}
    st = cfg.channel_settings()
    T = _Timer()
    out = {"kind": kind}
    flags = []
    c_total, w_total = time.process_time(), time.perf_counter()

    if kind == "bulk":
        with T("field"):
            F, grid = distance_field(atoms, h, radii=radii, r_cut=r_cut, **wk)
        with T("lcd"):
            L, _ = lcd(atoms, F, grid, radii=radii, r_cut=r_cut, **cfg.lcd_kwargs())
        with T("pld"):
            plds, info = free_sphere_diameters(atoms, F, grid, return_info=True, **wk, **cfg.pld_kwargs())
        best = _best_axis(plds)
        with T("channel"):
            ch = None if best is None else bulk_channel(atoms, F, grid, plds, info["grid"], best, radii=radii,
                                                        r_cut=r_cut, settings=st, workers=workers)
        layers = None
        finite = [p for p in plds if p is not None]
        out.update({"lcd": _r(L), "pld_a": _r(plds[0]), "pld_b": _r(plds[1]), "pld_c": _r(plds[2]),
                    "pld": _r(max(finite)) if finite else None, "best_axis": None if best is None else AXES[best],
                    "pld_grid": {AXES[i]: _r(v) for i, v in enumerate(info["grid"])}})
    else:
        with T("prepare"):
            slab, sinfo = prepare_slab(atoms, min_vacuum=cfg.min_vacuum, radii=radii)
        with T("field"):
            F, grid = distance_field(slab, h, radii=radii, r_cut=r_cut, **wk)
        with T("lcd"):  # refined like the bulk LCD, with the centre kept between the outer planes (queue A1c)
            L = lcd_slab(F, grid, sinfo, atoms=slab, radii=radii, r_cut=r_cut, refine=True, **cfg.lcd_kwargs())
            L_grid = lcd_slab(F, grid, sinfo)
        with T("pld"):  # = slab.pld_through(..., refine=cfg.pld_refine): direction c of the prepared cell
            p, info = free_sphere_diameters(slab, F, grid, radii=radii, r_cut=r_cut, tol=cfg.bisection_tol,
                                            directions=[(0, 0, 1)], refine=cfg.pld_refine,
                                            settings=RefineSettings.from_config(cfg), return_info=True, **wk)
        p = p[0]
        with T("channel"):
            ch = slab_channel(F, grid, p, sinfo, settings=st)
        z = voxel_heights(grid)
        layers = (z >= sinfo.lower_plane) & (z <= sinfo.upper_plane)
        out.update({"lcd_slab": _r(L), "lcd_slab_grid": _r(L_grid), "pld_through": _r(p),
                    "pld_through_grid": _r(info["grid"][0]),
                    "best_axis": "c", "thickness": _r(sinfo.thickness), "vacuum_before": _r(sinfo.free_vacuum_before),
                    "padded": sinfo.padded, "slab_info": {k: (_r(v) if isinstance(v, float) else v)
                                                          for k, v in sinfo.as_dict().items()}})
    capped = cap_flag(atoms, radii, r_cut, L)
    if capped:
        flags.append(capped)
    flags += list(info.get("flags", []))
    with T("accessible"):
        out["accessible_fraction"] = {f"{r:.1f}": round(accessible_fraction(F, grid.pbc, r, layers), 6)
                                      for r in cfg.probe_radii}
    with T("histogram"):
        out["distance_histogram"] = distance_histogram(F, cfg.histogram_edges, layers)
    out["channel"] = ch
    if ch is not None and not ch.get("check_ok", False):
        flags.append("channel: " + ch.get("failed", "|2 min(profile) - PLD| > 2h"))
    if ch is not None and ch.get("transverse_mismatch_frac", 0) > 1e-9:
        flags.append("channel: open path (closed loop not found)")
    out["flags"] = flags

    commit, dirty = package_commit()
    out["structure"] = {"n_atoms": len(atoms), "formula": atoms.get_chemical_formula(),
                        "cellpar": [round(float(x), 6) for x in atoms.cell.cellpar()],
                        "volume_A3": round(float(abs(np.linalg.det(np.asarray(atoms.cell[:], float)))), 4),
                        "grid_n": list(grid.n)}
    out["provenance"] = {
        "h_A": h, "radii_A": radii, "r_cut_A": r_cut, "package": "atommks", "package_version": version("atommks"),
        "package_commit": commit, "package_dirty": dirty, "config": cfg.summary(),
        "input_path": None if input_path is None else str(input_path),
        "input_sha256": None if input_path is None else hashlib.sha256(Path(input_path).read_bytes()).hexdigest(),
        "structure_sha256": structure_sha256(atoms),
        "versions": {m: version(m) for m in ("numpy", "scipy", "ase")} | {"python": sys.version.split()[0]}}
    T.cpu["total"] = round(time.process_time() - c_total, 3)
    T.wall["total"] = round(time.perf_counter() - w_total, 3)
    out["timing_cpu_s"], out["timing_wall_s"] = T.cpu, T.wall
    return _clean(out)
