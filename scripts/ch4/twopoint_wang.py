"""Item M3 of the MKS work order (notes/mks_two_point_work_order.md §5.6, §6.4, as amended 6 Dec 2026):
grid measures and two-point statistics of pore space for the 4,194 Wang structures, with every structure's
distance field and grid kept.

Run from code/atomMKS (or a clean worktree of it), detached from the editor, logged and resumable:
    VIRTUAL_ENV= uv run python scripts/ch4/twopoint_wang.py --h=0.1 [OUT] [--procs=4] [--max-tasks=20]
        [--densest=20] ["--only=ID;ID"] [--allow-dirty] [--no-assemble] [--assemble-only] [--readme-only]
Default OUT: <workspace>/data/derived/wang_twopoint_v1 (h = 0.1 Å) or .../wang_twopoint_v1/h0.2 (h = 0.2 Å).
An OUT inside data/derived/ needs a clean atomMKS tree (tracked files) and at least 70 GB free disk.

Reads the Wang structures (`structure_readers.list_wang()`, `read()`) and, from
data/derived/wang_descriptors_v1/summary.csv, the columns `id`, `cellpar` (scheduling only),
`channel_winding_vector` (the channel direction of §5.5) and `flags` (the open-path flag of h8117607).
At assembly, for the voxel-count check only, it reads `structure.grid_n`, `provenance.h_A` and the config
SHA-256 from each stored descriptor JSON (data/derived/wang_descriptors_v1/json/<id>.json). Nothing else:
no file holding a diffusion or adsorption value is opened (work order §3 rule 1).

Per structure (worker process, one thread):
  F, grid = geometry.distance_field(atoms, h, Chapter 4 radii and r_cut)   (config/ch4_validation.toml)
  u = twopoint.channel_direction(channel_winding_vector, grid.cell)
  features = twopoint.two_point_features(F, grid, u, TwoPointSettings.load())   (config/mks_twopoint.toml)
and writes, each atomically (temporary name, then rename), first
  fields/<id>.npy    F exactly as computed: float32, C order, shape (n1, n2, n3)
then
  parts/<id>.npz     the features, the grid (cell, n, h), u, the field file's SHA-256, timings, peak RSS.
A structure whose two files exist is skipped on restart. Failures go to failures/<id>.json and are retried.

Assembly (after every structure is done), in the row order of ids.txt (list_wang() file order; join any other
table BY ID, never by position): ids.txt, phi.npy (n x 17), area.npy (n x 17), radial.npy (n x 17 x 60),
axial.npy (n x 17 x 30 x 25), scalar_mean.npy (n), scalar_radial.npy (n x 60), scalar_axial.npy (n x 30 x 25),
radial_weight.npy (n x 60), axial_weight.npy (n x 30 x 25), u.npy (n x 3), levels.npy (17), grids.csv,
per_structure.csv, checks.json, run.json (SHA-256 of every assembled file), README.md. Every field file's
SHA-256 is re-verified against the one recorded when it was written.

Checks (checks.json): no NaN or inf; phi non-increasing in t; area >= 0; empty levels have zero maps and area;
node values within the bounds of an autocorrelation (levels: [max(0, 2 phi - 1), phi]; scalar: [0, mean g]);
radial node 0 within the span of the lag values it averages (on the reload sample); smallest node weight > 0;
h8117607 flagged; voxel counts against n_i = ceil(|a_i| / h) and (h = 0.1) the stored descriptors; the
reload check (20 seeded structures recomputed from fields/<id>.npy and grids.csv); 3 seeded structures
recomputed from the CIF (field and features).
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["ATOMMKS_WORKERS"] = "1"

import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import resource  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from importlib.metadata import version  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402
import structure_readers as R  # noqa: E402

from atommks import ch4_config  # noqa: E402
from atommks import geometry, measures, percolation, twopoint  # noqa: E402
from atommks.geometry import Grid, distance_field  # noqa: E402
from atommks.measures import level_mask  # noqa: E402
from atommks.twopoint import TwoPointSettings, autocorrelation, channel_direction, two_point_features  # noqa: E402

SUMMARY = provenance.DERIVED / "wang_descriptors_v1" / "summary.csv"
DESCRIPTOR_JSON = provenance.DERIVED / "wang_descriptors_v1" / "json"
MIN_FREE_GB = 70.0      # work order §6.4: stop before a run if less is free
GUARD_FREE_GB = 40.0    # during a run: stop submitting if free space falls below this (shared machine)
RELOAD_N, RELOAD_SEED = 20, 20261206
CIF_N, CIF_SEED = 3, 20261207
OPEN_PATH_FLAG = "channel: open path (closed loop not found)"
FLAG_TEXT = "open channel path in the stored descriptors (closed loop not found): channel direction less certain"
CELL_COLS = [f"a{i}_{x}" for i in (1, 2, 3) for x in "xyz"]
ARRAYS = ["phi", "area", "radial", "axial", "scalar_mean", "scalar_radial", "scalar_axial", "radial_weight",
          "axial_weight", "u"]
MODULES = (geometry, measures, percolation, twopoint, ch4_config)


# --- small helpers ----------------------------------------------------------------------------------------

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(out, msg):
    line = f"{now()} {msg}"
    print(line, flush=True)
    with open(Path(out) / "run.log", "a") as f:
        f.write(line + "\n")


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def sha256_file(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def source_hashes():
    """SHA-256 of the atommks sources this process imported, and of this script."""
    out = {m.__name__: sha256_file(m.__file__) for m in MODULES}
    out["script"] = sha256_file(__file__)
    return out


def atomic_save_npy(path, arr):
    tmp = path.with_name("." + path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr, allow_pickle=False)
    os.replace(tmp, path)


def atomic_write_text(path, text):
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def default_out(h):
    base = provenance.DERIVED / "wang_twopoint_v1"
    return base if abs(h - 0.1) < 1e-12 else base / f"h{h:g}"


def tree_state():
    """(commit, clean): clean means no modified tracked file (`git status --porcelain --untracked-files=no`)."""
    head = provenance.git("rev-parse", "HEAD")
    modified = provenance.git("status", "--porcelain", "--untracked-files=no")
    return head, not modified, modified


# --- inputs -----------------------------------------------------------------------------------------------

def wang_inputs():
    """[(id, path, reader, winding (3 ints), flag, voxels_per_A3_at_0.1)] in list_wang() order."""
    with open(SUMMARY) as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    out = []
    for sid, path, reader in R.list_wang():
        r = rows[sid]
        w = tuple(int(x) for x in r["channel_winding_vector"].split())
        flag = FLAG_TEXT if OPEN_PATH_FLAG in (r["flags"] or "") else ""
        a, b, c, al, be, ga = (float(x) for x in r["cellpar"].split())
        vol = a * b * c * math.sqrt(max(0.0, 1 - sum(math.cos(math.radians(x)) ** 2 for x in (al, be, ga))
                                        + 2 * math.prod(math.cos(math.radians(x)) for x in (al, be, ga))))
        dens = math.prod(math.ceil(x / 0.1) for x in (a, b, c)) / vol
        out.append((sid, str(path), reader, w, flag, dens))
    return out


# --- one structure ----------------------------------------------------------------------------------------

_SOURCES = None


def _init_worker():
    global _SOURCES
    _SOURCES = source_hashes()


def compute(atoms, h, winding, cfg=None, settings=None):
    """(F, grid, u, features, seconds for the field) for one structure: the whole M3 recipe."""
    cfg = cfg or ch4_config.load()
    settings = settings or TwoPointSettings.load()
    t0 = time.perf_counter()
    F, grid = distance_field(atoms, h, radii=cfg.radii, r_cut=cfg.r_cut, workers=1)
    t_field = time.perf_counter() - t0
    u = channel_direction(winding, grid.cell)
    feats = two_point_features(F, grid, u, settings)
    return F, grid, u, feats, t_field


def work(task):
    """One structure, in a worker process. Returns a small dict (status, timings, source hashes)."""
    sid, path, reader, winding, flag, h, out = task
    out = Path(out)
    t0 = time.perf_counter()
    try:
        cfg, settings = ch4_config.load(), TwoPointSettings.load()
        atoms, _meta = R.read(path, reader)
        F, grid, u, feats, t_field = compute(atoms, h, winding, cfg, settings)
        t1 = time.perf_counter()
        fpath = out / "fields" / f"{sid}.npy"
        atomic_save_npy(fpath, F)
        fsha, fbytes = sha256_file(fpath), fpath.stat().st_size
        timing = {"field": round(t_field, 4), **feats["timing_s"]}
        meta = {"id": sid, "flag": flag, "n_atoms": len(atoms), "h": float(h), "n": [int(x) for x in grid.n],
                "winding": list(winding), "field_sha256": fsha, "field_bytes": int(fbytes),
                "n_empty_levels": feats["n_empty_levels"], "radial_weight_min": feats["radial_weight_min"],
                "axial_weight_min": feats["axial_weight_min"], "n_voxels": feats["n_voxels"],
                "volume_A3": float(abs(np.linalg.det(grid.cell))),
                "mks_twopoint_sha256": settings.sha256, "ch4_config_sha256": cfg.sha256,
                "sources": _SOURCES or source_hashes(), "pid": os.getpid(), "date_utc": now()}
        arrays = {k: np.asarray(feats[k]) for k in ARRAYS if k != "u"}
        arrays |= {"u": np.asarray(u, dtype=np.float64), "levels": feats["levels"],
                   "empty_levels": feats["empty_levels"], "cell": np.asarray(grid.cell, dtype=np.float64),
                   "n": np.asarray(grid.n, dtype=np.int64)}
        timing["write"] = round(time.perf_counter() - t1, 4)
        timing["total"] = round(time.perf_counter() - t0, 4)
        meta["timing_s"] = timing
        meta["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        ppath = out / "parts" / f"{sid}.npz"
        tmp = ppath.with_name("." + ppath.name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, meta=np.array(json.dumps(meta)), **arrays)
        os.replace(tmp, ppath)
        fail = out / "failures" / f"{sid}.json"
        if fail.exists():
            fail.unlink()
        return {"id": sid, "status": "ok", "seconds": time.perf_counter() - t0, "timing": timing,
                "peak_rss_mb": meta["peak_rss_mb"], "n_voxels": meta["n_voxels"], "sources": meta["sources"]}
    except Exception as e:  # recorded, retried on the next run
        atomic_write_text(out / "failures" / f"{sid}.json",
                          json.dumps({"id": sid, "file": path, "error": f"{type(e).__name__}: {e}",
                                      "traceback": traceback.format_exc()}, indent=1) + "\n")
        return {"id": sid, "status": "failed", "seconds": time.perf_counter() - t0,
                "error": f"{type(e).__name__}: {e}", "sources": _SOURCES}


def is_done(out, sid):
    return (out / "parts" / f"{sid}.npz").exists() and (out / "fields" / f"{sid}.npy").exists()


def load_part(out, sid):
    with np.load(out / "parts" / f"{sid}.npz", allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


# --- the run ----------------------------------------------------------------------------------------------

def run(out, h, inputs, procs, max_tasks):
    """Compute every structure not yet done. Returns True if all are done."""
    todo = [x for x in inputs if not is_done(out, x[0])]
    todo.sort(key=lambda x: -x[5])  # most voxels per Å^3 first: the costliest start first
    log(out, f"run: {len(inputs)} inputs, {len(inputs) - len(todo)} already done, {len(todo)} to do; "
             f"procs={procs} max_tasks={max_tasks}; free {free_gb(out):.1f} GB")
    if not todo:
        return True
    ref = source_hashes()
    ctx = mp.get_context("spawn")
    t_start = time.perf_counter()
    n_ok = n_fail = 0
    stop = None
    with ProcessPoolExecutor(max_workers=procs, mp_context=ctx, initializer=_init_worker,
                             max_tasks_per_child=max_tasks) as pool:
        queue = list(todo)
        running = set()
        while queue or running:
            while queue and len(running) < procs and stop is None:
                if free_gb(out) < GUARD_FREE_GB:
                    stop = f"free disk below {GUARD_FREE_GB} GB"
                    break
                sid, path, reader, w, flag, _ = queue.pop(0)
                running.add(pool.submit(work, (sid, path, reader, w, flag, h, str(out))))
            if not running:
                break
            done, running = wait(running, return_when=FIRST_COMPLETED)
            for fut in done:
                try:
                    r = fut.result()
                except Exception as e:  # a worker process died (e.g. killed for memory): stop; a rerun resumes
                    n_fail += 1
                    stop = f"worker process failed: {type(e).__name__}: {e}"
                    log(out, f"FAILED (worker process): {type(e).__name__}: {e}")
                    continue
                if r.get("sources") and r["sources"] != ref:
                    stop = f"source files changed under the run (structure {r['id']}): {r['sources']} != {ref}"
                if r["status"] == "ok":
                    n_ok += 1
                    tm = r["timing"]
                    log(out, f"ok {r['id']} {r['n_voxels'] / 1e6:.2f}M vox {r['seconds']:.1f}s "
                             f"(field {tm['field']:.1f}, ac {tm['autocorrelation']:.1f}, rad {tm['radial']:.1f}, "
                             f"ax {tm['axial']:.1f}, write {tm['write']:.1f}) rss {r['peak_rss_mb']:.0f}MB "
                             f"[{n_ok + n_fail}/{len(todo)}, {time.perf_counter() - t_start:.0f}s]")
                else:
                    n_fail += 1
                    log(out, f"FAILED {r['id']}: {r['error']}")
            if stop is not None:
                queue.clear()
        if stop is not None:
            log(out, f"STOP: {stop}; waiting for running structures to finish")
    wall = time.perf_counter() - t_start
    log(out, f"run ended: {n_ok} ok, {n_fail} failed, wall {wall:.0f}s; free {free_gb(out):.1f} GB"
             + (f"; stopped: {stop}" if stop else ""))
    with open(out / "invocations.jsonl", "a") as f:
        f.write(json.dumps({"ended_utc": now(), "wall_s": round(wall, 1), "ok": n_ok, "failed": n_fail,
                            "procs": procs, "max_tasks": max_tasks, "stopped": stop,
                            "git_head": tree_state()[0]}) + "\n")
    return stop is None and n_fail == 0 and all(is_done(out, x[0]) for x in inputs)


# --- assembly and checks ----------------------------------------------------------------------------------

def grid_from_row(row):
    """The Grid of one grids.csv row (exact: the cell components are written with repr)."""
    cell = np.array([float(row[k]) for k in CELL_COLS], dtype=np.float64).reshape(3, 3)
    n = (int(row["n1"]), int(row["n2"]), int(row["n3"]))
    return Grid(cell, n, float(row["h"]), (True, True, True), abs(np.linalg.det(cell)) / np.prod(n))


def max_diff(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def compare_features(stored, feats):
    """Largest absolute difference per stored array, and whether every array is bit-identical."""
    diffs, identical = {}, True
    for k in ARRAYS:
        if k == "u":
            continue
        a, b = np.asarray(stored[k]), np.asarray(feats[k])
        diffs[k] = max_diff(a, b)
        identical &= bool(a.shape == b.shape and np.array_equal(a, b))
    return diffs, identical


def node0_span(F, grid, phi, radial, levels, dr):
    """Radial node 0 is a hat-weighted mean of A over the lags with |r| < dr: check it lies within the span of
    those A values (brute-force lag search, independent of twopoint's enumerator). Returns the worst excess."""
    C = np.asarray(grid.cell, dtype=np.float64)
    n = np.asarray(grid.n)
    G = np.linalg.inv(C)
    kmax = [int(math.ceil(dr * n[i] * np.linalg.norm(G[:, i]))) + 1 for i in range(3)]
    K = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in kmax], indexing="ij"), -1).reshape(-1, 3)
    r = K @ (C / n[:, None])
    K = K[np.einsum("ij,ij->i", r, r) < dr * dr]
    flat = (np.mod(K[:, 0], n[0]) * n[1] + np.mod(K[:, 1], n[1])) * n[2] + np.mod(K[:, 2], n[2])
    worst, n_lags = 0.0, len(K)
    for i, t in enumerate(levels):
        if phi[i] == 0:
            continue
        a = autocorrelation(level_mask(F, t)).ravel()[flat]
        worst = max(worst, float(a.min() - radial[i, 0]), float(radial[i, 0] - a.max()))
    return worst, n_lags


def assemble(out, h, inputs, wall_run_s):
    t0 = time.perf_counter()
    cfg, settings = ch4_config.load(), TwoPointSettings.load()
    ids = [x[0] for x in inputs]
    n = len(ids)
    log(out, f"assemble: {n} structures")
    L = len(settings.levels)
    shapes = {"phi": (L,), "area": (L,), "radial": (L, settings.radial_n),
              "axial": (L, settings.axial_n_par, settings.axial_n_perp), "scalar_mean": (),
              "scalar_radial": (settings.radial_n,), "scalar_axial": (settings.axial_n_par, settings.axial_n_perp),
              "radial_weight": (settings.radial_n,), "axial_weight": (settings.axial_n_par, settings.axial_n_perp),
              "u": (3,)}
    A = {k: np.zeros((n,) + s) for k, s in shapes.items()}
    empty = np.zeros((n, L), dtype=bool)
    grid_rows, per_rows, metas = [], [], {}
    sha_mismatch, sources_seen, levels_ref = [], set(), None
    for j, sid in enumerate(ids):
        d = load_part(out, sid)
        m = d["meta"]
        metas[sid] = m
        for k in shapes:
            A[k][j] = d[k]
        empty[j] = d["empty_levels"]
        if levels_ref is None:
            levels_ref = d["levels"]
        assert np.array_equal(d["levels"], levels_ref)
        fpath = out / "fields" / f"{sid}.npy"
        fsha = sha256_file(fpath)
        if fsha != m["field_sha256"]:
            sha_mismatch.append(sid)
        sources_seen.add(json.dumps(m["sources"], sort_keys=True))
        cell = d["cell"]
        grid_rows.append({"id": sid, "n1": int(d["n"][0]), "n2": int(d["n"][1]), "n3": int(d["n"][2]),
                          "h": repr(float(m["h"])),
                          **{c: repr(float(v)) for c, v in zip(CELL_COLS, cell.ravel(), strict=True)},
                          "field_sha256": fsha})
        tm = m["timing_s"]
        per_rows.append({"id": sid, "flag": m["flag"], "n_atoms": m["n_atoms"], "n1": int(d["n"][0]),
                         "n2": int(d["n"][1]), "n3": int(d["n"][2]), "n_voxels": m["n_voxels"],
                         "volume_A3": round(m["volume_A3"], 6),
                         "voxels_per_A3": round(m["n_voxels"] / m["volume_A3"], 3),
                         "winding_vector": " ".join(map(str, m["winding"])),
                         "n_empty_levels": m["n_empty_levels"], "radial_weight_min": m["radial_weight_min"],
                         "axial_weight_min": m["axial_weight_min"],
                         **{f"s_{k}": tm[k] for k in ("field", "measures", "autocorrelation", "radial", "axial",
                                                      "write", "total")},
                         "peak_rss_mb": m["peak_rss_mb"], "field_bytes": m["field_bytes"]})
        if (j + 1) % 500 == 0:
            log(out, f"assemble: read {j + 1}/{n} parts (field checksums verified)")

    # write the arrays and tables
    (out / "ids.txt").write_text("".join(i + "\n" for i in ids))
    files = ["ids.txt"]
    for k, arr in A.items():
        atomic_save_npy(out / f"{k}.npy", arr)
        files.append(f"{k}.npy")
    atomic_save_npy(out / "levels.npy", np.asarray(levels_ref, dtype=np.float64))
    files.append("levels.npy")
    for name, rows in (("grids.csv", grid_rows), ("per_structure.csv", per_rows)):
        with open(out / name, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        files.append(name)
    log(out, "assemble: arrays written; checks")

    checks = run_checks(out, h, inputs, A, empty, metas, grid_rows, settings, cfg)
    checks["field_sha256_reverified"] = {"n": n, "mismatches": sha_mismatch, "pass": not sha_mismatch}
    checks["sources_consistent"] = {"n_distinct_source_sets": len(sources_seen), "pass": len(sources_seen) == 1}
    checks["all_pass"] = all(v.get("pass", True) for v in checks.values() if isinstance(v, dict))
    atomic_write_text(out / "checks.json", json.dumps(checks, indent=1) + "\n")
    files.append("checks.json")

    # provenance
    head, clean, modified = tree_state()
    commits = sorted({json.loads(x).get("git_head", "") for x in _lines(out / "invocations.jsonl")})
    field_bytes = sum(m["field_bytes"] for m in metas.values())
    run_walls = [json.loads(x) for x in _lines(out / "invocations.jsonl")]
    run_info = {
        "item": "M3, notes/mks_two_point_work_order.md §6.4 (amended 2026-12-06)",
        "script": "code/atomMKS/scripts/ch4/twopoint_wang.py", "date_utc": now(), "h_A": h,
        "n_structures": n, "ids_order": "list_wang() file order (ids.txt); join by id, never by position",
        "atommks_commit_at_assembly": head, "atommks_tree_clean_tracked": clean, "atommks_modified": modified,
        "atommks_commits_of_runs": commits,
        "git_branch": provenance.git("rev-parse", "--abbrev-ref", "HEAD"),
        "mks_twopoint_config": {"path": settings.path, "sha256": settings.sha256},
        "ch4_config": {"path": str(cfg.path), "sha256": cfg.sha256, "radii_A": cfg.radii, "r_cut_A": cfg.r_cut},
        "inputs": {"summary_csv": str(SUMMARY.relative_to(provenance.WORKSPACE)),
                   "summary_csv_sha256": sha256_file(SUMMARY),
                   "columns_read": ["id", "cellpar (scheduling)", "channel_winding_vector", "flags"],
                   "structures": str(R.WANG_DIR.relative_to(provenance.WORKSPACE)),
                   "descriptor_json_fields_read_for_checks": ["structure.grid_n", "provenance.h_A",
                                                              "provenance.config.config_sha256"]},
        "sources_sha256": json.loads(next(iter(sources_seen))) if len(sources_seen) == 1 else sorted(sources_seen),
        "versions": {p: version(p) for p in ("numpy", "scipy", "ase", "atommks")}
                    | {"python": sys.version.split()[0], "platform": platform.platform()},
        "wall_s": {"runs": [r["wall_s"] for r in run_walls], "runs_total": round(sum(r["wall_s"] for r in run_walls), 1),
                   "assembly_and_checks": None, "per_structure_total_sum": round(sum(r["s_total"] for r in per_rows), 1)},
        "invocations": run_walls,
        "disk": {"fields_bytes": int(field_bytes), "fields_GB": round(field_bytes / 1e9, 3)},
        "checks_all_pass": checks["all_pass"],
    }
    run_info["wall_s"]["assembly_and_checks"] = round(time.perf_counter() - t0, 1)
    run_info["sha256"] = {f: sha256_file(out / f) for f in files}
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file() and "h0.2" not in p.relative_to(out).parts)
    run_info["disk"]["folder_bytes"] = int(total)
    run_info["disk"]["folder_GB"] = round(total / 1e9, 3)
    atomic_write_text(out / "run.json", json.dumps(run_info, indent=1) + "\n")
    write_readme(out, h, run_info, checks, per_rows)
    log(out, f"assemble done: all checks pass = {checks['all_pass']}; {time.perf_counter() - t0:.0f}s")
    return checks["all_pass"]


def _lines(path):
    return [x for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def run_checks(out, h, inputs, A, empty, metas, grid_rows, settings, cfg):
    ids = [x[0] for x in inputs]
    levels = np.asarray(settings.levels)
    phi, area = A["phi"], A["area"]
    c = {}
    finite = {k: int(np.count_nonzero(~np.isfinite(v))) for k, v in A.items()}
    c["finite"] = {"non_finite_counts": finite, "pass": not any(finite.values())}
    dphi = np.diff(phi, axis=1)
    c["phi_non_increasing"] = {"n_violations": int(np.count_nonzero(dphi > 0)),
                               "largest_increase": float(max(0.0, dphi.max())), "pass": bool(np.all(dphi <= 0))}
    c["area_non_negative"] = {"min": float(area.min()), "pass": bool(area.min() >= 0)}
    c["phi_in_unit_interval"] = {"min": float(phi.min()), "max": float(phi.max()),
                                 "pass": bool(phi.min() >= 0 and phi.max() <= 1)}
    emp = phi == 0
    zero_maps = bool(np.all(A["radial"][emp] == 0) and np.all(A["axial"][emp] == 0) and np.all(area[emp] == 0))
    c["empty_levels_zero"] = {"n_empty_level_structure_pairs": int(emp.sum()),
                              "empty_flag_equals_phi_zero": bool(np.array_equal(emp, empty)),
                              "per_level_empty_counts": {f"{t:g}": int(emp[:, i].sum()) for i, t in enumerate(levels)},
                              "maps_and_area_zero": zero_maps, "pass": zero_maps and bool(np.array_equal(emp, empty))}
    filled = ~emp
    c["filled_level_with_zero_area"] = {"n": int(np.count_nonzero(filled & (area == 0))),
                                        "note": "recorded, no pass condition"}
    # bounds of an indicator autocorrelation: max(0, 2 phi - 1) <= A[K] <= phi, so every node value too
    eps = 1e-12
    lo = np.maximum(0.0, 2 * phi - 1)
    rad_hi = float(np.max(A["radial"] - phi[:, :, None]))
    rad_lo = float(np.max(lo[:, :, None] - A["radial"]))
    ax_hi = float(np.max(A["axial"] - phi[:, :, None, None]))
    ax_lo = float(np.max(lo[:, :, None, None] - A["axial"]))
    sm = A["scalar_mean"]
    s_hi = float(max(np.max(A["scalar_radial"] - sm[:, None]), np.max(A["scalar_axial"] - sm[:, None, None])))
    s_lo = float(-min(A["scalar_radial"].min(), A["scalar_axial"].min()))
    c["node_value_bounds"] = {
        "rule": "levels: max(0, 2 phi - 1) <= node <= phi; scalar: 0 <= node <= mean g (A_g[K] <= mean g^2 <= mean g)",
        "largest_excess": {"radial_above_phi": rad_hi, "radial_below_lower": rad_lo, "axial_above_phi": ax_hi,
                           "axial_below_lower": ax_lo, "scalar_above_mean": s_hi, "scalar_below_zero": s_lo},
        "tolerance": eps, "pass": max(rad_hi, rad_lo, ax_hi, ax_lo, s_hi, s_lo) <= eps}
    c["node_weights"] = {"radial_min": float(A["radial_weight"].min()), "axial_min": float(A["axial_weight"].min()),
                         "radial_min_id": ids[int(np.argmin(A["radial_weight"].min(axis=1)))],
                         "axial_min_id": ids[int(np.argmin(A["axial_weight"].reshape(len(ids), -1).min(axis=1)))],
                         "pass": bool(A["radial_weight"].min() > 0 and A["axial_weight"].min() > 0)}
    flagged = [sid for sid in ids if metas[sid]["flag"]]
    expected = [sid for sid in ids if sid == "h8117607"]
    c["flagged"] = {"ids": flagged, "expected": expected, "text": FLAG_TEXT, "pass": flagged == expected}
    # voxel counts
    bad_formula = []
    for row in grid_rows:
        cell = np.array([float(row[k]) for k in CELL_COLS]).reshape(3, 3)
        nn = [math.ceil(np.linalg.norm(cell[i]) / h) for i in range(3)]
        if nn != [row["n1"], row["n2"], row["n3"]]:
            bad_formula.append(row["id"])
    c["voxel_counts_formula"] = {"rule": "n_i = ceil(|a_i| / h)", "mismatches": bad_formula, "pass": not bad_formula}
    if abs(h - 0.1) < 1e-12:
        mism, missing, cfg_sha = [], [], set()
        for row in grid_rows:
            p = DESCRIPTOR_JSON / f"{row['id']}.json"
            if not p.exists():
                missing.append(row["id"])
                continue
            d = json.loads(p.read_text())
            cfg_sha.add(d["provenance"]["config"]["config_sha256"])
            if d["structure"]["grid_n"] != [row["n1"], row["n2"], row["n3"]] or d["provenance"]["h_A"] != h:
                mism.append(row["id"])
        c["voxel_counts_vs_stored_descriptors"] = {
            "source": "data/derived/wang_descriptors_v1/json/<id>.json: structure.grid_n", "mismatches": mism,
            "missing": missing, "descriptor_config_sha256": sorted(cfg_sha), "this_config_sha256": cfg.sha256,
            "pass": not mism and not missing and cfg_sha == {cfg.sha256}}
    # reload check and node-0 span
    rng = np.random.default_rng(RELOAD_SEED)
    sample = sorted(rng.choice(len(ids), size=min(RELOAD_N, len(ids)), replace=False).tolist())
    rows_by_id = {r["id"]: r for r in grid_rows}
    rel, worst, identical_all, span_worst = [], 0.0, True, 0.0
    for j in sample:
        sid = ids[j]
        row = rows_by_id[sid]
        F = np.load(out / "fields" / f"{sid}.npy")
        grid = grid_from_row(row)
        u = channel_direction(metas[sid]["winding"], grid.cell)
        feats = two_point_features(F, grid, u, settings)
        stored = {k: A[k][j] for k in ARRAYS}
        diffs, identical = compare_features(stored, feats)
        u_same = bool(np.array_equal(u, A["u"][j]))
        sp, n_lags = node0_span(F, grid, phi[j], A["radial"][j], levels, settings.radial_dr)
        span_worst = max(span_worst, sp)
        rel.append({"id": sid, "largest_difference": max(diffs.values()), "identical": identical,
                    "u_identical": u_same, "node0_span_excess": sp, "node0_lags": n_lags})
        worst = max(worst, max(diffs.values()))
        identical_all &= identical and u_same
    c["reload"] = {"n": len(sample), "seed": RELOAD_SEED, "largest_difference": worst,
                   "all_bit_identical": identical_all, "per_structure": rel,
                   "how": "fields/<id>.npy + grids.csv row -> Grid; u from the winding vector; two_point_features",
                   "pass": identical_all}
    c["radial_node0_within_span"] = {
        "rule": "radial node 0 lies within [min, max] of A over the lags with |r| < 0.2 Å it averages "
                "(brute-force lag search), per filled level, on the reload sample",
        "largest_excess": span_worst, "tolerance": eps, "pass": span_worst <= eps}
    # recompute from the CIF
    rng = np.random.default_rng(CIF_SEED)
    sample = sorted(rng.choice(len(ids), size=min(CIF_N, len(ids)), replace=False).tolist())
    cif = []
    for j in sample:
        sid, path, reader, w, _flag, _ = inputs[j]
        atoms, _ = R.read(path, reader)
        F, grid, u, feats, _ = compute(atoms, h, w, cfg, settings)
        Fs = np.load(out / "fields" / f"{sid}.npy")
        stored = {k: A[k][j] for k in ARRAYS}
        diffs, identical = compare_features(stored, feats)
        cif.append({"id": sid, "field_identical": bool(F.shape == Fs.shape and np.array_equal(F, Fs)),
                    "field_largest_difference": max_diff(F, Fs) if F.shape == Fs.shape else None,
                    "features_identical": identical, "largest_difference": max(diffs.values())})
    c["recompute_from_cif"] = {"n": len(cif), "seed": CIF_SEED, "per_structure": cif,
                               "pass": all(x["field_identical"] and x["features_identical"] for x in cif)}
    return c


def write_readme(out, h, info, checks, per_rows):
    secs = np.array([r["s_total"] for r in per_rows])
    rss = np.array([r["peak_rss_mb"] for r in per_rows])
    sub = "" if abs(h - 0.1) < 1e-12 else f"h{h:g}/"
    text = f"""# wang_twopoint_v1{'/' + sub.rstrip('/') if sub else ''}: grid measures and two-point statistics of pore space, 4,194 Wang structures, h = {h:g} Å

Item M3 of `notes/mks_two_point_work_order.md` (§5.6, §6.4, as amended 6 Dec 2026). Phase 1: **no label was read and
no model was fitted.** Generated by `code/atomMKS/scripts/ch4/twopoint_wang.py` on {info['date_utc']}.

## Provenance
- atomMKS commit of the runs: {', '.join('`' + x + '`' for x in info['atommks_commits_of_runs'])} (branch `thesis/ch4-validation`; tracked tree clean at assembly: {info['atommks_tree_clean_tracked']}).
- Definitions: `code/atomMKS/config/mks_twopoint.toml`, SHA-256 `{info['mks_twopoint_config']['sha256']}`.
- Distance field: `atommks.geometry.distance_field(atoms, h = {h:g} Å)` with the Chapter 4 radii {info['ch4_config']['radii_A']} Å and r_cut {info['ch4_config']['r_cut_A']} Å (`config/ch4_validation.toml`, SHA-256 `{info['ch4_config']['sha256']}`, the same file as the stored Chapter 4 descriptors).
- Inputs: the structures in `{info['inputs']['structures']}` (`structure_readers.list_wang()`, `read()`), and from `{info['inputs']['summary_csv']}` (SHA-256 `{info['inputs']['summary_csv_sha256']}`) only the columns {', '.join(info['inputs']['columns_read'])}. The voxel-count check also reads `structure.grid_n`, `provenance.h_A` and the config SHA-256 of each `wang_descriptors_v1/json/<id>.json`. No label file is opened.
- Versions: {', '.join(f'{k} {v}' for k, v in info['versions'].items() if k != 'platform')}.
- Run: {len(info['invocations'])} invocation(s), wall {info['wall_s']['runs_total']:.0f} s in all; {info['invocations'][-1]['procs'] if info['invocations'] else '?'} processes, one thread each. Per structure: median {np.median(secs):.1f} s, max {secs.max():.1f} s; peak RSS of a worker process max {rss.max():.0f} MB. Assembly and checks {info['wall_s']['assembly_and_checks']:.0f} s.
- SHA-256 of every assembled file: `run.json` → `sha256`. Every field file's SHA-256: `grids.csv`, re-verified at assembly.
- Disk: fields {info['disk']['fields_GB']:.2f} GB; this folder {info['disk']['folder_GB']:.2f} GB{' (without h0.2/)' if not sub else ''}.

## Files (row order = `ids.txt`)

**Join by id, never by position.** `ids.txt` is `list_wang()` file order; any other table (labels, descriptors) must be
joined on the id column, not on row number.

| File | Shape | Content |
|---|---|---|
| `ids.txt` | n lines | structure ids (`h` + number, or the lower-case IZA code) |
| `levels.npy` | 17 | the levels t (Å): 0, 0.25, ..., 4.0 (t = 0 is the binary state) |
| `phi.npy` | n x 17 | volume fraction `mean(F >= t)` (§5.3), straight from the grid |
| `area.npy` | n x 17 | surface area of F = t per unit cell volume, Å² per Å³ (§5.3, δ = 0.2 Å); x cell volume for Å² per cell |
| `radial.npy` | n x 17 x 60 | radial form of each level's autocorrelation, nodes 0.2 k Å (§5.5) |
| `axial.npy` | n x 17 x 30 x 25 | channel-aligned form, nodes (0.4 i, 0.4 j) Å in (along, across) the channel (§5.5) |
| `scalar_mean.npy`, `scalar_radial.npy`, `scalar_axial.npy` | n; n x 60; n x 30 x 25 | the same for g = clip(F, 0, 4) / 4 |
| `radial_weight.npy`, `axial_weight.npy` | n x 60; n x 30 x 25 | node weight sums (cell only) |
| `u.npy` | n x 3 | channel direction used (unit vector, Cartesian): `channel_direction(channel_winding_vector, cell)` |
| `fields/<id>.npy` | n1 x n2 x n3 | the distance field F exactly as computed (float32, C order): the array everything above was computed from |
| `grids.csv` | n rows | id, n1, n2, n3, h, the nine cell components (Å, rows = lattice vectors, written with full precision), SHA-256 of the field file |
| `per_structure.csv` | n rows | flag, atoms, voxels, voxels per Å³, winding vector, empty levels, smallest node weights, seconds per stage, peak RSS |
| `parts/<id>.npz` | | per-structure results as written by the run (the assembled arrays are stacked from these) |
| `checks.json`, `run.json`, `run.log`, `invocations.jsonl` | | checks; provenance and checksums; logs |

All maps are stored **as computed**: no scaling, no principal components (§5.6). A level with no voxel has phi 0, area 0
and maps of zeros. The node at zero lag is not phi (§5.5).

**Flagged:** `h8117607`: {FLAG_TEXT}. Its features are computed like every other's.

## Reload a field and recompute anything from it

```python
import csv, numpy as np
from atommks.geometry import Grid
from atommks.measures import level_mask, grid_measures
from atommks.twopoint import TwoPointSettings, autocorrelation, channel_direction, two_point_features

D = "data/derived/wang_twopoint_v1/{sub}"
row = next(r for r in csv.DictReader(open(D + "grids.csv")) if r["id"] == "h8001310")
F = np.load(D + f"fields/{{row['id']}}.npy")                     # float32, shape (n1, n2, n3); mmap_mode="r" also works
cell = np.array([float(row[k]) for k in ("a1_x a1_y a1_z a2_x a2_y a2_z a3_x a3_y a3_z".split())]).reshape(3, 3)
n = (int(row["n1"]), int(row["n2"]), int(row["n3"]))
grid = Grid(cell, n, float(row["h"]), (True, True, True), abs(np.linalg.det(cell)) / np.prod(n))
A = autocorrelation(level_mask(F, 1.0))                           # the full 3-D two-point map of level t = 1.0 Å
ids = open(D + "ids.txt").read().split()
u = np.load(D + "u.npy")[ids.index(row["id"])]                    # or channel_direction(winding_vector, cell)
feats = two_point_features(F, grid, u, TwoPointSettings.load())  # phi, area, radial, axial, ...: bit-identical
```

The shift K of `A[K]` is the lag vector `(k1/n1) a1 + (k2/n2) a2 + (k3/n3) a3` (§5.4). `checks.json` → `reload` shows
the recomputation is bit-identical for {checks['reload']['n']} seeded structures.

## Checks (`checks.json`; all pass: {checks['all_pass']})

{chr(10).join(f'- `{k}`: pass = {v.get("pass")}' for k, v in checks.items() if isinstance(v, dict))}

Headline values: reload of {checks['reload']['n']} seeded structures bit-identical = {checks['reload']['all_bit_identical']} (largest difference {checks['reload']['largest_difference']:.3g}); recompute of {checks['recompute_from_cif']['n']} seeded structures from the CIF identical = {checks['recompute_from_cif']['pass']}; smallest node weight radial {checks['node_weights']['radial_min']:.4g} (`{checks['node_weights']['radial_min_id']}`), channel-aligned {checks['node_weights']['axial_min']:.4g} (`{checks['node_weights']['axial_min_id']}`); flagged {checks['flagged']['ids']}.

## SHA-256 of the assembled files

Only this README is in git (the folder's other files are ignored by design), so the checksums are repeated here.

| File | SHA-256 |
|---|---|
{chr(10).join(f'| `{f}` | `{v}` |' for f, v in info['sha256'].items())}

Rerun the checks without recomputing: `VIRTUAL_ENV= uv run python scripts/ch4/twopoint_wang.py --h={h:g} --assemble-only` (from `code/atomMKS`).
{secondary_section(out) if not sub else ''}"""
    atomic_write_text(out / "README.md", text)


def secondary_section(out):
    """The h0.2/ run, summarised in the top-level README (h0.2/README.md is not in git)."""
    d = out / "h0.2"
    if not (d / "run.json").exists():
        return "\n## h0.2/\n\nThe same at h = 0.2 Å goes in `h0.2/` (not yet run when this README was written).\n"
    info = json.loads((d / "run.json").read_text())
    checks = json.loads((d / "checks.json").read_text())
    rows = "\n".join(f"| `h0.2/{f}` | `{v}` |" for f, v in info["sha256"].items())
    return f"""
## h0.2/: the same at h = 0.2 Å

Same script, definitions and inputs; h = 0.2 Å (work order §6.4), so that a later comparison between spacings needs no new
run. atomMKS commit {', '.join('`' + x + '`' for x in info['atommks_commits_of_runs'])}; wall {info['wall_s']['runs_total']:.0f} s
in {len(info['invocations'])} invocation(s); fields {info['disk']['fields_GB']:.2f} GB, folder {info['disk']['folder_GB']:.2f} GB.
All checks pass: {checks['all_pass']} (reload bit-identical {checks['reload']['all_bit_identical']}; recompute from the CIF identical
{checks['recompute_from_cif']['pass']}; smallest node weight radial {checks['node_weights']['radial_min']:.4g}, channel-aligned
{checks['node_weights']['axial_min']:.4g}). Its own `h0.2/README.md` has the details (not in git).

| File | SHA-256 |
|---|---|
{rows}
"""


# --- main -------------------------------------------------------------------------------------------------

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in sys.argv[1:] if a.startswith("--"))
    h = float(opts.get("h", "0.1"))
    out = Path(args[0]).resolve() if args else default_out(h)
    procs = int(opts.get("procs", "4"))
    max_tasks = int(opts.get("max-tasks", "20"))
    inside = out.is_relative_to(provenance.DERIVED.resolve())
    head, clean, modified = tree_state()
    if not clean and (inside or "allow-dirty" not in opts):
        sys.exit(f"refusing to write {out}: code/atomMKS has modified tracked files:\n{modified}")
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("fields", "parts", "failures"):
        (out / sub).mkdir(exist_ok=True)
    free = free_gb(out)
    log(out, f"start: h={h} out={out} atommks {head} (tracked tree {'clean' if clean else 'DIRTY'}); "
             f"free {free:.1f} GB; python {sys.version.split()[0]}")
    if inside and free < MIN_FREE_GB and not ({"readme-only", "assemble-only"} & set(opts)):
        log(out, f"STOP: {free:.1f} GB free, under the floor of {MIN_FREE_GB} GB (work order §6.4)")
        sys.exit(2)

    inputs = wang_inputs()
    if "only" in opts:
        keep = set(opts["only"].split(";"))
        inputs = [x for x in inputs if x[0] in keep]
    if "densest" in opts:
        inputs = sorted(inputs, key=lambda x: -x[5])[: int(opts["densest"])]
    if "readme-only" in opts:  # rebuild README.md from run.json, checks.json and per_structure.csv
        info = json.loads((out / "run.json").read_text())
        checks = json.loads((out / "checks.json").read_text())
        with open(out / "per_structure.csv") as f:
            per_rows = [{**r, "s_total": float(r["s_total"]), "peak_rss_mb": float(r["peak_rss_mb"])}
                        for r in csv.DictReader(f)]
        write_readme(out, h, info, checks, per_rows)
        log(out, "README.md rebuilt (--readme-only)")
        return
    ok = True
    if "assemble-only" not in opts:
        t0 = time.perf_counter()
        ok = run(out, h, inputs, procs, max_tasks)
        log(out, f"compute stage wall {time.perf_counter() - t0:.0f}s")
    if not ok:
        log(out, "not all structures done: no assembly (rerun to resume)")
        sys.exit(1)
    if "no-assemble" in opts:
        return
    if not all(is_done(out, x[0]) for x in inputs):
        sys.exit("not all structures are done")
    good = assemble(out, h, inputs, None)
    sys.exit(0 if good else 3)


if __name__ == "__main__":
    main()
