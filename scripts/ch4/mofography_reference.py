"""Queue item A2b: mofography on the 231 IZA frameworks (Ch4 spec §6.2, third reference).

Run from code/atomMKS:
    uv run python scripts/ch4/mofography_reference.py [OUT_DIR] [--allow-dirty] [--only=LTA,MFI]
                                                       [--procs=3] [--timeout=7200]
                                                       [--skip-existing] [--smallest-first] [--parse-only]
Default OUT_DIR: <workspace>/data/derived/mofography_reference_v1 (needs a clean commit).
Needs the Docker image named in config [mofography] image (code/third_party/mofography/Dockerfile).

Input: A2's P1 CIFs (data/derived/zeopp_reference_v1/p1_cifs/), mounted read-only. Each
framework runs in its own container (--cpus=1, no network, RAYON_NUM_THREADS from the config)
with scripts/ch4/mofography_driver.py mounted read-only; see that file for the mofography calls.
Radii: geometry.radii_A, passed per atom to dgrid_from_atoms_rust (mofography's van der Waals
table is never consulted). Spacing and segmentation arguments: config [mofography].

Writes raw/<FW>.json (the driver's record, with any traceback), mofography.csv, provenance.json.

The full run takes about a day of CPU (the single-threaded watershed on the padded 0.1 Å grid
dominates). To use more processes than one invocation started with, run a second invocation
with --skip-existing --smallest-first (it skips frameworks whose raw/<FW>.json already holds a
result, checked when each job starts), then build mofography.csv from all records with
--parse-only. The driver must be the same file for every invocation; provenance records its hash.
"""

import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from atommks import ch4_config

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402

CFG = ch4_config.load()
MG = CFG.raw["mofography"]
P1_DIR = provenance.DERIVED / "zeopp_reference_v1" / "p1_cifs"
FLAGS = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True) for a in sys.argv[1:] if a.startswith("--")}
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = Path(ARGS[0]) if ARGS else provenance.DERIVED / "mofography_reference_v1"
PROCS = int(FLAGS.get("--procs", 3))
TIMEOUT = int(FLAGS.get("--timeout", 7200))
AXES = {"x": "a", "y": "b", "z": "c"}


def settings():
    keys = ("spacing_A", "mask_thickness_A", "h_A", "threshold_abs_A", "min_distance_A", "extra_padding_A",
            "include_dangling", "expand_components")
    return {"radii_A": CFG.radii, **{k: MG[k] for k in keys}}


def done(fw):
    f = OUT / "raw" / f"{fw}.json"
    if not f.exists():
        return None
    rec = json.loads(f.read_text())
    return None if rec.get("error") else rec


def run_one(fw, settings_json):
    raw = OUT / "raw"
    if ("--skip-existing" in FLAGS or "--parse-only" in FLAGS) and done(fw) is not None:
        rec = done(fw)
        return fw, rec, "existing", rec.get("time_total_s")
    if "--parse-only" in FLAGS:
        return fw, {"error": "no result in raw/"}, "missing", None
    name = f"a2b-mofography-{fw.lower()}-{os.getpid()}"
    cmd = ["docker", "run", "--rm", "--name", name, "--cpus=1", "--network=none", "--user", f"{os.getuid()}:{os.getgid()}",
           "-e", f"RAYON_NUM_THREADS={MG['rayon_threads']}", "-e", "OMP_NUM_THREADS=1",
           "-e", "OPENBLAS_NUM_THREADS=1", "-e", "MPLCONFIGDIR=/tmp",
           "-v", f"{P1_DIR.resolve()}:/in:ro", "-v", f"{Path(__file__).parent.resolve()}:/drv:ro",
           "-v", f"{raw.resolve()}:/out", "-w", "/tmp", MG["image"],
           "python", "/drv/mofography_driver.py", f"/in/{fw}.cif", f"/out/{fw}.json", settings_json]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
        code, err = proc.returncode, proc.stderr[-2000:]
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        code, err = "timeout", f"no result after {TIMEOUT} s"
    (raw / f"{fw}.stderr.txt").write_text(err)
    dt = time.perf_counter() - t0
    f = raw / f"{fw}.json"
    rec = json.loads(f.read_text()) if f.exists() else {"error": f"no output (exit {code})"}
    return fw, rec, code, round(dt, 1)


def flat(fw, rec, code, dt):
    row = {"framework": fw, "exit": code, "wall_s": dt, "error": rec.get("error", ""),
           "mg_lcd": rec.get("lcd"), "mg_pld": rec.get("pld"), "mg_lis": rec.get("lis")}
    for ax, lat in AXES.items():
        row[f"mg_pld_{lat}"] = (rec.get("pld_axis") or {}).get(ax)
        w = (rec.get("winds_at_mask_thickness") or {}).get(ax)
        row[f"mg_channel_{lat}"] = w
    for k in ("n_atoms", "grid_shape", "grid_step_A", "dgrid_max", "dgrid_argmax_frac", "graph_nodes", "graph_edges",
              "n_threshold_candidates", "time_dgrid_s", "time_segmentation_s", "time_pore_dia_s", "time_axes_s",
              "time_total_s"):
        v = rec.get(k)
        row[k] = " ".join(map(str, v)) if isinstance(v, list) else v
    return row


def main():
    head, state = provenance.check_tree(OUT, "--allow-dirty" in FLAGS)
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    cifs = sorted(P1_DIR.glob("*.cif"))
    if "--only" in FLAGS:
        keep = set(FLAGS["--only"].split(","))
        cifs = [c for c in cifs if c.stem in keep]
    s = settings()
    sj = json.dumps(s)
    image_id = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", MG["image"]],
                              capture_output=True, text=True).stdout.strip()
    toolchain = subprocess.run(["docker", "run", "--rm", MG["image"], "sh", "-c",
                                "cat /opt/mofography/TOOLCHAIN /opt/mofography/COMMIT;"
                                "python -c \"import numpy, scipy, ase, networkx, skimage; print('numpy', numpy.__version__, "
                                "'scipy', scipy.__version__, 'ase', ase.__version__, 'networkx', networkx.__version__, "
                                "'scikit-image', skimage.__version__)\""],
                               capture_output=True, text=True).stdout.strip()
    # Largest grids first so the pool ends evenly (cost ~ voxels x atoms).
    sizes = {}
    for c in cifs:
        txt = c.read_text()
        par = [float(next(l.split()[1] for l in txt.splitlines() if l.startswith(k))) for k in
               ("_cell_length_a", "_cell_length_b", "_cell_length_c")]
        sizes[c.stem] = float(np.prod(np.array(par) / s["spacing_A"])) * txt.count("\n")
    order = sorted(sizes, key=lambda fw: sizes[fw] if "--smallest-first" in FLAGS else -sizes[fw])
    rows = {}
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=PROCS) as pool:
        futs = [pool.submit(run_one, fw, sj) for fw in order]
        for k, fut in enumerate(as_completed(futs), 1):
            fw, rec, code, dt = fut.result()
            rows[fw] = flat(fw, rec, code, dt)
            r = rows[fw]
            print(f"[{k}/{len(order)} {time.perf_counter() - t_start:.0f}s] {fw}: LCD {r['mg_lcd']} PLD {r['mg_pld']} "
                  f"axes {[r[f'mg_pld_{x}'] for x in 'abc']} channels {[r[f'mg_channel_{x}'] for x in 'abc']} "
                  f"({dt} s) {r['error'][:120]}", flush=True)
    table = [rows[fw] for fw in sorted(rows)]
    with open(OUT / "mofography.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    prov = provenance.record(
        __file__, CFG, head, state,
        inputs={"folder": "data/derived/zeopp_reference_v1/p1_cifs", "n_cif": len(cifs),
                "manifest_sha256": provenance.manifest_sha256(cifs)},
        mofography={"image": MG["image"], "image_id": image_id, "toolchain_and_commit": toolchain,
                    "dockerfile": "code/third_party/mofography/Dockerfile",
                    "source": "github.com/mofography/mofography",
                    "commit": (provenance.WORKSPACE / "code/third_party/mofography/upstream/COMMIT").read_text().strip(),
                    "calls": "dgrid_from_atoms_rust -> do_periodic_segmentation_rust -> get_pore_dia_mgr_winding; "
                             "per-axis limits with percolation_all_axes_winding (scripts/ch4/mofography_driver.py)"},
        settings=s | {"image": MG["image"], "rayon_threads": MG["rayon_threads"], "processes": PROCS,
                      "timeout_s": TIMEOUT},
        mode={k: k in FLAGS for k in ("--skip-existing", "--smallest-first", "--parse-only")},
        records={"from_raw_json": sum(1 for r in table if r["exit"] == "existing"),
                 "run_now": sum(1 for r in table if r["exit"] not in ("existing", "missing"))},
        sha256={p: provenance.sha256(provenance.PKG / p) for p in
                ("config/ch4_validation.toml", "scripts/ch4/mofography_reference.py", "scripts/ch4/mofography_driver.py")},
        wall_time_s=round(time.perf_counter() - t_start, 1),
    )
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=2, default=str) + "\n")
    bad = [r["framework"] for r in table if r["error"] or r["mg_pld"] is None]
    print(f"wrote {OUT}; {len(table)} frameworks; failures: {bad}")


if __name__ == "__main__":
    main()
