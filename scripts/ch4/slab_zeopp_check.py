"""Queue A3: Zeo++ against atomMKS on 20 slabs (Ch4 spec §6.2, last paragraph), and the surface-hydrogen
sensitivity of Table S4 (spec §6.3b step 5).

Run from code/atomMKS:
    uv run python scripts/ch4/slab_zeopp_check.py [OUT] [--procs=3] [--allow-dirty] [--n=20] ["--only=STEM;STEM"]
(--only takes ';'-separated file stems: slab names contain commas.)
Default OUT: <workspace>/data/derived/slab_zeopp_check_v1 (refuses a dirty tree).

Sample: the 845 slab CIFs of data/raw/slabs_likely_min_energy/, sorted by name, permuted with
numpy.random.default_rng(SEED); the first N. If fewer than MIN_TILTED of them have a tilted c, the
untilted ones at the end of the N are replaced by the next tilted ones in the permutation. "Tilted": the
angle between c and the slab normal exceeds config [cells] audit_angle_tol_deg (0.5 deg; A2's count: 395).

For each slab (and again with every H atom removed, for Table S4):
  1. prepare_slab (config min_vacuum, radii) and write the prepared cell as a P1 CIF with ASE;
  2. Zeo++ (A2's build, code/third_party/zeo++-0.3/network): network -ha <config zeopp.high_accuracy>
     -r radii.rad -resex, radii from config; Df_c (column 7 of -resex; zeo++-0.3/network.cc:455-520) is the
     free sphere along c, i.e. through the slab;
  3. atomMKS on the same P1 file read back: prepare_slab again (a no-op on a prepared cell; checked),
     distance field at h_production, pld_through refined (and grid-only) as in describe(kind="slab").
Compared within config tolerances.zeopp_diameter_A (0.15 Å). Zeo++ "no path" (Df_c <= 0) and atomMKS
None both mean no channel.

Writes slabs.csv, summary.json, provenance in summary.json, p1_cifs/, zeopp_res/, zeopp_logs/.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import csv  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import ase.io  # noqa: E402
import numpy as np  # noqa: E402

from atommks import ch4_config  # noqa: E402
from atommks.bottleneck import RefineSettings, free_sphere_diameters  # noqa: E402
from atommks.geometry import distance_field  # noqa: E402
from atommks.slab import prepare_slab  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402

CFG = ch4_config.load()
SLAB_DIR = provenance.WORKSPACE / "data" / "raw" / "slabs_likely_min_energy"
ZEOPP = provenance.WORKSPACE / "code" / "third_party" / "zeo++-0.3" / "network"
SEED = 20261129
MIN_TILTED = 8
FLAGS = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True) for a in sys.argv[1:] if a.startswith("--")}
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = Path(ARGS[0]) if ARGS else provenance.DERIVED / "slab_zeopp_check_v1"
PROCS = int(FLAGS.get("--procs", 3))
N = int(FLAGS.get("--n", 20))


def read(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = ase.io.read(path)
    a.pbc = True
    return a


def tilt_deg(atoms):
    C = np.asarray(atoms.cell[:], float)
    nrm = np.cross(C[0], C[1])
    nrm /= np.linalg.norm(nrm)
    return float(np.degrees(np.arccos(min(1.0, abs(C[2] @ nrm) / np.linalg.norm(C[2])))))


def draw_sample():
    files = sorted(SLAB_DIR.glob("*.cif"))
    perm = np.random.default_rng(SEED).permutation(len(files))
    tilted = {i: tilt_deg(read(files[i])) > CFG.audit_angle_tol for i in perm[:max(N, 200)]}
    pick = list(perm[:N])
    extra = [i for i in perm[N:200] if tilted[i]]
    while sum(tilted[i] for i in pick) < MIN_TILTED and extra:
        j = max(k for k, i in enumerate(pick) if not tilted[i])  # last untilted one
        pick[j] = extra.pop(0)
    return [(files[i], tilted[i]) for i in pick]


def zeopp(p1, res, log):
    t0 = time.perf_counter()
    proc = subprocess.run([str(ZEOPP), "-ha", CFG.zeopp_high_accuracy, "-r", str(OUT / "radii.rad"), "-resex",
                           str(res), str(p1)], capture_output=True, text=True)
    log.write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0 or not res.exists():
        return {"zeopp_df_c": None, "zeopp_di": None, "zeopp_error": f"exit {proc.returncode}",
                "zeopp_s": round(time.perf_counter() - t0, 2)}
    v = [float(x) for x in res.read_text().split()[1:10]]
    return {"zeopp_df_c": v[5] if v[5] > 0 else None, "zeopp_df_c_raw": v[5], "zeopp_di": v[0],
            "zeopp_df_a": v[3], "zeopp_df_b": v[4], "zeopp_error": "", "zeopp_s": round(time.perf_counter() - t0, 2)}


def atommks_pld(p1):
    a = read(p1)
    s, info = prepare_slab(a, min_vacuum=CFG.min_vacuum, radii=CFG.radii)
    # prepare_slab moves atoms by lattice vectors (and pads nothing here), so compare modulo the lattice
    df = s.get_scaled_positions(wrap=False) - a.get_scaled_positions(wrap=False)
    df -= np.round(df)
    moved = float(np.linalg.norm(df @ np.asarray(a.cell[:], float), axis=1).max())
    F, grid = distance_field(s, CFG.h_production, radii=CFG.radii, r_cut=CFG.r_cut, workers=1)
    p, inf = free_sphere_diameters(s, F, grid, radii=CFG.radii, r_cut=CFG.r_cut, tol=CFG.bisection_tol,
                                   directions=[(0, 0, 1)], refine=CFG.pld_refine,
                                   settings=RefineSettings.from_config(CFG), return_info=True, workers=1)
    return {"pld_through": p[0], "pld_through_grid": inf["grid"][0], "reprepare_shift_A": moved,
            "reprepare_padded": info.padded, "flags": "; ".join(inf["flags"])}


def one(task):
    path, tilted, variant = task
    stem = path.stem
    tag = stem if variant == "H" else f"{stem}__noH"
    t0 = time.process_time()
    atoms = read(path)
    if variant == "noH":
        atoms = atoms[[s != "H" for s in atoms.get_chemical_symbols()]]
    prep, info = prepare_slab(atoms, min_vacuum=CFG.min_vacuum, radii=CFG.radii)
    p1 = OUT / "p1_cifs" / f"{tag}.cif"
    ase.io.write(p1, prep, format="cif")
    row = {"slab": stem, "variant": variant, "c_tilt_deg": round(info.c_tilt_deg, 3), "tilted": tilted,
           "padded": info.padded, "thickness": round(info.thickness, 4), "n_atoms": len(prep),
           "n_h": sum(s == "H" for s in prep.get_chemical_symbols())}
    row |= zeopp(p1, OUT / "zeopp_res" / f"{tag}.res", OUT / "zeopp_logs" / f"{tag}.log")
    row |= atommks_pld(p1)
    row["atommks_cpu_s"] = round(time.process_time() - t0, 1)
    a, z = row["pld_through"], row["zeopp_df_c"]
    row["channel_agrees"] = (a is None) == (z is None)
    row["diff_A"] = None if a is None or z is None else round(a - z, 4)
    row["within_tol"] = row["channel_agrees"] and (row["diff_A"] is None or abs(row["diff_A"]) <= CFG.tol["zeopp_diameter_A"])
    return row


def main():
    head, state = provenance.check_tree(OUT, "--allow-dirty" in FLAGS)
    for sub in ("p1_cifs", "zeopp_res", "zeopp_logs"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    (OUT / "radii.rad").write_text("".join(f"{el} {r}\n" for el, r in CFG.radii.items()))
    sample = draw_sample()
    if "--only" in FLAGS:
        keep = set(FLAGS["--only"].split(";"))
        sample = [s for s in sample if s[0].stem in keep]
        if not sample:
            sys.exit(f"--only matched none of the {N} sampled slabs")
    tasks = [(p, t, v) for p, t in sample for v in ("H", "noH")]
    rows = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=PROCS) as ex:
        futs = [ex.submit(one, t) for t in tasks]
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            rows.append(r)
            print(f"[{k}/{len(tasks)} {time.perf_counter() - t0:.0f}s] {r['slab'][:40]} {r['variant']}: atomMKS "
                  f"{r['pld_through']} Zeo++ {r['zeopp_df_c']} diff {r['diff_A']}", flush=True)
    rows.sort(key=lambda r: (r["slab"], r["variant"]))
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "slabs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    def stats(rs):
        d = np.array([r["diff_A"] for r in rs if r["diff_A"] is not None])
        return {"n": len(rs), "n_tilted": sum(r["tilted"] for r in rs), "n_padded": sum(r["padded"] for r in rs),
                "channel_agrees": sum(r["channel_agrees"] for r in rs), "within_tol": sum(r["within_tol"] for r in rs),
                "n_both_channel": int(len(d)), "diff_mean": round(float(d.mean()), 4) if len(d) else None,
                "diff_sd": round(float(d.std()), 4) if len(d) else None,
                "diff_min": round(float(d.min()), 4) if len(d) else None,
                "diff_max": round(float(d.max()), 4) if len(d) else None,
                "misses": [{k: r[k] for k in ("slab", "pld_through", "zeopp_df_c", "diff_A", "c_tilt_deg")}
                           for r in rs if not r["within_tol"]]}

    byv = {v: [r for r in rows if r["variant"] == v] for v in ("H", "noH")}
    h_effect = []
    for r in byv["H"]:
        o = next(x for x in byv["noH"] if x["slab"] == r["slab"])
        h_effect.append({"slab": r["slab"], "pld_through_H": r["pld_through"], "pld_through_noH": o["pld_through"],
                         "change_A": None if r["pld_through"] is None or o["pld_through"] is None
                         else round(o["pld_through"] - r["pld_through"], 4),
                         "zeopp_H": r["zeopp_df_c"], "zeopp_noH": o["zeopp_df_c"]})
    summary = {"sample_seed": SEED, "n": N, "min_tilted": MIN_TILTED, "tilt_threshold_deg": CFG.audit_angle_tol,
               "tolerance_A": CFG.tol["zeopp_diameter_A"], "with_H": stats(byv["H"]), "H_removed": stats(byv["noH"]),
               "h_sensitivity": h_effect, "wall_s": round(time.perf_counter() - t0, 1),
               "provenance": provenance.record(__file__, CFG, head, state, zeopp_binary=str(ZEOPP),
                                               zeopp_sha256=provenance.sha256(ZEOPP),
                                               command=" ".join(["uv run python", *sys.argv]))}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("with_H", "H_removed")}, indent=1))


if __name__ == "__main__":
    main()
