"""Queue item A2b: PoreBlazer v4.0 on the 231 IZA frameworks (Ch4 spec §6.2, second reference).

Run from code/atomMKS:
    uv run python scripts/ch4/poreblazer_reference.py [OUT_DIR] [--allow-dirty] [--only=LTA,MFI]
                                                       [--procs=3] [--cube=0.1] [--no-checked]
Default OUT_DIR: <workspace>/data/derived/poreblazer_reference_v1 (needs a clean commit).
Needs the Docker image named in config [poreblazer] image (code/third_party/poreblazer/Dockerfile).

Input: A2's P1 CIFs, data/derived/zeopp_reference_v1/p1_cifs/ (the same files Zeo++ and atomMKS
read). For each framework the script writes, under inputs/<FW>/:
  <FW>.xyz      element and Cartesian position, in PoreBlazer's frame (a along x, b in the
                xy plane: fundcell.f90:216-250), from the fractional coordinates wrapped to [0, 1);
  input.dat     xyz path, a b c, alpha beta gamma (poreblazer.f90:222-226);
  atoms_hs.dat  the atom-types file: one line per element, sigma = 2 x geometry.radii_A, so the
                hard-sphere radius PoreBlazer uses (0.5*sigma, poreblazer.f90:504, :514) is the
                configured radius; epsilon and mass from config [poreblazer];
  defaults.dat  upstream defaults with the atom-types file and cube size from config.
Then, in Docker with inputs/<FW>/ mounted read-only at /in: copy them to raw/<FW>/ and run
poreblazer.exe input.dat there (file names are relative: Fortran list-directed reads stop at a
'/', so an absolute path in defaults.dat is read as empty). The copies are deleted afterwards.
PoreBlazer prints PLD and LCD with format f12.2 (0.01 Å) to stdout and to summary.dat, with the
same variables and format (poreblazer.f90:1196-1226).
Early stop (config [poreblazer] stop_after_limiting_diameter, default true; --full overrides):
PLD, LCD and D come from the subroutine limiting_diameter, which runs second (poreblazer.f90:118).
The later steps (surface area, pore-size distribution, volumes) do not change them and take hours
on the largest cells (the PSD step tries 10000 random points, each against up to every cube). So
the script watches stdout.txt (unbuffered: GFORTRAN_UNBUFFERED_PRECONNECTED=y in the image), stops
the container when "Step 3/10" appears, and parses PLD, LCD and D from stdout; summary.dat is then
incomplete (its unit is not flushed).
--checked (default on) repeats every run with the -fcheck=bounds binary into raw_checked/<FW>/,
to catch out-of-bounds array writes (its percolation arrays hold 100000 labels).

Writes poreblazer.csv, provenance.json, inputs/, raw/, raw_checked/ (large probe-point files
removed after parsing).
"""

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ase.io
import numpy as np

from atommks import ch4_config

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402

CFG = ch4_config.load()
PB = CFG.raw["poreblazer"]
P1_DIR = provenance.DERIVED / "zeopp_reference_v1" / "p1_cifs"
FLAGS = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True) for a in sys.argv[1:] if a.startswith("--")}
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = Path(ARGS[0]) if ARGS else provenance.DERIVED / "poreblazer_reference_v1"
PROCS = int(FLAGS.get("--procs", 3))
CUBE = float(FLAGS.get("--cube", PB["cube_size_A"]))
CHECKED = "--no-checked" not in FLAGS
EARLY = bool(PB.get("stop_after_limiting_diameter", True)) and "--full" not in FLAGS
DROP = ("probe_occupiable_volume.xyz", "new.xyz")  # large point clouds; not needed for PLD/LCD
INPUTS = ("input.dat", "defaults.dat", "atoms_hs.dat")


def pb_frame(cellpar):
    """PoreBlazer's lattice vectors (rows), fundcell.f90:216-250."""
    a, b, c = cellpar[:3]
    al, be, ga = np.radians(cellpar[3:])
    v1 = [a, 0.0, 0.0]
    v2 = [b * math.cos(ga), b * math.sin(ga), 0.0]
    cx = c * math.cos(be)
    cy = c * (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)
    v3 = [cx, cy, math.sqrt(c * c - cx * cx - cy * cy)]
    return np.array([v1, v2, v3])


def as_input(cellpar):
    """The cell parameters exactly as PoreBlazer reads them from input.dat (6 decimals)."""
    return np.array([float(f"{x:.6f}") for x in cellpar])


def pb_grid(cellpar, cube):
    """PoreBlazer's grid (poreblazer.f90:361-365): n_a = int(a / cube), cube corrected to
    a / n_a, then n_b = int(b / cube), n_c = int(c / cube); b and c are not exactly covered.
    Pass the input.dat values (as_input): when b / cube is an exact integer (a = b cells), the
    truncation depends on the last bit of b."""
    a, b, c = cellpar[:3]
    na = int(a / cube)
    cs = a / na
    nb, nc = int(b / cs), int(c / cs)
    return cs, (na, nb, nc), (round(b - nb * cs, 4), round(c - nc * cs, 4))


def write_inputs(fw, cif, cube):
    atoms = ase.io.read(cif)
    cellpar = atoms.cell.cellpar()
    L = pb_frame(cellpar)
    frac = atoms.get_scaled_positions(wrap=True)
    pos = frac @ L
    # PoreBlazer's frame and ASE's must describe the same crystal: compare Gram matrices.
    gram_ok = bool(np.allclose(L @ L.T, atoms.cell[:] @ atoms.cell[:].T, atol=1e-6))
    d = OUT / "inputs" / fw
    d.mkdir(parents=True, exist_ok=True)
    sym = atoms.get_chemical_symbols()
    with open(d / f"{fw}.xyz", "w") as fh:
        fh.write(f"{len(atoms)}\n{fw} P1 from data/derived/zeopp_reference_v1/p1_cifs, PoreBlazer frame\n")
        for s, p in zip(sym, pos):
            fh.write(f"{s:2s} {p[0]:14.8f} {p[1]:14.8f} {p[2]:14.8f}\n")
    (d / "input.dat").write_text(f"{fw}.xyz\n{cellpar[0]:.6f} {cellpar[1]:.6f} {cellpar[2]:.6f}\n"
                                 f"{cellpar[3]:.6f} {cellpar[4]:.6f} {cellpar[5]:.6f}\n")
    elements = sorted(set(sym))
    lines = [f"{len(elements)}"]
    for el in elements:  # KeyError if an element has no configured radius: no silent default
        lines.append(f"{el} {2.0 * CFG.radii[el]:.6f} {PB['uff_epsilon_K'][el]} {PB['uff_mass'][el]}")
    (d / "atoms_hs.dat").write_text("\n".join(lines) + "\n")
    he = PB["helium"]
    (d / "defaults.dat").write_text(
        "atoms_hs.dat\n"
        f"{he[0]}, {he[1]}, {he[2]}, {he[3]}\n{PB['nitrogen_sigma_A']}\n{PB['surface_samples_per_atom']}\n"
        f"{cube}\n{PB['psd'][0]}, {PB['psd'][1]}\n{PB['seed']}\n{PB['visualisation']}\n")
    cs, n, gap = pb_grid(as_input(cellpar), cube)
    return {"framework": fw, "n_atoms": len(atoms), "elements": " ".join(elements),
            "frame_gram_matches_ase": gram_ok, "pb_cube_eff_A": round(cs, 5), "pb_grid_n": "x".join(map(str, n)),
            "pb_uncovered_b_A": gap[0], "pb_uncovered_c_A": gap[1]}


def run_one(fw, sub, exe):
    out = OUT / sub / fw
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    name = f"a2b-poreblazer-{sub}-{fw.lower()}-{os.getpid()}"
    cmd = ["docker", "run", "--rm", "--name", name, "--cpus=1", "--network=none", "--user", f"{os.getuid()}:{os.getgid()}",
           "-v", f"{(OUT / 'inputs' / fw).resolve()}:/in:ro", "-v", f"{out.resolve()}:/work", "-w", "/work",
           PB["image"], "sh", "-c", f"cp /in/* . && {exe} input.dat > stdout.txt 2> stderr.txt"]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stopped = False
    while proc.poll() is None:
        time.sleep(1.0)
        so = out / "stdout.txt"
        if EARLY and so.exists() and "Step 3/10" in so.read_text(errors="replace"):
            subprocess.run(["docker", "kill", name], capture_output=True)
            stopped = True
            break
    _, err = proc.communicate()
    code = 0 if stopped else proc.returncode
    dt = time.perf_counter() - t0
    for fname in DROP + INPUTS + (f"{fw}.xyz",):  # inputs are kept once, in inputs/<FW>/
        (out / fname).unlink(missing_ok=True)
    vals = parse(out)
    se = (out / "stderr.txt").read_text().strip() if (out / "stderr.txt").exists() else ""
    vals.update({"exit": code, "stopped_after_limiting_diameter": stopped, "time_s": round(dt, 2),
                 "docker_stderr": (err.strip() + " " + se).strip()[:300]})
    return fw, sub, vals


def parse(out):
    """PLD, LCD, D from stdout.txt (poreblazer.f90:1196-1206) and V, density, and (in full runs)
    PLD, LCD, D from summary.dat (V_A^3, RHO_g/cm^3, PLD_A, LCD_A, D; :1224-1226)."""
    res = {"volume_A3": None, "density": None, "pld": None, "lcd": None, "D": None}
    so = out / "stdout.txt"
    if so.exists():
        for line in so.read_text(errors="replace").splitlines():
            t = line.split()
            if line.strip().startswith("Pore limiting diameter in A:"):
                res["pld"] = float(t[-1])
            elif line.strip().startswith("Maximum pore diameter in A:"):
                res["lcd"] = float(t[-1])
            elif line.strip().startswith("The system is percolated in"):
                res["D"] = int(t[5])
            elif line.strip().startswith("System volume in A^3:"):
                res["volume_A3"] = float(t[-1])
            elif line.strip().startswith("System density, g/cm^3:"):
                res["density"] = float(t[-1])
    from_stdout = dict(res)
    res = {k: None for k in res}
    f = out / "summary.dat"
    if not f.exists():
        return from_stdout
    for line in f.read_text(errors="replace").splitlines():
        tok = line.split()
        if len(tok) < 2:
            continue
        key = {"V_A^3": "volume_A3", "RHO_g/cm^3": "density", "PLD_A": "pld", "LCD_A": "lcd", "D": "D"}.get(tok[0])
        if key and res[key] is None:
            try:
                res[key] = int(tok[1]) if key == "D" else float(tok[1])
            except ValueError:
                pass
    for k, v in from_stdout.items():  # summary.dat is incomplete after an early stop
        if res[k] is None:
            res[k] = v
        elif v is not None and v != res[k]:
            raise ValueError(f"{out}: {k} differs between stdout ({v}) and summary.dat ({res[k]})")
    return res


def main():
    head, state = provenance.check_tree(OUT, "--allow-dirty" in FLAGS)
    OUT.mkdir(parents=True, exist_ok=True)
    cifs = sorted(P1_DIR.glob("*.cif"))
    if "--only" in FLAGS:
        keep = set(FLAGS["--only"].split(","))
        cifs = [c for c in cifs if c.stem in keep]
    rows = {c.stem: write_inputs(c.stem, c, CUBE) for c in cifs}
    image_id = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", PB["image"]],
                              capture_output=True, text=True).stdout.strip()
    gfortran = subprocess.run(["docker", "run", "--rm", PB["image"], "cat", "/opt/poreblazer/GFORTRAN_VERSION"],
                              capture_output=True, text=True).stdout.strip()
    jobs = [(fw, "raw", "poreblazer.exe") for fw in rows]
    if CHECKED:
        jobs += [(fw, "raw_checked", "poreblazer_checked.exe") for fw in rows]
    # Largest cells first so the pool ends evenly.
    size = {fw: float(np.prod([int(x) for x in rows[fw]["pb_grid_n"].split("x")])) * rows[fw]["n_atoms"] for fw in rows}
    jobs.sort(key=lambda j: -size[j[0]])
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=PROCS) as pool:
        futs = [pool.submit(run_one, *j) for j in jobs]
        for k, fut in enumerate(as_completed(futs), 1):
            fw, sub, vals = fut.result()
            prefix = "pb_" if sub == "raw" else "pbchk_"
            rows[fw].update({prefix + key: v for key, v in vals.items()})
            print(f"[{k}/{len(jobs)} {time.perf_counter() - t_start:.0f}s] {sub} {fw}: PLD {vals['pld']} "
                  f"LCD {vals['lcd']} D {vals['D']} exit {vals['exit']} ({vals['time_s']} s)", flush=True)
    table = [rows[fw] for fw in sorted(rows)]
    for r in table:
        if CHECKED:
            r["checked_same"] = all(r.get(f"pb_{k}") == r.get(f"pbchk_{k}") for k in ("pld", "lcd", "D")) \
                and r.get("pbchk_exit") == 0
    with open(OUT / "poreblazer.csv", "w", newline="") as fh:
        keys = list(dict.fromkeys(k for r in table for k in r))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(table)
    prov = provenance.record(
        __file__, CFG, head, state,
        inputs={"folder": "data/derived/zeopp_reference_v1/p1_cifs", "n_cif": len(cifs),
                "manifest_sha256": provenance.manifest_sha256(cifs)},
        poreblazer={"image": PB["image"], "image_id": image_id, "gfortran": gfortran,
                    "dockerfile": "code/third_party/poreblazer/Dockerfile",
                    "source": "github.com/SarkisovGroup/PoreBlazer",
                    "commit": (provenance.WORKSPACE / "code/third_party/poreblazer/upstream/COMMIT").read_text().strip(),
                    "command": "cp /in/* . && poreblazer.exe input.dat (cwd raw/<FW>/, inputs/<FW>/ mounted read-only at /in)",
                    "checked_binary_rerun": CHECKED, "stop_after_limiting_diameter": EARLY},
        settings={"cube_size_A": CUBE, "sigma_A": {el: 2.0 * r for el, r in CFG.radii.items()},
                  "poreblazer_config": PB, "processes": PROCS},
        sha256={p: provenance.sha256(provenance.PKG / p) for p in
                ("config/ch4_validation.toml", "scripts/ch4/poreblazer_reference.py")},
        wall_time_s=round(time.perf_counter() - t_start, 1),
    )
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=2, default=str) + "\n")
    bad = [r["framework"] for r in table if r.get("pb_exit") != 0 or r.get("pb_pld") is None]
    print(f"wrote {OUT}; {len(table)} frameworks; failures: {bad}")


if __name__ == "__main__":
    main()
