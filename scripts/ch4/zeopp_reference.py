"""Queue item A2: Zeo++ against atomMKS on all 231 IZA frameworks (Ch4 spec §6.2), Gate 0 numbers.

Run from code/atomMKS:
    uv run python scripts/ch4/zeopp_reference.py [OUT_DIR] [--allow-dirty] [--only=MFI,LTA] [--procs=4]
        [--h=0.05] [--reuse-zeopp=DIR]
Default OUT_DIR: <workspace>/data/derived/zeopp_reference_v1 (needs a clean commit).
Zeo++ binary: <workspace>/code/third_party/zeo++-0.3/network (build it first; see its README).

Queue A1b additions:
  --h=H             grid spacing for atomMKS (default: config h_validation).
  --reuse-zeopp=DIR take the P1 CIFs and the Zeo++ .res files from an earlier run (e.g. zeopp_reference_v1)
                    instead of writing and running them again; its radii.rad must match the config radii.
  --inputs=CSV      (queue A1c) take the structures from a CSV with columns framework, path (relative to
                    the workspace), set, expected_n_atoms instead of data/raw/iza_bulk_structures. A structure
                    whose P1 file does not have expected_n_atoms atoms, O = 2 Si, no other element and no
                    pair closer than 1.2 Å is a reader failure: listed in reader_failures.csv, not run.
                    The table is then structures.csv, and acceptance.json is also split by set.
  atomMKS columns: refined LCD (seeds per config [refinement]) and the A1/A2 top-5-seed LCD; PLD_a/b/c
  refined off the grid (bottleneck.free_sphere_diameters, if config pld_refine) and the grid-only
  PLD_a/b/c of A1/A2, both from the same distance field.

For each CIF in data/raw/iza_bulk_structures/:
  1. read it with ASE and write a P1 CIF (p1_cifs/<FW>.cif);
  2. Zeo++: network -ha <setting> -r radii.rad -resex zeopp_res/<FW>.res p1_cifs/<FW>.cif,
     with radii.rad written from config geometry.radii_A;
  3. atomMKS reads the same P1 file: distance field at h_validation, refined LCD, PLD_a/b/c.
Every radius, spacing, tolerance and the Zeo++ accuracy setting comes from
config/ch4_validation.toml (or ATOMMKS_CH4_CONFIG).

-resex columns (zeo++-0.3/network.cc:455-520, calculateFreeSphereParameters):
  name, Di, Df, Dif, Df_a, Df_b, Df_c, Dif_a, Dif_b, Dif_c
  Di = largest included sphere; Df = largest free sphere over the three axes; Dif = included
  sphere along that free-sphere path; Df_i / Dif_i the same per lattice direction i.
  Zeo++ searches a max-bottleneck path through 11 copies of the cell along i, the other two
  axes periodic. If no path exists it prints 2 x (-1) = -2. We read Df_i <= 0 as "no channel",
  the same rule as atomMKS: PLD_i is None when {F > 0} does not wind.

Writes iza.csv (one row per framework), acceptance.json (the three Gate 0 numbers against the
config thresholds), misses.csv (every comparison outside zeopp_diameter_A, cause to be filled by
the miss analysis), provenance.json, and the Zeo++ inputs and outputs.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # stay within the CPU budget: parallelism is explicit below

import csv  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import ase.io  # noqa: E402
import numpy as np  # noqa: E402
from ase.neighborlist import neighbor_list  # noqa: E402

from atommks import ch4_config  # noqa: E402
from atommks.bottleneck import free_sphere_diameters  # noqa: E402
from atommks.geometry import distance_field, lcd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402

CFG = ch4_config.load()
IZA_DIR = provenance.WORKSPACE / "data" / "raw" / "iza_bulk_structures"
ZEOPP = provenance.WORKSPACE / "code" / "third_party" / "zeo++-0.3" / "network"
AXES = "abc"
FLAGS = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True) for a in sys.argv[1:] if a.startswith("--")}
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = Path(ARGS[0]) if ARGS else provenance.DERIVED / "zeopp_reference_v1"
PROCS = int(FLAGS.get("--procs", 4))
KD_WORKERS = 1  # per process; PROCS processes in all
H = float(FLAGS.get("--h", CFG.h_validation))
REUSE = Path(FLAGS["--reuse-zeopp"]) if "--reuse-zeopp" in FLAGS else None
INPUTS = Path(FLAGS["--inputs"]) if "--inputs" in FLAGS else None
TABLE = "structures.csv" if INPUTS is not None else "iza.csv"


def read_quiet(path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        atoms = ase.io.read(path)
    return atoms, sorted({str(w.message) for w in caught})


SYMOP_TAGS = ("_space_group_symop_operation_xyz", "_symmetry_equiv_pos_as_xyz")


def _symop(text):
    """'x-y,-y+1/2,z' -> (R, t): fractional rotation and translation. Linear terms in x, y, z and fractions."""
    R, t = np.zeros((3, 3)), np.zeros(3)
    for i, comp in enumerate(text.replace("'", "").replace('"', "").replace(" ", "").lower().split(",")):
        for sign, term in re.findall(r"([+-]?)([^+-]+)", comp):
            v = -1.0 if sign == "-" else 1.0
            if term in "xyz":
                R[i, "xyz".index(term)] += v
            elif "/" in term:
                num, den = term.split("/")
                t[i] += v * float(num) / float(den)
            else:
                t[i] += v * float(term)
    return R, t


def read_symops_cif(path, tol=1e-3):
    """Queue A1c (amendment 1): a CIF read by expanding the symmetry operations it lists, dropping images
    within `tol` (fractional, periodic) of one already kept: the rule of zeoscreen.structures.read_pcod.
    Returns None if the file lists no operations (then ASE reads it)."""
    from ase import Atoms
    from ase.geometry import cellpar_to_cell
    lines = [ln.strip() for ln in Path(path).read_text(errors="replace").splitlines()]
    par = {}
    for ln in lines:
        for k in ("_cell_length_a", "_cell_length_b", "_cell_length_c", "_cell_angle_alpha", "_cell_angle_beta",
                  "_cell_angle_gamma"):
            if ln.split()[:1] == [k]:
                par[k] = float(ln.split()[1].split("(")[0])
    ops, sites, i = [], [], 0
    while i < len(lines):
        if lines[i] == "loop_":
            j, tags = i + 1, []
            while j < len(lines) and lines[j].startswith("_"):
                tags.append(lines[j].split()[0])
                j += 1
            rows = []
            while j < len(lines) and lines[j] and not lines[j].startswith(("loop_", "_", "#", "data_")):
                rows.append(lines[j])
                j += 1
            if any(t in SYMOP_TAGS for t in tags):
                col = next(k for k, t in enumerate(tags) if t in SYMOP_TAGS)
                for r in rows:
                    tok = re.findall(r"'[^']*'|\"[^\"]*\"|\S+", r)
                    ops.append(_symop(tok[col] if len(tags) > 1 else r))
            if "_atom_site_fract_x" in tags:
                ix = [tags.index(t) for t in ("_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z")]
                isym = tags.index("_atom_site_type_symbol") if "_atom_site_type_symbol" in tags else tags.index("_atom_site_label")
                for r in rows:
                    tok = r.split()
                    sym = re.match(r"[A-Za-z]+", tok[isym]).group(0)
                    sites.append((sym[0].upper() + sym[1:].lower(), np.array([float(tok[k].split("(")[0]) for k in ix])))
            i = j
        else:
            i += 1
    if not ops:
        return None
    symbols, frac = [], []
    for el, p0 in sites:
        kept = []
        for R, t in ops:
            q = (R @ p0 + t) % 1.0
            if not any(np.all(np.abs((q - k + 0.5) % 1.0 - 0.5) < tol) for k in kept):
                kept.append(q)
        symbols += [el] * len(kept)
        frac += kept
    cell = cellpar_to_cell([par[k] for k in ("_cell_length_a", "_cell_length_b", "_cell_length_c", "_cell_angle_alpha",
                                             "_cell_angle_beta", "_cell_angle_gamma")])
    return Atoms(symbols, scaled_positions=np.array(frac), cell=cell, pbc=True)


def to_p1(src, dst):
    """Write the ASE reading of `src` as a P1 CIF and check that re-reading it gives the same crystal.
    With --inputs (queue A1c, amendment 1) the CIF's own symmetry operations are expanded instead
    (read_symops_cif); ASE only for files without an operation list."""
    atoms, msgs = (None, [])
    if INPUTS is not None:
        atoms = read_symops_cif(src)
        msgs = ["read by expanding the CIF's symmetry operations"] if atoms is not None else []
    if atoms is None:
        atoms, msgs = read_quiet(src)
    ase.io.write(dst, atoms, format="cif")
    back, _ = read_quiet(dst)
    dfrac = back.get_scaled_positions() - atoms.get_scaled_positions()
    dfrac -= np.round(dfrac)  # periodic: 0.99999999 and 0.0 are the same coordinate
    same = (back.get_chemical_symbols() == atoms.get_chemical_symbols()
            and np.allclose(back.cell[:], atoms.cell[:], atol=1e-8)
            and bool(np.abs(dfrac).max() < 1e-8))
    text = src.read_text(errors="replace")
    sg = re.search(r"_symmetry_space_group_name_H-M\s+'([^']+)'", text)
    return {"ase_warnings": " | ".join(msgs), "p1_roundtrip_identical": bool(same),
            "space_group": sg.group(1) if sg else ""}


def read_zeopp(fw):
    """Zeo++ values of an earlier run (--reuse-zeopp)."""
    res = REUSE / "zeopp_res" / f"{fw}.res"
    if not res.exists():
        return {"zeopp_di": None, "zeopp_df": None, "zeopp_dif": None,
                **{f"zeopp_{k}_{a}": None for k in ("df", "dif") for a in AXES},
                "zeopp_error": "no res file in reused run", "time_zeopp_s": None}
    v = [float(x) for x in res.read_text().split()[1:10]]
    return {"zeopp_di": v[0], "zeopp_df": v[1], "zeopp_dif": v[2],
            **{f"zeopp_df_{a}": v[3 + i] for i, a in enumerate(AXES)},
            **{f"zeopp_dif_{a}": v[6 + i] for i, a in enumerate(AXES)},
            "zeopp_error": "", "time_zeopp_s": None}


def run_zeopp(fw, p1, radfile):
    res = OUT / "zeopp_res" / f"{fw}.res"
    t0 = time.perf_counter()
    proc = subprocess.run([str(ZEOPP), "-ha", CFG.zeopp_high_accuracy, "-r", str(radfile), "-resex", str(res), str(p1)],
                          capture_output=True, text=True)
    dt = time.perf_counter() - t0
    (OUT / "zeopp_logs" / f"{fw}.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0 or not res.exists():
        return {"zeopp_di": None, "zeopp_df": None, "zeopp_dif": None,
                **{f"zeopp_{k}_{a}": None for k in ("df", "dif") for a in AXES},
                "zeopp_error": f"exit {proc.returncode}", "time_zeopp_s": round(dt, 3)}
    tok = res.read_text().split()
    v = [float(x) for x in tok[1:10]]
    return {"zeopp_di": v[0], "zeopp_df": v[1], "zeopp_dif": v[2],
            **{f"zeopp_df_{a}": v[3 + i] for i, a in enumerate(AXES)},
            **{f"zeopp_dif_{a}": v[6 + i] for i, a in enumerate(AXES)},
            "zeopp_error": "", "time_zeopp_s": round(dt, 3)}


def run_atommks(fw, p1):
    """LCD and PLD_a/b/c at spacing H on the P1 file, refined and grid-only. Runs in a worker process."""
    atoms, _ = read_quiet(p1)
    h = H
    t0 = time.perf_counter()
    F, grid = distance_field(atoms, h, radii=CFG.radii, r_cut=CFG.r_cut, workers=KD_WORKERS)
    t_field = time.perf_counter() - t0
    lcd_grid = 2.0 * float(F.max())
    t1 = time.perf_counter()
    lcd_ref, centre = lcd(atoms, F, grid, radii=CFG.radii, r_cut=CFG.r_cut, **CFG.lcd_kwargs())
    t2 = time.perf_counter()
    lcd_top5 = lcd(atoms, F, grid, radii=CFG.radii, r_cut=CFG.r_cut,
                   n_starts=CFG.lcd_kwargs()["n_starts"], local_maxima=False)[0]
    t3 = time.perf_counter()
    pld, info = free_sphere_diameters(atoms, F, grid, return_info=True, workers=KD_WORKERS, **CFG.pld_kwargs())
    t4 = time.perf_counter()
    grid_pld = info["grid"]
    groups = info["groups"]
    diag = {k: sum(g.get(k, 0) for g in groups) for k in ("windows", "saddles", "pockets", "pockets_explored", "ascents_failed", "edges_refined",
                                                          "band_maxima", "merged")}
    return fw, {"atommks_lcd": round(float(lcd_ref), 5), "atommks_lcd_top5": round(float(lcd_top5), 5),
                "atommks_lcd_grid": round(lcd_grid, 5),
                "atommks_lcd_centre_xyz": " ".join(f"{x:.4f}" for x in centre),
                **{f"atommks_pld_{a}": (None if p is None else round(float(p), 5)) for a, p in zip(AXES, pld)},
                **{f"atommks_pld_grid_{a}": (None if p is None else round(float(p), 5)) for a, p in zip(AXES, grid_pld)},
                "pld_refined": bool(info.get("refined")),
                "refine_consistent": all(g["consistent"] for g in groups), "refine_flags": " | ".join(info["flags"]),
                **{f"refine_{k}": v for k, v in diag.items()},
                "grid_n": "x".join(map(str, grid.n)), "n_voxels": int(np.prod(grid.n)),
                "time_field_s": round(t_field, 2), "time_lcd_s": round(t2 - t1, 3), "time_lcd_top5_s": round(t3 - t2, 3),
                "time_pld_s": round(t4 - t3, 2),
                "time_pld_refine_s": round(sum(g["time_graph_s"] + g["time_refine_s"] for g in groups), 2),
                "time_atommks_s": round(time.perf_counter() - t0, 2)}


def structure_info(p1):
    """Composition, cell, and a check that the CIF expanded correctly: in a silica framework every
    Si has 4 O within 2.0 Å and every O has 2 Si (1 in interrupted frameworks: terminal O-H)."""
    atoms, _ = read_quiet(p1)
    sym = np.array(atoms.get_chemical_symbols())
    counts = Counter(sym.tolist())
    cellpar = atoms.cell.cellpar()
    i, j, d = neighbor_list("ijd", atoms, 2.0)
    si_o = np.bincount(i[(sym[i] == "Si") & (sym[j] == "O")], minlength=len(atoms))
    o_si = np.bincount(i[(sym[i] == "O") & (sym[j] == "Si")], minlength=len(atoms))
    close = (d < 1.2) & ~(((sym[i] == "O") & (sym[j] == "H")) | ((sym[i] == "H") & (sym[j] == "O")))
    ortho = bool(np.all(np.abs(cellpar[3:] - 90) <= CFG.orthogonal_angle_tol))
    return {"n_atoms": len(atoms), "n_Si": counts.get("Si", 0), "n_O": counts.get("O", 0), "n_H": counts.get("H", 0),
            "other_elements": " ".join(sorted(set(counts) - {"Si", "O", "H"})),
            **{k: round(float(x), 4) for k, x in zip(("a", "b", "c", "alpha", "beta", "gamma"), cellpar)},
            "cell": "orthogonal" if ortho else "non-orthogonal",
            "min_dist_A": round(float(d.min()), 4) if len(d) else None,
            "Si_not_4_O": int(np.sum(si_o[sym == "Si"] != 4)),
            "O_with_1_Si": int(np.sum(o_si[sym == "O"] == 1)),
            "O_not_1_or_2_Si": int(np.sum(~np.isin(o_si[sym == "O"], (1, 2)))),
            "close_pairs_not_OH_below_1.2A": int(close.sum() // 2)}


def channel(x, zeopp):
    if x is None:
        return False
    return x > 0 if zeopp else True


def compare(row):
    tol = CFG.tol["zeopp_diameter_A"]
    ok = row["zeopp_di"] is not None  # a Zeo++ failure counts as a miss everywhere
    row["diff_lcd"] = round(row["atommks_lcd"] - row["zeopp_di"], 5) if ok else None
    row["lcd_within"] = ok and abs(row["diff_lcd"]) <= tol
    plds = [row[f"atommks_pld_{a}"] for a in AXES if row[f"atommks_pld_{a}"] is not None]
    row["atommks_pld"] = max(plds) if plds else None  # spec §3: PLD = max_i PLD_i, compare with Zeo++ Df
    row["diff_pld_max"] = round(row["atommks_pld"] - row["zeopp_df"], 5) if (plds and ok and row["zeopp_df"] > 0) else None
    row["diff_lcd_top5"] = round(row["atommks_lcd_top5"] - row["zeopp_di"], 5) if ok else None
    for a in AXES:
        z, m = row[f"zeopp_df_{a}"], row[f"atommks_pld_{a}"]
        cz, cm = channel(z, True), channel(m, False)
        row[f"channel_zeopp_{a}"], row[f"channel_atommks_{a}"] = cz, cm
        row[f"channel_agree_{a}"] = cz == cm
        row[f"diff_pld_{a}"] = round(m - z, 5) if (cz and cm) else None
        row[f"pld_within_{a}"] = (abs(m - z) <= tol) if (cz and cm) else None
        g = row[f"atommks_pld_grid_{a}"]
        row[f"diff_pld_grid_{a}"] = round(g - z, 5) if (cz and g is not None) else None
    return row


def acceptance(rows):
    tol, need, need_ch = (CFG.tol[k] for k in ("zeopp_diameter_A", "zeopp_fraction_within", "zeopp_channel_agreement"))
    n_lcd = len(rows)
    lcd_ok = sum(r["lcd_within"] for r in rows)
    ref_axes = [(r, a) for r in rows for a in AXES if r[f"channel_zeopp_{a}"]]  # axes where Zeo++ finds a channel
    pld_ok = sum(bool(r[f"pld_within_{a}"]) for r, a in ref_axes)  # atomMKS "no channel" there counts as a miss
    both = [(r, a) for r in rows for a in AXES if r[f"channel_zeopp_{a}"] and r[f"channel_atommks_{a}"]]
    all_axes = [(r, a) for r in rows for a in AXES]  # a Zeo++ failure reads as "no channel" and so disagrees
    ch_ok = sum(r[f"channel_agree_{a}"] for r, a in all_axes)
    diffs_pld = np.array([r[f"diff_pld_{a}"] for r, a in both])
    diffs_lcd = np.array([r["diff_lcd"] for r in rows if r["diff_lcd"] is not None])

    def dist(x):
        return {"n": int(len(x)), "mean": round(float(x.mean()), 4), "median": round(float(np.median(x)), 4),
                "sd": round(float(x.std()), 4), "min": round(float(x.min()), 4), "max": round(float(x.max()), 4)}

    by_cell = {}
    for cell in ("orthogonal", "non-orthogonal"):
        sub = [(r, a) for r, a in both if r["cell"] == cell]
        by_cell[cell] = {"frameworks": sum(r["cell"] == cell for r in rows),
                         "pld_axes": len(sub), "pld_within": sum(bool(r[f"pld_within_{a}"]) for r, a in sub),
                         "pld_diff": dist(np.array([r[f"diff_pld_{a}"] for r, a in sub])) if sub else None,
                         "lcd_within": sum(r["lcd_within"] for r in rows if r["cell"] == cell)}
    return {
        "h_validation_A": CFG.h_validation, "tolerance_A": tol,
        "included_sphere": {"within": lcd_ok, "n": n_lcd, "share": round(lcd_ok / n_lcd, 4), "threshold": need,
                            "pass": lcd_ok / n_lcd >= need},
        "free_sphere_per_axis": {"within": pld_ok, "n": len(ref_axes), "share": round(pld_ok / len(ref_axes), 4),
                                 "threshold": need, "pass": pld_ok / len(ref_axes) >= need,
                                 "denominator": "axes where Zeo++ finds a channel (Df_i > 0); atomMKS None there is a miss"},
        "channel_agreement": {"agree": ch_ok, "n": len(all_axes), "share": round(ch_ok / len(all_axes), 4),
                              "threshold": need_ch, "pass": ch_ok / len(all_axes) >= need_ch},
        "difference_atommks_minus_zeopp": {"lcd": dist(diffs_lcd), "pld_axes_with_channel": dist(diffs_pld),
                                           "pld_max_vs_df": dist(np.array([r["diff_pld_max"] for r in rows
                                                                            if r["diff_pld_max"] is not None]))},
        "difference_grid_only_minus_zeopp": {
            "lcd_top5_seeds": dist(np.array([r["diff_lcd_top5"] for r in rows if r.get("diff_lcd_top5") is not None])),
            "lcd_grid_max": dist(np.array([r["atommks_lcd_grid"] - r["zeopp_di"] for r in rows if r["zeopp_di"] is not None])),
            "pld_axes_with_channel": dist(np.array([r[f"diff_pld_grid_{a}"] for r, a in both
                                                    if r.get(f"diff_pld_grid_{a}") is not None]))},
        "h_A": H,
        "by_cell": by_cell,
    }


def misses(rows):
    out = []
    for r in rows:
        if not r["lcd_within"]:
            out.append({"framework": r["framework"], "quantity": "lcd", "cell": r["cell"], "zeopp": r["zeopp_di"],
                        "atommks": r["atommks_lcd"], "diff": r["diff_lcd"], "cause": ""})
        for a in AXES:
            if not r[f"channel_agree_{a}"]:
                out.append({"framework": r["framework"], "quantity": f"channel_{a}", "cell": r["cell"],
                            "zeopp": r[f"zeopp_df_{a}"], "atommks": r[f"atommks_pld_{a}"], "diff": None, "cause": ""})
            elif r[f"pld_within_{a}"] is False:
                out.append({"framework": r["framework"], "quantity": f"pld_{a}", "cell": r["cell"],
                            "zeopp": r[f"zeopp_df_{a}"], "atommks": r[f"atommks_pld_{a}"], "diff": r[f"diff_pld_{a}"],
                            "cause": ""})
    return out


def to_json(obj):
    return json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n"


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    head, state = provenance.check_tree(OUT, "--allow-dirty" in FLAGS)
    for sub in ("p1_cifs", "zeopp_res", "zeopp_logs"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    if INPUTS is None:
        entries = [(c.stem, c, "iza", None) for c in sorted(IZA_DIR.glob("*.cif"))]
    else:
        with open(INPUTS) as fh:
            entries = [(r["framework"], provenance.WORKSPACE / r["path"], r["set"], int(r["expected_n_atoms"]))
                       for r in csv.DictReader(fh)]
    if "--only" in FLAGS:
        keep = set(FLAGS["--only"].split(","))
        entries = [e for e in entries if e[0] in keep]
    cifs = [e[1] for e in entries]
    radfile = OUT / "radii.rad"
    radfile.write_text("".join(f"{el} {r}\n" for el, r in CFG.radii.items()))

    if REUSE is not None:
        if (REUSE / "radii.rad").read_text() != radfile.read_text():
            sys.exit(f"{REUSE}/radii.rad differs from the config radii; rerun Zeo++ instead of reusing it")
    p1_dir = (REUSE if REUSE is not None else OUT) / "p1_cifs"
    rows, failures = {}, []
    for fw, src, group, expected in entries:
        p1 = p1_dir / f"{fw}.cif"
        if REUSE is None:
            row = {"framework": fw, "set": group, **to_p1(src, p1)}
        else:
            row = {"framework": fw, "set": group, "ase_warnings": "", "p1_roundtrip_identical": None, "space_group": ""}
            text = src.read_text(errors="replace")
            sg = re.search(r"_symmetry_space_group_name_H-M\s+'([^']+)'", text)
            row["space_group"] = sg.group(1) if sg else ""
        row.update(structure_info(p1))
        if expected is not None:  # queue A1c reader rule (pre-registered)
            why = []
            if row["n_atoms"] != expected:
                why.append(f"{row['n_atoms']} atoms, expected {expected}")
            if row["n_O"] != 2 * row["n_Si"] or row["other_elements"] or row["n_H"]:
                why.append(f"composition Si{row['n_Si']} O{row['n_O']} H{row['n_H']} {row['other_elements']}".strip())
            if row["min_dist_A"] is not None and row["min_dist_A"] < 1.2:
                why.append(f"atoms {row['min_dist_A']} A apart")
            if why:
                failures.append({**row, "source": str(src.relative_to(provenance.WORKSPACE)), "reason": "; ".join(why)})
                print(f"reader failure {fw}: {'; '.join(why)}", flush=True)
                continue
        row.update(run_zeopp(fw, p1, radfile) if REUSE is None else read_zeopp(fw))
        rows[fw] = row
        print(f"zeo++ {fw}: Di {row.get('zeopp_di')} Df {[row.get(f'zeopp_df_{a}') for a in AXES]}", flush=True)
    if failures:
        write_csv(OUT / "reader_failures.csv", failures)

    voxels = {fw: np.prod([np.ceil(rows[fw][x] / H) for x in "abc"]) for fw in rows}
    order = sorted(rows, key=lambda fw: -voxels[fw])  # biggest grids first, so the pool ends evenly
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=PROCS) as pool:
        futures = [pool.submit(run_atommks, fw, p1_dir / f"{fw}.cif") for fw in order]
        for k, fut in enumerate(as_completed(futures), 1):
            fw, vals = fut.result()
            rows[fw].update(vals)
            print(f"[{k}/{len(order)} {time.perf_counter() - t_start:.0f}s] atomMKS {fw}: LCD {vals['atommks_lcd']} "
                  f"PLD {[vals[f'atommks_pld_{a}'] for a in AXES]} ({vals['time_atommks_s']} s)", flush=True)

    table = [compare(rows[fw]) for fw in sorted(rows)]
    write_csv(OUT / TABLE, table)
    acc = acceptance(table)
    if INPUTS is not None:
        acc["by_set"] = {g: acceptance([r for r in table if r["set"] == g]) for g in sorted({r["set"] for r in table})}
        acc["reader_failures"] = [{"framework": f["framework"], "set": f["set"], "reason": f["reason"]} for f in failures]
    (OUT / "acceptance.json").write_text(to_json(acc))
    miss = misses(table)
    if miss:
        write_csv(OUT / "misses.csv", miss)
    zeopp_version = (provenance.WORKSPACE / "code" / "third_party" / "zeo++-0.3" / "NEWS").read_text().splitlines()[0]
    reuse = None
    if REUSE is not None:
        reuse = {"folder": str(REUSE.resolve().relative_to(provenance.WORKSPACE)) if REUSE.resolve().is_relative_to(provenance.WORKSPACE) else str(REUSE),
                 "p1_cifs_manifest_sha256": provenance.manifest_sha256(sorted((REUSE / "p1_cifs").glob("*.cif"))),
                 "zeopp_res_manifest_sha256": provenance.manifest_sha256(sorted((REUSE / "zeopp_res").glob("*.res"))),
                 "iza_csv_sha256": provenance.sha256(REUSE / "iza.csv") if (REUSE / "iza.csv").exists() else None}
    prov = provenance.record(
        __file__, CFG, head, state,
        inputs={"folder": "data/raw/iza_bulk_structures" if INPUTS is None else "see inputs_csv", "n_cif": len(cifs),
                "manifest_sha256": provenance.manifest_sha256(cifs),
                "inputs_csv": None if INPUTS is None else str(INPUTS), "inputs_csv_sha256":
                None if INPUTS is None else provenance.sha256(INPUTS)},
        reused_zeopp_run=reuse,
        sha256={p: provenance.sha256(provenance.PKG / p) for p in
                ("atommks/geometry.py", "atommks/percolation.py", "atommks/bottleneck.py", "config/ch4_validation.toml",
                 "scripts/ch4/zeopp_reference.py")} | {"zeopp_network_binary": provenance.sha256(ZEOPP)},
        zeopp={"binary": "code/third_party/zeo++-0.3/network", "source": "archive/phd_assets/atom-testbed/n2dm/pore-analytics/zeo++-0.3",
               "folder_name": "zeo++-0.3", "NEWS_first_line": zeopp_version,
               "command": f"network -ha {CFG.zeopp_high_accuracy} -r radii.rad -resex zeopp_res/<FW>.res p1_cifs/<FW>.cif",
               "radii_file": radfile.read_text()},
        parameters={"h_A": H, "h_validation_A": CFG.h_validation, "radii_A": CFG.radii, "r_cut_A": CFG.r_cut,
                    "bisection_tol_r_A": CFG.bisection_tol, "refinement": CFG.refinement,
                    "lcd_refinement": "Nelder-Mead from config [refinement] seeds (lcd_top5 column: the 5 highest voxels)",
                    "processes": PROCS, "kdtree_workers_per_process": KD_WORKERS,
                    "orthogonal_angle_tol_deg": CFG.orthogonal_angle_tol,
                    "tolerances": {k: CFG.tol[k] for k in ("zeopp_diameter_A", "zeopp_fraction_within", "zeopp_channel_agreement")}},
        wall_time_s=round(time.perf_counter() - t_start, 1),
    )
    (OUT / "provenance.json").write_text(to_json(prov))
    print(to_json(acc))
    print(f"{len(miss)} misses; wrote {OUT}")


if __name__ == "__main__":
    main()
