"""Item M2 of the MKS work order (notes/mks_two_point_work_order.md §6.3): checks of the grid measures and the
two-point statistics against known answers and other tools.

Four tables, each with the expectation §6.3 sets, marked met or missed (a miss is a finding, not a setting to
tune):
  1. zeopp        volume fraction and surface area computed from the grid against Zeo++ 0.3 on the 231 IZA
                  frameworks, probe radii 0, 1.0, 1.5, 2.0 Å, h = 0.1 Å (§6.3.1); Zeo++'s own spread with a
                  second random seed on 20 frameworks; accessible parts; the slope cross-check for the record.
  2. invariance   the 20 frameworks and four re-descriptions of PROGRESS SQ-13, each through distance_field
                  afresh, h = 0.2 and 0.1 Å (§6.3.2).
  3. convergence  the seeded 240-structure Wang sample of the planner's two_point_ladder_design.py (seed
                  20261205), h = 0.2 and 0.1 Å, the first 24 also at 0.05 Å (§6.3.3).
  4. cost         seconds and peak memory per stage on the 12 frameworks of SQ-11, one core, one thread (§6.3.4).

Run from code/atomMKS (or a clean worktree of it), detached from the editor, one stage at a time:
    VIRTUAL_ENV= uv run python scripts/ch4/twopoint_checks.py <stage> [--out=DIR] [--allow-dirty] [--only=A,B]
Stages that compute (resumable: a part whose file exists is skipped):
    convergence-run [--h=0.1]   zeopp-run   seed-run   invariance-run [--h=0.2]   cost-run
    build-zeopp-seed --seed=S   (a copy of Zeo++ 0.3 that differs only in its random seed; see below)
    area-reference              (table 1 diagnostic: dimer closed form, exact-geometry Monte Carlo)
    delta-check                 (table 1 diagnostic: the area error at a finer grid and a narrower shell)
Stages that read the parts and write the tables (no computation of features):
    tables     (convergence, zeopp, invariance, cost tables and README.md)
Default OUT: <workspace>/data/derived/twopoint_validation_v1 (needs a clean atomMKS tree).

No file holding a diffusion or adsorption value is opened (work order §3 rule 1). The Wang structures are read
with structure_readers.list_wang()/read(); data/derived/wang_descriptors_v1/summary.csv gives the channel
direction (`channel_winding_vector`) and the sample of table 3; data/derived/iza_descriptors_v1/summary.csv the
per-axis PLDs (to pick the fixed direction of table 2). Neither holds a label.

Zeo++ 0.3 (code/third_party/zeo++-0.3, read before use):
  - `-vol r_chan r_probe N`: N points drawn uniformly in fractional coordinates; a point counts if it lies
    outside every atom inflated by r_probe (networkaccessibility.cc:47-48 inflates; area_and_volume.cc:187-600
    samples). So AV + NAV is the probe-CENTRE volume, our phi_t at t = r_probe. AV is the part in channels found
    with radius max(0, r_chan - r_probe) on the inflated atoms (networkaccessibility.cc:64), i.e. with
    r_chan = r_probe the components of {F > t} that percolate; NAV the rest (pockets).
  - `-sa r_chan r_probe N`: N points per atom on the sphere of radius r_atom + r_probe; a point counts if it is
    in no other inflated atom (area_and_volume.cc:1677-1918). So ASA + NASA is the area of the probe-CENTRE
    surface, our surface F = t; ASA the part on channels, NASA on pockets.
  - A probe radius of 0 is accepted (atoms not inflated; checked on AFI before this run).
  - The random seed is a compile-time constant, `randSeed = 994879221` in voronoicell.h, used by srand() in
    calcAV and calcASA; it cannot be set at run time. `build-zeopp-seed --seed=S` copies the source tree,
    changes that one constant, rebuilds with the same Makefiles, and checks that the copy differs from the
    original source by that line only and gives the same -resex output.
Calling convention as scripts/ch4/zeopp_reference.py: `network -ha DEF -r radii.rad ... p1_cifs/<FW>.cif`, the
same P1 files A2 gave both programs (data/derived/zeopp_reference_v1/p1_cifs/), radii from the config.
Sample counts as the work order says: -vol t t 50000, -sa t t 2000.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["ATOMMKS_WORKERS"] = "1"

import ast  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import resource  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from importlib.metadata import version  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402
import structure_readers as R  # noqa: E402

from atommks import ch4_config  # noqa: E402
from atommks.descriptors import accessible_fraction  # noqa: E402
from atommks.geometry import RADII, distance_field  # noqa: E402
from atommks.measures import accessible_surface_area, grid_measures, level_mask, scalar_field  # noqa: E402
from atommks.measures import surface_area, volume_fraction  # noqa: E402
from atommks.twopoint import (TwoPointSettings, autocorrelation, channel_direction,  # noqa: E402
                              lag_average_stack, surface_area_from_slope, two_point_features)

CFG = ch4_config.load()
TP = TwoPointSettings.load()
WS = provenance.WORKSPACE
P1_DIR = provenance.DERIVED / "zeopp_reference_v1" / "p1_cifs"
A2_RADII = provenance.DERIVED / "zeopp_reference_v1" / "radii.rad"
ZEOPP_SRC = WS / "code" / "third_party" / "zeo++-0.3"
ZEOPP = ZEOPP_SRC / "network"
ZEOPP_SEED_DEFAULT = 994879221
WANG_SUMMARY = provenance.DERIVED / "wang_descriptors_v1" / "summary.csv"
IZA_SUMMARY = provenance.DERIVED / "iza_descriptors_v1" / "summary.csv"
BENCH = provenance.DERIVED / "pore_tool_benchmark_v1"
MANIFEST = BENCH / "inputs" / "manifest.csv"

FLAGS = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True) for a in sys.argv[2:] if a.startswith("--")}
STAGE = sys.argv[1] if len(sys.argv) > 1 else "help"
OUT = Path(FLAGS["--out"]) if "--out" in FLAGS else provenance.DERIVED / "twopoint_validation_v1"
ONLY = set(FLAGS["--only"].split(",")) if "--only" in FLAGS else None

# Table 1 (§6.3.1)
Z_LEVELS = (0.0, 1.0, 1.5, 2.0)
Z_H = 0.1
Z_NVOL, Z_NSA = 50000, 2000
SEED_B = 20261206  # the second Zeo++ seed (any constant other than the default)
# Table 3 (§6.3.3): exactly the planner's sample
SAMPLE_N, SAMPLE_SEED, SAMPLE_EXCLUDED = 240, 20261205, {"h8117607"}
FIRST = 24
# Memory: the 18-column stack of two_point_features is 18 x 8 bytes per voxel. Above this many bytes the same
# sums are taken in groups of columns (`features`); each column's weighted sum is computed independently, so
# the numbers are the same (checked bit for bit by `selfcheck`, run before every computing stage).
STACK_LIMIT_BYTES = 2.5e9


# --- small helpers ----------------------------------------------------------------------------------------

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    line = f"{now()} {msg}"
    print(line, flush=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    with open(OUT / "logs" / f"{STAGE}.log", "a") as f:
        f.write(line + "\n")


def sha256_file(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def atomic_savez(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def to_json(obj):
    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if hasattr(o, "item"):
            return o.item()
        return str(o)
    return json.dumps(obj, indent=1, default=default) + "\n"


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def read_quiet(path):
    import ase.io
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ase.io.read(path)


def head_and_state():
    """(commit, tree state) of code/atomMKS; refuses a dirty tree for an output in data/derived/."""
    return provenance.check_tree(OUT, "--allow-dirty" in FLAGS)


def provenance_block(head, state, **extra):
    return {"script": f"code/atomMKS/{Path(__file__).resolve().relative_to(provenance.PKG)}",
            "stage": STAGE, "date_utc": now(), "git_head": head, "working_tree": state,
            "config_sha256": {"config/ch4_validation.toml": CFG.sha256 if hasattr(CFG, "sha256") else
                              sha256_file(provenance.PKG / "config" / "ch4_validation.toml"),
                              "config/mks_twopoint.toml": TP.sha256},
            "radii_A": CFG.radii, "r_cut_A": CFG.r_cut,
            "versions": {p: version(p) for p in ("numpy", "scipy", "ase")} | {"python": sys.version.split()[0]},
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                       "MKL_NUM_THREADS", "ATOMMKS_WORKERS")},
            **extra}


# --- features with bounded memory --------------------------------------------------------------------------

def features(F, grid, u, settings=TP, limit=STACK_LIMIT_BYTES):
    """`twopoint.two_point_features`, unchanged, when its 18-column stack fits in `limit` bytes; otherwise the
    same quantities with the autocorrelations applied in groups of columns (the lag weights are enumerated once
    per group). Returns the dict of two_point_features (timing_s has the grouped stages' times)."""
    F = np.asarray(F)
    n_cols = len(settings.levels) + 1
    if F.size * n_cols * 8 <= limit:
        out = two_point_features(F, grid, u, settings)
        out["grouped"] = 1
        return out
    T = {}
    t0 = time.perf_counter()
    levels = np.asarray(settings.levels, dtype=np.float64)
    phi, area = grid_measures(F, levels, settings.delta)
    scalar_mean = float(scalar_field(F, settings.scalar_cutoff).mean())
    T["measures"] = time.perf_counter() - t0
    filled = [i for i in range(len(levels)) if phi[i] > 0]
    cols = [("level", i) for i in filled] + [("scalar", None)]
    per = max(1, int(limit // (F.size * 8)))
    groups = [cols[k:k + per] for k in range(0, len(cols), per)]
    radial_nodes, axial_nodes = settings.radial_nodes(), settings.axial_nodes(u)
    rv, av = {}, {}
    T["autocorrelation"] = T["radial"] = T["axial"] = 0.0
    for grp in groups:
        t0 = time.perf_counter()
        stack = np.empty((F.size, len(grp)))
        for c, (kind, i) in enumerate(grp):
            m = level_mask(F, levels[i]) if kind == "level" else scalar_field(F, settings.scalar_cutoff)
            stack[:, c] = autocorrelation(m).ravel()
            del m
        T["autocorrelation"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        v, rw = lag_average_stack(stack, grid, radial_nodes, settings.lags_per_chunk)
        T["radial"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        a, aw = lag_average_stack(stack, grid, axial_nodes, settings.lags_per_chunk)
        T["axial"] += time.perf_counter() - t0
        del stack
        for c, key in enumerate(grp):
            rv[key], av[key] = v[c], a[c]
    radial = np.zeros((len(levels),) + radial_nodes.shape)
    axial = np.zeros((len(levels),) + axial_nodes.shape)
    for i in filled:
        radial[i], axial[i] = rv[("level", i)], av[("level", i)]
    empty = phi == 0
    return {"levels": levels, "phi": phi, "area": area, "radial": radial, "axial": axial,
            "scalar_mean": scalar_mean, "scalar_radial": rv[("scalar", None)], "scalar_axial": av[("scalar", None)],
            "radial_weight": rw, "axial_weight": aw,
            "radial_weight_min": float(rw.min()), "axial_weight_min": float(aw.min()),
            "empty_levels": empty, "n_empty_levels": int(empty.sum()), "n_voxels": int(F.size),
            "u": np.asarray(axial_nodes.u), "settings_sha256": settings.sha256,
            "timing_s": {k: round(v, 4) for k, v in T.items()}, "grouped": len(groups)}


FEATURE_KEYS = ("phi", "area", "radial", "axial", "scalar_mean", "scalar_radial", "scalar_axial", "radial_weight",
                "axial_weight", "u")


def selfcheck():
    """The grouped path of `features` gives the same numbers as two_point_features: bit for bit on two Wang
    structures at h = 0.2 with a tiny stack limit (one column per group and three per group)."""
    wang = {i: (p, r) for i, p, r in R.list_wang()}
    res = {}
    for sid in ("h8001310", "bof"):
        atoms = R.read(*wang[sid])[0]
        F, grid = distance_field(atoms, 0.2, radii=CFG.radii, r_cut=CFG.r_cut, workers=1)
        u = channel_direction([0, 0, 1], grid.cell)
        ref = two_point_features(F, grid, u, TP)
        for per in (1, 3):
            got = features(F, grid, u, TP, limit=F.size * 8 * per)
            assert got["grouped"] > 1
            same = all(np.array_equal(np.asarray(ref[k]), np.asarray(got[k])) for k in FEATURE_KEYS)
            res[f"{sid} {per} column(s) per group"] = same
    ok = all(res.values())
    log(f"selfcheck: grouped features bit-identical to two_point_features: {ok} {res}")
    if not ok:
        sys.exit("selfcheck failed: the grouped path differs from two_point_features")
    return res


def feature_arrays(feat):
    return {k: np.asarray(feat[k]) for k in FEATURE_KEYS} | {
        "empty_levels": np.asarray(feat["empty_levels"]), "grouped": np.asarray(feat["grouped"])}


# --- table 3: convergence (§6.3.3) -------------------------------------------------------------------------

def convergence_sample():
    """The planner's 240 ids (two_point_ladder_design.py main(): summary rows of Wang structures with a channel
    vector, h8117607 left out, sorted by id; numpy default_rng(20261205).choice(n, 240, replace=False), sorted)."""
    wang = {i: (p, r) for i, p, r in R.list_wang()}
    with open(WANG_SUMMARY) as fh:
        rows = [r for r in csv.DictReader(fh)
                if r["id"] in wang and r["id"] not in SAMPLE_EXCLUDED and r["channel_winding_vector"].strip()]
    rows.sort(key=lambda r: r["id"])
    pick = np.sort(np.random.default_rng(SAMPLE_SEED).choice(len(rows), SAMPLE_N, replace=False))
    return [(rows[i]["id"], *wang[rows[i]["id"]], [int(x) for x in rows[i]["channel_winding_vector"].split()])
            for i in pick], len(rows)


def convergence_one(sid, path, reader, wv, h, part):
    t0 = time.perf_counter()
    atoms = R.read(path, reader)[0]
    F, grid = distance_field(atoms, h, radii=CFG.radii, r_cut=CFG.r_cut, workers=1)
    t_field = time.perf_counter() - t0
    u = channel_direction(wv, grid.cell)
    feat = features(F, grid, u, TP)
    atomic_savez(part, **feature_arrays(feat), n=np.asarray(grid.n), cell=np.asarray(grid.cell, dtype=np.float64),
                 h=np.asarray(h), winding=np.asarray(wv),
                 timing=np.asarray([t_field] + [feat["timing_s"][k] for k in
                                                ("measures", "autocorrelation", "radial", "axial")]),
                 peak_rss_mb=np.asarray(peak_rss_mb()))
    return int(np.prod(grid.n)), time.perf_counter() - t0


def stage_convergence_run():
    head, state = head_and_state()
    h = float(FLAGS.get("--h", 0.1))
    sample, n_rows = convergence_sample()
    ids = [s[0] for s in sample]
    d = OUT / "convergence"
    d.mkdir(parents=True, exist_ok=True)
    atomic_write_text(d / "sample_ids.txt", "".join(f"{i}\n" for i in ids))
    todo = sample if abs(h - 0.05) > 1e-12 else sample[:FIRST]
    if ONLY:
        todo = [s for s in todo if s[0] in ONLY]
    log(f"convergence-run h={h}: {len(todo)} structures (sample of {SAMPLE_N} from {n_rows}, seed {SAMPLE_SEED}); "
        f"atomMKS {head[:7]} ({state}); radii {CFG.radii} (geometry.RADII {RADII})")
    if not (d / "selfcheck.json").exists():
        atomic_write_text(d / "selfcheck.json", to_json({"result": selfcheck(), **provenance_block(head, state)}))
    for k, (sid, path, reader, wv) in enumerate(todo):
        part = d / f"h{h:g}" / f"{sid}.npz"
        if part.exists():
            continue
        try:
            nvox, dt = convergence_one(sid, path, reader, wv, h, part)
            log(f"  [{k + 1}/{len(todo)}] {sid} h={h} {nvox:,} voxels {dt:.1f} s, peak {peak_rss_mb():.0f} MB")
        except Exception:
            log(f"  FAILED {sid} h={h}\n{traceback.format_exc()}")
    atomic_write_text(d / f"h{h:g}" / "run.json", to_json(provenance_block(head, state, h_A=h, n=len(todo))))
    log(f"convergence-run h={h} done")


# --- table 1: Zeo++ (§6.3.1) -------------------------------------------------------------------------------

def zeopp_binary(seed):
    if seed == ZEOPP_SEED_DEFAULT:
        return ZEOPP
    return OUT / f"zeopp_seed_{seed}" / "network"


def parse_zeopp(text, keys):
    out = {}
    for k in keys:
        m = re.search(rf"(?<![A-Za-z_]){re.escape(k)}:?\s+(\S+)", text)
        out[k] = float(m.group(1)) if m else None
    return out


def run_zeopp(fw, t, nvol, nsa, seed, outdir):
    """One Zeo++ call with -vol and -sa at probe radius t (channel radius t). Returns the parsed numbers."""
    outdir.mkdir(parents=True, exist_ok=True)
    stem = f"{fw}_t{t:g}_v{nvol}_s{nsa}"
    vol, sa, logf = outdir / f"{stem}.vol", outdir / f"{stem}.sa", outdir / f"{stem}.log"
    if not (vol.exists() and sa.exists()):
        cmd = [str(zeopp_binary(seed)), "-ha", CFG.zeopp_high_accuracy, "-r", str(OUT / "zeopp" / "radii.rad"),
               "-vol", f"{t:g}", f"{t:g}", str(nvol), str(vol), "-sa", f"{t:g}", f"{t:g}", str(nsa), str(sa),
               str(P1_DIR / f"{fw}.cif")]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=outdir)
        dt = time.perf_counter() - t0
        logf.write_text(" ".join(cmd) + f"\n# exit {proc.returncode}, {dt:.3f} s\n" + proc.stdout + proc.stderr)
        if proc.returncode != 0 or not (vol.exists() and sa.exists()):
            raise RuntimeError(f"Zeo++ failed on {fw} t={t}: exit {proc.returncode}")
    vt, st, lt = vol.read_text(), sa.read_text(), logf.read_text()
    v = parse_zeopp(vt, ["Unitcell_volume", "AV_Volume_fraction", "NAV_Volume_fraction", "Number_of_channels",
                         "Number_of_pockets"])
    s = parse_zeopp(st, ["ASA_A^2", "NASA_A^2", "Number_of_channels", "Number_of_pockets"])
    m = re.search(r"# exit 0, ([0-9.]+) s", lt)
    return {"V": v["Unitcell_volume"], "av": v["AV_Volume_fraction"], "nav": v["NAV_Volume_fraction"],
            "vol_channels": v["Number_of_channels"], "vol_pockets": v["Number_of_pockets"],
            "asa": s["ASA_A^2"], "nasa": s["NASA_A^2"], "sa_channels": s["Number_of_channels"],
            "sa_pockets": s["Number_of_pockets"], "resampled": "Resampled" in lt,
            "seconds": float(m.group(1)) if m else None}


def zeopp_frameworks():
    fws = sorted(p.stem for p in P1_DIR.glob("*.cif"))
    assert len(fws) == 231, len(fws)
    return fws


def atommks_levels(fw, levels, h=Z_H):
    """Grid measures of one P1 file at the given levels: volume fraction and surface area (total, §5.3),
    accessible fraction (descriptors.accessible_fraction) and accessible area (measures.accessible_surface_area,
    with its unreached part), and the slope cross-check. Areas in Å^2 per cell."""
    atoms = read_quiet(P1_DIR / f"{fw}.cif")
    t0 = time.perf_counter()
    F, grid = distance_field(atoms, h, radii=CFG.radii, r_cut=CFG.r_cut, workers=1)
    t_field = time.perf_counter() - t0
    V = float(abs(np.linalg.det(np.asarray(grid.cell, dtype=np.float64))))
    flat = F.ravel()
    out = {"V": V, "n": list(map(int, grid.n)), "F_max": float(F.max()), "t_field_s": t_field, "levels": {}}
    for t in levels:
        t1 = time.perf_counter()
        phi = volume_fraction(F, t)
        sig = surface_area(F, t, TP.delta)
        # the raw shell weight, before §5.3's "a level with no voxel has area 0" (recorded, not used)
        sel = (flat > np.float64(t) - TP.delta) & (flat < np.float64(t) + TP.delta)
        raw = float(np.maximum(0.0, 1.0 - np.abs(flat[sel].astype(np.float64) - t) / TP.delta).sum()
                    / F.size / TP.delta)
        acc_phi = accessible_fraction(F, grid.pbc, t)
        parts = accessible_surface_area(F, grid, t, TP.delta, parts=True, workers=1)
        slope = (surface_area_from_slope(autocorrelation(level_mask(F, t)), grid, TP.slope_r_fit, TP.slope_order)
                 if phi > 0 else None)
        out["levels"][f"{t:g}"] = {
            "phi": phi, "area_A2": sig * V, "shell_raw_A2": raw * V, "acc_phi": acc_phi,
            "acc_area_A2": parts["accessible"] * V, "unreached_A2": parts["unreached"] * V,
            "n_unreached": parts["n_unreached"], "n_solid_shell": parts["n_solid_shell"], "reach_A": parts["reach"],
            "slope_area_A2": None if slope is None else slope * V, "seconds": time.perf_counter() - t1}
    out["peak_rss_mb"] = peak_rss_mb()
    return out


def stage_zeopp_run():
    head, state = head_and_state()
    d = OUT / "zeopp"
    (d / "parts").mkdir(parents=True, exist_ok=True)
    rad = d / "radii.rad"
    rad.write_text("".join(f"{el} {r}\n" for el, r in CFG.radii.items()))
    if rad.read_text() != A2_RADII.read_text():
        sys.exit(f"{rad} differs from A2's {A2_RADII}")
    fws = zeopp_frameworks()
    if ONLY:
        fws = [f for f in fws if f in ONLY]
    log(f"zeopp-run: {len(fws)} frameworks, levels {Z_LEVELS}, h={Z_H}; Zeo++ -vol t t {Z_NVOL}, -sa t t {Z_NSA}; "
        f"atomMKS {head[:7]} ({state}); Zeo++ {sha256_file(ZEOPP)[:12]}")
    for k, fw in enumerate(fws):
        part = d / "parts" / f"{fw}.json"
        if part.exists():
            continue
        try:
            t0 = time.perf_counter()
            rec = {"framework": fw, "atommks": atommks_levels(fw, Z_LEVELS)}
            t1 = time.perf_counter()
            rec["zeopp"] = {f"{t:g}": run_zeopp(fw, t, Z_NVOL, Z_NSA, ZEOPP_SEED_DEFAULT,
                                                d / f"zeopp_out_seed{ZEOPP_SEED_DEFAULT}") for t in Z_LEVELS}
            rec["seconds"] = {"atommks": t1 - t0, "zeopp": time.perf_counter() - t1}
            rec["git_head"] = head
            atomic_write_text(part, to_json(rec))
            log(f"  [{k + 1}/{len(fws)}] {fw} {rec['atommks']['n']} atomMKS {t1 - t0:.1f} s, Zeo++ "
                f"{rec['seconds']['zeopp']:.1f} s, peak {peak_rss_mb():.0f} MB")
        except Exception:
            log(f"  FAILED {fw}\n{traceback.format_exc()}")
    atomic_write_text(d / "run.json", to_json(provenance_block(
        head, state, levels_A=Z_LEVELS, h_A=Z_H, zeopp_samples={"vol": Z_NVOL, "sa_per_atom": Z_NSA},
        zeopp_binary=str(ZEOPP.relative_to(WS)), zeopp_sha256=sha256_file(ZEOPP),
        zeopp_seed=ZEOPP_SEED_DEFAULT, p1_dir=str(P1_DIR.relative_to(WS)))))
    log("zeopp-run done")


def invariance_frameworks():
    with open(MANIFEST) as fh:
        rows = [r for r in csv.DictReader(fh) if r["set"] == "invariance"]
    return sorted({r["base"].split("__")[0] for r in rows}), rows


def stage_seed_run():
    """Zeo++'s own spread: the 20 frameworks of SQ-13 with the default seed and with SEED_B (same sample
    counts); `--extra=FW,FW` adds frameworks (e.g. the worst five of table 1), `--scale=K` multiplies both sample
    counts (a run with K x the samples, default seed and SEED_B)."""
    head, state = head_and_state()
    d = OUT / "zeopp"
    fws, _ = invariance_frameworks()
    if "--extra" in FLAGS:
        fws = sorted(set(fws) | set(FLAGS["--extra"].split(",")))
    if ONLY:
        fws = [f for f in fws if f in ONLY]
    k = int(FLAGS.get("--scale", 1))
    seeds = [ZEOPP_SEED_DEFAULT, SEED_B]
    if not zeopp_binary(SEED_B).exists():
        sys.exit(f"build the seed variant first: build-zeopp-seed --seed={SEED_B}")
    log(f"seed-run: {len(fws)} frameworks x {len(Z_LEVELS)} levels x seeds {seeds}, samples x{k}")
    for fw in fws:
        for seed in seeds:
            for t in Z_LEVELS:
                try:
                    run_zeopp(fw, t, Z_NVOL * k, Z_NSA * k, seed, d / f"zeopp_out_seed{seed}")
                except Exception:
                    log(f"  FAILED {fw} t={t} seed={seed}\n{traceback.format_exc()}")
        log(f"  {fw} done")
    atomic_write_text(d / f"seed_run_x{k}.json", to_json(provenance_block(
        head, state, frameworks=fws, seeds=seeds, scale=k,
        zeopp_sha256={str(s): sha256_file(zeopp_binary(s)) for s in seeds})))
    log("seed-run done")


def stage_build_zeopp_seed():
    """A copy of code/third_party/zeo++-0.3 that differs only in the constant randSeed (voronoicell.h), built
    with the same Makefiles, under OUT/zeopp_seed_<S>/. Checks: the sources (*.cc, *.h, Makefiles) differ from
    the original by that one line; the -resex output (no random numbers) is identical on three frameworks."""
    seed = int(FLAGS["--seed"])
    dst = OUT / f"zeopp_seed_{seed}"
    if (dst / "network").exists():
        log(f"{dst}/network exists")
        return
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(ZEOPP_SRC, dst, ignore=shutil.ignore_patterns("*.o", "network", "framework_builder",
                                                                   "molecule_to_abstract", "*.a"))
    h = dst / "voronoicell.h"
    text = h.read_text()
    old = f"const unsigned int randSeed = {ZEOPP_SEED_DEFAULT};"
    assert text.count(old) == 1, "randSeed line not found once"
    h.write_text(text.replace(old, f"const unsigned int randSeed = {seed};"))
    for cwd in (dst / "voro++" / "src", dst):
        p = subprocess.run(["make"], cwd=cwd, capture_output=True, text=True)
        (OUT / "logs").mkdir(parents=True, exist_ok=True)
        (OUT / "logs" / f"build_zeopp_seed_{seed}_{cwd.name}.log").write_text(p.stdout + p.stderr)
        if p.returncode != 0:
            sys.exit(f"make failed in {cwd}")
    diff = subprocess.run(["diff", "-r", "-q", "-x", "*.o", "-x", "*.a", "-x", "network", "-x", "framework_builder",
                           "-x", "molecule_to_abstract", "-x", "*.so", "-x", "*.dylib", str(ZEOPP_SRC), str(dst)],
                          capture_output=True, text=True).stdout
    line_diff = subprocess.run(["diff", str(ZEOPP_SRC / "voronoicell.h"), str(h)], capture_output=True,
                               text=True).stdout
    same = {}
    tmp = OUT / "logs" / f"seed_{seed}_resex"
    tmp.mkdir(parents=True, exist_ok=True)
    rad = tmp / "radii.rad"
    rad.write_text(A2_RADII.read_text())
    for fw in ("AFI", "MFI", "LTA"):
        res = []
        for b in (ZEOPP, dst / "network"):
            o = tmp / f"{fw}_{b.parent.name}.res"
            subprocess.run([str(b), "-ha", CFG.zeopp_high_accuracy, "-r", str(rad), "-resex", str(o),
                            str(P1_DIR / f"{fw}.cif")], capture_output=True, text=True)
            res.append(o.read_text().split()[1:])
        same[fw] = res[0] == res[1]
    rec = {"seed": seed, "default_seed": ZEOPP_SEED_DEFAULT, "source": str(ZEOPP_SRC.relative_to(WS)),
           "copy": str(dst), "files_differing": diff, "voronoicell_h_diff": line_diff,
           "resex_identical": same, "sha256_network": sha256_file(dst / "network"),
           "sha256_original_network": sha256_file(ZEOPP), "date_utc": now()}
    atomic_write_text(OUT / "zeopp" / f"seed_build_{seed}.json", to_json(rec))
    log(f"build-zeopp-seed {seed}: {rec}")
    if not all(same.values()) or diff.strip().count("\n") > 0 or "voronoicell.h" not in diff:
        sys.exit("seed variant check failed: see the json")


MC_PER_ATOM, MC_VOL, MC_SEED = 50000, 1_000_000, 20261208
DIMER_D = (1.6, 2.2, 2.6)  # Å; 1.6 is the Si-O bond
DIMER_T = (0.0, 1.0, 2.0)
DIMER_H = (0.2, 0.1, 0.05)


def stage_area_reference():
    """Diagnostic for table 1 (added after its first run showed the area at t = 0 below Zeo++ on almost every
    framework). Two references that do not use the shell estimate:
      (a) closed form: two equal spheres R = 1.35 Å at distance d in a 12 Å cubic cell, generic orientation;
          the surface F = t is the union of two spheres of radius R + t, area 4 pi (R + t)(R + t + d / 2)
          (d < 2 (R + t)); against surface_area(F, t) x V at h = 0.2, 0.1, 0.05;
      (b) exact-geometry Monte Carlo on the 20 SQ-13 frameworks at the four levels: area = sum over atoms of
          4 pi (r_i + t)^2 x the share of MC_PER_ATOM uniform points on that sphere with F(p) >= t (F evaluated off
          the grid by geometry.PeriodicField, i.e. in no other inflated atom); volume = share of MC_VOL uniform
          points in the cell with F(p) >= t. Seeded. Nothing here changes a definition."""
    from ase import Atoms
    from atommks.geometry import PeriodicField
    head, state = head_and_state()
    d = OUT / "area_reference"
    d.mkdir(parents=True, exist_ok=True)
    R = CFG.radii["Si"]
    rng = np.random.default_rng(MC_SEED)
    dimer = []
    if not (d / "dimer.json").exists():
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        centre = np.array([6.03, 5.97, 6.11])
        for dd in DIMER_D:
            atoms = Atoms("Si2", positions=[centre - axis * dd / 2, centre + axis * dd / 2], cell=np.eye(3) * 12.0,
                          pbc=True)
            for h in DIMER_H:
                F, grid = distance_field(atoms, h, radii=CFG.radii, r_cut=CFG.r_cut, workers=1)
                V = float(abs(np.linalg.det(np.asarray(grid.cell, float))))
                for t in DIMER_T:
                    exact = 4 * np.pi * (R + t) * (R + t + dd / 2)
                    single = 4 * np.pi * (R + t) ** 2  # one isolated sphere, for the curvature term
                    got = surface_area(F, t, TP.delta) * V
                    dimer.append({"d_A": dd, "h_A": h, "t_A": t, "exact_A2": exact, "atommks_A2": got,
                                  "rel": got / exact - 1, "sphere_curvature_term": TP.delta ** 2 / (6 * (R + t) ** 2),
                                  "crease_angle_deg": float(np.degrees(2 * np.arccos(min(1.0, dd / (2 * (R + t)))))),
                                  "single_sphere_A2": single})
                    log(f"  dimer d={dd} h={h} t={t}: atomMKS {got:.4f} exact {exact:.4f} ({100 * (got / exact - 1):+.3f}%)")
        atomic_write_text(d / "dimer.json", to_json({"rows": dimer, **provenance_block(head, state)}))
    fws, _ = invariance_frameworks()
    if ONLY:
        fws = [f for f in fws if f in ONLY]
    for fw in fws:
        part = d / "mc" / f"{fw}.json"
        if part.exists():
            continue
        atoms = read_quiet(P1_DIR / f"{fw}.cif")
        field = PeriodicField(atoms, CFG.radii, CFG.r_cut, 1)
        r_atoms = np.array([CFG.radii[s] for s in atoms.get_chemical_symbols()])
        cell = np.asarray(atoms.cell[:], dtype=np.float64)
        V = float(abs(np.linalg.det(cell)))
        pos = atoms.get_positions()
        g = np.random.default_rng([MC_SEED, zeopp_frameworks().index(fw)])
        rec = {"framework": fw, "n_atoms": len(atoms), "V_A3": V, "per_atom": MC_PER_ATOM, "vol_points": MC_VOL,
               "levels": {}}
        t0 = time.perf_counter()
        frac = g.random((MC_VOL, 3))
        Fv = field.at(frac @ cell)
        dirs = g.normal(size=(MC_PER_ATOM, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        for t in Z_LEVELS:
            area, var = 0.0, 0.0
            for i in range(len(atoms)):
                rad = r_atoms[i] + t
                pts = pos[i] + dirs * rad
                p = float(np.mean(field.at(pts) >= t - 1e-9))
                area += 4 * np.pi * rad ** 2 * p
                var += (4 * np.pi * rad ** 2) ** 2 * p * (1 - p) / MC_PER_ATOM
            pv = float(np.mean(Fv >= t))
            rec["levels"][f"{t:g}"] = {"area_A2": area, "area_se_A2": float(np.sqrt(var)), "phi": pv,
                                       "phi_se": float(np.sqrt(pv * (1 - pv) / MC_VOL))}
        rec["seconds"] = time.perf_counter() - t0
        atomic_write_text(part, to_json(rec))
        log(f"  MC {fw}: {len(atoms)} atoms, {rec['seconds']:.0f} s")
    atomic_write_text(d / "run.json", to_json(provenance_block(head, state, mc_seed=MC_SEED, per_atom=MC_PER_ATOM,
                                                              vol_points=MC_VOL)))
    log("area-reference done")


def stage_delta_check():
    """Diagnostic for table 1 (not a change of definition; §5.3 fixes delta = 0.2 Å): is atomMKS's area error
    against the exact-geometry Monte Carlo a property of the grid (shrinks with h) or of the shell half-width delta?
    The three largest positive and two largest negative atomMKS / MC - 1 of area_reference/mc_comparison.csv:
    surface_area at (h 0.1, delta 0.2), (h 0.05, delta 0.2), (h 0.05, delta 0.1), and the extrapolation in delta
    (4 A(0.1) - A(0.2)) / 3 that an error growing as delta^2 would allow."""
    head, state = head_and_state()
    d = OUT / "area_reference"
    mc = list(csv.DictReader(open(d / "mc_comparison.csv")))
    mc.sort(key=lambda r: float(r["atommks_vs_mc_area"]))
    cases = [(r["framework"], float(r["level_A"]), float(r["mc_area_A2"]), float(r["mc_area_se_A2"]))
             for r in mc[::-1][:3] + mc[:2]]
    out = []
    for fw, t, ref, se in cases:
        atoms = read_quiet(P1_DIR / f"{fw}.cif")
        row = {"framework": fw, "level_A": t, "mc_area_A2": ref, "mc_area_se_A2": se}
        for h in (0.1, 0.05):
            F, grid = distance_field(atoms, h, radii=CFG.radii, r_cut=CFG.r_cut, workers=1)
            V = float(abs(np.linalg.det(np.asarray(grid.cell, float))))
            for delta in ((0.2, 0.1) if h == 0.05 else (0.2,)):
                row[f"area_h{h:g}_delta{delta:g}_A2"] = surface_area(F, t, delta) * V
        row["extrapolated_A2"] = (4 * row["area_h0.05_delta0.1_A2"] - row["area_h0.05_delta0.2_A2"]) / 3
        out.append(row)
        log(f"  {fw} t={t}: MC {ref:.2f}; " + ", ".join(f"{k} {v:.2f}" for k, v in row.items() if k.startswith(("area_", "extra"))))
    atomic_write_text(d / "delta_check.json", to_json({"rows": out, **provenance_block(head, state)}))
    log("delta-check done")


# --- table 2: invariance (§6.3.2) --------------------------------------------------------------------------

def fixed_axis():
    """Per framework: the lattice axis (0, 1, 2) with the largest PLD in the stored IZA descriptors."""
    out = {}
    with open(IZA_SUMMARY) as fh:
        for r in csv.DictReader(fh):
            p = [float(r[f"pld_{a}"]) if r[f"pld_{a}"] not in ("", "None", "nan") else -np.inf for a in "abc"]
            out[r["id"]] = int(np.argmax(p))
    return out


def carried_winding(row, axis):
    """The original lattice vector e_axis written in the re-description's lattice coordinates."""
    e = np.zeros(3)
    e[axis] = 1.0
    tr = row["transform"]
    if tr.startswith("2x2x2"):
        return e / 2.0, np.diag([2.0, 2.0, 2.0])
    if tr.startswith("re-celled"):
        M = np.array(ast.literal_eval(tr.split("M =", 1)[1].strip()), dtype=np.float64)
        return e @ np.linalg.inv(M), M
    return e, np.eye(3)


def stage_invariance_run():
    head, state = head_and_state()
    h = float(FLAGS.get("--h", 0.2))
    fws, rows = invariance_frameworks()
    axes = fixed_axis()
    d = OUT / "invariance" / f"h{h:g}"
    d.mkdir(parents=True, exist_ok=True)
    if ONLY:
        rows = [r for r in rows if r["base"].split("__")[0] in ONLY]
    log(f"invariance-run h={h}: {len(rows)} descriptions of {len(fws)} frameworks; atomMKS {head[:7]} ({state})")
    if not (OUT / "invariance" / "selfcheck.json").exists():
        atomic_write_text(OUT / "invariance" / "selfcheck.json",
                          to_json({"result": selfcheck(), **provenance_block(head, state)}))
    orig_cell = {}
    for r in sorted(rows, key=lambda r: (r["base"], r["transform"] != "none")):
        fw = r["base"].split("__")[0]
        part = d / f"{r['id']}.npz"
        try:
            atoms = read_quiet(WS / r["path"])
            cell = np.asarray(atoms.cell[:], dtype=np.float64)
            if r["transform"] == "none":
                orig_cell[fw] = cell
            if part.exists():
                continue
            w, M = carried_winding(r, axes[fw])
            # the carried direction is the original one: same length and same angles with the new cell vectors
            C0 = orig_cell.get(fw)
            if C0 is None:
                C0 = np.asarray(read_quiet(WS / f"data/derived/zeopp_reference_v1/p1_cifs/{fw}.cif").cell[:], float)
                orig_cell[fw] = C0
            e = np.zeros(3)
            e[axes[fw]] = 1.0
            v_old, v_new = e @ C0, w @ cell
            g_old = (M @ C0) @ v_old / np.linalg.norm(v_old)
            g_new = cell @ v_new / np.linalg.norm(v_new)
            carried_ok = bool(abs(np.linalg.norm(v_old) - np.linalg.norm(v_new)) < 1e-6
                              and np.allclose(g_old, g_new, atol=1e-6))
            t0 = time.perf_counter()
            F, grid = distance_field(atoms, h, radii=CFG.radii, r_cut=CFG.r_cut, workers=1)
            t_field = time.perf_counter() - t0
            u = channel_direction(w, grid.cell)
            feat = features(F, grid, u, TP)
            atomic_savez(part, **feature_arrays(feat), n=np.asarray(grid.n), cell=np.asarray(grid.cell, float),
                         h=np.asarray(h), winding=np.asarray(w), axis=np.asarray(axes[fw]),
                         carried_ok=np.asarray(carried_ok), t_field=np.asarray(t_field),
                         seconds=np.asarray(time.perf_counter() - t0), peak_rss_mb=np.asarray(peak_rss_mb()))
            log(f"  {r['id']} h={h} n={tuple(grid.n)} carried_ok={carried_ok} {time.perf_counter() - t0:.1f} s, "
                f"groups {feat['grouped']}, peak {peak_rss_mb():.0f} MB")
        except Exception:
            log(f"  FAILED {r['id']} h={h}\n{traceback.format_exc()}")
    atomic_write_text(d / "run.json", to_json(provenance_block(head, state, h_A=h, n=len(rows))))
    log(f"invariance-run h={h} done")


# --- table 4: cost (§6.3.4) ---------------------------------------------------------------------------------

COST_FWS = ("AFG", "CDO", "EPI", "ITH", "IWR", "MEL", "MVY", "NES", "OFF", "SFE", "TOL", "VFI")  # SQ-11 timing12
COST_H = (0.2, 0.1)
COST_REPS = 2
SCALING_FWS, SCALING_H = ("LTA", "MFI", "CHA"), (0.3, 0.25, 0.2, 0.15, 0.12, 0.1, 0.07)
# PoreBlazer v4's surface area (poreblazer.f90:247, 261, 815): points on spheres of radius
# 1.122 x (sigma_atom + sigma_N2) / 2 around each atom (coeff_surface = 1.122 hard-coded), sigma_atom = 2.70 Å
# (2 x 1.35, the benchmark's atoms_hs.dat), sigma_N2 = 3.314 Å: the probe-centre surface at this level t.
T_POREBLAZER_SA = 1.122 * 0.5 * (2.70 + 3.314) - 1.35
PB_RUN = BENCH / "runs" / "timing" / "poreblazer__cube0.2_full__timing12"


def cost_one(fw, h, out_json, extra_levels=()):
    """One framework at spacing h, in a fresh process (cost-run starts it): the production path of
    two_point_features, stage by stage with the same public functions in the same order, timed (wall and CPU) with
    the peak RSS after each stage; then, untimed, a check that the staged result equals two_point_features, the
    lag-operator construction alone (enumeration and weights, no averaging), and the grid measures at
    `extra_levels`."""
    from atommks.twopoint import _flat_index, _lag_blocks
    stages, cpu, rss = {}, {}, {}
    atoms = read_quiet(P1_DIR / f"{fw}.cif")
    rss["read"] = peak_rss_mb()

    def stage(name, fn):
        c, w = time.process_time(), time.perf_counter()
        r = fn()
        stages[name], cpu[name] = time.perf_counter() - w, time.process_time() - c
        rss[name] = peak_rss_mb()
        return r

    c0, w0 = time.process_time(), time.perf_counter()
    F, grid = stage("field", lambda: distance_field(atoms, h, radii=CFG.radii, r_cut=CFG.r_cut, workers=1))
    u = channel_direction([0, 0, 1], grid.cell)
    levels = np.asarray(TP.levels, dtype=np.float64)
    phi, area = stage("grid_measures", lambda: grid_measures(F, levels, TP.delta))
    g_mean = float(scalar_field(F, TP.scalar_cutoff).mean())
    filled = [i for i in range(len(levels)) if phi[i] > 0]

    def fft_all():
        st = np.empty((F.size, len(filled) + 1))
        for col, i in enumerate(filled):
            st[:, col] = autocorrelation(level_mask(F, levels[i])).ravel()
        st[:, -1] = autocorrelation(scalar_field(F, TP.scalar_cutoff)).ravel()
        return st
    stack = stage("autocorrelations", fft_all)
    rn, an = TP.radial_nodes(), TP.axial_nodes(u)
    rv, rw = stage("lag_radial", lambda st=stack: lag_average_stack(st, grid, rn, TP.lags_per_chunk))
    av, aw = stage("lag_axial", lambda st=stack: lag_average_stack(st, grid, an, TP.lags_per_chunk))
    compute_wall, compute_cpu = time.perf_counter() - w0, time.process_time() - c0
    del stack
    # untimed checks and extras
    ref = two_point_features(F, grid, u, TP)
    radial = np.zeros((len(levels),) + rn.shape)
    axial = np.zeros((len(levels),) + an.shape)
    radial[filled], axial[filled] = rv[:-1], av[:-1]
    same = (np.array_equal(ref["phi"], phi) and np.array_equal(ref["area"], area)
            and np.array_equal(ref["radial"], radial) and np.array_equal(ref["axial"], axial)
            and np.array_equal(ref["scalar_radial"], rv[-1]) and np.array_equal(ref["scalar_axial"], av[-1])
            and ref["scalar_mean"] == g_mean)
    op = {}
    n = np.asarray(grid.n, dtype=np.int64)
    for name, nodes in (("radial", rn), ("axial", an)):
        t0 = time.perf_counter()
        n_lags = nnz = 0
        for K, r in _lag_blocks(grid, nodes.region, TP.lags_per_chunk):
            node, lag, w = nodes.entries(r)
            _flat_index(K, n)[lag]
            n_lags += len(r)
            nnz += len(w)
        op[name] = {"seconds": time.perf_counter() - t0, "lags": n_lags, "weights": nnz}
    V = float(abs(np.linalg.det(np.asarray(grid.cell, float))))
    ex = {f"{t:.6g}": {"phi": volume_fraction(F, t), "area_A2": surface_area(F, t, TP.delta) * V}
          for t in extra_levels}
    t0 = time.perf_counter()
    for t in extra_levels:
        volume_fraction(F, t), surface_area(F, t, TP.delta)
    t_extra = time.perf_counter() - t0
    rec = {"framework": fw, "h_A": h, "n": list(map(int, grid.n)), "n_voxels": int(F.size), "V_A3": V,
           "n_fft": len(filled) + 1, "stages_wall_s": stages, "stages_cpu_s": cpu, "peak_rss_mb_after": rss,
           "compute_wall_s": compute_wall, "compute_cpu_s": compute_cpu, "staged_equals_two_point_features": same,
           "operator_construction": op, "extra_levels": ex, "extra_levels_wall_s": t_extra,
           "phi0_V_A3": float(phi[0] * V)}
    atomic_write_text(out_json, to_json(rec))


def stage_cost_one():
    fw, h, out_json = sys.argv[2], float(sys.argv[3]), Path(sys.argv[4])
    extra = tuple(float(x) for x in FLAGS["--extra"].split(",")) if "--extra" in FLAGS else ()
    cost_one(fw, h, out_json, extra)


def run_child(args, log_path):
    """Start `python <this script> args` as a fresh process; return (wall s, peak RSS MB from wait4, exit)."""
    cmd = [sys.executable, str(Path(__file__).resolve())] + args
    t0 = time.perf_counter()
    with open(log_path, "w") as fh:
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=provenance.PKG)
        _, status, ru = os.wait4(p.pid, 0)
    return time.perf_counter() - t0, ru.ru_maxrss / 1024.0, os.waitstatus_to_exitcode(status)


def direct_autocorrelation(m):
    """A[K] for every shift K by direct summation over voxels (the pair count the FFT replaces)."""
    m = np.asarray(m, dtype=np.float64)
    out = np.empty(m.shape)
    for k1 in range(m.shape[0]):
        r1 = np.roll(m, -k1, axis=0)
        for k2 in range(m.shape[1]):
            r2 = np.roll(r1, -k2, axis=1)
            for k3 in range(m.shape[2]):
                out[k1, k2, k3] = np.dot(m.ravel(), np.roll(r2, -k3, axis=2).ravel())
    return out / m.size


def stage_cost_run():
    """Table 4. Needs a quiet machine: refuses to start while twopoint_wang.py runs (unless --force), records
    `uptime` load before and after. Each (framework, h, rep) is a fresh child process (cost-one)."""
    head, state = head_and_state()
    d = OUT / "cost"
    (d / "parts").mkdir(parents=True, exist_ok=True)
    busy = subprocess.run(["pgrep", "-f", "python.*twopoint_wang.py"], capture_output=True, text=True).stdout.split()
    if busy and "--force" not in FLAGS:
        sys.exit(f"twopoint_wang.py is running ({busy}); table 4 needs a quiet machine")
    load_before = os.getloadavg()
    log(f"cost-run: load before {load_before}; atomMKS {head[:7]} ({state})")
    jobs = [(fw, h, rep, "timing") for rep in range(1, COST_REPS + 1) for h in COST_H for fw in COST_FWS]
    jobs += [(fw, h, 1, "scaling") for fw in SCALING_FWS for h in SCALING_H]
    for fw, h, rep, kind in jobs:
        out = d / "parts" / f"{kind}__{fw}__h{h:g}__rep{rep}.json"
        if out.exists():
            continue
        extra = f"--extra=0,{T_POREBLAZER_SA:.6f}" if kind == "timing" else ""
        load = os.getloadavg()
        wall, maxrss, code = run_child(["cost-one", fw, f"{h:g}", str(out)] + ([extra] if extra else []),
                                       d / "parts" / f"{out.stem}.log")
        if code != 0 or not out.exists():
            log(f"  FAILED {out.stem} exit {code}")
            continue
        rec = json.loads(out.read_text())
        rec.update({"process_wall_s": wall, "process_peak_rss_mb": maxrss, "loadavg_at_start": load, "rep": rep,
                    "kind": kind, "git_head": head})
        atomic_write_text(out, to_json(rec))
        log(f"  {out.stem}: {rec['n_voxels']:,} voxels, compute {rec['compute_wall_s']:.2f} s, process {wall:.2f} s, "
            f"peak {maxrss:.0f} MB, load {load[0]:.2f}")
    # direct pair counting against the FFT on small cells
    pc = d / "pair_count.json"
    if not pc.exists():
        res = []
        atoms = read_quiet(P1_DIR / "MVY.cif")
        for h in (0.5, 0.4, 0.33, 0.25):
            F, grid = distance_field(atoms, h, radii=CFG.radii, r_cut=CFG.r_cut, workers=1)
            m = level_mask(F, 0.0)
            t0 = time.perf_counter()
            A_fft = autocorrelation(m)
            t_fft = time.perf_counter() - t0
            t0 = time.perf_counter()
            A_dir = direct_autocorrelation(m)
            t_dir = time.perf_counter() - t0
            res.append({"framework": "MVY", "h_A": h, "n": list(map(int, grid.n)), "n_voxels": int(F.size),
                        "fft_s": t_fft, "direct_s": t_dir, "max_abs_diff": float(np.abs(A_fft - A_dir).max())})
            log(f"  pair count MVY h={h}: {F.size} voxels, FFT {t_fft:.4f} s, direct {t_dir:.2f} s, "
                f"max diff {res[-1]['max_abs_diff']:.1e}")
        atomic_write_text(pc, to_json(res))
    # Zeo++ at the PoreBlazer surface-area level, for the comparison column
    zd = d / "zeopp_tpb"
    for fw in COST_FWS:
        try:
            run_zeopp(fw, round(T_POREBLAZER_SA, 6), Z_NVOL, Z_NSA, ZEOPP_SEED_DEFAULT, zd)
        except Exception:
            log(f"  FAILED Zeo++ {fw} at t = {T_POREBLAZER_SA}\n{traceback.format_exc()}")
    load_after = os.getloadavg()
    atomic_write_text(d / "run.json", to_json(provenance_block(
        head, state, load_before=load_before, load_after=load_after, frameworks=COST_FWS, h_A=COST_H,
        reps=COST_REPS, scaling={"frameworks": SCALING_FWS, "h_A": SCALING_H},
        busy_at_start=busy, uptime_before=load_before, t_poreblazer_sa_A=T_POREBLAZER_SA,
        cpu=subprocess.run(["lscpu"], capture_output=True, text=True).stdout.splitlines()[:20])))
    log(f"cost-run done; load after {load_after}")


def poreblazer_values():
    """PoreBlazer v4 (cube 0.2 Å, full run) on the 12 frameworks, from the benchmark's existing timing12 run:
    median process wall time over its two passes, geometric volume V_G (Å^3, point probe) and total S_AC (Å^2)."""
    out = {}
    with open(PB_RUN / "rows.csv") as fh:
        for r in csv.DictReader(fh):
            ex = json.loads(r["extra"]) if r["extra"] else {}
            sa = re.search(r"Total surface area in A\^2:\s+([0-9.]+)", ex.get("pb_sa_lines", ""))
            vg = re.search(r"Total geometric volume in A\^3:\s+([0-9.]+)", ex.get("pb_vol_lines", ""))
            o = out.setdefault(r["id"], {"wall": [], "sa": None, "vg": None})
            o["wall"].append(float(r["proc_wall_s"]))
            if sa:
                o["sa"] = float(sa.group(1))
            if vg:
                o["vg"] = float(vg.group(1))
    return {k: {"wall_s": float(np.median(v["wall"])), "S_AC_A2": v["sa"], "V_G_A3": v["vg"]} for k, v in out.items()}


def tables_cost():
    d = OUT / "cost"
    P = {}
    for p in sorted((d / "parts").glob("*.json")) if (d / "parts").exists() else []:
        P[p.stem] = json.loads(p.read_text())
    if not P:
        return {"complete": False}, ("## Table 4: cost against other grid tools (§6.3.4)\n\nNot run yet: it needs a "
                                     "quiet machine (after M3's production run).\n")
    run = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
    res = {"complete": bool(run), "load_before": run.get("load_before"), "load_after": run.get("load_after")}
    rows, med = [], {}
    stage_names = ("field", "grid_measures", "autocorrelations", "lag_radial", "lag_axial")
    for h in COST_H:
        for fw in COST_FWS:
            reps = [P[k] for k in P if k.startswith(f"timing__{fw}__h{h:g}__")]
            if not reps:
                continue
            row = {"framework": fw, "h_A": h, "n_voxels": reps[0]["n_voxels"], "reps": len(reps)}
            for s_ in stage_names:
                row[f"{s_}_s"] = float(np.median([r["stages_wall_s"][s_] for r in reps]))
            row["operator_construction_s"] = float(np.median([r["operator_construction"]["radial"]["seconds"]
                                                              + r["operator_construction"]["axial"]["seconds"]
                                                              for r in reps]))
            row["compute_s"] = float(np.median([r["compute_wall_s"] for r in reps]))
            row["process_s"] = float(np.median([r["process_wall_s"] for r in reps]))
            row["peak_rss_mb"] = float(max(r["process_peak_rss_mb"] for r in reps))
            for s_ in stage_names:
                row[f"rss_after_{s_}_mb"] = float(max(r["peak_rss_mb_after"][s_] for r in reps))
            row["staged_equals_two_point_features"] = all(r["staged_equals_two_point_features"] for r in reps)
            row["lags_radial"] = reps[0]["operator_construction"]["radial"]["lags"]
            row["lags_axial"] = reps[0]["operator_construction"]["axial"]["lags"]
            row["load_at_start"] = max(r["loadavg_at_start"][0] for r in reps)
            rows.append(row)
    write_csv(d / "timing.csv", rows)
    for h in COST_H:
        R_ = [r for r in rows if r["h_A"] == h]
        if R_:
            med[f"{h:g}"] = {k: float(np.median([r[k] for r in R_])) for k in R_[0] if k.endswith("_s")
                             or k.endswith("_mb") or k == "n_voxels"}
    res["median"] = med
    res["staged_equals_two_point_features"] = all(r["staged_equals_two_point_features"] for r in rows)
    # scaling with voxel count: log-log slope per stage
    sc = [P[k] for k in P if k.startswith("scaling__")]
    fit = {}
    if sc:
        nv = np.log([r["n_voxels"] for r in sc])
        for s_ in stage_names + ("total",):
            y = [r["compute_wall_s"] if s_ == "total" else r["stages_wall_s"][s_] for r in sc]
            fit[s_] = float(np.polyfit(nv, np.log(y), 1)[0])
        fit["peak_rss"] = float(np.polyfit(nv, np.log([r["process_peak_rss_mb"] for r in sc]), 1)[0])
        write_csv(d / "scaling.csv", [{"framework": r["framework"], "h_A": r["h_A"], "n_voxels": r["n_voxels"],
                                       **{f"{s_}_s": r["stages_wall_s"][s_] for s_ in stage_names},
                                       "compute_s": r["compute_wall_s"], "peak_rss_mb": r["process_peak_rss_mb"]}
                                      for r in sc])
    res["scaling_exponent"] = fit
    pc = json.loads((d / "pair_count.json").read_text()) if (d / "pair_count.json").exists() else []
    res["pair_count"] = pc
    # beside PoreBlazer and Zeo++
    pb = poreblazer_values() if (PB_RUN / "rows.csv").exists() else {}
    side = []
    zpart = OUT / "zeopp" / "parts"
    for fw in COST_FWS:
        z0 = json.loads((zpart / f"{fw}.json").read_text())["zeopp"]["0"] if (zpart / f"{fw}.json").exists() else None
        zt = None
        f = d / "zeopp_tpb" / f"{fw}_t{round(T_POREBLAZER_SA, 6):g}_v{Z_NVOL}_s{Z_NSA}.sa"
        if f.exists():
            s_ = parse_zeopp(f.read_text(), ["ASA_A^2", "NASA_A^2"])
            zt = s_["ASA_A^2"] + s_["NASA_A^2"]
        row = {"framework": fw}
        if z0:
            row["zeopp_V0_A3"] = (z0["av"] + z0["nav"]) * z0["V"]
        row["zeopp_area_tPB_A2"] = zt
        if fw in pb:
            row |= {"poreblazer_s": pb[fw]["wall_s"], "poreblazer_V_G_A3": pb[fw]["V_G_A3"],
                    "poreblazer_S_AC_A2": pb[fw]["S_AC_A2"]}
        for h in COST_H:
            reps = [P[k] for k in P if k.startswith(f"timing__{fw}__h{h:g}__")]
            if reps:
                r = reps[0]
                row[f"atommks_h{h:g}_V0_A3"] = r["extra_levels"]["0"]["phi"] * r["V_A3"]
                row[f"atommks_h{h:g}_area_tPB_A2"] = r["extra_levels"][f"{T_POREBLAZER_SA:.6g}"]["area_A2"]
                row[f"atommks_h{h:g}_field_plus_two_measures_s"] = float(np.median(
                    [x["stages_wall_s"]["field"] + x["extra_levels_wall_s"] for x in reps]))
        side.append(row)
    write_csv(d / "beside_poreblazer.csv", side)
    res["beside_poreblazer"] = side
    md = cost_md(res, rows, side, pc)  # adds the pair-count extrapolation to res
    atomic_write_text(d / "summary.json", to_json(res))
    return res, md


def cost_md(res, rows, side, pc):
    s = ["## Table 4: cost against other grid tools (§6.3.4)\n",
         f"The 12 frameworks of SQ-11 (A2's P1 files), one core, one thread, each (framework, h, repetition) a fresh "
         f"process; {COST_REPS} repetitions, medians. Stages are the production path of `two_point_features` "
         "(the same functions in the same order; checked equal to `two_point_features` bit for bit: "
         f"{res.get('staged_equals_two_point_features')}). The lag weights are built and applied block by block in "
         "one pass (`lag_average_stack`), so 'lag radial' and 'lag axial' include building the operator; its "
         "construction alone (enumeration and weights, no averaging) is timed separately. Peak memory: the process's "
         f"peak RSS (wait4), and the running peak after each stage. The channel-aligned direction is the c axis "
         f"(cost only). Load average before / after: "
         f"{res.get('load_before')} / {res.get('load_after')}.\n\n"]
    hdr = ["h (Å)", "voxels", "field", "grid measures (17 levels)", "autocorrelations", "lag radial",
           "lag channel-aligned", "of which operator construction", "compute total", "process total",
           "peak RSS (MB)"]
    out = []
    for h, m in res.get("median", {}).items():
        out.append([h, f"{m['n_voxels']:,.0f}", f"{m['field_s']:.2f}", f"{m['grid_measures_s']:.2f}",
                    f"{m['autocorrelations_s']:.2f}", f"{m['lag_radial_s']:.2f}", f"{m['lag_axial_s']:.2f}",
                    f"{m['operator_construction_s']:.2f}", f"{m['compute_s']:.2f}", f"{m['process_s']:.2f}",
                    f"{m['peak_rss_mb']:.0f}"])
    s.append("Medians over the 12 frameworks (seconds):\n\n" + md_table(hdr, out))
    s.append("\nPer framework: `cost/timing.csv`.\n")
    fit = res.get("scaling_exponent", {})
    if fit:
        s.append(f"\n**Scaling with voxel count** ({', '.join(SCALING_FWS)} at h = "
                 f"{', '.join(f'{h:g}' for h in SCALING_H)} Å; log-log slope of time against voxels): "
                 + ", ".join(f"{k} {v:.2f}" for k, v in fit.items()) + " (`cost/scaling.csv`).\n")
    if pc:
        nv = np.log([r["n_voxels"] for r in pc])
        bd = float(np.polyfit(nv, np.log([r["direct_s"] for r in pc]), 1)[0])
        n_med = 2.62e6  # median voxels of a Wang structure at h = 0.1 (work order §4; wang_voxel_counts.out)
        r_ = max(pc, key=lambda r: r["n_voxels"])
        t_dir = r_["direct_s"] * (n_med / r_["n_voxels"]) ** 2
        t_dir_fit = r_["direct_s"] * (n_med / r_["n_voxels"]) ** bd
        res["pair_count_direct_exponent"] = bd
        res["pair_count_direct_extrapolated_s_at_2.62M"] = {"N^2": t_dir, "measured exponent": t_dir_fit}
        s.append("\n**Direct pair counting against the FFT** (MVY, mask [F ≥ 0], every shift):\n\n")
        s.append(md_table(["h (Å)", "voxels", "FFT (s)", "direct (s)", "direct / FFT", "largest difference"],
                          [[f"{r['h_A']:g}", r["n_voxels"], f"{r['fft_s']:.4f}", f"{r['direct_s']:.2f}",
                            f"{r['direct_s'] / r['fft_s']:,.0f}", sci(r["max_abs_diff"])] for r in pc]))
        s.append(f"\nThe direct time grows as N^{bd:.2f} over these sizes (per-shift overhead; the work is N² "
                 f"multiply-adds). Extrapolated from the largest case to the median Wang structure at h = 0.1 (2.62 "
                 f"million voxels): {t_dir_fit / 3600:.1f} h per level with the measured exponent, {t_dir / 3600:.1f} h "
                 "with N²; the 18 FFT autocorrelations of a structure that size take seconds (table above).\n")
    if side:
        s.append(f"\n**Beside PoreBlazer v4** (cube 0.2 Å, its full run, from the benchmark's existing timing12 run; "
                 f"time is PoreBlazer's whole run: PLD, PSD, volumes, surface area). PoreBlazer's geometric volume "
                 f"V_G (point probe) is our phi_0 × V; its total surface area uses spheres of 1.122 × (σ + σ_N2)/2 "
                 f"about each atom, i.e. the probe-centre surface at t = {T_POREBLAZER_SA:.4f} Å. Each against "
                 f"Zeo++ at the same level (V: `-vol 0 0 {Z_NVOL}`; area: `-sa t t {Z_NSA}`).\n\n")
        out = []
        for r in side:
            def rd(a, b):
                return pct(a / b - 1) if a is not None and b else "—"
            out.append([r["framework"], f"{r.get('poreblazer_s', float('nan')):.2f}",
                        f"{r.get('atommks_h0.2_field_plus_two_measures_s', float('nan')):.2f}",
                        f"{r.get('atommks_h0.1_field_plus_two_measures_s', float('nan')):.2f}",
                        rd(r.get("poreblazer_V_G_A3"), r.get("zeopp_V0_A3")),
                        rd(r.get("atommks_h0.1_V0_A3"), r.get("zeopp_V0_A3")),
                        rd(r.get("poreblazer_S_AC_A2"), r.get("zeopp_area_tPB_A2")),
                        rd(r.get("atommks_h0.2_area_tPB_A2"), r.get("zeopp_area_tPB_A2")),
                        rd(r.get("atommks_h0.1_area_tPB_A2"), r.get("zeopp_area_tPB_A2"))])
        s.append(md_table(["framework", "PoreBlazer s", "atomMKS field + 2 measures, h = 0.2 (s)",
                           "same, h = 0.1 (s)", "PoreBlazer V_G vs Zeo++", "atomMKS V (h = 0.1) vs Zeo++",
                           "PoreBlazer area vs Zeo++", "atomMKS area h = 0.2 vs Zeo++",
                           "atomMKS area h = 0.1 vs Zeo++"], out))
    return "".join(s)


# --- tables: shared helpers ----------------------------------------------------------------------------------

LEVELS17 = np.asarray(TP.levels, dtype=np.float64)
THIN = 0.01  # §6.3: expectations over pairs with phi_t >= 0.01


def q(x, p):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if x.size else float("nan")


def dist(x):
    """Distribution of signed values: n, min, 5%, 25%, median, 75%, 95%, max, median |x|, max |x|."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not x.size:
        return {"n": 0}
    return {"n": int(x.size), "min": float(x.min()), "p5": q(x, 5), "p25": q(x, 25), "median": q(x, 50),
            "p75": q(x, 75), "p95": q(x, 95), "max": float(x.max()), "median_abs": float(np.median(np.abs(x))),
            "max_abs": float(np.abs(x).max())}


def pct(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:+.{nd}f}%"


def apct(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.{nd}f}%"


def sci(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{nd}e}"


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0])
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def md_table(header, rows):
    out = "| " + " | ".join(header) + " |\n|" + "|".join("---" for _ in header) + "|\n"
    return out + "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)


def load_npz_dir(d, ids):
    out = {}
    for i in ids:
        p = Path(d) / f"{i}.npz"
        if p.exists():
            with np.load(p) as z:
                out[i] = {k: z[k] for k in z.files}
    return out


# --- tables: convergence (§6.3.3) ---------------------------------------------------------------------------

PLANNER_H02_SHARE = [100.0] * 8 + [95.0, 81.7, 50.4, 35.8, 28.7, 21.2, 16.7, 13.8, 10.0]
PLANNER_H02_MEDIAN_PHI = [0.56925, 0.41815, 0.28852, 0.19026, 0.12099, 0.07410, 0.04012, 0.01942, 0.00648, 0.00105,
                          0.00001] + [0.0] * 6
PLANNER_PROBE_RATIO_48 = [0.009, 0.006, 0.004, 0.004, 0.004, 0.003, 0.003, 0.003, 0.002, 0.003, 0.004, 0.005, 0.014,
                          0.014, 0.010, 0.038, 0.215]
FORMS = (("radial", "radial", "scalar_radial"), ("channel-aligned", "axial", "scalar_axial"))


def ratio(Mc, Mf, M01):
    """§6.3.3, as two_point_convergence_probe.py defines it: RMS over structures and nodes of (Mc - Mf), divided by
    the root of the node-averaged between-structure variance (ddof 1) of M01 (all 240 at h = 0.1)."""
    num = np.sqrt(np.mean((Mc - Mf) ** 2))
    den = np.sqrt(np.mean(M01.reshape(M01.shape[0], -1).var(axis=0, ddof=1)))
    return float(num / den) if den > 0 else float("nan")


def discretisation_size(Hc, Hf, ids):
    """Largest change between two spacings over `ids`, per quantity (the reference of table 2's rule)."""
    m = {"phi": 0.0, "area_rel": 0.0, "radial": 0.0, "axial": 0.0, "scalar_radial": 0.0, "scalar_axial": 0.0}
    for i in ids:
        a, b = Hc[i], Hf[i]
        m["phi"] = max(m["phi"], float(np.abs(a["phi"] - b["phi"]).max()))
        ok = b["phi"] >= THIN
        if ok.any():
            m["area_rel"] = max(m["area_rel"], float(np.abs(a["area"][ok] / b["area"][ok] - 1).max()))
        for k in ("radial", "axial", "scalar_radial", "scalar_axial"):
            m[k] = max(m[k], float(np.abs(a[k] - b[k]).max()))
    return m


def tables_convergence():
    d = OUT / "convergence"
    ids = (d / "sample_ids.txt").read_text().split()
    H = {h: load_npz_dir(d / f"h{h:g}", ids if h != 0.05 else ids[:FIRST]) for h in (0.2, 0.1, 0.05)}
    need = {0.2: len(ids), 0.1: len(ids), 0.05: FIRST}
    complete = {h: len(H[h]) == need[h] for h in H}
    res = {"n": {f"{h:g}": len(H[h]) for h in H}, "complete": {f"{h:g}": v for h, v in complete.items()}}
    if not (complete[0.1] and (complete[0.2] or complete[0.05])):
        return res, ""
    nan_free = all(np.isfinite(H[h][i][k]).all() for h in H for i in H[h] for k in FEATURE_KEYS)
    res["nan_free"] = nan_free
    pairs = [(0.1, 0.05, ids[:FIRST]), (0.2, 0.1, ids), (0.2, 0.05, ids[:FIRST])]
    pairs = [p for p in pairs if complete[p[0]] and complete[p[1]]]
    M01 = {k: np.stack([H[0.1][i][k] for i in ids]) for k in ("radial", "axial", "scalar_radial", "scalar_axial")}
    gm_rows, tp_rows = [], []
    for hc, hf, sel in pairs:
        expect = (hc, hf) == (0.1, 0.05)
        P = {k: (np.stack([H[hc][i][k] for i in sel]), np.stack([H[hf][i][k] for i in sel]))
             for k in ("phi", "area", "radial", "axial", "scalar_radial", "scalar_axial")}
        for k, t in enumerate(LEVELS17):
            pc, pf = P["phi"][0][:, k], P["phi"][1][:, k]
            ac, af = P["area"][0][:, k], P["area"][1][:, k]
            ok = pf >= THIN
            rp = np.abs(pc[ok] / pf[ok] - 1)
            ra = np.abs(ac[ok] / af[ok] - 1)
            row = {"pair": f"{hc:g} vs {hf:g}", "level_A": t, "n_structures": len(sel), "n_phi_ge_0.01": int(ok.sum()),
                   "median_rel_phi": float(np.median(rp)) if ok.any() else None,
                   "max_rel_phi": float(rp.max()) if ok.any() else None,
                   "max_phi_id": np.asarray(sel)[ok][int(rp.argmax())] if ok.any() else "",
                   "median_rel_area": float(np.median(ra)) if ok.any() else None,
                   "max_rel_area": float(ra.max()) if ok.any() else None,
                   "max_area_id": np.asarray(sel)[ok][int(ra.argmax())] if ok.any() else "",
                   "empty_at_one_spacing_only": int(((pc > 0) != (pf > 0)).sum())}
            if expect:
                row["expectation"] = "median <= 0.2% (phi and area)"
                row["verdict"] = ("no structure with phi >= 0.01" if not ok.any() else
                                  "met" if (np.median(rp) <= 0.002 and np.median(ra) <= 0.002) else "missed")
            gm_rows.append(row)
            for name, key, _ in FORMS:
                r = ratio(P[key][0][:, k], P[key][1][:, k], M01[key][:, k])
                row = {"pair": f"{hc:g} vs {hf:g}", "level_A": t, "form": name, "n_structures": len(sel), "ratio": r,
                       "empty_at_one_spacing_only": int(((pc > 0) != (pf > 0)).sum())}
                if key == "radial":  # diagnostic: node 0 (r = 0) holds almost only the zero lag at h = 0.2
                    row["ratio_without_node0"] = ratio(P[key][0][:, k, 1:], P[key][1][:, k, 1:], M01[key][:, k, 1:])
                if expect:
                    row["expectation"] = "<= 0.05" if t <= 3.5 + 1e-9 else "none (level above 3.5 A)"
                    row["verdict"] = ("met" if r <= 0.05 else "missed") if t <= 3.5 + 1e-9 else "recorded"
                tp_rows.append(row)
        for name, _, key in FORMS:
            r = ratio(P[key][0], P[key][1], M01[key])
            tp_rows.append({"pair": f"{hc:g} vs {hf:g}", "level_A": "scalar g", "form": name, "n_structures": len(sel),
                            "ratio": r, "empty_at_one_spacing_only": 0, "expectation": "none (not in §6.3.3)" if expect
                            else "", "verdict": "recorded" if expect else ""})
    write_csv(d / "grid_measures.csv", gm_rows)
    write_csv(d / "two_point_ratio.csv", tp_rows)
    stop = [r for r in tp_rows if r["pair"] == "0.1 vs 0.05" and r.get("verdict") == "missed"]
    res["STOP_two_point_level_over_0.05"] = [(r["level_A"], r["form"], r["ratio"]) for r in stop]
    res["grid_measures_missed"] = [(r["level_A"]) for r in gm_rows if r.get("verdict") == "missed"]
    # reproduction of the planner's recorded numbers (same sample, same definitions)
    rep = {}
    if complete[0.2]:
        phi02 = np.stack([H[0.2][i]["phi"] for i in ids])
        vox = np.array([int(np.prod(H[0.2][i]["n"])) for i in ids])
        share = [round(100 * float((phi02[:, k] > 0).mean()), 1) for k in range(17)]
        med = [round(float(np.median(phi02[:, k])), 5) for k in range(17)]
        rep["h0.2_voxels_median_max"] = [int(np.median(vox)), int(vox.max())]
        rep["h0.2_voxels_match_planner"] = [int(np.median(vox)), int(vox.max())] == [339603, 1003200]
        rep["h0.2_share_any_voxel"] = share
        rep["h0.2_share_matches_planner"] = share == PLANNER_H02_SHARE
        rep["h0.2_median_phi"] = med
        rep["h0.2_median_phi_matches_planner"] = bool(np.allclose(med, PLANNER_H02_MEDIAN_PHI, atol=1.5e-5))
        f48 = ids[:48]
        A2 = np.stack([H[0.2][i]["axial"] for i in f48])
        A1 = np.stack([H[0.1][i]["axial"] for i in f48])
        r48 = [round(ratio(A2[:, k], A1[:, k], A1[:, k]), 3) for k in range(17)]
        rep["probe48_axial_ratio_0.2_vs_0.1"] = r48
        rep["probe48_max_abs_diff_from_planner"] = float(np.max(np.abs(np.array(r48) - PLANNER_PROBE_RATIO_48)))
    # bit-for-bit against M3's production parts, where they exist
    m3 = {}
    for h, sub in ((0.1, "parts"), (0.2, "h0.2/parts")):
        got = load_npz_dir(provenance.DERIVED / "wang_twopoint_v1" / sub, ids)
        common = [i for i in got if i in H[h]]
        feats = [all(np.array_equal(H[h][i][k], got[i][k]) for k in FEATURE_KEYS if k != "u") for i in common]
        du = [float(np.abs(H[h][i]["u"] - got[i]["u"]).max()) for i in common]
        # M3 stores u as channel_direction returns it; two_point_features (stored here) returns it after AxialNodes
        # normalises it once more, so the two can differ in the last bit while every feature array is identical
        m3[f"{h:g}"] = {"compared": len(common), "feature_arrays_bit_identical": int(sum(feats)),
                        "u_max_abs_diff": max(du) if du else None}
    rep["against_M3_production_parts"] = m3
    res["planner_reproduction"] = rep
    res["discretisation_size"] = {}
    if complete[0.2]:
        res["discretisation_size"]["0.2"] = discretisation_size(H[0.2], H[0.1], ids)
    if complete[0.05]:
        res["discretisation_size"]["0.1"] = discretisation_size(H[0.1], H[0.05], ids[:FIRST])
    times = {f"{h:g}": [float(H[h][i]["timing"].sum()) for i in H[h]] for h in H}
    res["seconds_per_structure_median_max"] = {h: [float(np.median(v)), float(max(v))] for h, v in times.items() if v}
    res["peak_rss_mb_max"] = {f"{h:g}": float(max(H[h][i]["peak_rss_mb"] for i in H[h])) for h in H if H[h]}
    res["min_node_weight"] = {f"{h:g}": float(min(min(H[h][i]["radial_weight"].min(), H[h][i]["axial_weight"].min())
                                                  for i in H[h])) for h in H if H[h]}
    atomic_write_text(d / "summary.json", to_json(res))
    return res, convergence_md(res, gm_rows, tp_rows)


def convergence_md(res, gm_rows, tp_rows):
    s = ["## Table 3: convergence with grid spacing (§6.3.3)\n",
         f"Sample: the planner's 240 Wang structures (seed {SAMPLE_SEED}, `convergence/sample_ids.txt`); the first "
         f"{FIRST} also at h = 0.05 Å. Features from `two_point_features` (grouped columns above 2.5 GB, same "
         "numbers). Every structure counts; an empty level is a map of zeros.\n"]
    stop = res.get("STOP_two_point_level_over_0.05")
    s.append(f"**Stop condition (any two-point level up to 3.5 Å above 0.05 for h = 0.1 against 0.05): "
             f"{'TRIGGERED: ' + str(stop) if stop else 'not triggered'}.**\n")
    s.append("\n### Grid measures: relative difference between spacings, structures with phi_t ≥ 0.01 at the finer "
             "spacing\n\nExpectation (h = 0.1 against 0.05): median at most 0.2% for both phi and area.\n\n")
    rows = []
    for r in gm_rows:
        if r["pair"] == "0.2 vs 0.05":
            continue
        rows.append([r["pair"], f"{r['level_A']:.2f}", r["n_phi_ge_0.01"], apct(r["median_rel_phi"], 3),
                     f"{apct(r['max_rel_phi'], 2)} ({r['max_phi_id']})" if r["max_rel_phi"] is not None else "—",
                     apct(r["median_rel_area"], 3),
                     f"{apct(r['max_rel_area'], 2)} ({r['max_area_id']})" if r["max_rel_area"] is not None else "—",
                     r["empty_at_one_spacing_only"], r.get("verdict", "")])
    s.append(md_table(["spacings (Å)", "t (Å)", "n (phi ≥ 0.01)", "median phi", "largest phi", "median area",
                       "largest area", "empty at one spacing only", "verdict"], rows))
    s.append("\n### Two-point forms: ratio = RMS(difference) / between-structure spread at h = 0.1 (240)\n\n"
             "Expectation (h = 0.1 against 0.05): at most 0.05 for every level up to 3.5 Å; 3.75 and 4.0 Å and the "
             "scalar field recorded without one. The planner's probe gave at most 0.014 for 0.2 against 0.1 "
             "(48 structures).\n\n")
    by = {}
    for r in tp_rows:
        by.setdefault((r["pair"], str(r["level_A"])), {})[r["form"]] = r
    rows = []
    for (pair, lev), v in by.items():
        if pair == "0.2 vs 0.05":
            continue
        rr, ra = v.get("radial", {}), v.get("channel-aligned", {})
        verdicts = {rr.get("verdict"), ra.get("verdict")} - {None, ""}
        verdict = "missed" if "missed" in verdicts else ("met" if verdicts == {"met"} else ", ".join(verdicts))
        lev_s = lev if lev == "scalar g" else f"{float(lev):.2f}"
        rows.append([pair, lev_s, f"{rr.get('ratio', float('nan')):.4f}",
                     f"{rr['ratio_without_node0']:.4f}" if "ratio_without_node0" in rr else "—",
                     f"{ra.get('ratio', float('nan')):.4f}", rr.get("empty_at_one_spacing_only", ""), verdict])
    s.append(md_table(["spacings (Å)", "t (Å)", "radial", "radial without node 0 (diagnostic)", "channel-aligned",
                       "empty at one spacing only", "verdict"], rows))
    s.append("\nRadial node 0 (r = 0, hat width 0.2 Å) averages almost only the zero lag at h = 0.2 and lags up to "
             "0.2 Å at finer spacings, so it carries most of the 0.2-against-0.1 radial difference; the column "
             "without it is a diagnostic, not the §6.3.3 ratio.\n")
    rep = res.get("planner_reproduction", {})
    s.append("\n### Same sample and definitions as the planner\n\n")
    s.append(f"- h = 0.2 voxel counts, median / max: {rep.get('h0.2_voxels_median_max')} (planner 339,603 / "
             f"1,003,200): {'equal' if rep.get('h0.2_voxels_match_planner') else 'DIFFERENT'}.\n")
    s.append(f"- h = 0.2 share of structures with any voxel per level: "
             f"{'equal to the planner' if rep.get('h0.2_share_matches_planner') else 'DIFFERENT'} "
             f"({rep.get('h0.2_share_any_voxel')}); median phi_t: "
             f"{'equal to the 5 printed digits' if rep.get('h0.2_median_phi_matches_planner') else 'DIFFERENT'}.\n")
    s.append(f"- Channel-aligned ratio 0.2 against 0.1 on the first 48 (the planner's probe, its own denominator): "
             f"{rep.get('probe48_axial_ratio_0.2_vs_0.1')}; largest difference from the planner's printed values "
             f"{rep.get('probe48_max_abs_diff_from_planner')}.\n")
    s.append(f"- Against M3's production parts (same code path, where already written): "
             f"{rep.get('against_M3_production_parts')}.\n")
    s.append(f"- Seconds per structure (median, max): {res.get('seconds_per_structure_median_max')}; peak RSS "
             f"(MB): {res.get('peak_rss_mb_max')}; smallest node weight: {res.get('min_node_weight')}; no NaN or "
             f"inf: {res.get('nan_free')}.\n")
    return "".join(s)


# --- tables: Zeo++ (§6.3.1) ---------------------------------------------------------------------------------

def zeopp_out(fw, t, seed, scale=1):
    p = OUT / "zeopp" / f"zeopp_out_seed{seed}" / f"{fw}_t{t:g}_v{Z_NVOL * scale}_s{Z_NSA * scale}.vol"
    if not p.exists() or not p.with_suffix(".sa").exists():
        return None
    v = parse_zeopp(p.read_text(), ["AV_Volume_fraction", "NAV_Volume_fraction", "Number_of_channels"])
    s = parse_zeopp(p.with_suffix(".sa").read_text(), ["ASA_A^2", "NASA_A^2"])
    if None in v.values() or None in s.values():  # a file Zeo++ has opened but not yet written
        return None
    return {"phi": v["AV_Volume_fraction"] + v["NAV_Volume_fraction"], "acc_phi": v["AV_Volume_fraction"],
            "area": s["ASA_A^2"] + s["NASA_A^2"], "acc_area": s["ASA_A^2"], "channels": v["Number_of_channels"]}


def spearman(x, y):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[ok], y[ok]).statistic) if ok.sum() > 2 else float("nan")


def tables_zeopp():
    d = OUT / "zeopp"
    fws = zeopp_frameworks()
    parts = {}
    for fw in fws:
        p = d / "parts" / f"{fw}.json"
        if p.exists():
            parts[fw] = json.loads(p.read_text())
    res = {"n_frameworks": len(parts), "complete": len(parts) == len(fws)}
    if not parts:
        return res, ""
    rows = []
    for fw, rec in parts.items():
        for t in Z_LEVELS:
            a, z = rec["atommks"]["levels"][f"{t:g}"], rec["zeopp"][f"{t:g}"]
            zp, za = z["av"] + z["nav"], z["asa"] + z["nasa"]
            row = {"framework": fw, "level_A": t, "V_A3": rec["atommks"]["V"], "zeopp_V_A3": z["V"],
                   "phi": a["phi"], "zeopp_phi": zp, "area_A2": a["area_A2"], "zeopp_area_A2": za,
                   "acc_phi": a["acc_phi"], "zeopp_acc_phi": z["av"], "acc_area_A2": a["acc_area_A2"],
                   "zeopp_acc_area_A2": z["asa"], "slope_area_A2": a["slope_area_A2"],
                   "unreached_A2": a["unreached_A2"], "shell_raw_A2": a["shell_raw_A2"],
                   "atommks_winds": a["acc_phi"] > 0, "zeopp_channels": z["vol_channels"],
                   "zeopp_pockets": z["vol_pockets"], "zeopp_resampled": z["resampled"],
                   "expectation_set": a["phi"] >= THIN}
            row["rel_phi"] = a["phi"] / zp - 1 if zp > 0 else float("nan")
            row["rel_area"] = a["area_A2"] / za - 1 if za > 0 else float("nan")
            row["rel_acc_phi"] = a["acc_phi"] / z["av"] - 1 if z["av"] > 0 else float("nan")
            row["rel_acc_area"] = a["acc_area_A2"] / z["asa"] - 1 if z["asa"] > 0 else float("nan")
            both = bool(a["acc_phi"] > 0) and (z["vol_channels"] or 0) > 0
            row["rel_acc_phi_both"] = row["rel_acc_phi"] if both else float("nan")
            row["rel_acc_area_both"] = row["rel_acc_area"] if both else float("nan")
            row["rel_slope_vs_area"] = (a["slope_area_A2"] / a["area_A2"] - 1
                                        if a["slope_area_A2"] is not None and a["area_A2"] > 0 else float("nan"))
            # Zeo++'s volume fraction is a binomial estimate from Z_NVOL points: its standard error, and the
            # difference in units of it (if the grid value were exact, about N(0, 1))
            se = np.sqrt(zp * (1 - zp) / Z_NVOL) if 0 < zp < 1 else float("nan")
            row["zeopp_phi_se"] = se
            row["z_phi"] = (a["phi"] - zp) / se if se > 0 else float("nan")
            row["unreached_share"] = a["unreached_A2"] / a["area_A2"] if a["area_A2"] > 0 else float("nan")
            row["rel_area_without_unreached"] = ((a["area_A2"] - a["unreached_A2"]) / za - 1 if za > 0
                                                 else float("nan"))
            sb = zeopp_out(fw, t, SEED_B)
            if sb is not None:
                row["zeopp_seedB_phi"], row["zeopp_seedB_area_A2"] = sb["phi"], sb["area"]
            for k in (10,):
                for seed, tag in ((ZEOPP_SEED_DEFAULT, "A"), (SEED_B, "B")):
                    sk = zeopp_out(fw, t, seed, k)
                    if sk is not None:
                        row[f"zeopp_x{k}{tag}_phi"], row[f"zeopp_x{k}{tag}_area_A2"] = sk["phi"], sk["area"]
            rows.append(row)
    write_csv(d / "frameworks_levels.csv", rows)
    E = [r for r in rows if r["expectation_set"]]
    T_ = [r for r in rows if not r["expectation_set"]]
    by_level = {}
    for key in ("rel_phi", "rel_area", "rel_acc_phi", "rel_acc_area", "rel_acc_phi_both", "rel_acc_area_both",
                "rel_slope_vs_area", "unreached_share", "rel_area_without_unreached"):
        by_level[key] = {"all": dist([r[key] for r in E])} | {
            f"{t:g}": dist([r[key] for r in E if r["level_A"] == t]) for t in Z_LEVELS}
    res["distributions_phi_ge_0.01"] = by_level
    med_phi, med_area = by_level["rel_phi"]["all"].get("median_abs"), by_level["rel_area"]["all"].get("median_abs")
    res["expectation"] = {"volume": {"median_abs_rel": med_phi, "limit": 0.02,
                                     "verdict": "met" if med_phi is not None and med_phi <= 0.02 else "missed"},
                          "area": {"median_abs_rel": med_area, "limit": 0.03,
                                   "verdict": "met" if med_area is not None and med_area <= 0.03 else "missed"},
                          "n_pairs": len(E)}
    worst = {}
    for key in ("rel_phi", "rel_area"):
        w = sorted([r for r in E if np.isfinite(r[key])], key=lambda r: -abs(r[key]))[:5]
        worst[key] = w
    res["worst5"] = {k: [(r["framework"], r["level_A"], r[k]) for r in v] for k, v in worst.items()}
    z = np.array([r["z_phi"] for r in E if np.isfinite(r["z_phi"])])
    res["volume_z"] = {"n": int(z.size), "median_abs": float(np.median(np.abs(z))), "mean": float(z.mean()),
                       "share_abs_lt_2": float(np.mean(np.abs(z) < 2)), "share_abs_lt_3": float(np.mean(np.abs(z) < 3)),
                       "max_abs": float(np.abs(z).max()), "note": "pure binomial noise: median |z| 0.674, 95.4% < 2, "
                                                                  "99.7% < 3"}
    # thin levels: no expectation
    res["thin"] = {"n": len(T_), "both_zero_phi": sum(r["phi"] == 0 and r["zeopp_phi"] == 0 for r in T_),
                   "atommks_zero_zeopp_not": sum(r["phi"] == 0 and r["zeopp_phi"] > 0 for r in T_),
                   "zeopp_zero_atommks_not": sum(r["phi"] > 0 and r["zeopp_phi"] == 0 for r in T_),
                   "abs_dphi": dist([r["phi"] - r["zeopp_phi"] for r in T_]),
                   "abs_darea_A2": dist([r["area_A2"] - r["zeopp_area_A2"] for r in T_]),
                   "empty_level_with_shell_weight": sum(r["phi"] == 0 and r["shell_raw_A2"] > 0 for r in rows)}
    # accessibility verdicts
    dis = [r for r in rows if bool(r["atommks_winds"]) != bool((r["zeopp_channels"] or 0) > 0)]
    dis_av = [r for r in rows if bool(r["atommks_winds"]) != bool(r["zeopp_acc_phi"] > 0)]
    # how far each such level is from the window that decides it: Zeo++'s largest free sphere (A2's -resex Df) and
    # atomMKS's refined and grid-only PLD (iza_descriptors_v1, h = 0.1), as radii
    a2 = {r["framework"]: r for r in csv.DictReader(open(provenance.DERIVED / "zeopp_reference_v1" / "iza.csv"))}
    desc = {r["id"]: r for r in csv.DictReader(open(IZA_SUMMARY))}

    def half_max(r, pre):
        v = [float(r[f"{pre}_{a}"]) for a in "abc" if r[f"{pre}_{a}"] not in ("", "None", "nan")]
        return max(v) / 2 if v else float("nan")
    for r in dis:
        r["zeopp_Df_half_A"] = float(a2[r["framework"]]["zeopp_df"]) / 2
        r["margin_A"] = r["zeopp_Df_half_A"] - r["level_A"]
        r["atommks_pld_half_A"] = half_max(desc[r["framework"]], "pld")
        r["atommks_pld_grid_half_A"] = half_max(desc[r["framework"]], "pld_grid")
    res["accessibility_disagreements"] = [(r["framework"], r["level_A"], r["acc_phi"], r["zeopp_channels"],
                                           r["zeopp_acc_phi"], r["zeopp_Df_half_A"], r["atommks_pld_half_A"],
                                           r["atommks_pld_grid_half_A"]) for r in dis]
    res["accessibility_disagreements_by_AV"] = len(dis_av)
    write_csv(d / "accessibility_disagreements.csv", [
        {k: r[k] for k in ("framework", "level_A", "phi", "zeopp_phi", "acc_phi", "zeopp_acc_phi", "acc_area_A2",
                           "zeopp_acc_area_A2", "zeopp_channels", "zeopp_pockets", "zeopp_Df_half_A", "margin_A",
                           "atommks_pld_half_A", "atommks_pld_grid_half_A")} for r in dis])
    # known property of §5.3: unreached shell weight
    res["unreached"] = {"spearman_abs_rel_area_vs_unreached_share": spearman([abs(r["rel_area"]) for r in E],
                                                                             [r["unreached_share"] for r in E]),
                        "median_abs_rel_area_without_unreached": by_level["rel_area_without_unreached"]["all"].get(
                            "median_abs")}
    # Zeo++'s own spread (second seed, same counts) on the pairs where both seeds exist
    sq13 = set(invariance_frameworks()[0])  # the 20 frameworks chosen beforehand (not the worst five, chosen by size)
    S = [r for r in E if "zeopp_seedB_phi" in r and r["framework"] in sq13]
    if S:
        sp = [abs(r["zeopp_seedB_phi"] / r["zeopp_phi"] - 1) for r in S if r["zeopp_phi"] > 0]
        sa = [abs(r["zeopp_seedB_area_A2"] / r["zeopp_area_A2"] - 1) for r in S if r["zeopp_area_A2"] > 0]
        res["seed_spread"] = {"n_pairs": len(S), "frameworks": sorted({r["framework"] for r in S}),
                              "phi": dist(sp), "area": dist(sa),
                              "ours_phi": dist([abs(r["rel_phi"]) for r in S]),
                              "ours_area": dist([abs(r["rel_area"]) for r in S])}
    X = [r for r in rows if "zeopp_x10A_phi" in r]
    if X:
        res["x10"] = [{"framework": r["framework"], "level_A": r["level_A"], "phi": r["phi"],
                       "zeopp_phi_x1": r["zeopp_phi"], "zeopp_phi_x10": [r.get("zeopp_x10A_phi"), r.get("zeopp_x10B_phi")],
                       "area_A2": r["area_A2"], "zeopp_area_x1": r["zeopp_area_A2"],
                       "zeopp_area_x10": [r.get("zeopp_x10A_area_A2"), r.get("zeopp_x10B_area_A2")],
                       "unreached_A2": r["unreached_A2"]} for r in X]
    res["seconds_median"] = {"atommks": float(np.median([p["seconds"]["atommks"] for p in parts.values()])),
                             "zeopp": float(np.median([p["seconds"]["zeopp"] for p in parts.values()]))}
    res["resampled_pairs"] = sum(bool(r["zeopp_resampled"]) for r in rows)
    ares, a_md = tables_area_reference(rows)
    res["area_reference"] = ares
    atomic_write_text(d / "summary.json", to_json(res))
    return res, zeopp_md(res, rows, E, worst) + a_md


def tables_area_reference(rows):
    """Table 1, diagnostic: atomMKS and Zeo++ against the dimer closed form and the exact-geometry Monte Carlo."""
    d = OUT / "area_reference"
    res, s = {}, []
    if (d / "dimer.json").exists():
        dim = json.loads((d / "dimer.json").read_text())["rows"]
        res["dimer"] = dim
        s.append("\n### Diagnostic: where the area at t = 0 comes from (closed form, and an exact-geometry Monte Carlo)\n\n"
                 "Added after the first pass of this table showed atomMKS's area at t = 0 below Zeo++'s on almost every "
                 "framework. No definition was changed; these only explain the difference.\n\n"
                 "**(a) Closed form: two overlapping spheres** (R = 1.35 Å, centres d apart, generic orientation, 12 Å "
                 "cell). The surface F = t is two spheres of radius R + t meeting at a sharp concave crease; its area is "
                 "4π(R + t)(R + t + d/2). A single sphere would read high by δ²/(6(R + t)²) (§4).\n\n")
        out = [[f"{r['d_A']:g}", f"{r['t_A']:g}", f"{r['crease_angle_deg']:.0f}°", f"{r['h_A']:g}",
                f"{r['exact_A2']:.3f}", f"{r['atommks_A2']:.3f}", pct(r["rel"], 3), pct(r["sphere_curvature_term"], 3)]
               for r in sorted(dim, key=lambda r: (r["t_A"], r["d_A"], -r["h_A"]))]
        s.append(md_table(["d (Å)", "t (Å)", "opening angle of the crease", "h (Å)", "exact (Å²)", "atomMKS (Å²)",
                           "rel. diff.", "single-sphere curvature term"], out))
    mc = load_json_dir(d / "mc")
    if mc:
        by = {(r["framework"], r["level_A"]): r for r in rows}
        tab, stats = [], {}
        for fw, m in sorted(mc.items()):
            for t in Z_LEVELS:
                ref = m["levels"][f"{t:g}"]
                r = by.get((fw, t))
                if r is None or ref["phi"] < THIN:
                    continue
                e = {"framework": fw, "level_A": t, "mc_phi": ref["phi"], "mc_phi_se": ref["phi_se"],
                     "mc_area_A2": ref["area_A2"], "mc_area_se_A2": ref["area_se_A2"],
                     "atommks_vs_mc_phi": r["phi"] / ref["phi"] - 1,
                     "atommks_vs_mc_area": r["area_A2"] / ref["area_A2"] - 1,
                     "zeopp_vs_mc_phi": r["zeopp_phi"] / ref["phi"] - 1,
                     "zeopp_vs_mc_area": r["zeopp_area_A2"] / ref["area_A2"] - 1}
                if "zeopp_seedB_phi" in r:
                    e["zeopp_seedB_vs_mc_phi"] = r["zeopp_seedB_phi"] / ref["phi"] - 1
                    e["zeopp_seedB_vs_mc_area"] = r["zeopp_seedB_area_A2"] / ref["area_A2"] - 1
                tab.append(e)
        write_csv(d / "mc_comparison.csv", tab)
        for t in ("all",) + tuple(f"{x:g}" for x in Z_LEVELS):
            T_ = [e for e in tab if t == "all" or f"{e['level_A']:g}" == t]
            stats[t] = {k: dist([e[k] for e in T_]) for k in ("atommks_vs_mc_phi", "atommks_vs_mc_area",
                                                               "zeopp_vs_mc_phi", "zeopp_vs_mc_area")}
        res["mc"] = stats
        res["mc_area_se_rel_max"] = max(m["levels"][f"{t:g}"]["area_se_A2"] / m["levels"][f"{t:g}"]["area_A2"]
                                        for m in mc.values() for t in Z_LEVELS if m["levels"][f"{t:g}"]["area_A2"] > 0)
        s.append(f"\n**(b) Exact-geometry Monte Carlo** on the {len(mc)} SQ-13 frameworks: area = Σ 4π(r_i + t)² × the "
                 f"share of {MC_PER_ATOM:,} uniform points on that sphere with F ≥ t (F evaluated off the grid by "
                 f"`geometry.PeriodicField`); volume = share of {MC_VOL:,} uniform points with F ≥ t. Seed {MC_SEED}. "
                 f"Its standard error is at most {apct(res['mc_area_se_rel_max'], 3)} of the area (25 times Zeo++'s "
                 "samples per atom, so a fifth of Zeo++'s error on the same pair; 20 times its volume points). "
                 "Pairs with phi_t ≥ 0.01.\n\n")
        out = []
        for t, st in stats.items():
            if not st["atommks_vs_mc_area"].get("n"):
                continue
            out.append([t, st["atommks_vs_mc_area"]["n"], pct(st["atommks_vs_mc_area"]["median"], 3),
                        f"{pct(st['atommks_vs_mc_area']['min'], 2)} to {pct(st['atommks_vs_mc_area']['max'], 2)}",
                        apct(st["zeopp_vs_mc_area"]["median_abs"], 3), pct(st["atommks_vs_mc_phi"]["median"], 3),
                        f"{pct(st['atommks_vs_mc_phi']['min'], 2)} to {pct(st['atommks_vs_mc_phi']['max'], 2)}",
                        apct(st["zeopp_vs_mc_phi"]["median_abs"], 3)])
        s.append(md_table(["t (Å)", "pairs", "atomMKS area vs MC, median", "range", "Zeo++ area vs MC, median |·|",
                           "atomMKS volume vs MC, median", "range", "Zeo++ volume vs MC, median |·|"], out))
        s.append("\nPer pair: `area_reference/mc_comparison.csv`.\n")
    if (d / "delta_check.json").exists():
        dc = json.loads((d / "delta_check.json").read_text())["rows"]
        res["delta_check"] = dc
        s.append("\n**(c) Grid or shell?** For the three largest positive and two largest negative differences from the "
                 "Monte Carlo: the area at δ = 0.2 Å (the fixed definition) on a grid twice as fine, at δ = 0.1 Å, and "
                 "the extrapolation (4 A(δ = 0.1) − A(δ = 0.2)) / 3 that an error growing as δ² allows. Diagnostic "
                 "only; δ is fixed by §5.3.\n\n")
        def rel(v, r):
            return pct(v / r["mc_area_A2"] - 1)
        s.append(md_table(["framework", "t (Å)", "MC (Å²)", "h 0.1, δ 0.2", "h 0.05, δ 0.2", "h 0.05, δ 0.1",
                           "extrapolated in δ"],
                          [[r["framework"], f"{r['level_A']:g}", f"{r['mc_area_A2']:.2f} ± {r['mc_area_se_A2']:.2f}",
                            rel(r["area_h0.1_delta0.2_A2"], r), rel(r["area_h0.05_delta0.2_A2"], r),
                            rel(r["area_h0.05_delta0.1_A2"], r), rel(r["extrapolated_A2"], r)] for r in dc]))
        fac = [(r["area_h0.05_delta0.2_A2"] / r["mc_area_A2"] - 1) / (r["area_h0.05_delta0.1_A2"] / r["mc_area_A2"] - 1)
               for r in dc]
        res["delta_check_error_ratio"] = fac
        s.append(f"\nAt δ = 0.2 the error does not change when the grid is halved; halving δ divides it by "
                 f"{min(fac):.1f} to {max(fac):.1f} (an error of order δ² would give 4). So the error is the shell's "
                 "own, set by the surface's geometry within δ of the level, not discretisation. The dimer above shows "
                 "that sharp concave creases between overlapping atom spheres (t = 0) read low; what makes some "
                 "levels t > 0 read high was not isolated here (candidates: ridges of F within δ of t, small curved "
                 "features).\n" if all(abs(r["area_h0.05_delta0.2_A2"] / r["area_h0.1_delta0.2_A2"] - 1) < 0.005
                                       for r in dc) else "\nRead the rows case by case.\n")
    if d.exists():
        atomic_write_text(d / "summary.json", to_json(res))
    return res, "".join(s)


def load_json_dir(d):
    d = Path(d)
    return {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))} if d.exists() else {}


def zeopp_md(res, rows, E, worst):
    s = ["## Table 1: volume fraction and surface area from the grid, against Zeo++ (§6.3.1)\n",
         f"{res['n_frameworks']} IZA frameworks (A2's P1 files), probe radii {', '.join(f'{t:g}' for t in Z_LEVELS)} Å "
         f"(levels of the ladder), atomMKS at h = {Z_H} Å: `volume_fraction(F, t)` and `surface_area(F, t)` × cell "
         f"volume against Zeo++'s probe-centre AV + NAV (`-vol t t {Z_NVOL}`) and ASA + NASA (`-sa t t {Z_NSA}`, "
         "per atom). Relative difference = atomMKS / Zeo++ − 1. Expectation over the pairs with phi_t ≥ 0.01: median "
         "|relative difference| at most 2% (volume) and 3% (area).\n\n"]
    e = res["expectation"]
    s.append(md_table(["quantity", "pairs (phi ≥ 0.01)", "median \\|rel. diff.\\|", "expectation", "verdict"], [
        ["volume fraction", e["n_pairs"], apct(e["volume"]["median_abs_rel"], 3), "≤ 2%", e["volume"]["verdict"]],
        ["surface area", e["n_pairs"], apct(e["area"]["median_abs_rel"], 3), "≤ 3%", e["area"]["verdict"]]]))
    vz = res.get("volume_z", {})
    if vz:
        s.append(f"\n**Is the volume difference Zeo++'s sampling noise?** Zeo++'s volume fraction is a binomial "
                 f"estimate from {Z_NVOL} points, so each difference can be put in units of its standard error "
                 f"sqrt(p(1 − p)/{Z_NVOL}). Over the {vz['n']} pairs: median |z| {vz['median_abs']:.2f}, mean z "
                 f"{vz['mean']:+.2f}, {100 * vz['share_abs_lt_2']:.1f}% within 2 and {100 * vz['share_abs_lt_3']:.1f}% "
                 f"within 3, largest {vz['max_abs']:.1f} (pure sampling noise: 0.67, 95.4%, 99.7%).\n")
    s.append("\n### Full distribution of the signed relative difference (pairs with phi_t ≥ 0.01)\n\n")
    hdr = ["quantity", "t (Å)", "n", "min", "5%", "25%", "median", "75%", "95%", "max", "median \\|·\\|"]
    out = []
    names = {"rel_phi": "volume", "rel_area": "area", "rel_acc_phi": "accessible volume (no expectation)",
             "rel_acc_area": "accessible area (no expectation)",
             "rel_acc_phi_both": "accessible volume, both tools find a channel",
             "rel_acc_area_both": "accessible area, both tools find a channel",
             "rel_area_without_unreached": "area minus unreached shell weight (diagnostic)"}
    for key, name in names.items():
        for lev, D in res["distributions_phi_ge_0.01"][key].items():
            if not D.get("n"):
                continue
            out.append([name, lev, D["n"], pct(D["min"]), pct(D["p5"]), pct(D["p25"]), pct(D["median"]),
                        pct(D["p75"]), pct(D["p95"]), pct(D["max"]), apct(D["median_abs"])])
    s.append(md_table(hdr, out))
    s.append("\n### Worst five (by |relative difference|, pairs with phi_t ≥ 0.01)\n\n")
    out = []
    for key, name in (("rel_phi", "volume"), ("rel_area", "area")):
        for r in worst[key]:
            v_m, v_z = (r["phi"], r["zeopp_phi"]) if key == "rel_phi" else (r["area_A2"], r["zeopp_area_A2"])
            sb = r.get("zeopp_seedB_phi" if key == "rel_phi" else "zeopp_seedB_area_A2")
            x10 = [r.get(f"zeopp_x10{tag}_{'phi' if key == 'rel_phi' else 'area_A2'}") for tag in "AB"]
            x10m = float(np.mean(x10)) if all(x is not None for x in x10) else None
            out.append([name, r["framework"], f"{r['level_A']:g}", f"{v_m:.5g}", f"{v_z:.5g}", pct(r[key]),
                        "—" if sb is None else f"{sb:.5g}",
                        " / ".join("—" if x is None else f"{x:.5g}" for x in x10),
                        "—" if x10m is None else pct(v_m / x10m - 1),
                        apct(r["unreached_share"]), f"{r['phi']:.4f}"])
            if x10m is not None:
                res.setdefault("worst_vs_x10", []).append((name, r["framework"], r["level_A"], v_m / x10m - 1))
    s.append(md_table(["quantity", "framework", "t (Å)", "atomMKS", "Zeo++ (seed A)", "rel. diff.", "Zeo++ seed B",
                       "Zeo++ 10× samples (A / B)", "atomMKS vs mean of 10× runs", "unreached share of area", "phi_t"],
                      out))
    if res.get("worst_vs_x10"):
        w = [abs(x[3]) for x in res["worst_vs_x10"]]
        s.append(f"\nWith ten times Zeo++'s samples (two seeds), the worst ten differences fall to {100 * min(w):.1f}% to "
                 f"{100 * max(w):.1f}% (median {100 * float(np.median(w)):.1f}%): they are Zeo++'s sampling noise at "
                 f"the default counts, where little volume or area is left to sample (phi_t "
                 f"{min(r['phi'] for v in worst.values() for r in v):.3f} to "
                 f"{max(r['phi'] for v in worst.values() for r in v):.3f}).\n")
    th = res["thin"]
    s.append(f"\n### Thin levels (phi_t < 0.01), no expectation\n\n{th['n']} pairs: both volumes 0 in "
             f"{th['both_zero_phi']}; atomMKS 0 and Zeo++ > 0 in {th['atommks_zero_zeopp_not']}; Zeo++ 0 and "
             f"atomMKS > 0 in {th['zeopp_zero_atommks_not']}. atomMKS − Zeo++: volume fraction "
             f"median {th['abs_dphi'].get('median', float('nan')):.2e}, largest |·| "
             f"{th['abs_dphi'].get('max_abs', float('nan')):.2e}; area median "
             f"{th['abs_darea_A2'].get('median', float('nan')):.3g} Å², largest |·| "
             f"{th['abs_darea_A2'].get('max_abs', float('nan')):.3g} Å². Levels with no voxel but shell weight within "
             f"δ below (area set to 0 by §5.3): {th['empty_level_with_shell_weight']} of {len(rows)} pairs.\n")
    if "seed_spread" in res:
        sp = res["seed_spread"]
        s.append(f"\n### Zeo++'s own spread: a second seed (same sample counts), the {len(sp['frameworks'])} SQ-13 "
                 f"frameworks chosen beforehand, {sp['n_pairs']} pairs with phi_t ≥ 0.01\n\n")
        s.append(md_table(["", "median", "95%", "max"], [
            ["Zeo++ seed A against seed B, volume", apct(sp["phi"].get("median"), 3), apct(sp["phi"].get("p95"), 3),
             apct(sp["phi"].get("max"), 3)],
            ["atomMKS against Zeo++ seed A, volume", apct(sp["ours_phi"].get("median"), 3),
             apct(sp["ours_phi"].get("p95"), 3), apct(sp["ours_phi"].get("max"), 3)],
            ["Zeo++ seed A against seed B, area", apct(sp["area"].get("median"), 3), apct(sp["area"].get("p95"), 3),
             apct(sp["area"].get("max"), 3)],
            ["atomMKS against Zeo++ seed A, area", apct(sp["ours_area"].get("median"), 3),
             apct(sp["ours_area"].get("p95"), 3), apct(sp["ours_area"].get("max"), 3)]]))
        s.append(f"\nFrameworks: {', '.join(sp['frameworks'])}. Zeo++'s seed is a compile-time constant; seed B is "
                 f"a copy built with randSeed = {SEED_B} (`zeopp/seed_build_{SEED_B}.json`). The worst five of each "
                 "quantity were also run with seed B and with 10× samples (their table above); they are left out here "
                 "because they were selected by the size of their difference.\n")
    s.append("\n### Accessible parts (no expectation)\n\n`descriptors.accessible_fraction` against AV, and "
             "`accessible_surface_area` against ASA (distributions above). Every framework-level where the tools "
             "disagree on whether the level is accessible at all (atomMKS: a winding component of [F ≥ t]; Zeo++: "
             f"Number_of_channels > 0 in the -vol output): {len(res['accessibility_disagreements'])} of {len(rows)} "
             f"(by AV > 0 instead: {res['accessibility_disagreements_by_AV']}).\n\n")
    if res["accessibility_disagreements"]:
        s.append(md_table(["framework", "t (Å)", "atomMKS accessible fraction", "Zeo++ channels", "Zeo++ AV fraction",
                           "Zeo++ Df/2 (Å)", "Df/2 − t (Å)", "atomMKS PLD/2, refined (Å)", "atomMKS PLD/2, grid only (Å)"],
                          [[a, f"{b:g}", f"{c:.5f}", f"{d:g}", f"{e:.5f}", f"{f:.4f}", f"{f - b:+.4f}", f"{g:.4f}",
                            f"{k:.4f}"] for a, b, c, d, e, f, g, k in res["accessibility_disagreements"]]))
        D_ = res["accessibility_disagreements"]
        m = [f - b for _, b, _, _, _, f, _, _ in D_]
        same_ref = all(abs(g - f) < 1e-3 for _, _, _, _, _, f, g, _ in D_)
        grid_low = all(k < b for _, b, _, _, _, _, _, k in D_)
        s.append(f"\nMargin Df/2 − t: {min(m):+.4f} to {max(m):+.4f} Å. atomMKS's refined PLD/2 equals Zeo++'s Df/2 "
                 f"(within 0.001 Å) on {'every one' if same_ref else 'not every one'}; the grid-only PLD/2 lies "
                 f"below t on {'every one' if grid_low else 'not every one'}. "
                 + ("So each is a window open by a few hundredths of an Å that the voxel mask [F ≥ t] at h = 0.1 Å "
                    "closes (the grid's known low bias at windows, A2): the near-threshold case of the work order "
                    "§9, not an error of the area or volume estimate; the refined PLD of `describe()` has it right.\n"
                    if (same_ref and grid_low and max(m) < 0.06) else "Read the rows above case by case.\n"))
    sl = res["distributions_phi_ge_0.01"]["rel_slope_vs_area"]
    s.append("\n### For the record: surface area from the slope of S2 against the direct measure (no expectation)\n\n"
             "`surface_area_from_slope(autocorrelation([F ≥ t]))` (cubic fit to 1 Å) / `surface_area(F, t)` − 1. "
             "A cross-check of the two modules; never the descriptor.\n\n")
    s.append(md_table(["t (Å)", "n", "5%", "median", "95%", "median \\|·\\|", "max \\|·\\|"], [
        [lev, D["n"], pct(D["p5"]), pct(D["median"]), pct(D["p95"]), apct(D["median_abs"]), apct(D["max_abs"])]
        for lev, D in sl.items() if D.get("n")]))
    u = res["unreached"]
    ud = res["distributions_phi_ge_0.01"]["unreached_share"]["all"]
    s.append(f"\n### The known property of §5.3 (shell weight with no surface)\n\nUnreached share of the area "
             f"(solid-side shell voxels with no pore voxel within δ + 3h, from `accessible_surface_area`): median "
             f"{apct(ud.get('median'), 3)}, 95% {apct(ud.get('p95'), 3)}, largest {apct(ud.get('max'), 2)}. Spearman "
             f"correlation between |area difference from Zeo++| and the unreached share: "
             f"{u['spearman_abs_rel_area_vs_unreached_share']:.3f}. Median |difference| if the unreached weight were "
             f"removed (diagnostic only; the definition is fixed): "
             f"{apct(u['median_abs_rel_area_without_unreached'], 3)}.\n")
    return "".join(s)


# --- tables: invariance (§6.3.2) ----------------------------------------------------------------------------

TRANSFORMS = ("super222", "shift", "permute", "recell")


def tables_invariance(disc):
    fws, rows = invariance_frameworks()
    res, out_rows, scale = {}, [], {}
    for h in (0.2, 0.1):
        d = OUT / "invariance" / f"h{h:g}"
        P = load_npz_dir(d, [r["id"] for r in rows])
        res[f"{h:g}"] = {"n": len(P), "complete": len(P) == len(rows)}
        # for scale: the change in units of the between-framework spread of the originals (the measure of table 3)
        O = [fw for fw in fws if f"{fw}__orig" in P]
        for tr in TRANSFORMS:
            have = [fw for fw in O if f"{fw}__{tr}" in P]
            groups = {tr: have}
            if tr == "super222":
                groups = {"super222_exact": [fw for fw in have if np.array_equal(P[f"{fw}__{tr}"]["n"],
                                                                                  2 * P[f"{fw}__orig"]["n"])],
                          "super222_not_exact": [fw for fw in have if not np.array_equal(P[f"{fw}__{tr}"]["n"],
                                                                                          2 * P[f"{fw}__orig"]["n"])]}
            for g, sel in groups.items():
                if len(O) < 3 or not sel:
                    continue
                for key in ("radial", "axial"):
                    Om = np.stack([P[f"{fw}__orig"][key] for fw in O])
                    Dm = np.stack([P[f"{fw}__{tr}"][key] - P[f"{fw}__orig"][key] for fw in sel])
                    rk = []
                    for k, t in enumerate(LEVELS17):
                        den = np.sqrt(np.mean(Om[:, k].reshape(len(O), -1).var(axis=0, ddof=1)))
                        if t <= 3.5 + 1e-9 and den > 0:
                            rk.append(float(np.sqrt(np.mean(Dm[:, k] ** 2)) / den))
                    scale[(h, g, key)] = max(rk) if rk else float("nan")
        for fw in fws:
            o = P.get(f"{fw}__orig")
            if o is None:
                continue
            for tr in TRANSFORMS:
                x = P.get(f"{fw}__{tr}")
                if x is None:
                    continue
                ok = o["phi"] >= THIN
                exact = bool(tr == "super222" and np.array_equal(x["n"], 2 * o["n"]))
                row = {"h_A": h, "framework": fw, "transform": tr, "n_orig": "x".join(map(str, o["n"])),
                       "n_new": "x".join(map(str, x["n"])), "counts_multiply_exactly": exact,
                       "carried_ok": bool(x["carried_ok"]),
                       "phi": float(np.abs(x["phi"] - o["phi"]).max()),
                       "area_rel": float(np.abs(x["area"][ok] / o["area"][ok] - 1).max()) if ok.any() else 0.0,
                       "area_abs": float(np.abs(x["area"] - o["area"]).max()),
                       "radial": float(np.abs(x["radial"] - o["radial"]).max()),
                       "axial": float(np.abs(x["axial"] - o["axial"]).max()),
                       "scalar_radial": float(np.abs(x["scalar_radial"] - o["scalar_radial"]).max()),
                       "scalar_axial": float(np.abs(x["scalar_axial"] - o["scalar_axial"]).max()),
                       "empty_flips": int((x["empty_levels"] != o["empty_levels"]).sum())}
                out_rows.append(row)
    write_csv(OUT / "invariance" / "per_framework.csv", out_rows)
    QK = ("phi", "area_rel", "radial", "axial", "scalar_radial", "scalar_axial")
    summary = []
    for h in (0.2, 0.1):
        groups = [("atom order", lambda r: r["transform"] == "permute", "rounding"),
                  ("supercell, counts multiply exactly", lambda r: r["transform"] == "super222"
                   and r["counts_multiply_exactly"], "rounding"),
                  ("supercell, counts do not multiply", lambda r: r["transform"] == "super222"
                   and not r["counts_multiply_exactly"], "discretisation"),
                  ("origin shift", lambda r: r["transform"] == "shift", "discretisation"),
                  ("re-celling", lambda r: r["transform"] == "recell", "discretisation")]
        ref = disc.get(f"{h:g}")
        for name, sel, kind in groups:
            G = [r for r in out_rows if r["h_A"] == h and sel(r)]
            if not G:
                summary.append({"h_A": h, "re-description": name, "n": 0})
                continue
            row = {"h_A": h, "re-description": name, "n": len(G)}
            for k in QK:
                r = max(G, key=lambda r: r[k])
                row[k], row[f"{k}_framework"] = r[k], r["framework"]
            gkey = {"atom order": "permute", "supercell, counts multiply exactly": "super222_exact",
                    "supercell, counts do not multiply": "super222_not_exact", "origin shift": "shift",
                    "re-celling": "recell"}[name]
            row["spread_ratio_radial"] = scale.get((h, gkey, "radial"), float("nan"))
            row["spread_ratio_axial"] = scale.get((h, gkey, "axial"), float("nan"))
            row["empty_flips"] = sum(r["empty_flips"] for r in G)
            row["carried_ok"] = all(r["carried_ok"] for r in G)
            if kind == "rounding":
                row["expectation"] = "rounding level (<= 1e-10)"
                row["verdict"] = "met" if all(row[k] <= 1e-10 for k in QK) else "missed"
            elif ref is None:
                row["expectation"], row["verdict"] = "discretisation size (table 3 at the same h)", "pending table 3"
            else:
                row["expectation"] = "no larger than table 3's largest change between h and h/2"
                bad = [k for k in ("phi", "area_rel", "radial", "axial") if row[k] > ref[k]]
                row["verdict"] = "met" if not bad else "missed (" + ", ".join(bad) + ")"
            summary.append(row)
    write_csv(OUT / "invariance" / "summary.csv", summary)
    res["summary"] = summary
    res["discretisation_reference"] = disc
    atomic_write_text(OUT / "invariance" / "summary.json", to_json(res))
    return res, invariance_md(res, summary, disc)


def invariance_md(res, summary, disc):
    s = ["## Table 2: invariance (§6.3.2)\n",
         "The 20 frameworks and four re-descriptions of SQ-13 (`data/derived/pore_tool_benchmark_v1/inputs/`), each "
         "read and passed through `distance_field` afresh, then `two_point_features`. Channel-aligned form: one fixed "
         "direction per framework, the lattice axis with the largest PLD in `iza_descriptors_v1/summary.csv`, carried "
         "through the re-description as a lattice vector (checked: same length and same angles with the new cell "
         "vectors). Largest change against the original description over the 20 frameworks: phi (absolute, 17 "
         "levels), area (relative, levels with phi ≥ 0.01), every radial and channel-aligned node (absolute).\n\n"
         "Expectation: atom order at rounding level; supercell at rounding level where the voxel counts multiply "
         "exactly; otherwise (and origin shift, re-celling) at the size of the discretisation error of table 3: here "
         "no larger than table 3's largest change between h and h/2 at the same h (rule fixed in the logbook before "
         "any number was computed).\n\n"]
    rows = []
    for r in summary:
        if not r.get("n"):
            rows.append([f"{r['h_A']:g}", r["re-description"], 0] + ["—"] * 8)
            continue
        rows.append([f"{r['h_A']:g}", r["re-description"], r["n"], sci(r["phi"]), sci(r["area_rel"]), sci(r["radial"]),
                     sci(r["axial"]), sci(r["scalar_radial"]), sci(r["scalar_axial"]), r["empty_flips"],
                     f"{r['spread_ratio_radial']:.4f} / {r['spread_ratio_axial']:.4f}", r["verdict"]])
    s.append(md_table(["h (Å)", "re-description", "frameworks", "phi", "area (rel.)", "radial", "channel-aligned",
                       "scalar radial", "scalar channel-aligned", "level emptiness flips",
                       "for scale: RMS change / spread, radial / channel-aligned", "verdict"], rows))
    s.append("\n'For scale' is the measure of table 3 applied here: the RMS change over the frameworks and nodes divided "
             "by the between-framework spread of the 20 original descriptions, largest over the levels up to 3.5 Å. "
             "It does not enter the verdict. Two descriptions at the same spacing each carry their own discretisation "
             "error, so their difference can approach twice that error, whereas h against h/2 shows only part of it; "
             "and the h = 0.1 reference of table 3 rests on 24 structures.\n")
    s.append("\nReference sizes from table 3 (largest change between h and h/2 over its structures): "
             + "; ".join(f"h = {h}: " + ", ".join(f"{k} {sci(v)}" for k, v in ref.items()) for h, ref in disc.items())
             + ".\n")
    return "".join(s)


def stage_runs():
    """The provenance block of every computing stage that has run."""
    out = {}
    extra = [OUT / "area_reference" / "dimer.json", OUT / "area_reference" / "delta_check.json"]
    for p in (sorted(OUT.glob("*/run.json")) + sorted(OUT.glob("*/h*/run.json")) + sorted(OUT.glob("zeopp/seed_*.json"))
              + [x for x in extra if x.exists()]):
        try:
            r = json.loads(p.read_text())
        except Exception:
            continue
        out[str(p.relative_to(OUT))] = {k: r.get(k) for k in ("stage", "git_head", "working_tree", "date_utc",
                                                              "h_A", "config_sha256", "zeopp_sha256", "seed",
                                                              "sha256_network", "resex_identical")}
    return out


def checksum_rows():
    rows = []
    for rel in ("convergence/summary.json", "convergence/grid_measures.csv", "convergence/two_point_ratio.csv",
                "convergence/sample_ids.txt", "zeopp/summary.json", "zeopp/frameworks_levels.csv",
                "zeopp/accessibility_disagreements.csv", "invariance/summary.json", "invariance/per_framework.csv",
                "invariance/summary.csv", "area_reference/summary.json", "area_reference/mc_comparison.csv",
                "area_reference/dimer.json", "area_reference/delta_check.json", "cost/summary.json",
                "cost/timing.csv", "cost/scaling.csv", "cost/pair_count.json", "cost/beside_poreblazer.csv"):
        f = OUT / rel
        if f.exists():
            rows.append([f"`{rel}`", f"`{sha256_file(f)}`", 1])
    for rel, pat in (("convergence/h0.2", "*.npz"), ("convergence/h0.1", "*.npz"), ("convergence/h0.05", "*.npz"),
                     ("zeopp/parts", "*.json"), ("invariance/h0.2", "*.npz"), ("invariance/h0.1", "*.npz"),
                     ("area_reference/mc", "*.json"), ("cost/parts", "*.json")):
        files = sorted((OUT / rel).glob(pat))
        if files:
            rows.append([f"`{rel}/{pat}`", f"`{provenance.manifest_sha256(files)}`", len(files)])
    return rows


def write_readme(head, state, conv, zres, ires, cres, conv_md, z_md, i_md, c_md):
    runs = stage_runs()
    e = zres.get("expectation", {})
    stop = conv.get("STOP_two_point_level_over_0.05")
    inv_verdicts = [(r["h_A"], r["re-description"], r.get("verdict")) for r in ires.get("summary", []) if r.get("n")]
    lines = [
        "# twopoint_validation_v1\n\n",
        "Item M2 of the MKS work order (`notes/mks_two_point_work_order.md` §6.3): the grid measures (volume fraction "
        "and surface area, computed straight from the distance field, §5.3) and the two-point statistics (§5.4, "
        "§5.5) checked against Zeo++, under re-description, against grid spacing, and for cost. Each table states "
        "the expectation of §6.3 and is marked **met** or **missed**; a miss is reported, not tuned away. "
        "No file holding a diffusion or adsorption value was opened and no model was fitted.\n\n",
        "## Verdicts\n\n",
        md_table(["table", "expectation (§6.3)", "result"], [
            ["1 Zeo++, volume", "median \\|rel. diff.\\| ≤ 2% (phi_t ≥ 0.01)",
             f"{e.get('volume', {}).get('verdict', 'not run')} ({apct(e.get('volume', {}).get('median_abs_rel'), 3)})"],
            ["1 Zeo++, area", "median \\|rel. diff.\\| ≤ 3% (phi_t ≥ 0.01)",
             f"{e.get('area', {}).get('verdict', 'not run')} ({apct(e.get('area', {}).get('median_abs_rel'), 3)})"],
            ["2 invariance", "atom order and exact supercells at rounding level; others at discretisation size",
             "; ".join(f"h {h:g} {n}: {v}" for h, n, v in inv_verdicts) or "not run"],
            ["3 convergence, grid measures", "h 0.1 vs 0.05: median ≤ 0.2% per level",
             "missed at " + str(conv.get("grid_measures_missed")) if conv.get("grid_measures_missed") else
             ("met" if conv.get("complete", {}).get("0.05") else "not run")],
            ["3 convergence, two-point", "h 0.1 vs 0.05: ratio ≤ 0.05 for levels ≤ 3.5 Å",
             ("**missed: " + str(stop) + "**") if stop else ("met" if conv.get("complete", {}).get("0.05")
                                                             else "not run")],
            ["4 cost", "no pass condition: seconds and memory against other grid tools",
             "written" if cres.get("complete") else "not run (needs a quiet machine)"]]),
        "\n## Provenance\n\n",
        md_table(["", ""], [
            ["Script", "`code/atomMKS/scripts/ch4/twopoint_checks.py`"],
            ["Tables written from", f"atomMKS `{head[:7]}` ({state}), {now()}"],
            ["Config", f"`config/ch4_validation.toml` SHA-256 `{CFG.sha256}`; `config/mks_twopoint.toml` SHA-256 "
                       f"`{TP.sha256}`"],
            ["Radii, cut-off", f"{CFG.radii}, r_cut {CFG.r_cut} Å (Chapter 4 config)"],
            ["Zeo++", f"`code/third_party/zeo++-0.3/network` SHA-256 `{sha256_file(ZEOPP)}` (seed "
                      f"{ZEOPP_SEED_DEFAULT}, compile-time); seed B = {SEED_B} from a copy differing in that constant "
                      f"only (`zeopp/seed_build_{SEED_B}.json`)"],
            ["Inputs", "`data/derived/zeopp_reference_v1/p1_cifs/` (231 IZA P1 files, A2); "
                       "`data/derived/pore_tool_benchmark_v1/inputs/` (SQ-13 re-descriptions, manifest SHA-256 "
                       f"`{sha256_file(MANIFEST)}`); Wang structures via `structure_readers`; "
                       "`wang_descriptors_v1/summary.csv` and `iza_descriptors_v1/summary.csv` (no label)"],
            ["Processes", "one at a time (M3's production run shared the machine); one thread each"]]),
        "\nComputing stages (each part file was written by the commit its stage records):\n\n",
        md_table(["record", "stage", "commit", "tree", "date (UTC)", "h"],
                 [[k, v.get("stage") or ("seed build" if v.get("seed") else ""), (v.get("git_head") or "")[:7],
                   v.get("working_tree") or "", v.get("date_utc") or "", v.get("h_A") or ""]
                  for k, v in runs.items()]),
        "\nThe compute functions are unchanged (equal ASTs) between the commit each stage ran from and the commit the "
        "tables were written from; later commits changed table code only "
        "(`scratch/mks_phase1_2026-12-06/m2_compute_code_identity.py`). The Monte Carlo parts and `dimer.json` of "
        "`area_reference/` were computed by a run at `4c9c08b` (log `scratch/mks_phase1_2026-12-06/m2_area_reference.log`); "
        "the queue's later `area-reference` call at `7a19eaa` found them and skipped, and rewrote `run.json`.\n",
        "\n", z_md, "\n", i_md, "\n", conv_md, "\n", c_md,
        "\n## Checksums\n\nOnly this README is in git; the other files are git-ignored by design. SHA-256 of the table "
        "files, and for each folder of part files the SHA-256 of its sorted `sha256  name` lines (as "
        "`sha256sum * | sha256sum` gives in that folder):\n\n",
        md_table(["file or folder", "SHA-256", "files"], checksum_rows()),
        "\n## Files\n\n",
        md_table(["path", "content"], [
            ["`convergence/sample_ids.txt`", "the 240 ids (planner's seed), in sample order; the first 24 are the "
                                             "h = 0.05 set"],
            ["`convergence/h{0.2,0.1,0.05}/<id>.npz`", "every feature array of §5.6 per structure, grid, timings"],
            ["`convergence/grid_measures.csv`, `two_point_ratio.csv`, `summary.json`", "table 3"],
            ["`zeopp/parts/<FW>.json`", "atomMKS measures (total, accessible, unreached, slope) and Zeo++ values "
                                        "per level"],
            ["`zeopp/zeopp_out_seed*/`", "raw Zeo++ .vol/.sa output and logs (with the command line)"],
            ["`zeopp/frameworks_levels.csv`, `accessibility_disagreements.csv`, `summary.json`", "table 1"],
            ["`zeopp_seed_<S>/`", "the seed-B copy of Zeo++ 0.3 (built here)"],
            ["`area_reference/dimer.json`, `mc/<FW>.json`, `mc_comparison.csv`", "table 1 diagnostic: dimer closed "
                                                                               "form and exact-geometry Monte Carlo"],
            ["`invariance/h{0.2,0.1}/<id>.npz`, `per_framework.csv`, `summary.csv`, `summary.json`", "table 2"],
            ["`cost/parts/`, `timing.csv`, `scaling.csv`, `pair_count.json`, `beside_poreblazer.csv`", "table 4"],
            ["`logs/`", "one log per stage"]]),
        "\n## Rerun\n\n```bash\ncd code/atomMKS   # or a clean worktree of the commit above\n"
        "export VIRTUAL_ENV= ATOMMKS_WORKERS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n"
        "S='uv run python scripts/ch4/twopoint_checks.py'\n"
        "$S convergence-run --h=0.1; $S convergence-run --h=0.05; $S convergence-run --h=0.2   # ~2 h\n"
        f"$S build-zeopp-seed --seed={SEED_B}; $S zeopp-run; $S seed-run                        # ~1 h\n"
        "$S seed-run --extra=W --only=W; $S seed-run --scale=10 --extra=W --only=W   # W = the worst five, comma-separated\n"
        "$S area-reference; $S delta-check                                               # table 1 diagnostics\n"
        "$S invariance-run --h=0.2; $S invariance-run --h=0.1                                  # ~1.5 h\n"
        "$S cost-run                     # quiet machine only\n$S tables                       # reads the parts\n```\n",
    ]
    atomic_write_text(OUT / "README.md", "".join(lines))


def stage_headline():
    """Print the headline numbers from the written summaries (reads only; for the PROGRESS check commands)."""
    def load(p):
        p = OUT / p
        return json.loads(p.read_text()) if p.exists() else {}
    c, z, i, k = (load("convergence/summary.json"), load("zeopp/summary.json"), load("invariance/summary.json"),
                  load("cost/summary.json"))
    if c:
        print("convergence: STOP", c.get("STOP_two_point_level_over_0.05"), "| grid measures missed",
              c.get("grid_measures_missed"), "| planner voxels", c["planner_reproduction"].get("h0.2_voxels_median_max"),
              "| probe48 max diff", c["planner_reproduction"].get("probe48_max_abs_diff_from_planner"),
              "| M3", c["planner_reproduction"].get("against_M3_production_parts"))
        rows = list(csv.DictReader(open(OUT / "convergence" / "two_point_ratio.csv")))
        for pair in ("0.1 vs 0.05", "0.2 vs 0.1"):
            for form in ("radial", "channel-aligned"):
                v = [float(r["ratio"]) for r in rows if r["pair"] == pair and r["form"] == form
                     and r["level_A"] not in ("scalar g",) and float(r["level_A"]) <= 3.5]
                if v:
                    print(f"  ratio {pair} {form}: max over levels <= 3.5 A = {max(v):.4f}")
    if z:
        e = z["expectation"]
        print(f"zeopp: n={z['n_frameworks']} pairs={e['n_pairs']} volume median|rel|={e['volume']['median_abs_rel']:.5f} "
              f"({e['volume']['verdict']}) area median|rel|={e['area']['median_abs_rel']:.5f} ({e['area']['verdict']}); "
              f"accessibility disagreements {len(z['accessibility_disagreements'])}; worst5 {z['worst5']}")
        if "seed_spread" in z:
            s = z["seed_spread"]
            print(f"  seed spread median vol {s['phi']['median']:.5f} area {s['area']['median']:.5f}; "
                  f"ours vol {s['ours_phi']['median']:.5f} area {s['ours_area']['median']:.5f}")
    if i:
        for r in i.get("summary", []):
            if r.get("n"):
                print(f"invariance h={r['h_A']} {r['re-description']}: phi {r['phi']:.1e} area {r['area_rel']:.1e} "
                      f"radial {r['radial']:.1e} axial {r['axial']:.1e} -> {r['verdict']}")
    if k.get("median"):
        for h, m in k["median"].items():
            print(f"cost h={h}: median compute {m['compute_s']:.2f} s, peak {m['peak_rss_mb']:.0f} MB")


def stage_tables():
    head, state = head_and_state()
    conv, conv_md = tables_convergence()
    zres, z_md = tables_zeopp()
    ires, i_md = tables_invariance(conv.get("discretisation_size", {}))
    cres, c_md = tables_cost()
    write_readme(head, state, conv, zres, ires, cres, conv_md, z_md, i_md, c_md)
    log("tables written")


# --- main ------------------------------------------------------------------------------------------------

STAGES = {"convergence-run": stage_convergence_run, "zeopp-run": stage_zeopp_run, "seed-run": stage_seed_run,
          "build-zeopp-seed": stage_build_zeopp_seed, "invariance-run": stage_invariance_run,
          "cost-run": stage_cost_run, "cost-one": stage_cost_one, "tables": stage_tables,
          "area-reference": stage_area_reference, "delta-check": stage_delta_check,
          "headline": stage_headline}

if __name__ == "__main__":
    if STAGE not in STAGES:
        print(__doc__)
        sys.exit(0 if STAGE == "help" else 2)
    OUT.mkdir(parents=True, exist_ok=True)
    STAGES[STAGE]()
