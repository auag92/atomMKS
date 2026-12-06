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


# --- main ------------------------------------------------------------------------------------------------

STAGES = {"convergence-run": stage_convergence_run, "zeopp-run": stage_zeopp_run, "seed-run": stage_seed_run,
          "build-zeopp-seed": stage_build_zeopp_seed, "invariance-run": stage_invariance_run}

if __name__ == "__main__":
    if STAGE not in STAGES:
        print(__doc__)
        sys.exit(0 if STAGE == "help" else 2)
    OUT.mkdir(parents=True, exist_ok=True)
    STAGES[STAGE]()
