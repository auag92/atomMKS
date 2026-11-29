# /// script
# requires-python = ">=3.12,<3.13"
# # The legacy modules' own needs (CLAUDE.md quirks): no torch (helpers.py falls back to numpy FFT),
# # scikit-image<0.25 (porosity.py imports skeletonize_3d), numba (imported, not declared), edt (used by
# # helpers.transform_edt when present, as in the 2018-2020 runs). numpy pinned as legacy requirements.txt.
# # pandas<3: helpers.get_radii indexes a Series by position.
# dependencies = ["numpy==1.26.4", "scipy<1.15", "scikit-image<0.25", "toolz", "edt", "numba", "ase", "pandas<3",
#                 "openpyxl"]
# ///
"""Queue A4 (Ch4 spec §6.4): run the LEGACY atomMKS (tag legacy-2024 = upstream 02f2c51) on the IZA
frameworks or the slabs, exactly as tests/legacy/test_gridGen.py runs it, in its own environment.

The legacy code is imported from a separate worktree checked out at the tag (never from this branch, and
never edited):
    git -C code/atomMKS worktree add --detach ../atomMKS-legacy-a4-wt legacy-2024

Run from code/atomMKS (this script carries its own environment, PEP 723):
    uv run scripts/ch4/legacy_run.py --legacy-src=../atomMKS-legacy-a4-wt --set=iza --radii=1.35 [OUT] [--procs=3]
    uv run scripts/ch4/legacy_run.py --legacy-src=../atomMKS-legacy-a4-wt --set=slabs --radii=cov --rep=2,2,1 \
        [OUT] ["--only=ID;ID"] [--sample=N --seed=S]
  --set     iza (data/raw/iza_bulk_structures, 231) | slabs (data/raw/slabs_likely_min_energy, 845)
  --radii   1.35: config/ch4_validation.toml [geometry] radii_A (Si = O = 1.35, H = 1.20 Å), the spec's geometry radii;
            cov: covalent radii from the legacy package's assets/Elemental_Radii.xlsx via its own
            helpers.get_radii(sym, "cov") (spec §6.4 says the archived slab run used covalent radii)
            Si=..,O=..,H=..: explicit radii in Å (the folder name then uses the string as given)
  --rep     a,b,c: repeat the cell before gridding (default 1,1,1 = test_gridGen). The ARCHIVED values were
            made on repeated cells (gen_gridStructures.py `rep`; plot titles "(2·2·2) super cell"; the dims
            columns of the archived CSVs): 2,2,2 for the IZA frameworks and 2,2,1 for the slabs
  OUT       default data/derived/legacy_vs_corrected_v1/legacy_runs/<set>_<radii>_rep<abc>/ (needs a clean tree)

Per structure, the legacy pipeline (test_gridGen.test_edtGen, which uses rep = [1, 1, 1]):
    atoms = ase.io.read(cif).repeat(rep)
    S = grid_maker(atoms, len_pixel=10, atomic_radii=radii, full=False, fft=False)[0]
    S = pad(S, ((1,1),(1,1),(0,0)), constant 0)        # solid walls on x and y, nothing on z
    D = dgrid(S, len_pixel=10); pld = get_pld(D); lcd = get_lcd(D)
`pld` is the legacy "PLD": along Cartesian z of one cell only, with solid side walls. grid_maker wraps
Cartesian positions modulo the cell DIAGONAL, so non-orthogonal cells are distorted. get_pld bisects the
radius in [0.5, 9.5] Å to 0.1 Å, so a blocked structure returns about 1.1 Å, never "no channel".

Writes OUT/legacy.csv (id, pld, lcd, box shape, CPU seconds, error), OUT/run.json and OUT/README.md.
"""

import hashlib
import json
import os
import subprocess
import sys
import time
import tomllib
import traceback
import warnings
from datetime import datetime, timezone
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]  # this atomMKS checkout (scripts live here; the legacy code does not)
WORKSPACE = PKG.parents[1]
DERIVED = WORKSPACE / "data" / "derived"
SETS = {"iza": WORKSPACE / "data" / "raw" / "iza_bulk_structures",
        "slabs": WORKSPACE / "data" / "raw" / "slabs_likely_min_energy"}
CONFIG = PKG / "config" / "ch4_validation.toml"
LEGACY_TAG_COMMIT = "02f2c51"


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()


def import_legacy(src):
    """Import atommks.grid_generator and atommks.porosity from the legacy worktree, and prove it."""
    src = Path(src).resolve()
    if src not in map(Path, sys.path):
        sys.path.insert(0, str(src))
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):  # the legacy helpers print install hints on import
        import atommks
        import atommks.grid_generator as gen
        import atommks.helpers as helpers
        import atommks.porosity as pore
    assert Path(atommks.__file__).resolve().is_relative_to(src), atommks.__file__
    return gen, pore, helpers


def radii_for(kind, helpers):
    if kind == "1.35":
        r = tomllib.loads(CONFIG.read_text())["geometry"]["radii_A"]
        return {k: float(r[k]) for k in ("Si", "O", "H")}
    if kind == "cov":
        return {s: float(helpers.get_radii(s, "cov")) for s in ("Si", "O", "H")}
    if "=" in kind:  # explicit, e.g. Si=1.35,O=1.35,H=0.23
        return {k: float(v) for k, v in (t.split("=") for t in kind.split(","))}
    raise SystemExit(f"--radii must be 1.35, cov or Si=..,O=..,H=.., not {kind}")


def work(task):
    sid, path, src, radii, rep = task
    t0 = time.process_time()
    try:
        import ase.io
        import numpy as np

        gen, pore, _ = import_legacy(src)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            atoms = ase.io.read(path).repeat(rep)  # as the archived gen_gridStructures.structure_maker
        S = gen.grid_maker(atoms, len_pixel=10, atomic_radii=radii, full=False, fft=False)[0]
        shape = S.shape
        S = np.pad(S, ((1, 1), (1, 1), (0, 0)), "constant", constant_values=0)
        D = pore.dgrid(S, len_pixel=10)
        pld, lcd = float(pore.get_pld(D)), float(pore.get_lcd(D))
        return {"id": sid, "pld": pld, "lcd": lcd, "box": "x".join(map(str, shape)), "n_atoms": len(atoms),
                "cpu_s": round(time.process_time() - t0, 2), "error": ""}
    except Exception as e:
        return {"id": sid, "pld": None, "lcd": None, "box": "", "n_atoms": None,
                "cpu_s": round(time.process_time() - t0, 2),
                "error": f"{type(e).__name__}: {e} | {traceback.format_exc(limit=2)!r}"}


def main():
    flags = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True) for a in sys.argv[1:] if a.startswith("--")}
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    src, which, rkind = Path(flags["--legacy-src"]).resolve(), flags["--set"], str(flags["--radii"])
    if git(src, "rev-parse", "--short=7", "HEAD") != LEGACY_TAG_COMMIT:
        sys.exit(f"{src} is not at legacy-2024 ({LEGACY_TAG_COMMIT})")
    if git(src, "status", "--porcelain", "--untracked-files=no"):
        sys.exit(f"{src} has modified files: the legacy code must be the tag, unchanged")
    rep = [int(x) for x in str(flags.get("--rep", "1,1,1")).split(",")]
    tag = "".join(map(str, rep))
    out = Path(args[0]) if args else DERIVED / "legacy_vs_corrected_v1" / "legacy_runs" / f"{which}_{rkind}_rep{tag}"
    head, dirty = git(PKG, "rev-parse", "HEAD"), bool(git(PKG, "status", "--porcelain"))
    if dirty and out.resolve().is_relative_to(DERIVED.resolve()):
        sys.exit(f"refusing to write {out}: {PKG} has uncommitted changes")
    out.mkdir(parents=True, exist_ok=True)
    _, _, helpers = import_legacy(src)
    radii = radii_for(rkind, helpers)
    files = sorted(SETS[which].glob("*.cif"))
    if "--only" in flags:
        keep = set(flags["--only"].split(";"))
        files = [p for p in files if p.stem in keep]
    if "--sample" in flags:  # a fixed random sample of the sorted list (as descriptor_run.py)
        import numpy as np

        rng = np.random.default_rng(int(flags.get("--seed", 0)))
        files = [files[i] for i in sorted(rng.choice(len(files), size=min(int(flags["--sample"]), len(files)),
                                                     replace=False))]
    files.sort(key=lambda p: -p.stat().st_size)  # largest first
    procs = int(flags.get("--procs", 3))
    t0 = time.perf_counter()
    rows = []
    with get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for i, r in enumerate(pool.imap_unordered(work, [(p.stem, str(p), str(src), radii, rep) for p in files]), 1):
            rows.append(r)
            if r["error"] or i % 50 == 0 or i == len(files):
                print(f"[{i}/{len(files)}] {r['id']} pld={r['pld']} lcd={r['lcd']} {r['cpu_s']}s {r['error'][:200]}",
                      flush=True)
    wall = round(time.perf_counter() - t0, 1)
    rows.sort(key=lambda r: r["id"])
    import csv

    with open(out / "legacy.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    prov = {
        "script": f"code/atomMKS/{Path(__file__).resolve().relative_to(PKG)}",
        "command": " ".join(["uv run", *sys.argv]),
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script_commit": head, "script_tree": "dirty" if dirty else "clean",
        "script_git_describe": git(PKG, "describe", "--tags", head),
        "legacy_src": str(src), "legacy_commit": git(src, "rev-parse", "HEAD"),
        "legacy_describe": git(src, "describe", "--tags"),
        "config": str(CONFIG.relative_to(PKG)),
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "set": which, "radii_kind": rkind, "radii_A": radii, "len_pixel": 10, "repeat": rep,
        "versions": {p: version(p) for p in ("numpy", "scipy", "scikit-image", "edt", "numba", "ase", "toolz",
                                             "pandas")} | {"python": sys.version.split()[0]},
        "n_inputs": len(files), "n_ok": sum(not r["error"] for r in rows),
        "n_failed": sum(bool(r["error"]) for r in rows),
        "cpu_hours": round(sum(r["cpu_s"] for r in rows) / 3600, 3), "wall_s": wall, "procs": procs,
    }
    (out / "run.json").write_text(json.dumps(prov, indent=1) + "\n")
    (out / "README.md").write_text(
        f"# Legacy atomMKS run: {which}, radii {rkind}, cell repeated {rep}\n\n"
        f"Queue A4 (Ch4 spec §6.4). The legacy package at tag `legacy-2024` (`{prov['legacy_commit']}`), run "
        f"as `tests/legacy/test_gridGen.py` runs it (see the script docstring), on the cell repeated {rep} "
        f"({'= test_gridGen' if rep == [1, 1, 1] else 'the archived 2018-2020 protocol, gen_gridStructures.py rep'}). Input to "
        f"`../../README.md`.\n\n"
        f"- Script: `{prov['script']}` at atomMKS `{head}` ({prov['script_tree']}; `git describe` "
        f"`{prov['script_git_describe']}`). Command: `{prov['command']}`\n"
        f"- Legacy code: worktree `{src.name}` at `{prov['legacy_describe']}` = `{prov['legacy_commit']}`, unmodified "
        f"(checked by the script)\n"
        f"- Radii (Å): {radii} ({'config `' + prov['config'] + '` SHA-256 ' + prov['config_sha256'] if rkind == '1.35' else 'legacy helpers.get_radii(sym, \"cov\"), assets/Elemental_Radii.xlsx'}); "
        f"len_pixel 10 (h = 0.1 Å); `atoms.repeat({rep})` before gridding\n"
        f"- Environment (PEP 723, own uv env): {prov['versions']}\n"
        f"- Date (UTC): {prov['date_utc']}\n"
        f"- Counts: {prov['n_ok']} of {prov['n_inputs']} ok, {prov['n_failed']} failed; {prov['cpu_hours']} CPU-h, "
        f"{wall} s wall on {procs} processes\n\n"
        f"Columns of `legacy.csv`: `pld`, `lcd` in Å (legacy meaning: `pld` along Cartesian z of one cell with solid "
        f"side walls; a blocked structure gives about 1.1 Å), `box` the voxel grid before padding, `cpu_s` per "
        f"structure.\n")
    print(json.dumps({k: prov[k] for k in ("n_inputs", "n_ok", "n_failed", "cpu_hours", "wall_s")}))


if __name__ == "__main__":
    main()
