"""Shared runner for the Chapter 4 descriptor folders (queue A3; imported by descriptors_<set>.py).

For each structure: read it (structure_readers), check it, run atommks.descriptors.describe, and write
one JSON to <OUT>/json/<id>.json (atomically). Finished structures are skipped, so an interrupted run
resumes where it stopped; a failure is written to <OUT>/failures/<id>.json with its traceback and is
retried on the next run. At the end: <OUT>/summary.csv (one flat row per structure), <OUT>/run.json
(provenance, counts, timings, failures) and <OUT>/README.md (generated; notes per dataset).

CPU: one KD-tree thread and one BLAS thread per process. The number of processes is re-read every
`--poll` seconds: at most --busy-procs (default 3) while any Docker container whose name contains
"env-main" (agent campaigns) or "mofography" (A2b) is running, otherwise --procs (default 6).

Memory: the channel graph of a large slab takes several GB (about 0.3 GB per 1000 Å^3 measured on SOF
[1,1,1]; the largest slab cell is 107,000 Å^3). Structures run largest first, and one is started only while
the estimated memory of those running plus its own stays within --mem-gb (default 28); a structure is
always started when nothing else runs. Estimate (GB): slab 0.4 + 0.2 V/1000, bulk 0.3 + 0.03 V/1000.

Flags (all scripts):
  OUT                 output folder (default: data/derived/<set>_descriptors_v1); data/derived needs a clean tree
  --procs=6 --busy-procs=3 --poll=60
  "--only=ID;ID"      just these IDs (';'-separated: slab names contain commas)       --sample=N --seed=S   a fixed random sample (timing runs)
  --allow-dirty       only for outputs outside data/derived
  --summarise-only    rebuild summary.csv, run.json and README.md from the JSONs already written
  --max-tasks=20      structures per worker process before it is replaced (bounds memory)
  --mem-gb=28         memory budget for the structures running at once (estimated from cell volume)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["ATOMMKS_WORKERS"] = "1"

import csv  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import resource  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402
import structure_readers as R  # noqa: E402

from atommks import ch4_config  # noqa: E402

KIND = {"iza": "bulk", "wang": "bulk", "pcod": "bulk", "slabs": "slab", "relaxed": "bulk"}


def log(out, msg):
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with open(out / "run.log", "a") as f:
        f.write(line + "\n")


def busy():
    """True while an agent campaign (container name contains 'env-main') or A2b's mofography runs."""
    try:
        names = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True,
                               timeout=20).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return True  # cannot tell: be conservative
    return any("env-main" in n or "mofography" in n for n in names)


def cell_volume(path):
    """Volume (Å^3) from the CIF's cell lines, without reading the structure (for scheduling only)."""
    import re

    from ase.geometry import cellpar_to_cell

    text = Path(path).read_text(errors="replace")
    par = [float(re.search(k + r"\s+([0-9.]+)", text).group(1)) for k in R.CELL_KEYS]
    return float(abs(np.linalg.det(cellpar_to_cell(par))))


def mem_estimate_gb(dataset, volume):
    return 0.4 + 0.2 * volume / 1000 if KIND[dataset] == "slab" else 0.3 + 0.03 * volume / 1000


def _write_json(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def work(task):
    """One structure, in a worker process. Returns (id, status, seconds, error)."""
    sid, path, reader, dataset, out = task
    out = Path(out)
    t0 = time.perf_counter()
    try:
        from atommks.descriptors import _clean, describe

        atoms, meta = R.read(path, reader)
        checks = R.composition_checks(atoms, meta) if dataset != "slabs" else {"n_atoms": len(atoms)}
        if dataset == "pcod":
            ref = R.pcod_label_density()[sid]
            checks["density_kg_m3"] = round(R.density(atoms), 4)
            checks["density_rel_diff_label"] = float(f"{R.density(atoms) / ref - 1:.3g}")
            checks["density_ok"] = bool(abs(R.density(atoms) / ref - 1) < 1e-3)
        if dataset == "wang":
            c = R.wang_checks().get(sid, {})
            checks["n_atoms_b1b"] = int(c["n_atoms"]) if c.get("n_atoms") else None
            checks["matches_b1b"] = checks["n_atoms_b1b"] == len(atoms)
            checks["structure_ok_b1b"] = c.get("structure_ok") == "True" if c else None
        d = describe(atoms, KIND[dataset], input_path=path)
        rec = {"id": sid, "dataset": dataset, "file": str(Path(path).relative_to(provenance.WORKSPACE)),
               "reader": meta, "checks": checks, **d}
        rec["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        _write_json(out / "json" / f"{sid}.json", _clean(rec))
        fail = out / "failures" / f"{sid}.json"
        if fail.exists():
            fail.unlink()
        return sid, "ok", time.perf_counter() - t0, None
    except Exception as e:  # recorded, retried on the next run
        _write_json(out / "failures" / f"{sid}.json",
                    {"id": sid, "file": str(path), "error": f"{type(e).__name__}: {e}",
                     "traceback": traceback.format_exc()})
        return sid, "failed", time.perf_counter() - t0, f"{type(e).__name__}: {e}"


# --- summary --------------------------------------------------------------------------------------

def flat_row(d):
    ch = d.get("channel") or {}
    row = {"id": d["id"], "kind": d["kind"], "n_atoms": d["structure"]["n_atoms"],
           "volume_A3": d["structure"]["volume_A3"], "cellpar": " ".join(map(str, d["structure"]["cellpar"]))}
    if d["kind"] == "bulk":
        row |= {k: d[k] for k in ("lcd", "pld_a", "pld_b", "pld_c", "pld", "best_axis")}
        row |= {f"pld_grid_{a}": d["pld_grid"][a] for a in "abc"}
    else:
        row |= {k: d[k] for k in ("lcd_slab", "lcd_slab_grid", "pld_through", "pld_through_grid", "best_axis",
                                  "thickness", "vacuum_before", "padded")}
        row["c_tilt_deg"] = d["slab_info"]["c_tilt_deg"]
    row |= {f"accessible_{k}": v for k, v in d["accessible_fraction"].items()}
    for k in ("length", "tortuosity", "tortuosity_axis", "period_length", "min", "max", "mean", "std",
              "lateral_offset_A", "check_2min_minus_pld", "check_ok", "off_axis", "recelled", "closed_loop",
              "extraction_axis"):
        row[f"channel_{k}"] = ch.get(k)
    row["channel_winding_vector"] = " ".join(map(str, ch["winding_vector"])) if ch.get("winding_vector") else None
    row["channel_n_profile"] = len(ch["profile"]) if ch.get("profile") else None
    row["channel_failed"] = ch.get("failed")
    row["flags"] = "; ".join(d.get("flags", []))
    row |= {f"check_{k}": v for k, v in d.get("checks", {}).items() if not isinstance(v, (list, dict))}
    row["cpu_s"] = d["timing_cpu_s"]["total"]
    row["wall_s"] = d["timing_wall_s"]["total"]
    row["peak_rss_mb"] = d.get("peak_rss_mb")
    row["input_sha256"] = d["provenance"]["input_sha256"]
    row["structure_sha256"] = d["provenance"]["structure_sha256"]
    row["package_commit"] = d["provenance"]["package_commit"]
    return row


def q(x, p):
    return None if not len(x) else round(float(np.quantile(x, p)), 2)


def summarise(out, dataset, items, prov, wall_s=None):
    recs = []
    for sid, _, _ in items:
        p = out / "json" / f"{sid}.json"
        if p.exists():
            recs.append(json.loads(p.read_text()))
    rows = [flat_row(d) for d in recs]
    if rows:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    fails = {p.stem: json.loads(p.read_text())["error"] for p in sorted((out / "failures").glob("*.json"))}
    cpu = np.array([d["timing_cpu_s"]["total"] for d in recs])
    stage = {}
    for d in recs:
        for k, v in d["timing_cpu_s"].items():
            stage[k] = stage.get(k, 0.0) + v
    ch = [d.get("channel") for d in recs]
    commits = sorted({d["provenance"]["package_commit"] for d in recs})
    configs = sorted({d["provenance"]["config"]["config_sha256"] for d in recs})
    summary = {
        "dataset": dataset, "kind": KIND[dataset], "n_inputs": len(items), "n_done": len(recs),
        "n_failed": len(fails), "failures": fails,
        "package_commits": commits, "config_sha256": configs,
        "cpu_s": {"sum": round(float(cpu.sum()), 1), "mean": round(float(cpu.mean()), 2) if len(cpu) else None,
                  "median": q(cpu, 0.5), "p90": q(cpu, 0.9), "max": q(cpu, 1.0)},
        "cpu_hours": round(float(cpu.sum()) / 3600, 2), "cpu_s_by_stage": {k: round(v, 1) for k, v in stage.items()},
        "peak_rss_mb_max": max((d.get("peak_rss_mb") or 0 for d in recs), default=None),
        "wall_s_this_run": wall_s,
        "channel": {"none": sum(c is None for c in ch), "failed": sum(bool(c and c.get("failed")) for c in ch),
                    "check_not_ok": sum(bool(c and not c.get("failed") and not c.get("check_ok")) for c in ch),
                    "open_path": sum(bool(c and c.get("closed_loop") is False) for c in ch),
                    "off_axis": sum(bool(c and c.get("off_axis")) for c in ch),
                    "recelled": sum(bool(c and c.get("recelled")) for c in ch),
                    "other_axis": sum(bool(c and c.get("extraction", "").startswith("input cell, other")) for c in ch),
                    "fallback_threshold": sum(bool(c and c.get("fallback_threshold")) for c in ch)},
        "flags": sum(bool(d.get("flags")) for d in recs),
        "provenance": prov}
    (out / "run.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary, recs


def main(dataset, notes=""):
    flags = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True) for a in sys.argv[1:] if a.startswith("--")}
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    default_name = {"iza": "iza", "slabs": "slab", "wang": "wang", "pcod": "pcod", "relaxed": "relaxed_bulk"}[dataset]
    out = Path(args[0]) if args else provenance.DERIVED / f"{default_name}_descriptors_v1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "json").mkdir(exist_ok=True)
    (out / "failures").mkdir(exist_ok=True)
    head, state = provenance.check_tree(out, allow_dirty=bool(flags.get("--allow-dirty")))
    cfg = ch4_config.load()
    items = R.LISTS[dataset]()
    if "--only" in flags:
        keep = set(flags["--only"].split(";"))
        items = [i for i in items if i[0] in keep]
        if not items:
            sys.exit("--only matched no input")
    if "--sample" in flags:
        rng = np.random.default_rng(int(flags.get("--seed", 0)))
        pick = sorted(rng.choice(len(items), size=min(int(flags["--sample"]), len(items)), replace=False))
        items = [items[i] for i in pick]
    script = Path(sys.argv[0]).resolve()
    gate0 = subprocess.run(["git", "-C", str(provenance.PKG), "merge-base", "--is-ancestor", "gate0-v1", head],
                           capture_output=True).returncode == 0
    prov = provenance.record(script, cfg, head, state, dataset=dataset, kind=KIND[dataset],
                             descends_from_gate0_v1=gate0, git_describe=provenance.git("describe", "--tags", head),
                             h_A=cfg.h_production, command=" ".join(["uv run python", *sys.argv]),
                             host={"cpus": os.cpu_count(), "machine": platform.machine()})
    if not flags.get("--summarise-only"):
        todo = [i for i in items if not (out / "json" / f"{i[0]}.json").exists()]
        est = {i[0]: mem_estimate_gb(dataset, cell_volume(i[1])) for i in todo}
        todo.sort(key=lambda i: -est[i[0]])  # largest first, so the run ends with small structures
        procs, busy_procs = int(flags.get("--procs", 6)), int(flags.get("--busy-procs", 3))
        poll, budget = float(flags.get("--poll", 60)), float(flags.get("--mem-gb", 28))
        log(out, f"{dataset}: {len(items)} inputs, {len(items) - len(todo)} already done, {len(todo)} to run; "
                 f"commit {head[:7]} ({state}); procs {procs} (busy {busy_procs}); memory budget {budget} GB "
                 f"(largest estimate {max(est.values(), default=0):.1f} GB)")
        t0 = time.perf_counter()
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=procs, mp_context=ctx,
                                 max_tasks_per_child=int(flags.get("--max-tasks", 20))) as ex:
            pending, queue, done, nfail = {}, list(todo), 0, 0
            last_check, allowed = 0.0, busy_procs
            while queue or pending:
                if time.time() - last_check > poll:
                    b = busy()
                    new = busy_procs if b else procs
                    if new != allowed or last_check == 0.0:
                        log(out, f"workers allowed: {new} ({'agent campaign or mofography running' if b else 'idle'})")
                    allowed, last_check = new, time.time()
                while queue and len(pending) < allowed:
                    used = sum(pending.values())
                    k = next((j for j, i in enumerate(queue) if used + est[i[0]] <= budget), None)
                    if k is None and not pending:
                        k = 0  # nothing running: start the next one even if it is over budget
                    if k is None:
                        break
                    sid, path, reader = queue.pop(k)
                    pending[ex.submit(work, (sid, str(path), reader, dataset, str(out)))] = est[sid]
                finished, _ = wait(list(pending), timeout=poll, return_when=FIRST_COMPLETED)
                for f in finished:
                    pending.pop(f)
                    sid, status, sec, err = f.result()
                    done += 1
                    nfail += status != "ok"
                    if status != "ok" or done % 25 == 0 or done == len(todo):
                        log(out, f"[{done}/{len(todo)}] {sid} {status} {sec:.1f}s" + (f" {err}" if err else "")
                            + f" (failed so far {nfail}; elapsed {time.perf_counter() - t0:.0f}s)")
        wall = round(time.perf_counter() - t0, 1)
    else:
        wall = None
    summary, recs = summarise(out, dataset, items, prov, wall)
    write_readme(out, dataset, summary, recs, notes)
    log(out, f"{dataset}: done {summary['n_done']}/{summary['n_inputs']}, failed {summary['n_failed']}, "
             f"CPU {summary['cpu_hours']} h; channel {summary['channel']}")


def write_readme(out, dataset, s, recs, notes):
    p = s["provenance"]
    cfg = p["config"]
    lines = [
        f"# {out.name}: Chapter 4 descriptors, {dataset} ({s['kind']})", "",
        ("Queue item A4 (Ch4 spec §4.5, §6.3b). " if dataset == "relaxed" else "Queue item A3 (Ch4 spec §4.5, §6.3). ")
        + f"One JSON per structure in `json/` (the output of "
        f"`atommks.descriptors.describe(kind=\"{s['kind']}\")` plus reader and checks), a flat `summary.csv`, "
        f"`run.json` (counts, timings, failures, provenance) and `run.log`. Generated by the script; "
        f"notes below the generated part.", "",
        "## Provenance", "",
        f"- Script: `{p['script']}` (shared runner `code/atomMKS/scripts/ch4/descriptor_run.py`, readers "
        f"`structure_readers.py`). Command, from `code/atomMKS`: `{p['command']}`",
        f"- atomMKS commit: `{', '.join(s['package_commits'])}` ({p['working_tree']} tree, branch `{p['git_branch']}`; "
        f"`git describe`: `{p.get('git_describe')}`; descends from tag `gate0-v1` (Gate 0 passed): "
        f"{'yes' if p.get('descends_from_gate0_v1') else 'NO'})",
        f"- Config: `{cfg['config_path'].split('code/atomMKS/')[-1] if 'code/atomMKS/' in cfg['config_path'] else cfg['config_path']}`, "
        f"SHA-256 `{', '.join(s['config_sha256'])}`; reference mode {cfg['reference_mode']}",
        f"- Parameters: h = {p['h_A']} Å; radii {cfg['radii_A']} Å; refinement, channel and descriptor settings "
        f"as in config `[refinement]`, `[channel]`, `[descriptors]` (copied into every JSON's `provenance.config`)",
        f"- Versions: {p['versions']}",
        f"- Date (UTC): {p['date_utc']}", "",
        "## Run", "",
        f"- Structures: {s['n_done']} of {s['n_inputs']} done; **{s['n_failed']} failed**"
        + (": " + "; ".join(f"`{k}` {v}" for k, v in s["failures"].items()) if s["failures"] else "."),
        f"- CPU time (one thread per structure): {s['cpu_hours']} CPU-hours in all; per structure mean "
        f"{s['cpu_s']['mean']} s, median {s['cpu_s']['median']} s, p90 {s['cpu_s']['p90']} s, max {s['cpu_s']['max']} s. "
        f"By stage (CPU-s): {s['cpu_s_by_stage']}",
        f"- Wall time of the last invocation: {s['wall_s_this_run']} s. Peak resident memory of a worker: "
        f"{s['peak_rss_mb_max']} MB",
        f"- Channel records: {s['channel']}",
        f"- Structures with any flag: {s['flags']}", "",
    ]
    (out / "README.md").write_text("\n".join(lines) + ("\n## Notes\n\n" + notes.strip() + "\n" if notes else ""))
