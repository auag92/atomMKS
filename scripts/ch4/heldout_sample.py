"""Queue item A1c: draw the pre-registered held-out sample (logbook/2026-11-29_A1c-heldout.md).

Run from code/atomMKS:
    uv run python scripts/ch4/heldout_sample.py OUT_CSV [--seed=20261130] [--n-wang=200] [--n-pcod=100]

One numpy.random.default_rng(seed), used in this order:
  1. Wang: rows of data/derived/zeoscreen_diffusion_labels_v1/labels_diffusion.csv with eligible == True,
     sorted by id; rng.choice(n, n_wang, replace=False), in the order drawn.
  2. PCOD: rows of data/derived/zeoscreen_labels_v1/labels_pcod.csv with parse_ok == True, sorted by id,
     minus the Wang picks; rng.choice(n, n_pcod, replace=False) with the same generator.
Writes OUT_CSV with columns framework, path (relative to the workspace), set, expected_n_atoms (the
B1/B1b reader's atom count), draw_index. This is the --inputs file of scripts/ch4/zeopp_reference.py.
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402

FLAGS = {a.split("=")[0]: a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--") and "=" in a}
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
SEED = int(FLAGS.get("--seed", 20261130))
N_WANG, N_PCOD = int(FLAGS.get("--n-wang", 200)), int(FLAGS.get("--n-pcod", 100))
WS = provenance.WORKSPACE


def read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def main():
    out = Path(ARGS[0])
    wang = sorted((r for r in read(WS / "data/derived/zeoscreen_diffusion_labels_v1/labels_diffusion.csv")
                   if r["eligible"] == "True"), key=lambda r: r["id"])
    checks = {r["id"]: r for r in read(WS / "data/derived/wang_structures_v1/structure_checks.csv")}
    pcod = sorted((r for r in read(WS / "data/derived/zeoscreen_labels_v1/labels_pcod.csv") if r["parse_ok"] == "True"),
                  key=lambda r: r["id"])
    rng = np.random.default_rng(SEED)
    picks = [wang[i] for i in rng.choice(len(wang), N_WANG, replace=False)]
    taken = {r["id"] for r in picks}
    pool = [r for r in pcod if r["id"] not in taken]
    picks_p = [pool[i] for i in rng.choice(len(pool), N_PCOD, replace=False)]
    rows = []
    for k, r in enumerate(picks):
        rows.append({"framework": r["id"], "path": f"data/derived/wang_structures_v1/Zeolites/{r['id'][1:]}.cif",
                     "set": "wang", "expected_n_atoms": int(checks[r["id"]]["n_atoms"]), "draw_index": k})
    for k, r in enumerate(picks_p):
        rows.append({"framework": r["id"], "path": f"data/raw/pcod_structures/{r['id'][1:]}.cif",
                     "set": "pcod", "expected_n_atoms": int(r["n_atoms"]), "draw_index": k})
    assert len({r["framework"] for r in rows}) == len(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"seed {SEED}: {len(picks)} Wang of {len(wang)} eligible, {len(picks_p)} PCOD of {len(pool)} "
          f"(labelled, parse_ok, not among the Wang picks); wrote {out}")


if __name__ == "__main__":
    main()
