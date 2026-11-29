"""Queue A4 (Ch4 spec §6.5, part of experiment E-slab): nearest neighbours among slab channel profiles.

A DEMONSTRATION only. Whether the similarity measure means anything physically is tested in §6.7 (queue A5)
on data with transport labels; nothing here tests it.

Population: every slab in data/derived/slab_descriptors_v1 with pld_through >= 2.0 Å. Profile: the JSON's
channel.profile (radius F in Å every 0.1 Å of arc length along the widest through-path, cropped to the slab).
Distance (spec §4.4):
    d(a, b) = min(DTW(a, b), DTW(a, reversed b)) / (len a + len b),
    DTW = dtaidistance.dtw.distance_fast(., ., inner_dist="euclidean")  (exact; cost = sum |a_i - b_j|)
Queries: the draft's two targets (archived notebook analytics-minEnergySlabs_cascadeAnalysis.ipynb,
tutorial_poreMKS.ipynb) and, as extra queries, the other BEC [1,0,0] and BOG [0,1,0] slabs in the population.
Neighbours are listed with and without slabs of the query's own framework.

Run from code/atomMKS:  uv run python scripts/ch4/slab_similarity.py [OUT] [--procs=3]
Default OUT: data/derived/slab_similarity_v1 (needs a clean tree). Writes distance_matrix.npy (float64, N x N),
ids.txt (row order), population.csv, queries.csv, draft_check.csv, summary.json, README.md.
"""

import json
import os
import re
import sys
import time
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402

from atommks import ch4_config  # noqa: E402

DER = provenance.DERIVED
PLD_MIN = 2.0  # Å, spec §6.5
TOP = 5
DRAFT_TARGETS = ["zz_BECff-[1,0,0]-L-0.379015_0-U-0.810225_0-ss-17.8292106027",
                 "zz_BOGff-[0,1,0]-L-0.083414_0-U-0.916667_0-ss-17.16021641"]
# The draft's reported nearest neighbours (v15 Fig. 11; the BOG answer's full name from the archived notebook)
DRAFT_ANSWERS = {DRAFT_TARGETS[0]: "zz_BOGff-[0,1,0]-L-0.083414_0-U-0.916667_0-ss-17.16021641",
                 DRAFT_TARGETS[1]: "zz_BSVff-[1,1,1]-L-0.513974_3-U-0.292928_2-ss-18.1418071129"}
_P = None


def framework(sid):
    return re.match(r"zz_(.+?)ff-", sid).group(1)


def profile_distance(a, b):
    """Spec §4.4: exact DTW (sum of |a_i - b_j|), the smaller of b and reversed b, over len a + len b."""
    from dtaidistance import dtw

    d = min(dtw.distance_fast(a, b, inner_dist="euclidean"),
            dtw.distance_fast(a, np.ascontiguousarray(b[::-1]), inner_dist="euclidean"))
    return d / (len(a) + len(b))


def _init(profiles):
    global _P
    _P = profiles


def _row(i):
    return i, np.array([profile_distance(_P[i], _P[j]) for j in range(i + 1, len(_P))])


def main():
    flags = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True) for a in sys.argv[1:] if a.startswith("--")}
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(args[0]) if args else DER / "slab_similarity_v1"
    out.mkdir(parents=True, exist_ok=True)
    head, state = provenance.check_tree(out, allow_dirty=bool(flags.get("--allow-dirty")))
    cfg = ch4_config.load()
    s = pd.read_csv(DER / "slab_descriptors_v1" / "summary.csv")
    pop = s[s["pld_through"].fillna(0) >= PLD_MIN].sort_values("id").reset_index(drop=True)
    ids = list(pop["id"])
    profiles = []
    for sid in ids:
        d = json.loads((DER / "slab_descriptors_v1" / "json" / f"{sid}.json").read_text())
        profiles.append(np.ascontiguousarray(d["channel"]["profile"], dtype=np.float64))
    n = len(ids)
    print(f"population: {n} of {len(s)} slabs with pld_through >= {PLD_MIN} Å; profile lengths "
          f"{min(map(len, profiles))}-{max(map(len, profiles))}", flush=True)
    D = np.zeros((n, n))
    t0 = time.perf_counter()
    order = sorted(range(n - 1), key=lambda i: -(n - i))  # long rows first
    with get_context("spawn").Pool(int(flags.get("--procs", 3)), initializer=_init, initargs=(profiles,)) as pool:
        for k, (i, row) in enumerate(pool.imap_unordered(_row, order, chunksize=4), 1):
            D[i, i + 1:] = row
            D[i + 1:, i] = row
            if k % 100 == 0:
                print(f"  rows {k}/{n - 1} ({time.perf_counter() - t0:.0f} s)", flush=True)
    wall = round(time.perf_counter() - t0, 1)
    np.save(out / "distance_matrix.npy", D)
    (out / "ids.txt").write_text("\n".join(ids) + "\n")
    pop.assign(framework=pop["id"].map(framework), profile_points=[len(p) for p in profiles])[
        ["id", "framework", "pld_through", "thickness", "channel_length", "channel_tortuosity", "profile_points"]
    ].to_csv(out / "population.csv", index=False)

    fw = np.array([framework(i) for i in ids])
    extra = [i for i in ids if re.match(r"zz_BECff-\[1,0,0\]|zz_BOGff-\[0,1,0\]", i) and i not in DRAFT_TARGETS]
    rows = []
    for q in DRAFT_TARGETS + extra:
        if q not in ids:
            rows.append({"query": q, "draft_target": q in DRAFT_TARGETS, "mode": "-", "rank": None,
                         "neighbour": "NOT IN POPULATION", "distance": None})
            continue
        i = ids.index(q)
        for mode, mask in (("any", np.arange(n) != i), ("other_framework", fw != fw[i])):
            js = np.flatnonzero(mask)
            js = js[np.argsort(D[i, js], kind="stable")][:TOP]
            for r, j in enumerate(js, 1):
                rows.append({"query": q, "draft_target": q in DRAFT_TARGETS, "mode": mode, "rank": r,
                             "neighbour": ids[j], "framework": fw[j], "distance": round(float(D[i, j]), 5),
                             "pld_through": float(pop.loc[j, "pld_through"]),
                             "query_pld_through": float(pop.loc[i, "pld_through"])})
    qt = pd.DataFrame(rows)
    qt.to_csv(out / "queries.csv", index=False)
    chk = []
    for q, a in DRAFT_ANSWERS.items():
        if q in ids and a in ids:
            i, j = ids.index(q), ids.index(a)
            others = np.arange(n) != i
            chk.append({"query": q, "draft_neighbour": a, "distance": round(float(D[i, j]), 5),
                        "rank_any": int((D[i, others] < D[i, j]).sum()) + 1,
                        "rank_other_framework": int((D[i, fw != fw[i]] < D[i, j]).sum()) + 1,
                        "population": n})
    chk = pd.DataFrame(chk)
    chk.to_csv(out / "draft_check.csv", index=False)
    off = D[np.triu_indices(n, 1)]
    same = fw[:, None] == fw[None, :]
    nn_any = np.array([np.flatnonzero(np.arange(n) != i)[np.argmin(D[i, np.arange(n) != i])] for i in range(n)])
    summary = {"population": n, "slabs": int(len(s)), "pld_min_A": PLD_MIN, "pairs": int(len(off)),
               "distance_quantiles": dict(zip(["min", "p25", "median", "p75", "max"],
                                              np.round(np.percentile(off, [0, 25, 50, 75, 100]), 5).tolist())),
               "nearest_neighbour_same_framework_share": round(float(np.mean(fw[nn_any] == fw)), 4),
               "same_framework_pairs": int(same[np.triu_indices(n, 1)].sum()),
               "frameworks": int(len(set(fw))), "wall_s": wall,
               "symmetric": bool(np.allclose(D, D.T)), "zero_diagonal": bool(np.all(np.diag(D) == 0))}
    from importlib.metadata import version

    prov = provenance.record(__file__, cfg, head, state, git_describe=provenance.git("describe", "--tags", head),
                             command=" ".join(["uv run python", *sys.argv]),
                             dtaidistance=version("dtaidistance"),
                             inputs={"slab_descriptors_v1/summary.csv":
                                     provenance.sha256(DER / "slab_descriptors_v1" / "summary.csv")})
    (out / "summary.json").write_text(json.dumps({"summary": summary, "provenance": prov}, indent=1, default=str) + "\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    print(json.dumps(summary, indent=1))
    print(qt.to_string())
    print(chk.to_string())


if __name__ == "__main__":
    main()
