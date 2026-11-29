# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.5.5",
#     "pandas==3.1.1",
#     "matplotlib==3.10.8",
# ]
# ///
"""Queue W2: the figures of thesis Chapter 4 ("The Instrument").

Reads existing files under data/derived/ only. It runs no analysis: every plotted value is a
column of a table that an earlier queue item wrote and the orchestrator checked (PROGRESS C4-*).
Each figure function names its input files and PROGRESS rows, and prints the few numbers that
the thesis text quotes beside the figure, so the text can be checked against the plot.
Notation: the thesis writes the distance field as psi (Chapter 3 already uses F); the descriptor
files call it F. Profiles in the JSONs are radii, so the figures plot 2 psi, a local diameter.

Run from code/atomMKS:
    uv run scripts/ch4/w2_figures.py [--out=DIR]
Default DIR: <workspace>/writing/thesis/figures/ch4 (the Overleaf clone). Also writes
DIR/provenance.json: git commit and tree state of this script, the SHA-256 of every input
file, library versions and the date.

Figures (file: content; inputs; PROGRESS rows):
  ch4_zeopp_offsets.pdf     atomMKS - Zeo++ per-axis free sphere, grid-only and refined, IZA and
                            held-out; zeopp_reference_v2/h0.1/iza.csv,
                            zeopp_heldout_v1/h0.1/structures.csv; C4-13, C4-17
  ch4_three_references.pdf  tool - atomMKS (LCD, PLD) for Zeo++, PoreBlazer, mofography;
                            gate0_three_references_v1/merged.csv; C4-11
  ch4_bulk_profiles.pdf     channel profiles of AFI, LTA and MFI; iza_descriptors_v1/json; C4-19
  ch4_old_vs_new.pdf        legacy against corrected PLD, IZA; legacy_vs_corrected_v1/iza.csv;
                            C4-25, C4-26
  ch4_slab_pld.pdf          pld_through of the 845 slabs with the S2 thresholds;
                            slab_descriptors_v1/summary.csv; C4-20, C4-27
  ch4_slab_vs_parent.pdf    Table S3 pairs; slab_results_v1/s3_pairs.csv; C4-27
  ch4_similarity.pdf        the draft's two queries, their nearest neighbour and the draft's
                            answer; slab_similarity_v1/{queries,draft_check}.csv and the slab
                            JSONs of slab_descriptors_v1; C4-28
  ch4_haldoupis.pdf         R^2 per feature set; haldoupis_linkage_v1/results.csv; C4-29
  ch4_transport.pdf         E-transport headline (R^2, top-5%, kNN);
                            wang_diffusion_linkage_v1/headline.csv; C4-23
  ch4_permutation.pdf       E-transport permutation tests; wang_diffusion_linkage_v1/permutation.csv;
                            C4-23
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]                       # code/atomMKS (or a worktree of it)
WS = Path("/home/ubuntu/projects/phd")       # the workspace root (data/derived lives here)
DERIVED = WS / "data" / "derived"
DEFAULT_OUT = WS / "writing" / "thesis" / "figures" / "ch4"

# Colours: the first three slots of the reference categorical palette (validated with the dataviz
# skill's validate_palette.js, light mode, all pairs: CVD dE 12.6, normal-vision dE 23.0). Two of
# them sit below 3:1 contrast on white, so every series also has a legend or a direct label.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, LIGHT, INK, INK2 = "#9a9a9a", "#d9d9d9", "#191919", "#666666"

TEXTWIDTH_IN = 6.0   # thesis text block: 8.5 in - 1.5 in - 1 in

INPUTS: dict[str, Path] = {}


def use(rel: str) -> Path:
    """Register an input file (relative to data/derived) and return its path."""
    p = DERIVED / rel
    if not p.exists():
        sys.exit(f"missing input: {p}")
    INPUTS[rel] = p
    return p


def style() -> None:
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def save(fig, out: Path, name: str) -> None:
    path = out / name
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(f"  wrote {path.relative_to(WS) if path.is_relative_to(WS) else path}")


def ecdf(x: np.ndarray):
    x = np.sort(np.asarray(x, dtype=float))
    return x, np.arange(1, len(x) + 1) / len(x)


# ---------------------------------------------------------------------------------------------
# Figure 1: Zeo++ agreement, grid-only against refined, in sample and held out (C4-13, C4-17)
# ---------------------------------------------------------------------------------------------
def fig_zeopp_offsets(out: Path) -> None:
    iza = pd.read_csv(use("zeopp_reference_v2/h0.1/iza.csv"))
    ho = pd.read_csv(use("zeopp_heldout_v1/h0.1/structures.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 2.4), sharey=True)
    for ax, df, title in [(axes[0], iza, "(a) 231 IZA frameworks (in sample)"),
                          (axes[1], ho, "(b) 300 held-out structures")]:
        grid = np.concatenate([df[f"diff_pld_grid_{a}"].to_numpy() for a in "abc"])
        ref = np.concatenate([df[f"diff_pld_{a}"].to_numpy() for a in "abc"])
        for vals, col, lab in [(grid, ORANGE, "grid only"), (ref, BLUE, "refined")]:
            x, y = ecdf(vals)
            ax.step(x, y, where="post", color=col, label=lab)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_xlim(-0.16, 0.04)
        ax.set_title(title, loc="left")
        print(f"  {title}: n_axes {len(ref)}; grid mean {grid.mean():+.4f} sd {grid.std(ddof=1):.4f}; "
              f"refined mean {ref.mean():+.4f} sd {ref.std(ddof=1):.4f}; "
              f"refined within 0.01 {int((np.abs(ref) <= 0.01).sum())}")
    axes[0].set_ylabel("share of axes at or below")
    axes[0].legend(loc="upper left")
    fig.supxlabel("atomMKS $-$ Zeo++, free-sphere diameter per axis (Å)", fontsize=9, y=0.02)
    fig.tight_layout()
    save(fig, out, "ch4_zeopp_offsets.pdf")


# ---------------------------------------------------------------------------------------------
# Figure 2: three references against atomMKS (C4-11)
# ---------------------------------------------------------------------------------------------
def fig_three_references(out: Path) -> None:
    m = pd.read_csv(use("gate0_three_references_v1/merged.csv"))
    tools = [("Zeo++", "Z", BLUE), ("PoreBlazer v4", "P", ORANGE), ("mofography", "M", AQUA)]
    rng = np.random.default_rng(0)  # jitter only
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 2.2), sharey=True)
    for ax, q, title in [(axes[0], "lcd", "(a) included-sphere diameter"),
                         (axes[1], "pld", "(b) free-sphere diameter (max over axes)")]:
        ax.axvspan(-0.15, 0.15, color="#f2f2f2", lw=0)
        ax.axvline(0, color=INK2, lw=0.6)
        for i, (name, key, col) in enumerate(tools):
            d = (m[f"{key}_{q}"] - m[f"A_{q}"]).to_numpy()
            yj = i + rng.uniform(-0.18, 0.18, len(d))
            ax.scatter(d, yj, s=7, color=col, alpha=0.7, lw=0)
            n_in = int((np.abs(d) <= 0.15).sum())
            ax.text(0.99, i + 0.32, f"{n_in}/{len(d)} within 0.15 Å", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=7.5, color=INK2)
            print(f"  {q} {name}: within 0.15 {n_in}/{len(d)}; min {d.min():+.3f} max {d.max():+.3f}")
        ax.set_title(title, loc="left")
        ax.set_xlabel("tool $-$ atomMKS (Å)")
        ax.set_xlim(-0.36, 0.58)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(3), [t[0] for t in tools])
    axes[0].set_ylim(-0.5, 2.6)
    save(fig, out, "ch4_three_references.pdf")


# ---------------------------------------------------------------------------------------------
# Figure 3: what a kept channel profile looks like (C4-19)
# ---------------------------------------------------------------------------------------------
def fig_bulk_profiles(out: Path) -> None:
    fws = [("AFI", "straight channel"), ("LTA", "cage, window, cage"),
           ("MFI", "sinusoidal channel")]
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH_IN, 2.1), sharey=True)
    for ax, (fw, desc) in zip(axes, fws):
        d = json.loads(use(f"iza_descriptors_v1/json/{fw}.json").read_text())
        c = d["channel"]
        prof = 2 * np.asarray(c["profile"], dtype=float)  # radius psi (code: F) -> diameter 2 psi
        s = np.arange(len(prof)) * c["spacing"]
        ax.plot(s, prof, color=BLUE, lw=1.4)
        ax.axhline(d["pld"], color=ORANGE, lw=0.9)
        ax.text(s[-1], d["pld"] - 0.25, f"PLD {d['pld']:.2f} Å", ha="right", va="top", fontsize=7.5,
                color=INK2)
        ax.set_title(f"{fw} along {c['axis']}: {desc}", loc="left", fontsize=8)
        print(f"  {fw}: axis {c['axis']} pld {d['pld']:.4f} lcd {d['lcd']:.4f} length {c['length']} "
              f"tortuosity {c['tortuosity']} 2min {2 * c['min']:.4f} n {len(prof)}")
    axes[0].set_ylabel(r"local diameter $2\psi$ along the path (Å)")
    axes[0].set_ylim(0, 12)
    fig.supxlabel("arc length along the channel, one period (Å)", fontsize=9, y=0.02)
    fig.tight_layout()
    save(fig, out, "ch4_bulk_profiles.pdf")


# ---------------------------------------------------------------------------------------------
# Figure 4: old against new on the IZA frameworks (C4-25, C4-26)
# ---------------------------------------------------------------------------------------------
def fig_old_vs_new(out: Path) -> None:
    t = pd.read_csv(use("legacy_vs_corrected_v1/iza.csv"))
    panels = [("leg_arch_pld", "corr_pld_c", "(a) archived (2×2×2) vs new PLD$_c$",
               "archived legacy PLD (Å)", "new PLD$_c$ (Å)"),
              ("leg_arch_pld", "corr_pld", "(b) archived (2×2×2) vs new PLD (max)",
               "archived legacy PLD (Å)", "new PLD, max over axes (Å)"),
              ("leg_rep111_pld", "corr_pld_c", "(c) one cell (test_gridGen) vs new PLD$_c$",
               "one-cell legacy PLD (Å)", "new PLD$_c$ (Å)")]
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH_IN, 2.35))
    lim = (0, 9.5)
    for ax, (xc, yc, title, xl, yl) in zip(axes, panels):
        d = t[[xc, yc]].dropna()
        x, y = d[xc].to_numpy(), d[yc].fillna(0).to_numpy()
        flip = (x >= 2.0) != (y >= 2.0)
        ax.plot(lim, lim, color=LIGHT, lw=0.8)
        ax.axvline(2.0, color=GREY, lw=0.5)
        ax.axhline(2.0, color=GREY, lw=0.5)
        ax.scatter(x[~flip], y[~flip], s=6, color=BLUE, alpha=0.55, lw=0, label="same R1 decision")
        ax.scatter(x[flip], y[flip], s=14, color=ORANGE, lw=0, marker="D", label="R1 decision flips")
        ax.text(0.03, 0.97, f"{int(flip.sum())} of {len(x)} flip on R1", transform=ax.transAxes,
                ha="left", va="top", fontsize=7.5, color=INK2)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel(yl, fontsize=8)
        print(f"  {title}: n {len(x)}; R1 flips {int(flip.sum())}")
    axes[0].legend(loc="lower right", fontsize=7, handletextpad=0.2, borderaxespad=0.2)
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "ch4_old_vs_new.pdf")


# ---------------------------------------------------------------------------------------------
# Figure 5: through-thickness limiting diameter of the slabs, with the S2 thresholds (C4-20, C4-27)
# ---------------------------------------------------------------------------------------------
def fig_slab_pld(out: Path) -> None:
    s = pd.read_csv(use("slab_descriptors_v1/summary.csv"))
    v = s["pld_through"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, 2.2))
    ax.hist(v, bins=np.arange(1.2, 9.3, 0.1), color=BLUE, edgecolor="white", linewidth=0.4)
    marks = [(2.9, "H$_2$"), (3.3, "CO$_2$"), (3.64, "N$_2$"), (3.8, "CH$_4$")]
    for dmol, _ in marks:
        ax.axvline(dmol, color=ORANGE, lw=0.8)
    top = ax.secondary_xaxis("top")
    top.set_xticks([m[0] for m in marks], [m[1] for m in marks], rotation=90, fontsize=7)
    top.tick_params(length=2, pad=1)
    ax.set_xlabel("through-thickness free-sphere diameter, pld_through (Å)")
    ax.set_ylabel("slabs (of 845)")
    print(f"  n {len(v)}; admit 2.9/3.3/3.64/3.8: "
          f"{[int((v >= d).sum()) for d in (2.9, 3.3, 3.64, 3.8)]}; min {v.min():.3f} max {v.max():.3f}")
    save(fig, out, "ch4_slab_pld.pdf")


# ---------------------------------------------------------------------------------------------
# Figure 6: slab against relaxed parent, Table S3 (C4-27)
# ---------------------------------------------------------------------------------------------
def fig_slab_vs_parent(out: Path) -> None:
    p = pd.read_csv(use("slab_results_v1/s3_pairs.csv"))
    x, y, dlt = p["parent_pld_axis"].to_numpy(), p["pld_through"].to_numpy(), p["delta"].to_numpy()
    big = dlt > 0.3
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    lim = (1.0, 9.5)
    ax.plot(lim, lim, color=LIGHT, lw=0.8)
    ax.fill_between(lim, [lim[0] - 0.3, lim[1] - 0.3], [lim[0] + 0.3, lim[1] + 0.3], color="#f2f2f2", lw=0)
    ax.scatter(x[~big], y[~big], s=7, color=BLUE, alpha=0.6, lw=0, label=f"|Δ| ≤ 0.3 Å ({int((~big).sum())})")
    ax.scatter(x[big], y[big], s=16, color=ORANGE, marker="D", lw=0, label=f"Δ > +0.3 Å ({int(big.sum())})")
    # Direct labels for the eight; EON has three slabs at the same parent value.
    seen = {}
    for xi, yi, fw in zip(x[big], y[big], p.loc[big, "framework"]):
        seen.setdefault(fw, []).append((xi, yi))
    for fw, pts in seen.items():
        xi, yi = max(pts, key=lambda q: q[1])
        lab = fw if len(pts) == 1 else f"{fw} ({len(pts)})"
        ax.annotate(lab, (xi, yi), xytext=(4, 2), textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("relaxed parent, PLD along the slab normal (Å)")
    ax.set_ylabel("slab, pld_through (Å)")
    ax.legend(loc="lower right")
    print(f"  compared {len(p)}; delta > 0.3: {int(big.sum())}; delta < -0.3: {int((dlt < -0.3).sum())}; "
          f"median {np.median(dlt):+.4f}")
    save(fig, out, "ch4_slab_vs_parent.pdf")


# ---------------------------------------------------------------------------------------------
# Figure 7: similarity demonstration, the draft's two queries (C4-28)
# ---------------------------------------------------------------------------------------------
def slab_profile(slab_id: str) -> np.ndarray:
    d = json.loads(use(f"slab_descriptors_v1/json/{slab_id}.json").read_text())
    return 2 * np.asarray(d["channel"]["profile"], dtype=float), d["channel"]["spacing"]


def short(slab_id: str) -> str:
    # zz_BECff-[1,0,0]-L-...-ss-17.8292106027 -> BEC [1,0,0], 17.8 Å cut
    core = slab_id.removeprefix("zz_")
    fw = core[:3]
    idx = core[core.index("["): core.index("]") + 1]
    ss = float(core.rsplit("-ss-", 1)[1])
    return f"{fw} {idx} (ss {ss:.1f})"


def fig_similarity(out: Path) -> None:
    q = pd.read_csv(use("slab_similarity_v1/queries.csv"))
    dc = pd.read_csv(use("slab_similarity_v1/draft_check.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 2.4), sharey=True)
    for ax, qid, tag in zip(axes, dc["query"], ["(a)", "(b)"]):
        nn = q[(q["query"] == qid) & (q["mode"] == "any") & (q["rank"] == 1)].iloc[0]
        dr = dc[dc["query"] == qid].iloc[0]
        for sid, col, lab, lw in [
            (qid, BLUE, f"query: {short(qid)}", 1.6),
            (nn["neighbour"], ORANGE, f"nearest: {short(nn['neighbour'])}, d = {nn['distance']:.4f}", 1.2),
            (dr["draft_neighbour"], GREY,
             f"draft's answer: {short(dr['draft_neighbour'])}, d = {dr['distance']:.3f}, rank {dr['rank_any']}", 1.0),
        ]:
            prof, sp = slab_profile(sid)
            ax.plot(np.arange(len(prof)) * sp, prof, color=col, lw=lw, label=lab)
        ax.set_title(f"{tag} query {short(qid).split(' (')[0]}", loc="left")
        ax.set_xlabel("arc length through the slab (Å)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=7, handlelength=1.5)
        print(f"  {short(qid)}: nearest {short(nn['neighbour'])} d={nn['distance']}; "
              f"draft {short(dr['draft_neighbour'])} d={dr['distance']} rank {dr['rank_any']}")
    axes[0].set_ylabel(r"local diameter $2\psi$ along the path (Å)")
    save(fig, out, "ch4_similarity.pdf")


# ---------------------------------------------------------------------------------------------
# Figure 8: small regression on the Haldoupis labels (C4-29)
# ---------------------------------------------------------------------------------------------
def fig_haldoupis(out: Path) -> None:
    r = pd.read_csv(use("haldoupis_linkage_v1/results.csv"))
    sets = ["A", "B", "C1", "C2"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 2.2), sharey=False)
    for ax, tgt, title in [(axes[0], "log10_barrier_CH4", "(a) log$_{10}$ CH$_4$ barrier (primary)"),
                           (axes[1], "log10_henry_CH4", "(b) log$_{10}$ CH$_4$ Henry constant")]:
        for k, (model, col, mk, lab) in enumerate([("ridge", BLUE, "o", "ridge"), ("rf", ORANGE, "s", "random forest")]):
            sub = r[(r["target"] == tgt) & (r["model"] == model)].set_index("set").loc[sets]
            xs = np.arange(len(sets)) + (k - 0.5) * 0.18
            ax.errorbar(xs, sub["r2_mean"], yerr=sub["r2_sd_repeats"], fmt=mk, color=col, ms=5,
                        lw=1.0, capsize=2, label=lab)
            print(f"  {tgt} {model}: " + ", ".join(f"{s} {v:.3f}" for s, v in zip(sets, sub["r2_mean"])))
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xticks(range(len(sets)), sets)
        ax.set_xlabel("feature set")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("$R^2$ (mean of 50 folds)")
    axes[0].legend(loc="lower right")
    save(fig, out, "ch4_haldoupis.pdf")


# ---------------------------------------------------------------------------------------------
# Figure 9: E-transport headline (C4-23)
# ---------------------------------------------------------------------------------------------
def fig_transport(out: Path) -> None:
    h = pd.read_csv(use("wang_diffusion_linkage_v1/headline.csv"))
    sets = ["W0", "W1", "A", "B", "C1", "C2", "C2+W0"]
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH_IN, 2.35), gridspec_kw={"width_ratios": [1.25, 1.25, 1]})
    for ax, metric, title, scale in [(axes[0], "r2", "(a) $R^2$", 1.0), (axes[1], "top5", "(b) top-5% recovery (%)", 100.0)]:
        for k, (model, col, mk, lab) in enumerate([("ridge", BLUE, "o", "ridge"), ("rf", ORANGE, "s", "random forest")]):
            sub = h[h["model"] == model].set_index("row").loc[sets]
            xs = np.arange(len(sets)) + (k - 0.5) * 0.2
            ax.errorbar(xs, scale * sub[f"{metric}_mean"], yerr=scale * sub[f"{metric}_sd_repeats"], fmt=mk,
                        color=col, ms=4.5, lw=1.0, capsize=2, label=lab)
            print(f"  {metric} {model}: " + ", ".join(f"{s} {scale * v:.3f}" for s, v in zip(sets, sub[f'{metric}_mean'])))
        ax.axvspan(3.5, 5.5, color="#f2f2f2", lw=0)  # C1 and C2: the comparison of rule 1
        ax.set_xticks(range(len(sets)), sets, rotation=45, fontsize=7.5)
        ax.set_title(title, loc="left")
    axes[0].legend(loc="lower right", fontsize=7)
    knn = h[h["row"].str.startswith("kNN")].copy()
    knn["dist"] = knn["row"].str.split().str[1]
    knn["k"] = knn["model"].str.removeprefix("k=").astype(int)
    for dist, col, mk, lab in [("dtw", BLUE, "o", "time-warping"), ("euclid", ORANGE, "s", "Euclidean"),
                               ("hist", AQUA, "^", "radius histogram")]:
        sub = knn[knn["dist"] == dist].sort_values("k")
        axes[2].errorbar(sub["k"], 100 * sub["top5_mean"], yerr=100 * sub["top5_sd_repeats"], fmt=mk + "-",
                         color=col, ms=4, lw=1.0, capsize=2, label=lab)
        print(f"  kNN {dist}: top5 " + ", ".join(f"k={kk} {100 * v:.1f}" for kk, v in zip(sub['k'], sub['top5_mean'])))
    axes[2].set_xticks([5, 10, 20])
    axes[2].set_xlabel("k (neighbours)")
    axes[2].set_title("(c) kNN + PLD, top-5% (%)", loc="left")
    axes[2].legend(loc="lower right", fontsize=7)
    fig.tight_layout(w_pad=0.8)
    save(fig, out, "ch4_transport.pdf")


# ---------------------------------------------------------------------------------------------
# Figure 10: E-transport permutation tests (C4-23)
# ---------------------------------------------------------------------------------------------
def fig_permutation(out: Path) -> None:
    p = pd.read_csv(use("wang_diffusion_linkage_v1/permutation.csv"))
    blocks = [(1, "rule 1: profile block (32 columns), refit C2"), (2, "rule 2: statistics block (5 columns), refit C1")]
    cols = [("ridge", "r2_mean", "ridge, $R^2$"), ("ridge", "top5_mean", "ridge, top-5%"),
            ("rf", "r2_mean", "RF, $R^2$"), ("rf", "top5_mean", "RF, top-5%")]
    fig, axes = plt.subplots(2, 4, figsize=(TEXTWIDTH_IN, 3.0))
    for i, (bid, btitle) in enumerate(blocks):
        for j, (model, metric, ctitle) in enumerate(cols):
            ax = axes[i, j]
            sub = p[(p["block_id"] == bid) & (p["model"] == model)]
            obs = float(sub.loc[sub["perm"] == -1, metric].iloc[0])
            null = sub.loc[sub["perm"] >= 0, metric].to_numpy()
            pval = (1 + int((null >= obs).sum())) / (len(null) + 1)
            ax.hist(null, bins=20, color=LIGHT, edgecolor="white", linewidth=0.3)
            ax.axvline(obs, color=BLUE, lw=1.4)
            ax.text(0.97, 0.95, f"p = {pval:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                    color=INK)
            ax.tick_params(labelsize=6.5)
            ax.set_yticks([])
            ax.grid(False)
            if i == 0:
                ax.set_title(ctitle, fontsize=8)
            print(f"  block {bid} {model} {metric}: observed {obs:.4f}; null n {len(null)}; p {pval:.4f}")
        axes[i, 0].set_ylabel(btitle.split(":")[0], fontsize=8)
    fig.text(0.5, -0.01, "mean over repeat 0's 10 folds; grey: 200 permutations of the block's rows; blue: observed",
             ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    save(fig, out, "ch4_permutation.pdf")


# ---------------------------------------------------------------------------------------------
def git_info() -> dict:
    def g(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()
    return {"git_head": g("rev-parse", "HEAD"), "git_branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "working_tree": "clean" if not g("status", "--porcelain") else "dirty",
            "script_sha256": hashlib.sha256(HERE.read_bytes()).hexdigest()}


def main() -> None:
    out = DEFAULT_OUT
    for a in sys.argv[1:]:
        if a.startswith("--out="):
            out = Path(a.split("=", 1)[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    style()
    for f in (fig_zeopp_offsets, fig_three_references, fig_bulk_profiles, fig_old_vs_new, fig_slab_pld,
              fig_slab_vs_parent, fig_similarity, fig_haldoupis, fig_transport, fig_permutation):
        print(f.__name__)
        f(out)
    prov = {
        "script": "code/atomMKS/scripts/ch4/w2_figures.py",
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **git_info(),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                     "matplotlib": matplotlib.__version__},
        "inputs_sha256": {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in sorted(INPUTS.items())},
    }
    (out / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    print(f"  wrote {out / 'provenance.json'} ({len(INPUTS)} inputs; tree {prov['working_tree']})")


if __name__ == "__main__":
    main()
