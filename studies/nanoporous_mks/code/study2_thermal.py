"""Study 2 (Pick 2 — Flagship Solid-Framework MKS Study):
In-plane thermal conductivity of 2,471 2D monolayer COF sheets (Thakolkaran et al., 2025).

Tests whether physically informed solid-framework local states — covalent bond-stiffness maps,
backbone vs. dangling decomposition, 3D out-of-plane buckling fields, periodic backbone
tortuosity, and rotation-invariant circular-harmonic (m=0,2,4,6) 2D two-point statistics —
close the gap from scalar pore descriptors (R²=0.59) toward fine-tuned PMTransformer (R²=0.909)
without any pretraining.

Outputs saved to data/derived/study2_cof_thermal_v1/.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

[os.environ.setdefault(k, "1") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")]
warnings.simplefilter("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
import networkx as nx
import numpy as np
import pandas as pd
from ase.neighborlist import natural_cutoffs, neighbor_list
from scipy.spatial import cKDTree
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

ROOT = Path("/home/ubuntu/projects/phd")
RAW = ROOT / "data" / "raw"
SPLITS_CSV = ROOT / "data" / "derived" / "nanoporous_mks_splits_v1" / "study2_cof_thermal_splits.csv"
OUT_DIR = ROOT / "data" / "derived" / "study2_cof_thermal_v1"

# Grid parameters for 2D periodic solid-framework MKS
H_2D = 0.25       # Å grid spacing
SIGMA_2D = 0.40   # Å Gaussian smearing width
R_MAX = 24.0      # Å max lag
DR = 0.50         # Å radial bin width -> 48 radial bins
NB = int(round(R_MAX / DR))


def _dreiding_bond_stiffness(s1: str, s2: str, dist: float) -> tuple[float, int]:
    """Estimate DREIDING harmonic bond force constant k_b (kcal mol^-1 A^-2) and bond class.

    Classes:
      0 = X-H terminal bond
      1 = stiff conjugated / multiple heavy bond (aromatic, double, triple)
      2 = moderate single C/N/O heavy bond
      3 = soft Si-X bond
    """
    pair = tuple(sorted((s1, s2)))
    if "H" in pair:
        return 700.0, 0
    if "Si" in pair:
        return 520.0, 3
    if pair == ("C", "C"):
        if dist < 1.26:
            return 2100.0, 1   # C#C triple
        if dist < 1.445:
            return 1050.0, 1   # aromatic / double C=C
        return 700.0, 2        # single C-C
    if pair == ("C", "N"):
        if dist < 1.22:
            return 2100.0, 1   # C#N
        if dist < 1.37:
            return 1150.0, 1   # imine / aromatic C=N
        return 700.0, 2
    if pair == ("C", "O"):
        if dist < 1.28:
            return 1400.0, 1   # carbonyl C=O
        return 700.0, 2        # ether / C-O
    if pair == ("N", "N"):
        if dist < 1.33:
            return 1250.0, 1   # azo / aromatic
        return 700.0, 2
    return 700.0, 2


def _shortest_periodic_backbone_path(
    n_atoms: int,
    bb_edges: list[tuple[int, int, tuple[int, int], float]],
    bb_nodes: list[int],
    cell2: np.ndarray,
) -> tuple[float, float]:
    """Compute minimum covalent-path tortuosity along lattice axes a=(1,0) and b=(0,1)
    on the periodic 2D backbone graph via Dijkstra over (node, lattice_shift) states.
    """
    import heapq

    adj: dict[int, list[tuple[int, int, int, float]]] = {u: [] for u in bb_nodes}
    for u, v, (sx, sy), d in bb_edges:
        adj[u].append((v, sx, sy, d))
        adj[v].append((u, -sx, -sy, d))

    # Pick up to 3 high-degree anchor atoms to keep runtime tiny (<3 ms)
    anchors = sorted(bb_nodes, key=lambda u: -len(adj[u]))[:3]
    len_a = float(np.linalg.norm(cell2[0]))
    len_b = float(np.linalg.norm(cell2[1]))
    best_a, best_b = np.inf, np.inf

    for start in anchors:
        dist_map: dict[tuple[int, int, int], float] = {(start, 0, 0): 0.0}
        pq: list[tuple[float, int, int, int]] = [(0.0, start, 0, 0)]
        while pq:
            cost, u, ox, oy = heapq.heappop(pq)
            if cost > dist_map.get((u, ox, oy), np.inf):
                continue
            if cost > max(len_a, len_b) * 3.5:
                break
            if u == start and (ox != 0 or oy != 0):
                if abs(ox) == 1 and oy == 0 and cost < best_a:
                    best_a = cost
                if ox == 0 and abs(oy) == 1 and cost < best_b:
                    best_b = cost
                if best_a < np.inf and best_b < np.inf:
                    break
                continue
            for v, sx, sy, w in adj[u]:
                nx_, ny_ = ox + sx, oy + sy
                if abs(nx_) > 2 or abs(ny_) > 2:
                    continue
                nc = cost + w
                key = (v, nx_, ny_)
                if nc < dist_map.get(key, np.inf):
                    dist_map[key] = nc
                    heapq.heappush(pq, (nc, v, nx_, ny_))

    tort_a = float(best_a / len_a) if np.isfinite(best_a) else 3.0
    tort_b = float(best_b / len_b) if np.isfinite(best_b) else 3.0
    return tort_a, tort_b


def _extract_one_sheet(cif_path: str) -> dict:
    """Extract solid-framework 1-point physics/graph descriptors + 2D periodic MKS
    (atomic, backbone/dangling, buckling, bond-stiffness, circular harmonics, 2D distance field).
    """
    a = common.read_cif_fast(cif_path)
    cell = np.asarray(a.cell[:], dtype=np.float64)
    C = cell[:2, :2].copy()
    A_cell = float(abs(np.linalg.det(C)))
    vol = float(a.get_volume())
    pos = a.get_positions()
    frac = np.mod(a.get_scaled_positions(), 1.0)
    f2 = frac[:, :2]
    masses = a.get_masses().astype(np.float64)
    syms = a.get_chemical_symbols()
    n_atoms = len(a)

    # 1. Exact covalent bond graph & bridge-based backbone vs dangling decomposition
    cutoffs = natural_cutoffs(a, mult=1.18)
    ii, jj, SS, DD, vecs = neighbor_list("ijSdD", a, cutoffs)
    G_multi = nx.MultiGraph()
    G_multi.add_nodes_from(range(n_atoms))
    bond_list = []
    for x, y, s, d, v in zip(ii, jj, SS, DD, vecs):
        x, y = int(x), int(y)
        st = (int(s[0]), int(s[1]), int(s[2]))
        if x < y or (x == y and st > (0, 0, 0)):
            G_multi.add_edge(x, y)
            kb, bcls = _dreiding_bond_stiffness(syms[x], syms[y], float(d))
            bond_list.append((x, y, st, float(d), v, kb, bcls))

    G_simple = nx.Graph(G_multi)
    multi_edges = {(min(u, v), max(u, v)) for u, v, k in G_multi.edges(keys=True) if k > 0}
    bridges = [e for e in nx.bridges(G_simple) if (min(e), max(e)) not in multi_edges]
    G_2core = G_simple.copy()
    G_2core.remove_edges_from(bridges)
    comps = list(nx.connected_components(G_2core))
    main_comp = max(comps, key=lambda c: masses[list(c)].sum()) if comps else set(range(n_atoms))
    is_bb = np.zeros(n_atoms, dtype=bool)
    is_bb[list(main_comp)] = True
    is_dang = ~is_bb

    # Heavy-atom backbone degrees & ring participation
    deg_all = np.array([G_simple.degree(u) for u in range(n_atoms)], dtype=np.float64)
    G_bb = G_simple.subgraph(main_comp)
    deg_bb = np.array([G_bb.degree(u) if is_bb[u] else 0 for u in range(n_atoms)], dtype=np.float64)
    # Atoms inside cycles of G_bb
    cycle_nodes = set()
    for cyc in nx.cycle_basis(G_bb):
        if len(cyc) <= 8:
            cycle_nodes.update(cyc)
    in_ring = np.array([u in cycle_nodes for u in range(n_atoms)], dtype=bool)

    # 2. 3D out-of-plane buckling & corrugation (unwrap z relative to backbone median)
    z = pos[:, 2].copy()
    # Handle periodic wrap in z if sheet straddles z=0
    c_len = float(np.linalg.norm(cell[2]))
    z_frac = frac[:, 2]
    ang = 2.0 * np.pi * z_frac
    z_mean_ang = math.atan2(float(np.sin(ang).mean()), float(np.cos(ang).mean()))
    z_rel = ((z_frac - z_mean_ang / (2.0 * np.pi) + 0.5) % 1.0 - 0.5) * c_len
    z_bb = z_rel[is_bb] if np.any(is_bb) else z_rel
    z_bb_centered = z_bb - np.mean(z_bb)
    z_std_all = float(np.std(z_rel))
    z_std_bb = float(np.std(z_bb_centered))
    z_span_bb = float(np.max(z_bb_centered) - np.min(z_bb_centered))
    z_iqr_bb = float(np.quantile(z_bb_centered, 0.90) - np.quantile(z_bb_centered, 0.10))

    # 3. Harmonic stiffness tensor, phonon speed & Klemens mass-disorder proxies
    K_xx, K_yy, K_xy = 0.0, 0.0, 0.0
    n_bb_bonds, n_conj_bb, n_flex_bb, n_si_bb, n_dang_bonds = 0, 0, 0, 0, 0
    tilt_list, mass_mismatch, speed_sum = [], [], 0.0
    bb_graph_edges = []

    # Bond quadrature samples for 2D bond-field MKS
    # Store fractional 2D positions + weights for 4 bond fields
    bond_f_pts = []
    bond_w_kbb = []
    bond_w_conj = []
    bond_w_flex = []
    bond_w_dang = []
    quad_t = np.array([0.15, 0.325, 0.5, 0.675, 0.85], dtype=np.float64)

    for x, y, st, d, v, kb, bcls in bond_list:
        vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
        inv_d2 = 1.0 / max(d * d, 1e-8)
        cos2_xy = (vx * vx + vy * vy) * inv_d2
        both_bb = bool(is_bb[x] and is_bb[y])
        # Fractional vector from x to y+st
        df2 = (f2[y] + np.array([st[0], st[1]], dtype=np.float64)) - f2[x]
        pts = (f2[x][None, :] + quad_t[:, None] * df2[None, :]) % 1.0
        bond_f_pts.append(pts)
        w_q = 1.0 / len(quad_t)

        if both_bb:
            n_bb_bonds += 1
            K_xx += kb * (vx * vx) * inv_d2
            K_yy += kb * (vy * vy) * inv_d2
            K_xy += kb * (vx * vy) * inv_d2
            tilt_list.append(abs(vz) / max(d, 1e-6))
            mu = (masses[x] * masses[y]) / (masses[x] + masses[y])
            speed_sum += math.sqrt(kb / mu) * cos2_xy
            mass_mismatch.append(((masses[x] - masses[y]) / (masses[x] + masses[y])) ** 2)
            bb_graph_edges.append((x, y, (st[0], st[1]), d))
            if bcls == 1:
                n_conj_bb += 1
            elif bcls == 2:
                n_flex_bb += 1
            elif bcls == 3:
                n_si_bb += 1
            bond_w_kbb.append(np.full(len(quad_t), kb * cos2_xy * w_q))
            bond_w_conj.append(np.full(len(quad_t), (1.0 if bcls == 1 else 0.0) * w_q))
            bond_w_flex.append(np.full(len(quad_t), (1.0 if bcls in (2, 3) else 0.0) * w_q))
            bond_w_dang.append(np.zeros(len(quad_t)))
        else:
            n_dang_bonds += 1
            bond_w_kbb.append(np.zeros(len(quad_t)))
            bond_w_conj.append(np.zeros(len(quad_t)))
            bond_w_flex.append(np.zeros(len(quad_t)))
            bond_w_dang.append(np.full(len(quad_t), (kb if bcls != 0 else 250.0) * w_q))

    K_xx /= A_cell
    K_yy /= A_cell
    K_xy /= A_cell
    K_tr = 0.5 * (K_xx + K_yy)
    K_det = max(K_xx * K_yy - K_xy * K_xy, 0.0)
    K_aniso = abs(K_xx - K_yy) / max(K_xx + K_yy, 1e-8)
    m_total = float(masses.sum())
    m_bb = float(masses[is_bb].sum())
    m_dang = float(masses[is_dang].sum())
    rho_areal = m_total / A_cell
    rho_bb = m_bb / A_cell
    rho_dang = m_dang / A_cell
    dmr_graph = m_dang / max(m_total, 1e-8)
    v_sound_proxy = math.sqrt(max(K_tr, 0.0) / max(rho_areal, 1e-8))
    v_sound_bb = math.sqrt(max(K_tr, 0.0) / max(rho_bb, 1e-8))

    tort_a, tort_b = _shortest_periodic_backbone_path(
        n_atoms, bb_graph_edges, list(main_comp), C
    )
    tort_mean = 0.5 * (tort_a + tort_b)
    tort_min = min(tort_a, tort_b)
    tort_max = max(tort_a, tort_b)

    # Elemental areal densities & fractions
    el_counts = {e: sum(1 for s in syms if s == e) for e in ("C", "H", "N", "O", "Si")}
    el_areal = [el_counts[e] / A_cell for e in ("C", "H", "N", "O", "Si")]
    el_frac = [el_counts[e] / n_atoms for e in ("C", "H", "N", "O", "Si")]

    # Degree fractions in backbone
    n_bb_atoms = max(int(is_bb.sum()), 1)
    deg2_frac = float(((deg_bb == 2) & is_bb).sum() / n_bb_atoms)
    deg3_frac = float(((deg_bb == 3) & is_bb).sum() / n_bb_atoms)
    deg4_frac = float(((deg_bb >= 4) & is_bb).sum() / n_bb_atoms)
    junc_areal = float(((deg_bb >= 3) & is_bb).sum() / A_cell)
    ring_frac = float((in_ring & is_bb).sum() / n_bb_atoms)
    mean_deg_bb = float(deg_bb[is_bb].mean()) if np.any(is_bb) else 0.0

    one_pt_topo = np.array([
        A_cell, vol, n_atoms / A_cell, rho_areal, rho_bb, rho_dang, dmr_graph,
        m_bb / max(m_total, 1e-8),
        *el_areal, *el_frac,
        K_tr, math.sqrt(K_det), K_aniso, speed_sum / A_cell,
        v_sound_proxy, v_sound_bb,
        n_bb_bonds / A_cell, n_conj_bb / A_cell, n_flex_bb / A_cell, n_si_bb / A_cell,
        n_dang_bonds / A_cell,
        n_conj_bb / max(n_bb_bonds, 1), n_flex_bb / max(n_bb_bonds, 1), n_si_bb / max(n_bb_bonds, 1),
        z_std_all, z_std_bb, z_span_bb, z_iqr_bb,
        float(np.mean(tilt_list)) if tilt_list else 0.0,
        float(np.std(tilt_list)) if tilt_list else 0.0,
        float(np.mean(mass_mismatch)) if mass_mismatch else 0.0,
        deg2_frac, deg3_frac, deg4_frac, junc_areal, ring_frac, mean_deg_bb,
        tort_mean, tort_min, tort_max, 1.0 / max(tort_mean, 1.0),
    ], dtype=np.float64)

    # 4. 2D Periodic Grid + Reciprocal-Space Gaussian Smeared Local States
    n0 = max(16, int(math.ceil(np.linalg.norm(C[0]) / H_2D)))
    n1 = max(16, int(math.ceil(np.linalg.norm(C[1]) / H_2D)))
    # Cap grid size gently for giant cells (> 240x240)
    if n0 * n1 > 48000:
        scale = math.sqrt(48000.0 / (n0 * n1))
        n0 = max(16, int(round(n0 * scale)))
        n1 = max(16, int(round(n1 * scale)))

    B = 2.0 * np.pi * np.linalg.inv(C).T
    k0 = np.fft.fftfreq(n0, d=1.0 / n0)
    k1 = np.fft.fftfreq(n1, d=1.0 / n1)
    K_vec = k0[:, None, None] * B[0] + k1[None, :, None] * B[1]
    G_filt = np.exp(-0.5 * (K_vec ** 2).sum(axis=-1) * (SIGMA_2D ** 2))

    # Exact multi-image lag enumeration in 2D up to R_MAX + circular harmonics m=0,2,4,6
    w0 = A_cell / np.linalg.norm(C[1])
    w1 = A_cell / np.linalg.norm(C[0])
    M0 = int(math.ceil(R_MAX / w0)) + 1
    M1 = int(math.ceil(R_MAX / w1)) + 1
    I0 = np.arange(n0, dtype=np.float64) / n0
    I1 = np.arange(n1, dtype=np.float64) / n1
    grid_f = np.stack(np.meshgrid(I0, I1, indexing="ij"), axis=-1)

    lag_r_list, lag_th_list, lag_idx_list = [], [], []
    for s0 in range(-M0, M0 + 1):
        for s1 in range(-M1, M1 + 1):
            rvec = (grid_f + np.array([s0, s1], dtype=np.float64)) @ C
            rr = np.hypot(rvec[..., 0], rvec[..., 1]).ravel()
            keep = np.flatnonzero(rr < R_MAX)
            if keep.size > 0:
                lag_r_list.append(rr[keep])
                lag_th_list.append(np.arctan2(rvec[..., 1].ravel()[keep], rvec[..., 0].ravel()[keep]))
                lag_idx_list.append(keep)
    lag_r = np.concatenate(lag_r_list)
    lag_th = np.concatenate(lag_th_list)
    lag_idx = np.concatenate(lag_idx_list)
    bins = (lag_r / DR).astype(np.int64)
    np.clip(bins, 0, NB - 1, out=bins)
    cnt = np.bincount(bins, minlength=NB).astype(np.float64)
    cnt_safe = np.maximum(cnt, 1.0)
    cos2, sin2 = np.cos(2.0 * lag_th), np.sin(2.0 * lag_th)
    cos4, sin4 = np.cos(4.0 * lag_th), np.sin(4.0 * lag_th)
    cos6, sin6 = np.cos(6.0 * lag_th), np.sin(6.0 * lag_th)

    # Atom-based Fourier transforms S_a(k)
    e0_a = np.exp(-2j * np.pi * np.outer(k0, f2[:, 0]))
    e1_a = np.exp(-2j * np.pi * np.outer(k1, f2[:, 1]))

    def _fft_atoms(weights: np.ndarray) -> np.ndarray:
        return ((e0_a * weights[None, :]) @ e1_a.T) * G_filt

    S_mass = _fft_atoms(masses)
    S_C = _fft_atoms(np.array([1.0 if s == "C" else 0.0 for s in syms]))
    S_H = _fft_atoms(np.array([1.0 if s == "H" else 0.0 for s in syms]))
    S_N = _fft_atoms(np.array([1.0 if s == "N" else 0.0 for s in syms]))
    S_O = _fft_atoms(np.array([1.0 if s == "O" else 0.0 for s in syms]))
    S_bb = _fft_atoms(masses * is_bb)
    S_dang = _fft_atoms(masses * is_dang)
    S_junc = _fft_atoms(((deg_bb >= 3) & is_bb).astype(np.float64))
    z_dev = np.zeros(n_atoms, dtype=np.float64)
    if np.any(is_bb):
        z_dev[is_bb] = np.abs(z_rel[is_bb] - np.mean(z_rel[is_bb]))
    S_buck = _fft_atoms(z_dev)

    # Bond-segment Fourier transforms S_b(k)
    bf_all = np.concatenate(bond_f_pts, axis=0)
    e0_b = np.exp(-2j * np.pi * np.outer(k0, bf_all[:, 0]))
    e1_b = np.exp(-2j * np.pi * np.outer(k1, bf_all[:, 1]))

    def _fft_bonds(w_list: list[np.ndarray]) -> np.ndarray:
        w = np.concatenate(w_list)
        return ((e0_b * w[None, :]) @ e1_b.T) * G_filt

    S_kbb = _fft_bonds(bond_w_kbb)
    S_conj = _fft_bonds(bond_w_conj)
    S_flex = _fft_bonds(bond_w_flex)
    S_bdang = _fft_bonds(bond_w_dang)

    norm_factor = (n0 * n1) / (A_cell * A_cell)

    def _rad_and_harm(Sa: np.ndarray, Sb: np.ndarray, with_harm: bool = False):
        ac = (np.fft.ifft2(Sa * np.conj(Sb)).real * norm_factor).ravel()[lag_idx]
        rad = np.bincount(bins, weights=ac, minlength=NB) / cnt_safe
        if not with_harm:
            return rad
        h2 = np.hypot(
            np.bincount(bins, weights=ac * cos2, minlength=NB),
            np.bincount(bins, weights=ac * sin2, minlength=NB),
        ) / cnt_safe
        h4 = np.hypot(
            np.bincount(bins, weights=ac * cos4, minlength=NB),
            np.bincount(bins, weights=ac * sin4, minlength=NB),
        ) / cnt_safe
        h6 = np.hypot(
            np.bincount(bins, weights=ac * cos6, minlength=NB),
            np.bincount(bins, weights=ac * sin6, minlength=NB),
        ) / cnt_safe
        return rad, np.concatenate([h2, h4, h6])

    # Block A: Atomic + Backbone/Dangling radial 2PS (9 pairs x 48 = 432)
    tp_atom = np.concatenate([
        _rad_and_harm(S_mass, S_mass),
        _rad_and_harm(S_C, S_C),
        _rad_and_harm(S_H, S_H),
        _rad_and_harm(S_N, S_N),
        _rad_and_harm(S_O, S_O),
        _rad_and_harm(S_C, S_N),
        _rad_and_harm(S_bb, S_bb),
        _rad_and_harm(S_dang, S_dang),
        _rad_and_harm(S_bb, S_dang),
    ])

    # Block B: Bond-stiffness, conjugation, junction & buckling radial 2PS (8 pairs x 48 = 384)
    r_kbb, h_kbb = _rad_and_harm(S_kbb, S_kbb, with_harm=True)
    r_conj, h_conj = _rad_and_harm(S_conj, S_conj, with_harm=True)
    r_bb_h, h_bb = _rad_and_harm(S_bb, S_bb, with_harm=True)
    tp_bond = np.concatenate([
        r_kbb,
        r_conj,
        _rad_and_harm(S_flex, S_flex),
        _rad_and_harm(S_kbb, S_bdang),
        _rad_and_harm(S_conj, S_flex),
        _rad_and_harm(S_junc, S_junc),
        _rad_and_harm(S_buck, S_buck),
        _rad_and_harm(S_kbb, S_buck),
    ])

    # Block C: Rotation-invariant circular harmonics (m=2,4,6) on K_bb, K_conj, and m_bb (3 x 144 = 432)
    tp_harm = np.concatenate([h_kbb, h_conj, h_bb])

    # Block D: 2D Periodic Solid-Void Distance Field F_2D(x) (exact dual of atomMKS pore space!)
    # Project atoms onto 2D plane + periodic images within 15 Å
    r_pad = 15.0
    p0 = int(math.ceil(r_pad / w0))
    p1 = int(math.ceil(r_pad / w1))
    pts2, rad2 = [], []
    rad_a = np.array([common.FIXED_VDW_RADII.get(s, 1.7) for s in syms], dtype=np.float64)
    for s0 in range(-p0, p0 + 1):
        for s1 in range(-p1, p1 + 1):
            ff = f2 + np.array([s0, s1], dtype=np.float64)
            gap0 = np.maximum(np.maximum(ff[:, 0] - 1.0, -ff[:, 0]), 0.0) * w0
            gap1 = np.maximum(np.maximum(ff[:, 1] - 1.0, -ff[:, 1]), 0.0) * w1
            keep = (gap0 <= r_pad) & (gap1 <= r_pad)
            if np.any(keep):
                pts2.append(ff[keep] @ C)
                rad2.append(rad_a[keep])
    pts2_all = np.concatenate(pts2, axis=0)
    rad2_all = np.concatenate(rad2, axis=0)
    # Build KDTree per element radius class (max 5 elements -> super fast!)
    vox2 = (((grid_f + np.array([0.5 / n0, 0.5 / n1])) @ C).reshape(-1, 2))
    F2 = np.full(vox2.shape[0], 20.0, dtype=np.float64)
    for r_val in np.unique(rad2_all):
        m_r = rad2_all == r_val
        dd, _ = cKDTree(pts2_all[m_r]).query(vox2, k=1)
        np.minimum(F2, dd - r_val, out=F2)
    F2 = F2.reshape(n0, n1)
    # 2D distance field 1-point summary (void/wall fractions + quantiles)
    df2_one = np.array(
        [float((F2 <= t).mean()) for t in (-0.5, 0.0, 0.5, 1.0, 2.0, 4.0, 8.0)]
        + [float(F2.max()), float(F2.mean()), float(np.quantile(F2, 0.90))],
        dtype=np.float64,
    )
    # 2D solid-wall [F2 <= 0] and near-wall [F2 <= 1.0] & clipped field 2-point correlations
    df2_rad_list = []
    for arr in ((F2 <= 0.0).astype(np.float64), (F2 <= 1.0).astype(np.float64), np.clip(F2, 0.0, 10.0) / 10.0):
        fa = np.fft.fft2(arr)
        ac = (np.fft.ifft2(fa * np.conj(fa)).real / arr.size).ravel()[lag_idx]
        df2_rad_list.append(np.bincount(bins, weights=ac, minlength=NB) / cnt_safe)
    tp_df2 = np.concatenate(df2_rad_list)

    return {
        "one_topo": np.concatenate([one_pt_topo, df2_one]),
        "tp_atom": tp_atom,
        "tp_bond": tp_bond,
        "tp_harm": tp_harm,
        "tp_df2": tp_df2,
        "dmr_graph": dmr_graph,
    }


def _worker(cif_path: str):
    return _extract_one_sheet(cif_path)


def run_study2() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(SPLITS_CSV)
    tc = pd.read_csv(
        RAW / "thakolkaran2025_cof_thermal_2026-12-29/repo/data/TC-data.csv", index_col=0
    ).reset_index(drop=True)
    tc.columns = ["id", "k", "kx", "ky", "rho", "lcd", "vf", "gsa", "dmr"]
    assert (sp["id"].values == tc["id"].values).all(), "ID alignment mismatch!"
    df = sp.merge(tc[["id", "rho", "lcd", "vf", "gsa", "dmr"]], on="id", how="left")

    feat_npz = OUT_DIR / "thermal_solid_mks_features.npz"
    if feat_npz.exists():
        print(f"Loading cached Study 2 features from {feat_npz}")
        Z = np.load(feat_npz, allow_pickle=True)
        one_topo = Z["one_topo"]
        tp_atom = Z["tp_atom"]
        tp_bond = Z["tp_bond"]
        tp_harm = Z["tp_harm"]
        tp_df2 = Z["tp_df2"]
    else:
        print(f"Extracting Study 2 solid-framework MKS features for {len(df)} 2D COFs on 7 workers...")
        t0 = time.perf_counter()
        with Pool(7) as pool:
            res = pool.map(_worker, df["cif"].tolist(), chunksize=16)
        one_topo = np.vstack([r["one_topo"] for r in res])
        tp_atom = np.vstack([r["tp_atom"] for r in res])
        tp_bond = np.vstack([r["tp_bond"] for r in res])
        tp_harm = np.vstack([r["tp_harm"] for r in res])
        tp_df2 = np.vstack([r["tp_df2"] for r in res])
        print(f"Feature extraction finished in {time.perf_counter()-t0:.1f}s: "
              f"one_topo={one_topo.shape}, tp_atom={tp_atom.shape}, tp_bond={tp_bond.shape}, "
              f"tp_harm={tp_harm.shape}, tp_df2={tp_df2.shape}")
        np.savez_compressed(
            feat_npz,
            id=df["id"].values.astype(str),
            one_topo=one_topo,
            tp_atom=tp_atom,
            tp_bond=tp_bond,
            tp_harm=tp_harm,
            tp_df2=tp_df2,
        )

    # Verify our graph DMR vs authors' DMR
    dmr_ok = df["dmr"].notna().values
    dmr_spearman = float(pd.Series(df.loc[dmr_ok, "dmr"].values).corr(
        pd.Series(one_topo[dmr_ok, 6]), method="spearman"
    ))
    print(f"Graph-computed DMR vs authors' DMR Spearman rho = {dmr_spearman:.4f} (n={int(dmr_ok.sum())})")

    # Symmetry noise-floor audit for k_avg and kx/ky anisotropy
    iso_nets = df["net"].isin(["hcb", "kgm", "sql", "fxt", "bex", "hca"])
    rel_diff = np.abs(df["kx"] - df["ky"]) / df["k"]
    ratio_xy = np.maximum(df["kx"], df["ky"]) / np.minimum(df["kx"], df["ky"])
    # On isotropic nets (hcb/kgm/sql where true kx == ky), Var(ln kx - ln ky) = 2 * sigma_noise^2
    ln_diff_iso = np.log(df.loc[iso_nets, "kx"].values) - np.log(df.loc[iso_nets, "ky"].values)
    sigma_ln_single = float(np.std(ln_diff_iso) / math.sqrt(2.0))
    sigma_ln_avg = sigma_ln_single / math.sqrt(2.0)
    r2_ceiling_lnk = float(1.0 - (sigma_ln_avg ** 2) / np.var(df["ln_k"].values))
    aniso_noise_share = float(np.var(ln_diff_iso) / np.var(np.log(df["kx"].values) - np.log(df["ky"].values)))
    noise_audit = {
        "n_isotropic_nets": int(iso_nets.sum()),
        "median_rel_kx_ky_diff_iso": float(np.median(rel_diff[iso_nets])),
        "sigma_ln_k_avg": sigma_ln_avg,
        "r2_ceiling_ln_k": r2_ceiling_lnk,
        "anisotropy_noise_variance_share": aniso_noise_share,
        "n_cofs_ratio_gt_1p2": int((ratio_xy > 1.2).sum()),
    }
    print("Noise-floor audit:", json.dumps(noise_audit, indent=2))

    # Build clean feature blocks
    X_pore4 = df[["rho", "lcd", "vf", "gsa"]].values.astype(np.float64)
    X_pore4_log = np.column_stack([X_pore4, np.log(np.clip(X_pore4[:, 0], 1e-4, None)), 1.0 / np.clip(X_pore4[:, 1], 0.1, None)])
    X_dmr = np.where(np.isfinite(df["dmr"].values), df["dmr"].values, one_topo[:, 6])[:, None]
    X_net = pd.get_dummies(df["net"], dtype=float).values
    X_strong1 = np.hstack([X_pore4_log, X_net, one_topo])

    # Shuffled-row negative control (permute 2PS blocks identically across rows)
    rng_shuf = np.random.default_rng(20261229)
    perm = rng_shuf.permutation(len(df))

    # Define progressive feature ladder (blocks: (array, n_pca_or_None, block_weight))
    # Tune PCA dims & models strictly on dev (train/val + 5-fold grouped CV)!
    def make_ladder(k_atom=30, k_bond=30, k_harm=25, k_df2=15):
        return {
            "F0_pore4": [(X_pore4, None, 1.0)],
            "F0_pore4_DMR": [(np.hstack([X_pore4, X_dmr]), None, 1.0)],
            "F1_strong_1pt_graph": [(X_strong1, None, 1.0)],
            "F2_plus_atom_bb_2PS": [(X_strong1, None, 1.0), (tp_atom, k_atom, 1.5)],
            "F3_plus_bond_buck_df2_2PS": [
                (X_strong1, None, 1.0),
                (tp_atom, k_atom, 1.2),
                (tp_bond, k_bond, 1.5),
                (tp_df2, k_df2, 1.0),
            ],
            "F4_full_solid_MKS": [
                (X_strong1, None, 1.0),
                (tp_atom, k_atom, 1.2),
                (tp_bond, k_bond, 1.5),
                (tp_df2, k_df2, 1.0),
                (tp_harm, k_harm, 1.2),
            ],
            "F4_shuffled_control": [
                (X_strong1, None, 1.0),
                (tp_atom[perm], k_atom, 1.2),
                (tp_bond[perm], k_bond, 1.5),
                (tp_df2[perm], k_df2, 1.0),
                (tp_harm[perm], k_harm, 1.2),
            ],
            "MKS_2PS_only": [
                (tp_atom, k_atom, 1.0),
                (tp_bond, k_bond, 1.2),
                (tp_df2, k_df2, 1.0),
                (tp_harm, k_harm, 1.0),
            ],
        }

    # Indices for canonical split
    idx_tr = np.flatnonzero(df["split"].values == "train")
    idx_va = np.flatnonzero(df["split"].values == "val")
    idx_dev = np.flatnonzero(df["split"].values != "test")
    idx_te = np.flatnonzero(df["split"].values == "test")
    cv_dev = df.loc[idx_dev, "cv_fold"].values
    g_dev = df.loc[idx_dev, "group"].values
    g_te = df.loc[idx_te, "group"].values
    y_lnk = df["ln_k"].values
    y_k = df["k"].values

    # Hyperparameter tuning strictly on train -> val (NEVER touching test!)
    print("\n--- Step A: Model & PCA tuning strictly on train -> val ---")
    best_cfg = {}
    candidate_models = [
        ("ridge", {}),
        ("svr", {"C": 5.0, "epsilon": 0.02, "gamma": "scale"}),
        ("svr_c15", {"C": 15.0, "epsilon": 0.015, "gamma": "scale"}),
        ("et", {"n_estimators": 300, "max_features": 0.5, "min_samples_leaf": 2}),
        ("lgbm", {"n_estimators": 600, "learning_rate": 0.035, "num_leaves": 31, "min_child_samples": 12}),
        ("xgb", {"n_estimators": 700, "learning_rate": 0.035, "max_depth": 5, "min_child_weight": 3.0}),
    ]
    # Pick PCA dims on val using SVR + Ridge + LGBM on F4_full_solid_MKS
    best_pca_dims = (30, 30, 25, 15)
    best_val_r2 = -9e9
    for dims in [(20, 20, 15, 10), (30, 30, 25, 15), (45, 45, 35, 20)]:
        lad = make_ladder(*dims)
        p_va = common.fit_predict_split(
            lad["F4_full_solid_MKS"], y_lnk, idx_tr, idx_va, "svr", {"C": 10.0, "epsilon": 0.02, "gamma": "scale"}
        )
        r2_v = r2_score(y_lnk[idx_va], p_va)
        print(f"  PCA dims {dims} -> val R² (SVR, ln k) = {r2_v:.4f}")
        if r2_v > best_val_r2:
            best_val_r2 = r2_v
            best_pca_dims = dims
    print(f"Selected PCA dims on val: {best_pca_dims}")

    ladder = make_ladder(*best_pca_dims)
    model_specs = {
        "ridge": ("ridge", {}),
        "svr": ("svr", {"C": 10.0, "epsilon": 0.015, "gamma": "scale"}),
        "et": ("et", {"n_estimators": 300, "max_features": 0.5, "min_samples_leaf": 2}),
        "lgbm": ("lgbm", {"n_estimators": 700, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 12}),
        "xgb": ("xgb", {"n_estimators": 800, "learning_rate": 0.03, "max_depth": 5, "min_child_weight": 3.0}),
    }

    # --- Step B: Full Feature Ladder on Canonical Dev (5-fold grouped CV) + Val + Locked Test ---
    print("\n--- Step B: Evaluating full feature ladder (5-fold grouped CV on dev, val, and ONE locked test pass) ---")
    cv_table = []
    val_table = []
    test_table = []
    oof_preds = {}
    test_preds = {}

    for fname, blocks in ladder.items():
        blocks_dev = [(X[idx_dev], k, w) for X, k, w in blocks]
        for mkey, (mname, mparams) in model_specs.items():
            # 1. 5-fold grouped CV on dev (2,025 rows)
            p_oof = common.oof_cv_predict(blocks_dev, y_lnk[idx_dev], cv_dev, mname, mparams, seed=42, n_jobs=6)
            # Smearing bias correction for back-transforming ln(k) -> k (fitted on residuals)
            smear_cv = float(np.mean(np.exp(y_lnk[idx_dev] - p_oof)))
            m_cv_lnk = common.regression_metrics(y_lnk[idx_dev], p_oof)
            m_cv_k = common.regression_metrics(y_k[idx_dev], np.exp(p_oof) * smear_cv)
            cv_table.append({
                "feature_set": fname, "model": mkey,
                "r2_lnk": m_cv_lnk["r2"], "rmse_lnk": m_cv_lnk["rmse"], "mae_lnk": m_cv_lnk["mae"],
                "r2_k": m_cv_k["r2"], "rmse_k": m_cv_k["rmse"], "mae_k": m_cv_k["mae"],
                "spearman": m_cv_k["spearman"],
            })
            oof_preds[(fname, mkey)] = p_oof

            # 2. Train -> Val
            p_va = common.fit_predict_split(blocks, y_lnk, idx_tr, idx_va, mname, mparams, seed=42, n_jobs=6)
            p_tr_in = common.fit_predict_split(blocks, y_lnk, idx_tr, idx_tr, mname, mparams, seed=42, n_jobs=6)
            smear_tr = float(np.mean(np.exp(y_lnk[idx_tr] - p_tr_in)))
            m_va_lnk = common.regression_metrics(y_lnk[idx_va], p_va)
            m_va_k = common.regression_metrics(y_k[idx_va], np.exp(p_va) * smear_tr)
            val_table.append({
                "feature_set": fname, "model": mkey,
                "r2_lnk": m_va_lnk["r2"], "rmse_lnk": m_va_lnk["rmse"], "mae_lnk": m_va_lnk["mae"],
                "r2_k": m_va_k["r2"], "rmse_k": m_va_k["rmse"], "mae_k": m_va_k["mae"],
            })

            # 3. Frozen final fit on full dev (train+val) -> ONE evaluation on locked test!
            p_te = common.fit_predict_split(blocks, y_lnk, idx_dev, idx_te, mname, mparams, seed=42, n_jobs=6)
            # Smearing factor strictly from dev OOF residuals (unbiased!)
            k_te_hat = np.exp(p_te) * smear_cv
            m_te_lnk = common.regression_metrics(y_lnk[idx_te], p_te)
            m_te_k = common.regression_metrics(y_k[idx_te], k_te_hat)
            test_table.append({
                "feature_set": fname, "model": mkey,
                "r2_lnk": m_te_lnk["r2"], "rmse_lnk": m_te_lnk["rmse"], "mae_lnk": m_te_lnk["mae"],
                "r2_k": m_te_k["r2"], "rmse_k": m_te_k["rmse"], "mae_k": m_te_k["mae"],
                "spearman": m_te_k["spearman"],
            })
            test_preds[(fname, mkey)] = (p_te, k_te_hat)

        # Print summary line per feature set (best model on CV)
        sub_cv = [r for r in cv_table if r["feature_set"] == fname]
        best_r = max(sub_cv, key=lambda r: r["r2_lnk"])
        sub_te = [r for r in test_table if r["feature_set"] == fname and r["model"] == best_r["model"]][0]
        print(f"  {fname:28s} | best CV ({best_r['model']:5s}): ln_k R²={best_r['r2_lnk']:.4f}, k R²={best_r['r2_k']:.4f}, MAE={best_r['mae_k']:.4f} "
              f"| LOCKED TEST: ln_k R²={sub_te['r2_lnk']:.4f}, k R²={sub_te['r2_k']:.4f}, MAE={sub_te['mae_k']:.4f}")

    # Also evaluate stacked ensemble (50% SVR + 25% LGBM + 25% XGB, weights fixed cleanly without test tuning)
    for fname in ("F1_strong_1pt_graph", "F2_plus_atom_bb_2PS", "F3_plus_bond_buck_df2_2PS", "F4_full_solid_MKS", "F4_shuffled_control"):
        p_oof_ens = 0.50 * oof_preds[(fname, "svr")] + 0.25 * oof_preds[(fname, "lgbm")] + 0.25 * oof_preds[(fname, "xgb")]
        smear_ens = float(np.mean(np.exp(y_lnk[idx_dev] - p_oof_ens)))
        m_cv_lnk = common.regression_metrics(y_lnk[idx_dev], p_oof_ens)
        m_cv_k = common.regression_metrics(y_k[idx_dev], np.exp(p_oof_ens) * smear_ens)
        p_te_ens = (
            0.50 * test_preds[(fname, "svr")][0]
            + 0.25 * test_preds[(fname, "lgbm")][0]
            + 0.25 * test_preds[(fname, "xgb")][0]
        )
        k_te_ens = np.exp(p_te_ens) * smear_ens
        m_te_lnk = common.regression_metrics(y_lnk[idx_te], p_te_ens)
        m_te_k = common.regression_metrics(y_k[idx_te], k_te_ens)
        cv_table.append({
            "feature_set": fname, "model": "ensemble_svr_gbdt",
            "r2_lnk": m_cv_lnk["r2"], "rmse_lnk": m_cv_lnk["rmse"], "mae_lnk": m_cv_lnk["mae"],
            "r2_k": m_cv_k["r2"], "rmse_k": m_cv_k["rmse"], "mae_k": m_cv_k["mae"],
            "spearman": m_cv_k["spearman"],
        })
        test_table.append({
            "feature_set": fname, "model": "ensemble_svr_gbdt",
            "r2_lnk": m_te_lnk["r2"], "rmse_lnk": m_te_lnk["rmse"], "mae_lnk": m_te_lnk["mae"],
            "r2_k": m_te_k["r2"], "rmse_k": m_te_k["rmse"], "mae_k": m_te_k["mae"],
            "spearman": m_te_k["spearman"],
        })
        oof_preds[(fname, "ensemble_svr_gbdt")] = p_oof_ens
        test_preds[(fname, "ensemble_svr_gbdt")] = (p_te_ens, k_te_ens)
        print(f"  [ENS] {fname:24s} | CV: ln_k R²={m_cv_lnk['r2']:.4f}, k R²={m_cv_k['r2']:.4f}, MAE={m_cv_k['mae']:.4f} "
              f"| LOCKED TEST: ln_k R²={m_te_lnk['r2']:.4f}, k R²={m_te_k['r2']:.4f}, MAE={m_te_k['mae']:.4f}")

    # --- Step C: Paired Cluster Bootstrap & Holm-Bonferroni Significance Tests ---
    print("\n--- Step C: Paired cluster bootstrap hypothesis tests ---")
    comparisons = [
        ("F4_vs_F0_pore4 (SVR, ln k, CV)", "F0_pore4", "F4_full_solid_MKS", "svr", "cv"),
        ("F4_vs_F0_DMR (SVR, ln k, CV)", "F0_pore4_DMR", "F4_full_solid_MKS", "svr", "cv"),
        ("F4_vs_F1_strong (Ridge, ln k, CV)", "F1_strong_1pt_graph", "F4_full_solid_MKS", "ridge", "cv"),
        ("F4_vs_F1_strong (SVR, ln k, CV)", "F1_strong_1pt_graph", "F4_full_solid_MKS", "svr", "cv"),
        ("F4_vs_F1_strong (Ensemble, ln k, CV)", "F1_strong_1pt_graph", "F4_full_solid_MKS", "ensemble_svr_gbdt", "cv"),
        ("F4_vs_F2_atom2PS (SVR, ln k, CV)", "F2_plus_atom_bb_2PS", "F4_full_solid_MKS", "svr", "cv"),
        ("F4_vs_Shuffled (SVR, ln k, CV)", "F4_shuffled_control", "F4_full_solid_MKS", "svr", "cv"),
        ("F4_vs_F1_strong (SVR, ln k, LOCKED TEST)", "F1_strong_1pt_graph", "F4_full_solid_MKS", "svr", "test"),
        ("F4_vs_F1_strong (Ensemble, ln k, LOCKED TEST)", "F1_strong_1pt_graph", "F4_full_solid_MKS", "ensemble_svr_gbdt", "test"),
        ("F4_vs_F0_DMR (Ensemble, k, LOCKED TEST)", "F0_pore4_DMR", "F4_full_solid_MKS", "ensemble_svr_gbdt", "test_k"),
    ]
    boot_rows = []
    for label, fb, fn, mk, mode in comparisons:
        if mode == "cv":
            res_b = common.paired_cluster_bootstrap(y_lnk[idx_dev], oof_preds[(fb, mk)], oof_preds[(fn, mk)], g_dev, "r2")
        elif mode == "test":
            res_b = common.paired_cluster_bootstrap(y_lnk[idx_te], test_preds[(fb, mk)][0], test_preds[(fn, mk)][0], g_te, "r2")
        else:
            # Handle F0_pore4_DMR ensemble fallback to svr if ensemble not computed for F0
            pb = test_preds[(fb, "svr")][1] if (fb, mk) not in test_preds else test_preds[(fb, mk)][1]
            pn = test_preds[(fn, mk)][1]
            res_b = common.paired_cluster_bootstrap(y_k[idx_te], pb, pn, g_te, "r2")
        res_b["comparison"] = label
        boot_rows.append(res_b)
    adj_p = common.holm_bonferroni([r["p_two_sided"] for r in boot_rows])
    for r, ap in zip(boot_rows, adj_p):
        r["p_holm"] = ap
        print(f"  {r['comparison']:46s}: {r['base']:.4f} -> {r['new']:.4f}  delta={r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] p_holm={ap:.4g}")

    # --- Step D: Secondary Splits: Leave-Whole-Linker-Out (l2) & PMTransformer-matched 5x Random 80/10/10 ---
    print("\n--- Step D: Leave-whole-linker-out (l2) & PMTransformer-matched 5x random 80/10/10 ---")
    l2_dev = np.flatnonzero(df["split_l2"].values != "test")
    l2_te = np.flatnonzero(df["split_l2"].values == "test")
    l2_results = {}
    for fname in ("F0_pore4", "F0_pore4_DMR", "F1_strong_1pt_graph", "F4_full_solid_MKS"):
        blocks = ladder[fname]
        p_svr = common.fit_predict_split(blocks, y_lnk, l2_dev, l2_te, "svr", model_specs["svr"][1], seed=42, n_jobs=6)
        p_lgb = common.fit_predict_split(blocks, y_lnk, l2_dev, l2_te, "lgbm", model_specs["lgbm"][1], seed=42, n_jobs=6)
        p_xgb = common.fit_predict_split(blocks, y_lnk, l2_dev, l2_te, "xgb", model_specs["xgb"][1], seed=42, n_jobs=6)
        p_ens = 0.50 * p_svr + 0.25 * p_lgb + 0.25 * p_xgb
        # Smearing from dev in-sample? Better: use exp(0.5*var) or dev OOF on l2
        l2_cv = df.loc[l2_dev, "cv_fold_l2"].values
        blocks_d = [(X[l2_dev], k, w) for X, k, w in blocks]
        oof_s = common.oof_cv_predict(blocks_d, y_lnk[l2_dev], l2_cv, "svr", model_specs["svr"][1], seed=42, n_jobs=6)
        smear = float(np.mean(np.exp(y_lnk[l2_dev] - oof_s)))
        l2_results[fname] = {
            "svr_lnk": common.regression_metrics(y_lnk[l2_te], p_svr),
            "ens_lnk": common.regression_metrics(y_lnk[l2_te], p_ens),
            "ens_k": common.regression_metrics(y_k[l2_te], np.exp(p_ens) * smear),
        }
        print(f"  [l2 OOD test n={len(l2_te)}] {fname:24s}: SVR ln_k R²={l2_results[fname]['svr_lnk']['r2']:.4f} | "
              f"ENS ln_k R²={l2_results[fname]['ens_lnk']['r2']:.4f}, k R²={l2_results[fname]['ens_k']['r2']:.4f}, MAE={l2_results[fname]['ens_k']['mae']:.4f}")

    # PMTransformer protocol: 5 random 80/10/10 splits (train=80%, test=10%, N_test=247), report mean±std R² and MAE on k!
    pm_seeds = [0, 1, 2, 3, 4]
    pm_results = {}
    for fname in ("F0_pore4", "F0_pore4_DMR", "F1_strong_1pt_graph", "F4_full_solid_MKS"):
        blocks = ladder[fname]
        r2_k_list, mae_k_list, r2_lnk_list = [], [], []
        for sd in pm_seeds:
            rng_pm = np.random.default_rng(1000 + sd)
            order = rng_pm.permutation(len(df))
            n_tr = int(0.8 * len(df))
            n_va = int(0.1 * len(df))
            tr_i = order[:n_tr]
            te_i = order[n_tr + n_va :]  # 248 rows (~10%), matching Thakolkaran N_test=247
            p_svr = common.fit_predict_split(blocks, y_lnk, tr_i, te_i, "svr", model_specs["svr"][1], seed=sd, n_jobs=6)
            p_lgb = common.fit_predict_split(blocks, y_lnk, tr_i, te_i, "lgbm", model_specs["lgbm"][1], seed=sd, n_jobs=6)
            p_xgb = common.fit_predict_split(blocks, y_lnk, tr_i, te_i, "xgb", model_specs["xgb"][1], seed=sd, n_jobs=6)
            p_ens = 0.50 * p_svr + 0.25 * p_lgb + 0.25 * p_xgb
            # Also direct k fit blend? Keep clean ln_k with unbiased variance smearing from val slice
            va_i = order[n_tr : n_tr + n_va]
            p_va_svr = common.fit_predict_split(blocks, y_lnk, tr_i, va_i, "svr", model_specs["svr"][1], seed=sd, n_jobs=6)
            smear = float(np.mean(np.exp(y_lnk[va_i] - p_va_svr)))
            k_hat = np.exp(p_ens) * smear
            r2_lnk_list.append(r2_score(y_lnk[te_i], p_ens))
            r2_k_list.append(r2_score(y_k[te_i], k_hat))
            mae_k_list.append(float(np.mean(np.abs(y_k[te_i] - k_hat))))
        pm_results[fname] = {
            "r2_k_mean": float(np.mean(r2_k_list)), "r2_k_std": float(np.std(r2_k_list)),
            "mae_k_mean": float(np.mean(mae_k_list)), "mae_k_std": float(np.std(mae_k_list)),
            "r2_lnk_mean": float(np.mean(r2_lnk_list)), "r2_lnk_std": float(np.std(r2_lnk_list)),
        }
        print(f"  [PMTransformer 80/10/10 x5] {fname:24s}: k R² = {pm_results[fname]['r2_k_mean']:.4f} ± {pm_results[fname]['r2_k_std']:.4f}, "
              f"MAE = {pm_results[fname]['mae_k_mean']:.4f} ± {pm_results[fname]['mae_k_std']:.4f} W/(m·K) "
              f"(PMTransformer SOTA: R²=0.909±0.006, MAE=0.075)")

    # Save predictions table for notebook plotting & error forensics
    pred_df = df[["id", "net", "l1", "l2", "group", "split", "k", "kx", "ky", "ln_k", "rho", "lcd", "vf", "gsa", "dmr"]].copy()
    pred_df["dmr_graph"] = one_topo[:, 6]
    pred_df["K_tr"] = one_topo[:, 18]
    pred_df["v_sound_proxy"] = one_topo[:, 22]
    pred_df["z_std_bb"] = one_topo[:, 33]
    pred_df["tort_mean"] = one_topo[:, 45]
    for fname, mk in [
        ("F0_pore4", "svr"),
        ("F0_pore4_DMR", "svr"),
        ("F1_strong_1pt_graph", "svr"),
        ("F1_strong_1pt_graph", "ensemble_svr_gbdt"),
        ("F4_full_solid_MKS", "svr"),
        ("F4_full_solid_MKS", "ensemble_svr_gbdt"),
    ]:
        col_lnk = f"pred_lnk_{fname}_{mk}"
        col_k = f"pred_k_{fname}_{mk}"
        arr_lnk = np.full(len(df), np.nan)
        arr_k = np.full(len(df), np.nan)
        arr_lnk[idx_dev] = oof_preds[(fname, mk)]
        smear = float(np.mean(np.exp(y_lnk[idx_dev] - oof_preds[(fname, mk)])))
        arr_k[idx_dev] = np.exp(oof_preds[(fname, mk)]) * smear
        arr_lnk[idx_te] = test_preds[(fname, mk)][0]
        arr_k[idx_te] = test_preds[(fname, mk)][1]
        pred_df[col_lnk] = arr_lnk
        pred_df[col_k] = arr_k
    pred_df.to_csv(OUT_DIR / "predictions.csv", index=False)

    pd.DataFrame(cv_table).to_csv(OUT_DIR / "cv_results.csv", index=False)
    pd.DataFrame(val_table).to_csv(OUT_DIR / "val_results.csv", index=False)
    pd.DataFrame(test_table).to_csv(OUT_DIR / "test_results.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(OUT_DIR / "bootstrap_tests.csv", index=False)

    summary = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "script": "code/nanoporous_mks/study2_thermal.py",
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "n_total": int(len(df)),
        "grid_params": {"h_2d": H_2D, "sigma_2d": SIGMA_2D, "r_max": R_MAX, "dr": DR, "nb": NB},
        "selected_pca_dims": list(best_pca_dims),
        "dmr_graph_vs_author_spearman": dmr_spearman,
        "noise_audit": noise_audit,
        "cv_results": cv_table,
        "test_results": test_table,
        "bootstrap_tests": boot_rows,
        "l2_ood_results": l2_results,
        "pmtransformer_matched_80_10_10": pm_results,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n")

    readme = f"""# Study 2: Solid-Framework MKS for 2D COF Thermal Conductivity (`study2_cof_thermal_v1`)

- **Date:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}
- **Script:** `code/nanoporous_mks/study2_thermal.py`
- **Dataset:** Thakolkaran et al. (2025), 2,471 2D monolayer COFs (`data/raw/thakolkaran2025_cof_thermal_2026-12-29/`)
- **Splits:** `data/derived/nanoporous_mks_splits_v1/study2_cof_thermal_splits.csv` (1,517 train / 508 val / 446 locked test grouped by linker pair `l1|l2`; secondary leave-whole-linker-out `split_l2`; tertiary PMTransformer-matched 5× random 80/10/10).
- **Grid parameters:** 2D periodic grid `h={H_2D} Å`, Gaussian smearing `sigma={SIGMA_2D} Å`, lags `0–{R_MAX} Å` (`dr={DR} Å`), circular harmonics `m=0,2,4,6`.
- **Runtime:** {summary['elapsed_s']} s on 7 cores.
"""
    (OUT_DIR / "README.md").write_text(readme)
    print(f"\nStudy 2 complete in {summary['elapsed_s']}s! Outputs written to {OUT_DIR}")


if __name__ == "__main__":
    run_study2()
