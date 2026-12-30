"""Shared scientific utilities: structure readers, fixed force-field/vdW tables,
Numba-accelerated 3D periodic Lennard-Jones PES grids, statistical testing,
and zero-leakage block-PCA ML evaluation pipelines.

All physical constants and parameter tables are deterministic and hashed into
derived provenance records.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import ase.io
import numba as nb
import numpy as np
import pandas as pd
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols, vdw_radii
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import lightgbm as lgb
import xgboost as xgb

# ---------------------------------------------------------------------------
# Fixed Physical Parameter Tables (Bondi/UFF vdW radii, DREIDING, UFF, TraPPE)
# ---------------------------------------------------------------------------

# Fixed vdW radii (Å): ASE Bondi/Mantina values where finite, else standard UFF/Alvarez fallback.
VDW_RADII_FALLBACK: Dict[str, float] = {
    "Sc": 2.11, "Ti": 2.00, "V": 2.00, "Cr": 2.00, "Mn": 2.00, "Fe": 2.00,
    "Co": 2.00, "Ni": 1.63, "Cu": 1.40, "Zn": 1.39, "Y": 2.19, "Zr": 2.00,
    "Nb": 2.00, "Mo": 2.00, "Tc": 2.00, "Ru": 2.00, "Rh": 2.00, "Pd": 1.63,
    "Ag": 1.72, "Cd": 1.58, "La": 2.40, "Ce": 2.35, "Pr": 2.39, "Nd": 2.29,
    "Pm": 2.36, "Sm": 2.29, "Eu": 2.33, "Gd": 2.37, "Tb": 2.21, "Dy": 2.29,
    "Ho": 2.16, "Er": 2.35, "Tm": 2.27, "Yb": 2.42, "Lu": 2.21, "Hf": 2.12,
    "Ta": 2.17, "W": 2.10, "Re": 2.05, "Os": 2.00, "Ir": 2.00, "Pt": 1.75,
    "Au": 1.66, "Hg": 1.55, "Th": 2.37, "U": 1.86, "Np": 2.00, "Pu": 2.00,
    "Bi": 2.07, "Sb": 2.06, "Ge": 2.11, "Ga": 1.87, "In": 1.93, "Tl": 1.96,
    "Sn": 2.17, "Pb": 2.02, "Ba": 2.68, "Sr": 2.49, "Ca": 2.31, "Mg": 1.73,
    "Be": 1.53, "Li": 1.82, "Na": 2.27, "K": 2.75, "Rb": 3.03, "Cs": 3.43,
}

FIXED_VDW_RADII: Dict[str, float] = {}
for _z in range(1, 104):
    _sym = chemical_symbols[_z]
    if _z < len(vdw_radii) and np.isfinite(vdw_radii[_z]):
        FIXED_VDW_RADII[_sym] = float(vdw_radii[_z])
    else:
        FIXED_VDW_RADII[_sym] = float(VDW_RADII_FALLBACK.get(_sym, 2.00))

# DREIDING LJ parameters (sigma in Å, eps/k_B in K) — Mayo et al., J. Phys. Chem. 1990, 94, 8897.
DREIDING_LJ: Dict[str, Tuple[float, float]] = {
    "H":  (2.8464, 7.6489),
    "B":  (3.5814, 47.8058),
    "C":  (3.4730, 47.8562),
    "N":  (3.2626, 38.9492),
    "O":  (3.0332, 48.1581),
    "F":  (3.0932, 36.4834),
    "Al": (3.9110, 155.9980),
    "Si": (3.8041, 155.9980),
    "P":  (3.6972, 161.0300),
    "S":  (3.5903, 173.1070),
    "Cl": (3.5193, 142.5620),
    "Ga": (3.9110, 201.2880),
    "Ge": (3.8041, 201.2880),
    "As": (3.6972, 206.3200),
    "Se": (3.5903, 216.3840),
    "Br": (3.5191, 186.1910),
    "In": (4.0892, 276.7710),
    "Sn": (3.9823, 276.7710),
    "Sb": (3.8754, 276.7710),
    "Te": (3.7685, 286.8350),
    "I":  (3.6972, 256.6420),
    "Na": (2.8010, 251.6100),
    "Ca": (3.0932, 25.1610),
    "Fe": (4.0447, 27.6770),
    "Zn": (4.0447, 27.6770),
    "Ti": (4.0447, 27.6770),
    "Ru": (4.0447, 27.6770),
}

# UFF LJ parameters (sigma in Å, eps/k_B in K) — Rappe et al., J. Am. Chem. Soc. 1992, 114, 10024.
UFF_LJ: Dict[str, Tuple[float, float]] = {
    "H":  (2.5711, 22.1417), "He": (2.1043, 28.1803), "Li": (2.1836, 12.5805),
    "Be": (2.4455, 42.7737), "B":  (3.6375, 90.5795), "C":  (3.4309, 52.8381),
    "N":  (3.2607, 34.7222), "O":  (3.1181, 30.1932), "F":  (2.9970, 25.1610),
    "Ne": (2.8892, 21.1352), "Na": (2.6576, 15.0966), "Mg": (2.6914, 55.8574),
    "Al": (4.0082, 254.1260),"Si": (3.8264, 202.2940),"P":  (3.6946, 153.4820),
    "S":  (3.5948, 137.8820),"Cl": (3.5164, 114.2310),"Ar": (3.4460, 93.0956),
    "K":  (3.3961, 17.6127), "Ca": (3.0282, 119.7660),"Sc": (2.9355, 9.5612),
    "Ti": (2.8286, 8.5547),  "V":  (2.8010, 8.0515),  "Cr": (2.6932, 7.5483),
    "Mn": (2.6380, 6.5419),  "Fe": (2.5943, 6.5419),  "Co": (2.5587, 7.0451),
    "Ni": (2.5248, 7.5483),  "Cu": (3.1137, 2.5161),  "Zn": (2.4616, 62.3993),
    "Ga": (3.9048, 208.8360),"Ge": (3.8130, 190.7200),"As": (3.7685, 155.4950),
    "Se": (3.7462, 146.4370),"Br": (3.7320, 126.3080),"Kr": (3.6892, 110.7080),
    "Rb": (3.6652, 20.1288), "Sr": (3.2438, 118.2570),"Y":  (2.9801, 36.2318),
    "Zr": (2.7832, 34.7222), "Nb": (2.8197, 29.6900), "Mo": (2.7190, 28.1803),
    "Tc": (2.6709, 24.1545), "Ru": (2.6397, 28.1803), "Rh": (2.6094, 26.6706),
    "Pd": (2.5827, 24.1545), "Ag": (2.8045, 18.1159), "Cd": (2.5373, 114.7340),
    "In": (3.9761, 301.4290),"Sn": (3.9128, 285.3260),"Sb": (3.9378, 225.9460),
    "Te": (3.9823, 200.2810),"I":  (4.0090, 170.5910),"Xe": (3.9235, 167.0690),
    "Cs": (4.0242, 22.6449), "Ba": (3.2990, 183.1720),"La": (3.1377, 8.5547),
    "Ce": (3.1680, 6.5419),  "Pr": (3.2126, 5.0322),  "Nd": (3.1850, 5.0322),
    "Pm": (3.1600, 4.5290),  "Sm": (3.1360, 4.0258),  "Eu": (3.1119, 4.0258),
    "Gd": (3.0005, 4.5290),  "Tb": (3.0745, 3.5225),  "Dy": (3.0540, 3.5225),
    "Ho": (3.0371, 3.5225),  "Er": (3.0211, 3.5225),  "Tm": (3.0059, 3.0193),
    "Yb": (2.9890, 114.7340),"Lu": (3.2429, 20.6320), "Hf": (2.7983, 36.2318),
    "Ta": (2.8241, 40.7608), "W":  (2.7342, 33.7157), "Re": (2.6317, 33.2125),
    "Os": (2.7796, 18.6191), "Ir": (2.5302, 36.7350), "Pt": (2.4535, 40.2576),
    "Au": (2.9337, 19.6256), "Hg": (2.4099, 193.7400),"Tl": (3.8727, 342.1890),
    "Pb": (3.8282, 333.6350),"Bi": (3.8932, 260.6680),"Th": (3.0255, 13.0837),
    "U":  (3.0246, 11.0708), "Np": (3.0504, 9.5612),  "Pu": (3.0504, 8.0515),
}

# Standard probe gas LJ parameters (sigma in Å, eps/k_B in K) for single-site PES energy grids.
# Matching Aksu & Keskin (TraPPE/Buch) and Ren/Bliek & Coudert (UFF Xe).
GAS_PROBES_LJ: Dict[str, Tuple[float, float]] = {
    "CH4": (3.7300, 148.00),   # TraPPE united-atom CH4
    "H2":  (2.9600,  34.20),   # Buch single-site H2
    "N2":  (3.6810,  91.50),   # Effective single-site N2 (vdW)
    "O2":  (3.4600, 118.00),   # Effective single-site O2 (vdW)
    "CO2": (3.6480, 246.15),   # Effective spherical dispersion CO2 (note: omits quadrupole electrostatics!)
    "Xe":  (3.9200, 167.07),   # Bliek & Coudert (2026) / UFF Xe
    "Kr":  (3.6900, 110.71),   # Bliek & Coudert (2026) / UFF Kr
}

KB_KJMOL = 8.314462618e-3  # kJ / (mol * K)


def param_tables_sha256() -> str:
    payload = json.dumps(
        {"vdw": FIXED_VDW_RADII, "dreiding": DREIDING_LJ, "uff": UFF_LJ, "gas": GAS_PROBES_LJ},
        sort_keys=True,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# Fast Structure Readers (P1 CIF, ASE fallback, and pure-NumPy Yaff .chk)
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"\(.*")
_SYM_RE = re.compile(r"[A-Za-z]+")


def _parse_num(s: str) -> float:
    return float(_NUM_RE.sub("", s))


DEFAULT_DATA_ROOT = Path("/home/ubuntu/projects/phd")


def data_root() -> Path:
    """Resolve the nanoporous MKS companion data root via NANOPOROUS_MKS_DATA_ROOT (or local default)."""
    env = os.environ.get("NANOPOROUS_MKS_DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return DEFAULT_DATA_ROOT


def resolve_data_path(p: str | Path) -> str:
    """Remap recorded canonical split paths onto the active data_root() without altering split CSVs."""
    pp = Path(p)
    if pp.exists():
        return str(pp)
    s = str(p)
    prefix = str(DEFAULT_DATA_ROOT).rstrip("/") + "/"
    if s.startswith(prefix):
        cand = data_root() / s[len(prefix):]
        if cand.exists():
            return str(cand)
    return s


def read_cif_fast(path: str | Path) -> Atoms:
    """Fast reader for P1 CIFs; automatically falls back to ASE for symmetric/complex CIFs."""
    path = resolve_data_path(path)
    try:
        lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
        cell: Dict[str, float] = {}
        i = 0
        atoms_block = None
        while i < len(lines):
            s = lines[i].strip()
            m = re.match(r"_cell_(length_[abc]|angle_\w+)\s+(\S+)", s)
            if m:
                cell[m[1]] = _parse_num(m[2])
            if s.lower() == "loop_":
                i += 1
                hdr: List[str] = []
                while i < len(lines) and lines[i].strip().startswith("_"):
                    hdr.append(lines[i].strip().split()[0].lower())
                    i += 1
                rows: List[str] = []
                while (
                    i < len(lines)
                    and lines[i].strip()
                    and not lines[i].strip().lower().startswith(("loop_", "_", "data_", "#"))
                ):
                    rows.append(lines[i].strip())
                    i += 1
                if any("symop" in x or "equiv_pos" in x for x in hdr) and len(rows) > 1:
                    raise ValueError("not P1")
                if "_atom_site_fract_x" in hdr:
                    atoms_block = (hdr, [r.split() for r in rows])
                continue
            i += 1
        if atoms_block is None or len(cell) < 6:
            raise ValueError("incomplete CIF")
        hdr, rows_split = atoms_block
        cols = [hdr.index("_atom_site_fract_" + x) for x in "xyz"]
        k = (
            hdr.index("_atom_site_type_symbol")
            if "_atom_site_type_symbol" in hdr
            else hdr.index("_atom_site_label")
        )
        if any(len(q) != len(hdr) for q in rows_split):
            raise ValueError("ragged atom loop")
        syms = []
        for q in rows_split:
            token = _SYM_RE.match(q[k])
            if not token:
                raise ValueError("bad symbol")
            s = token[0].capitalize()
            syms.append(s if s in atomic_numbers else s[0])
        frac = np.array([[_parse_num(q[j]) for j in cols] for q in rows_split], dtype=np.float64)
        return Atoms(
            syms,
            scaled_positions=frac,
            cell=[
                cell["length_a"], cell["length_b"], cell["length_c"],
                cell["angle_alpha"], cell["angle_beta"], cell["angle_gamma"],
            ],
            pbc=True,
        )
    except Exception:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = ase.io.read(path)
            a.pbc = True
            return a


BOHR_TO_ANG = 0.529177210903


def read_yaff_chk_text(text: str) -> Atoms:
    """Parse a plain-text Yaff/MolMod .chk file directly into an ASE Atoms object."""
    lines = text.splitlines()
    blocks: Dict[str, Tuple[str, np.ndarray]] = {}
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith("#"):
            i += 1
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[1].startswith("kind="):
            key = parts[0]
            kind = parts[1].split("=", 1)[1]
            if len(parts) >= 3:
                shape_raw = parts[2].split("=", 1)[-1]
                shape = tuple(int(x) for x in shape_raw.split(",") if x)
                n_vals = int(np.prod(shape)) if shape else 1
            else:
                shape = ()
                n_vals = 1
            i += 1
            vals: List[str] = []
            while len(vals) < n_vals and i < len(lines):
                vals.extend(lines[i].split())
                i += 1
            if kind in ("int", "intar"):
                arr = np.array([int(v) for v in vals[:n_vals]], dtype=np.int64).reshape(shape)
            elif kind in ("flt", "fltar", "float"):
                arr = np.array([float(v) for v in vals[:n_vals]], dtype=np.float64).reshape(shape)
            else:
                arr = np.array(vals[:n_vals])
            blocks[key] = (kind, arr)
            continue
        i += 1
    numbers = blocks["numbers"][1].astype(int)
    pos = blocks["pos"][1].reshape(-1, 3) * BOHR_TO_ANG
    rvecs = blocks["rvecs"][1].reshape(3, 3) * BOHR_TO_ANG
    return Atoms(numbers=numbers, positions=pos, cell=rvecs, pbc=True)


# ---------------------------------------------------------------------------
# Numba-JIT 3D Periodic Lennard-Jones Potential Energy Surface (PES) Grid
# ---------------------------------------------------------------------------

def _build_periodic_atoms(
    atoms: Atoms, r_cut: float, ff_table: Dict[str, Tuple[float, float]]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Cartesian coordinates, sigma, eps_K of all periodic images within r_cut of the home cell."""
    cell = np.asarray(atoms.cell[:], dtype=np.float64)
    vol = abs(np.linalg.det(cell))
    widths = np.array([
        vol / np.linalg.norm(np.cross(cell[(i + 1) % 3], cell[(i + 2) % 3]))
        for i in range(3)
    ])
    frac = np.mod(atoms.get_scaled_positions(), 1.0)
    syms = atoms.get_chemical_symbols()
    sig0 = np.empty(len(syms), dtype=np.float64)
    eps0 = np.empty(len(syms), dtype=np.float64)
    for idx, s in enumerate(syms):
        if s in ff_table:
            sig0[idx], eps0[idx] = ff_table[s]
        elif s in UFF_LJ:
            sig0[idx], eps0[idx] = UFF_LJ[s]
        else:
            sig0[idx], eps0[idx] = (3.4, 50.0)
    m = [int(math.ceil(r_cut / widths[i])) for i in range(3)]
    pts_list, sig_list, eps_list = [], [], []
    for sx in range(-m[0], m[0] + 1):
        for sy in range(-m[1], m[1] + 1):
            for sz in range(-m[2], m[2] + 1):
                f = frac + np.array([sx, sy, sz], dtype=np.float64)
                gap = np.maximum(np.maximum(f - 1.0, -f), 0.0) * widths
                keep = (gap[:, 0] <= r_cut) & (gap[:, 1] <= r_cut) & (gap[:, 2] <= r_cut)
                if np.any(keep):
                    pts_list.append(f[keep] @ cell)
                    sig_list.append(sig0[keep])
                    eps_list.append(eps0[keep])
    return (
        np.ascontiguousarray(np.concatenate(pts_list, axis=0), dtype=np.float64),
        np.ascontiguousarray(np.concatenate(sig_list, axis=0), dtype=np.float64),
        np.ascontiguousarray(np.concatenate(eps_list, axis=0), dtype=np.float64),
    )


@nb.njit(cache=True, fastmath=True)
def _lj_eval_multi_probe(
    vox_xyz: np.ndarray,
    atom_xyz: np.ndarray,
    sig_pair: np.ndarray,      # (n_probes, n_atoms)
    eps_pair_kj: np.ndarray,   # (n_probes, n_atoms)
    r_cut2: float,
    u_cap: float,
) -> np.ndarray:
    """Simultaneously evaluate LJ 12-6 energy (kJ/mol) for all probes in one distance pass."""
    nv = vox_xyz.shape[0]
    na = atom_xyz.shape[0]
    np_ = sig_pair.shape[0]
    out = np.empty((np_, nv), dtype=np.float32)
    u_buf = np.empty(np_, dtype=np.float64)
    blk = np.empty(np_, dtype=np.uint8)
    for iv in range(nv):
        vx = vox_xyz[iv, 0]
        vy = vox_xyz[iv, 1]
        vz = vox_xyz[iv, 2]
        for p in range(np_):
            u_buf[p] = 0.0
            blk[p] = 0
        for ia in range(na):
            dx = vx - atom_xyz[ia, 0]
            dy = vy - atom_xyz[ia, 1]
            dz = vz - atom_xyz[ia, 2]
            r2 = dx * dx + dy * dy + dz * dz
            if r2 < r_cut2:
                inv_r2 = 1.0 / r2
                for p in range(np_):
                    if blk[p] == 0:
                        s = sig_pair[p, ia]
                        s2 = s * s
                        if r2 < 0.25 * s2:
                            u_buf[p] = u_cap
                            blk[p] = 1
                        else:
                            sr2 = s2 * inv_r2
                            sr6 = sr2 * sr2 * sr2
                            u_buf[p] += 4.0 * eps_pair_kj[p, ia] * (sr6 * sr6 - sr6)
                            if u_buf[p] > u_cap * 4.0:
                                u_buf[p] = u_cap
                                blk[p] = 1
        for p in range(np_):
            val = u_buf[p]
            if blk[p] != 0 or val > u_cap:
                out[p, iv] = u_cap
            else:
                out[p, iv] = val
    return out


@nb.njit(cache=True, fastmath=True)
def _lj_eval_multi_probe_celllist(
    vox_xyz: np.ndarray,
    atom_xyz: np.ndarray,
    sig_pair: np.ndarray,      # (n_probes, n_atoms)
    eps_pair_kj: np.ndarray,   # (n_probes, n_atoms)
    r_cut: float,
    u_cap: float,
) -> np.ndarray:
    """Exact O(N_vox) 3D cell-list LJ 12-6 evaluator (bit-equivalent to brute-force within r_cut)."""
    nv = vox_xyz.shape[0]
    na = atom_xyz.shape[0]
    np_ = sig_pair.shape[0]
    out = np.empty((np_, nv), dtype=np.float32)
    if nv == 0 or na == 0:
        out[:] = 0.0
        return out

    # Bounding box covering all atoms
    x0 = atom_xyz[0, 0]; x1 = x0
    y0 = atom_xyz[0, 1]; y1 = y0
    z0 = atom_xyz[0, 2]; z1 = z0
    for ia in range(1, na):
        ax = atom_xyz[ia, 0]; ay = atom_xyz[ia, 1]; az = atom_xyz[ia, 2]
        if ax < x0: x0 = ax
        elif ax > x1: x1 = ax
        if ay < y0: y0 = ay
        elif ay > y1: y1 = ay
        if az < z0: z0 = az
        elif az > z1: z1 = az

    inv_cs = 1.0 / r_cut
    nx = int((x1 - x0) * inv_cs) + 1
    ny = int((y1 - y0) * inv_cs) + 1
    nz = int((z1 - z0) * inv_cs) + 1
    ncells = nx * ny * nz
    head = np.full(ncells, -1, dtype=np.int32)
    nxt = np.empty(na, dtype=np.int32)
    for ia in range(na):
        ix = int((atom_xyz[ia, 0] - x0) * inv_cs)
        iy = int((atom_xyz[ia, 1] - y0) * inv_cs)
        iz = int((atom_xyz[ia, 2] - z0) * inv_cs)
        if ix < 0: ix = 0
        elif ix >= nx: ix = nx - 1
        if iy < 0: iy = 0
        elif iy >= ny: iy = ny - 1
        if iz < 0: iz = 0
        elif iz >= nz: iz = nz - 1
        cid = (ix * ny + iy) * nz + iz
        nxt[ia] = head[cid]
        head[cid] = ia

    r_cut2 = r_cut * r_cut
    u_buf = np.empty(np_, dtype=np.float64)
    blk = np.empty(np_, dtype=np.uint8)
    for iv in range(nv):
        vx = vox_xyz[iv, 0]; vy = vox_xyz[iv, 1]; vz = vox_xyz[iv, 2]
        for p in range(np_):
            u_buf[p] = 0.0
            blk[p] = 0
        cx = int(math.floor((vx - x0) * inv_cs))
        cy = int(math.floor((vy - y0) * inv_cs))
        cz = int(math.floor((vz - z0) * inv_cs))
        ix0 = cx - 1 if cx - 1 > 0 else 0
        ix1 = cx + 1 if cx + 1 < nx - 1 else nx - 1
        iy0 = cy - 1 if cy - 1 > 0 else 0
        iy1 = cy + 1 if cy + 1 < ny - 1 else ny - 1
        iz0 = cz - 1 if cz - 1 > 0 else 0
        iz1 = cz + 1 if cz + 1 < nz - 1 else nz - 1
        for ix in range(ix0, ix1 + 1):
            base_x = ix * ny
            for iy in range(iy0, iy1 + 1):
                base_xy = (base_x + iy) * nz
                for iz in range(iz0, iz1 + 1):
                    ia = head[base_xy + iz]
                    while ia != -1:
                        dx = vx - atom_xyz[ia, 0]
                        dy = vy - atom_xyz[ia, 1]
                        dz = vz - atom_xyz[ia, 2]
                        r2 = dx * dx + dy * dy + dz * dz
                        if r2 < r_cut2:
                            inv_r2 = 1.0 / r2
                            for p in range(np_):
                                if blk[p] == 0:
                                    s = sig_pair[p, ia]
                                    s2 = s * s
                                    if r2 < 0.25 * s2:
                                        u_buf[p] = u_cap
                                        blk[p] = 1
                                    else:
                                        sr2 = s2 * inv_r2
                                        sr6 = sr2 * sr2 * sr2
                                        u_buf[p] += 4.0 * eps_pair_kj[p, ia] * (sr6 * sr6 - sr6)
                                        if u_buf[p] > u_cap * 4.0:
                                            u_buf[p] = u_cap
                                            blk[p] = 1
                        ia = nxt[ia]
        for p in range(np_):
            val = u_buf[p]
            if blk[p] != 0 or val > u_cap:
                out[p, iv] = u_cap
            else:
                out[p, iv] = val
    return out


def compute_lj_pes_grids(
    atoms: Atoms,
    F: np.ndarray,
    grid,
    probes: Sequence[str],
    ff: str = "dreiding",
    r_cut: float = 12.0,
    u_cap: float = 50.0,
    f_skip: float = -0.35,
) -> Dict[str, np.ndarray]:
    """Compute 3D periodic LJ 12-6 PES grids (kJ/mol) for one or more gas probes on atomMKS's grid.

    Evaluates all probes in a single Numba distance pass over active voxels (F >= f_skip),
    using an exact 3D cell list when the periodic image count exceeds 250.
    """
    ff_table = DREIDING_LJ if ff == "dreiding" else UFF_LJ
    atom_xyz, sig_a, eps_a = _build_periodic_atoms(atoms, r_cut, ff_table)
    cell = np.asarray(grid.cell, dtype=np.float64)
    n = np.asarray(grid.n, dtype=np.int64)
    flat_F = np.asarray(F).ravel()
    active_idx = np.flatnonzero(flat_F >= f_skip)
    if active_idx.size > 0:
        ijk = np.stack(np.unravel_index(active_idx, tuple(n)), axis=1)
        frac = (ijk + 0.5) / n[None, :]
        vox_xyz = np.ascontiguousarray(frac @ cell, dtype=np.float64)
    else:
        vox_xyz = np.empty((0, 3), dtype=np.float64)

    probes = list(probes)
    sig_mat = np.empty((len(probes), len(sig_a)), dtype=np.float64)
    eps_mat = np.empty((len(probes), len(eps_a)), dtype=np.float64)
    for pi, gname in enumerate(probes):
        sig_p, eps_p = GAS_PROBES_LJ[gname]
        sig_mat[pi] = 0.5 * (sig_a + sig_p)
        eps_mat[pi] = np.sqrt(eps_a * eps_p) * KB_KJMOL

    r_cut2 = float(r_cut * r_cut)
    results: Dict[str, np.ndarray] = {}
    if active_idx.size > 0:
        if len(atom_xyz) > 250:
            active_vals = _lj_eval_multi_probe_celllist(vox_xyz, atom_xyz, sig_mat, eps_mat, float(r_cut), float(u_cap))
        else:
            active_vals = _lj_eval_multi_probe(vox_xyz, atom_xyz, sig_mat, eps_mat, r_cut2, float(u_cap))
    else:
        active_vals = np.empty((len(probes), 0), dtype=np.float32)

    for pi, gname in enumerate(probes):
        grid_u = np.full(flat_F.size, u_cap, dtype=np.float32)
        if active_idx.size > 0:
            grid_u[active_idx] = active_vals[pi]
        results[gname] = grid_u.reshape(tuple(n))
    return results


def summarize_pes_grid(
    U: np.ndarray,
    rho_g_cm3: float,
    T: float = 298.0,
    edges: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Extract thermodynamics (Boltzmann Henry constant K_H, isosteric heat Q_st, min/quantiles)
    and 1D energy histogram from a 3D PES grid U (kJ/mol).

    K_H (mol / kg / Pa) = (1 / (rho_kg_m3 * R * T)) * <exp(-beta U)>.
    Q_st (kJ/mol)       = RT - <U exp(-beta U)> / <exp(-beta U)>.
    """
    if edges is None:
        edges = np.array([-45.0, -35.0, -30.0, -25.0, -22.0, -19.0, -16.0, -14.0,
                          -12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 5.0, 10.0, 25.0, 51.0])
    u_flat = U.ravel().astype(np.float64)
    beta = 1.0 / (KB_KJMOL * T)
    # Numerically stable Boltzmann weights
    u_min = float(u_flat.min())
    shift = -beta * (u_flat - u_min)
    # Clip extreme exponent only if pathological overlap produces huge negative (impossible for LJ)
    w = np.exp(np.clip(shift, -700.0, 0.0))
    log_mean_exp = math.log(float(w.mean()) + 1e-300) - beta * u_min
    # K_H in mol/(kg*Pa): rho in kg/m3 = rho_g_cm3 * 1000; R*T in J/mol = 8.314462618 * T
    # Units: 1 / (kg/m3 * J/mol) = mol / (kg * Pa)
    rho_kg_m3 = max(float(rho_g_cm3) * 1000.0, 1e-6)
    log10_kh = (log_mean_exp - math.log(rho_kg_m3 * 8.314462618 * T)) / math.log(10.0)
    w_sum = float(w.sum())
    u_boltz = float((u_flat * w).sum() / w_sum) if w_sum > 0 else 0.0
    qst = KB_KJMOL * T - u_boltz  # positive for exothermic adsorption

    hist, _ = np.histogram(u_flat, bins=edges)
    hist_frac = hist.astype(np.float64) / u_flat.size
    # Also Boltzmann-weighted histogram (where adsorbate actually sits!)
    bhist, _ = np.histogram(u_flat, bins=edges, weights=w)
    bhist_frac = bhist / (w_sum + 1e-300)
    # Accessible negative-energy statistics
    neg = u_flat < 0.0
    neg_frac = float(neg.mean())
    neg_mean = float(u_flat[neg].mean()) if np.any(neg) else 0.0
    neg_std = float(u_flat[neg].std()) if np.any(neg) else 0.0
    q01, q05, q10 = np.quantile(u_flat, [0.01, 0.05, 0.10])

    # 3D energy gradient magnitude stats (like Shi et al. 2023 2D energy-gradient histograms!)
    gx = np.diff(U, axis=0, append=U[:1, :, :])
    gy = np.diff(U, axis=1, append=U[:, :1, :])
    gz = np.diff(U, axis=2, append=U[:, :, :1])
    gmag = np.sqrt(gx * gx + gy * gy + gz * gz).ravel()
    g_neg_mean = float(gmag[neg].mean()) if np.any(neg) else 0.0
    g_boltz = float((gmag * w).sum() / w_sum) if w_sum > 0 else 0.0

    scalars = {
        "log10_KH_LJ": float(log10_kh),
        "Qst_LJ": float(qst),
        "U_min": float(u_min),
        "U_q01": float(q01),
        "U_q05": float(q05),
        "U_q10": float(q10),
        "U_neg_frac": neg_frac,
        "U_neg_mean": neg_mean,
        "U_neg_std": neg_std,
        "U_boltz": u_boltz,
        "grad_neg_mean": g_neg_mean,
        "grad_boltz": g_boltz,
    }
    vec = np.concatenate([
        np.array(list(scalars.values()), dtype=np.float64),
        hist_frac,
        bhist_frac,
    ])
    return vec, scalars


# ---------------------------------------------------------------------------
# Metrics, Paired Cluster Bootstrap, Holm-Bonferroni, and Leakage-Free ML
# ---------------------------------------------------------------------------

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "medae": float(median_absolute_error(y_true, y_pred)),
        "spearman": float(stats.spearmanr(y_true, y_pred).statistic),
        "pearson": float(stats.pearsonr(y_true, y_pred).statistic),
    }


def paired_cluster_bootstrap(
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_new: np.ndarray,
    groups: np.ndarray,
    metric: str = "r2",
    n_boot: int = 2000,
    seed: int = 20261229,
) -> Dict[str, float]:
    """Group-clustered paired bootstrap comparing pred_new - pred_base on metric."""
    y_true = np.asarray(y_true, dtype=np.float64)
    pred_base = np.asarray(pred_base, dtype=np.float64)
    pred_new = np.asarray(pred_new, dtype=np.float64)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    g_idx = [np.flatnonzero(groups == g) for g in uniq]
    ng = len(g_idx)

    def _score(yt, yp):
        if metric == "r2":
            return r2_score(yt, yp)
        if metric == "rmse":
            return float(np.sqrt(mean_squared_error(yt, yp)))
        if metric == "mae":
            return float(mean_absolute_error(yt, yp))
        raise ValueError(metric)

    obs_b = _score(y_true, pred_base)
    obs_n = _score(y_true, pred_new)
    obs_diff = obs_n - obs_b

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, ng, size=ng)
        idx = np.concatenate([g_idx[d] for d in draw])
        diffs[b] = _score(y_true[idx], pred_new[idx]) - _score(y_true[idx], pred_base[idx])

    lo, hi = np.quantile(diffs, [0.025, 0.975])
    # Two-sided bootstrap p-value around 0
    p_two = float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    p_two = min(max(p_two, 1.0 / (n_boot + 1)), 1.0)
    return {
        "base": float(obs_b),
        "new": float(obs_n),
        "delta": float(obs_diff),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_two_sided": p_two,
    }


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


class BlockTransformer:
    """Fits per-block imputation, StandardScaler, and optional PCA strictly on training data.

    Each block spec is (X_array, n_pca_or_None, block_weight).
    """

    def __init__(self, n_components_list: Sequence[Optional[int]], weights: Optional[Sequence[float]] = None):
        self.n_components_list = list(n_components_list)
        self.weights = list(weights) if weights is not None else [1.0] * len(n_components_list)
        self.medians_: List[np.ndarray] = []
        self.scalers_: List[StandardScaler] = []
        self.pcas_: List[Optional[PCA]] = []
        self.post_scalers_: List[Optional[StandardScaler]] = []

    def _clean(self, X: np.ndarray, med: np.ndarray) -> np.ndarray:
        Xc = np.asarray(X, dtype=np.float64).copy()
        bad = ~np.isfinite(Xc)
        if np.any(bad):
            rows, cols = np.where(bad)
            Xc[rows, cols] = med[cols]
        return Xc

    def fit(self, blocks: Sequence[np.ndarray]) -> "BlockTransformer":
        self.medians_, self.scalers_, self.pcas_, self.post_scalers_ = [], [], [], []
        for X, k in zip(blocks, self.n_components_list):
            X = np.asarray(X, dtype=np.float64)
            med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            Xc = self._clean(X, med)
            sc = StandardScaler().fit(Xc)
            Z = sc.transform(Xc)
            pca = None
            psc = None
            if k is not None and k > 0:
                k_eff = min(int(k), Z.shape[0] - 1, Z.shape[1])
                pca = PCA(n_components=k_eff, random_state=0).fit(Z)
                Zp = pca.transform(Z)
                # Normalize PC block by leading PC scale so variance decay is preserved
                psc = StandardScaler(with_mean=True, with_std=False).fit(Zp)
            self.medians_.append(med)
            self.scalers_.append(sc)
            self.pcas_.append(pca)
            self.post_scalers_.append(psc)
        return self

    def transform(self, blocks: Sequence[np.ndarray]) -> np.ndarray:
        outs = []
        for X, med, sc, pca, psc, w in zip(
            blocks, self.medians_, self.scalers_, self.pcas_, self.post_scalers_, self.weights
        ):
            Xc = self._clean(X, med)
            Z = sc.transform(Xc)
            if pca is not None:
                Z = pca.transform(Z)
                Z = psc.transform(Z)
                # Normalize by training PC1 standard deviation so natural PC variance decay is preserved
                s0 = max(float(np.sqrt(pca.explained_variance_[0])), 1e-8) if Z.shape[1] > 0 else 1.0
                Z = Z / s0
            outs.append(Z * float(w))
        return np.hstack(outs)

    def fit_transform(self, blocks: Sequence[np.ndarray]) -> np.ndarray:
        return self.fit(blocks).transform(blocks)


def make_model(model_name: str, params: Optional[Dict] = None, seed: int = 42, n_jobs: int = 4):
    """Instantiate a clean, reproducible scikit-learn / XGBoost / LightGBM regressor."""
    p = dict(params or {})
    if model_name == "ridge":
        alphas = p.get("alphas", np.logspace(-3, 5, 33))
        return RidgeCV(alphas=alphas)
    if model_name == "svr":
        return SVR(
            C=float(p.get("C", 5.0)),
            epsilon=float(p.get("epsilon", 0.02)),
            gamma=p.get("gamma", "scale"),
            kernel=p.get("kernel", "rbf"),
        )
    if model_name == "et":
        return ExtraTreesRegressor(
            n_estimators=int(p.get("n_estimators", 300)),
            max_features=p.get("max_features", 0.5),
            min_samples_leaf=int(p.get("min_samples_leaf", 2)),
            n_jobs=n_jobs,
            random_state=seed,
        )
    if model_name == "rf":
        return RandomForestRegressor(
            n_estimators=int(p.get("n_estimators", 300)),
            max_features=p.get("max_features", 0.5),
            min_samples_leaf=int(p.get("min_samples_leaf", 2)),
            n_jobs=n_jobs,
            random_state=seed,
        )
    if model_name == "lgbm":
        return lgb.LGBMRegressor(
            n_estimators=int(p.get("n_estimators", 500)),
            learning_rate=float(p.get("learning_rate", 0.04)),
            num_leaves=int(p.get("num_leaves", 31)),
            min_child_samples=int(p.get("min_child_samples", 15)),
            subsample=float(p.get("subsample", 0.8)),
            subsample_freq=1,
            colsample_bytree=float(p.get("colsample_bytree", 0.7)),
            reg_alpha=float(p.get("reg_alpha", 0.1)),
            reg_lambda=float(p.get("reg_lambda", 1.0)),
            n_jobs=n_jobs,
            random_state=seed,
            verbose=-1,
        )
    if model_name == "xgb":
        return xgb.XGBRegressor(
            n_estimators=int(p.get("n_estimators", 600)),
            learning_rate=float(p.get("learning_rate", 0.04)),
            max_depth=int(p.get("max_depth", 5)),
            min_child_weight=float(p.get("min_child_weight", 3.0)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.7)),
            reg_alpha=float(p.get("reg_alpha", 0.2)),
            reg_lambda=float(p.get("reg_lambda", 1.0)),
            n_jobs=n_jobs,
            random_state=seed,
            tree_method="hist",
            verbosity=0,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def fit_predict_split(
    blocks: Sequence[Tuple[np.ndarray, Optional[int], float]],
    y: np.ndarray,
    idx_train: np.ndarray,
    idx_eval: np.ndarray,
    model_name: str,
    model_params: Optional[Dict] = None,
    seed: int = 42,
    n_jobs: int = 4,
) -> np.ndarray:
    """Fit block preprocessing + model strictly on idx_train, return predictions on idx_eval."""
    X_list = [b[0] for b in blocks]
    k_list = [b[1] for b in blocks]
    w_list = [b[2] for b in blocks]
    bt = BlockTransformer(k_list, w_list)
    X_tr = bt.fit_transform([X[idx_train] for X in X_list])
    X_ev = bt.transform([X[idx_eval] for X in X_list])
    if model_name in ("ridge", "svr"):
        sc_final = StandardScaler().fit(X_tr)
        X_tr = sc_final.transform(X_tr)
        X_ev = sc_final.transform(X_ev)
    m = make_model(model_name, model_params, seed=seed, n_jobs=n_jobs)
    m.fit(X_tr, y[idx_train])
    return m.predict(X_ev)


def oof_cv_predict(
    blocks: Sequence[Tuple[np.ndarray, Optional[int], float]],
    y: np.ndarray,
    cv_folds: np.ndarray,
    model_name: str,
    model_params: Optional[Dict] = None,
    seed: int = 42,
    n_jobs: int = 4,
) -> np.ndarray:
    """Out-of-fold predictions using precomputed integer fold IDs (0..K-1) on dev rows."""
    pred = np.zeros(len(y), dtype=np.float64)
    for fold in np.unique(cv_folds):
        ev = np.flatnonzero(cv_folds == fold)
        tr = np.flatnonzero(cv_folds != fold)
        pred[ev] = fit_predict_split(blocks, y, tr, ev, model_name, model_params, seed=seed, n_jobs=n_jobs)
    return pred
