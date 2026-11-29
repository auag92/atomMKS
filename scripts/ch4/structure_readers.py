"""Readers and input lists for the Chapter 4 descriptor runs (queue A3; imported as a sibling module).

Datasets (all paths under the workspace):
  iza    data/raw/iza_bulk_structures/<FW>.cif                     231, ASE (symmetry applied)
  slabs  data/raw/slabs_likely_min_energy/*.cif                    845, ASE (P1 slab cells)
  relaxed data/raw/relaxed_bulk_structures/zz_<FW>ff.cif           217, ASE (P1): the force-field-relaxed parents
                                                                   the slabs were cut from (queue A4, spec §6.3b);
                                                                   ID = the framework code <FW>
  wang   data/derived/wang_structures_v1/Zeolites/*.cif            4,194: 4,146 hypothetical (PCOD format,
                                                                   one pymatgen P1 file) + 48 IZA codes (ASE)
  pcod   data/raw/pcod_structures/<number>.cif, the 2,932 IDs with a Simon methane label
                                                                   (data/derived/zeoscreen_labels_v1/labels_pcod.csv)

PCOD files: ASE rejects their space-group names, so `read_pcod` applies the symmetry operations listed in
each file to the asymmetric-unit sites and drops duplicates within 1e-3 in fractional coordinates (spec
§6.3). It is a port of zeoscreen.structures.read_pcod (B1), with the same explicit operation parser
(no eval of file text) and the same constants, so the two give the same structures; atomMKS does not
depend on zeoscreen. Checks recorded per structure: atom count against 3 Z (the file's Z), O = 2 Si,
and, for PCOD, the density against the label file (Simon et al.) and for Wang against B1b's checks.
"""

import csv
import functools
import re
import warnings
from fractions import Fraction
from pathlib import Path

import ase
import ase.io
import numpy as np
from ase.geometry import cellpar_to_cell

import provenance

W = provenance.WORKSPACE
IZA_DIR = W / "data" / "raw" / "iza_bulk_structures"
SLAB_DIR = W / "data" / "raw" / "slabs_likely_min_energy"
RELAXED_DIR = W / "data" / "raw" / "relaxed_bulk_structures"
WANG_DIR = W / "data" / "derived" / "wang_structures_v1" / "Zeolites"
WANG_CHECKS = W / "data" / "derived" / "wang_structures_v1" / "structure_checks.csv"
PCOD_DIR = W / "data" / "raw" / "pcod_structures"
PCOD_LABELS = W / "data" / "derived" / "zeoscreen_labels_v1" / "labels_pcod.csv"

CELL_KEYS = ("_cell_length_a", "_cell_length_b", "_cell_length_c", "_cell_angle_alpha", "_cell_angle_beta",
             "_cell_angle_gamma")
ATOMIC_MASS = {"Si": 28.085, "O": 15.999}  # as zeoscreen.structures (ASE 3.30 values)
AMU_PER_A3_TO_KG_PER_M3 = 1.66054e3
DUP_TOL = 1e-3
_TERM = re.compile(r"([+-]?)(\d+(?:\.\d+)?(?:/\d+)?|[xyz])")


def parse_symop(op):
    """'-x+1/2,y,-z' -> (R, t) with q = R p + t. Raises ValueError on anything else."""
    parts = op.strip().strip("'\"").lower().replace(" ", "").split(",")
    if len(parts) != 3:
        raise ValueError(f"bad symmetry operation {op!r}")
    R, t = np.zeros((3, 3)), np.zeros(3)
    for row, expr in enumerate(parts):
        pos = 0
        for m in _TERM.finditer(expr):
            if m.start() != pos:
                raise ValueError(f"bad symmetry operation {op!r}")
            pos = m.end()
            sign = -1.0 if m.group(1) == "-" else 1.0
            tok = m.group(2)
            if tok in "xyz":
                R[row, "xyz".index(tok)] += sign
            else:
                t[row] += sign * float(Fraction(tok))
        if pos != len(expr) or not expr:
            raise ValueError(f"bad symmetry operation {op!r}")
    return R, t


def _wrapped_close(q, others, tol):
    return any(np.all(np.abs((q - s + 0.5) % 1.0 - 0.5) < tol) for s in others)


def read_pcod(path):
    """A PCOD/ZEFSAII CIF: cell, Z, explicit symmetry operations and sites. Returns (atoms, meta)."""
    lines = [ln.strip() for ln in Path(path).read_text().splitlines()]
    par = {}
    for ln in lines:
        for k in CELL_KEYS:
            if ln.startswith(k + " ") or ln == k:
                par[k] = float(ln.split()[1])
    cellpar = [par[k] for k in CELL_KEYS]
    z = next(int(ln.split()[1]) for ln in lines if ln.startswith("_cell_formula_units_Z"))
    i = lines.index("_space_group_symop_operation_xyz") + 1
    ops = []
    while i < len(lines) and lines[i] and not lines[i].startswith(("loop_", "_")):
        ops.append(parse_symop(lines[i]))
        i += 1
    j = lines.index("_atom_site_fract_z")
    h0 = j
    while h0 > 0 and lines[h0 - 1].startswith("_atom_site"):
        h0 -= 1
    header = lines[h0:j + 1]  # the atom-site loop's column names, in order
    while j + 1 < len(lines) and lines[j + 1].startswith("_atom_site"):
        j += 1
        header.append(lines[j])
    col = {name: k for k, name in enumerate(header)}
    el_col = col.get("_atom_site_type_symbol", col.get("_atom_site_label"))
    xyz_cols = [col["_atom_site_fract_x"], col["_atom_site_fract_y"], col["_atom_site_fract_z"]]
    j += 1
    sites = []
    while j < len(lines) and lines[j] and not lines[j].startswith(("loop_", "_", "#")):
        tok = lines[j].split()
        el = re.match(r"[A-Z][a-z]?", tok[el_col]).group(0)
        sites.append((el, np.array([float(tok[k].split("(")[0]) for k in xyz_cols])))
        j += 1
    if not ops or not sites:
        raise ValueError(f"{Path(path).name}: no symmetry operations or no sites")
    symbols, frac = [], []
    for el, p in sites:
        seen = []
        for R, t in ops:
            q = (R @ p + t) % 1.0
            if not _wrapped_close(q, seen, DUP_TOL):
                seen.append(q)
        symbols += [el] * len(seen)
        frac += seen
    atoms = ase.Atoms(symbols, scaled_positions=np.array(frac) % 1.0, cell=cellpar_to_cell(cellpar), pbc=True)
    return atoms, {"reader": "read_pcod", "z_file": z, "n_symops": len(ops), "n_sites": len(sites)}


def read_ase(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # ASE: "crystal system ... is not interpreted"
        atoms = ase.io.read(path)
    atoms.pbc = True
    return atoms, {"reader": "ase"}


def density(atoms):
    """kg/m^3, Si and O only (zeoscreen's constants)."""
    mass = sum(ATOMIC_MASS[s] for s in atoms.get_chemical_symbols())
    return mass * AMU_PER_A3_TO_KG_PER_M3 / abs(np.linalg.det(np.asarray(atoms.cell[:], float)))


def composition_checks(atoms, meta):
    sym = atoms.get_chemical_symbols()
    n_si, n_o = sym.count("Si"), sym.count("O")
    out = {"n_atoms": len(sym), "n_si": n_si, "n_o": n_o, "other_elements": sorted(set(sym) - {"Si", "O"}),
           "o_eq_2si": n_o == 2 * n_si}
    if "z_file" in meta:
        out["count_eq_3z"] = len(sym) == 3 * meta["z_file"]
    return out


# --- input lists: (id, path, reader) -----------------------------------------------------------------

def list_iza():
    return [(p.stem, p, "ase") for p in sorted(IZA_DIR.glob("*.cif"))]


def list_slabs():
    return [(p.stem, p, "ase") for p in sorted(SLAB_DIR.glob("*.cif"))]


def list_relaxed():
    """The 217 relaxed parents; ID = framework code (zz_ABWff.cif -> ABW), as in the slab file names."""
    out = []
    for p in sorted(RELAXED_DIR.glob("zz_*ff.cif")):
        out.append((p.stem[3:-2], p, "ase"))
    return out


def list_wang():
    """Workspace IDs as in zeoscreen.diffusion.label_id: 'h' + number, or the lower-case IZA code."""
    out = []
    for p in sorted(WANG_DIR.glob("*.cif")):
        if p.stem.isdigit():
            text = p.read_text()
            out.append((f"h{p.stem}", p, "read_pcod" if "_space_group_symop_operation_xyz" in text else "ase"))
        else:
            out.append((p.stem.lower(), p, "ase"))
    return out


def list_pcod():
    with open(PCOD_LABELS) as f:
        ids = [r["id"] for r in csv.DictReader(f)]
    return [(i, PCOD_DIR / f"{i[1:]}.cif", "read_pcod") for i in ids]


LISTS = {"iza": list_iza, "slabs": list_slabs, "wang": list_wang, "pcod": list_pcod, "relaxed": list_relaxed}


def read(path, reader):
    return read_pcod(path) if reader == "read_pcod" else read_ase(path)


@functools.cache
def pcod_label_density():
    with open(PCOD_LABELS) as f:
        return {r["id"]: float(r["density_kg_m3"]) for r in csv.DictReader(f)}


@functools.cache
def wang_checks():
    """B1b's per-structure checks (n_atoms, density, structure_ok), keyed by workspace ID."""
    with open(WANG_CHECKS) as f:
        return {r["id"]: r for r in csv.DictReader(f)}
