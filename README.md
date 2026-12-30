# atomMKS

atomMKS measures the pores of nanoporous crystals such as zeolites, and of slabs cut from them. Give it a structure
with any cell shape and it returns:

- the largest sphere that fits inside (LCD, included-sphere diameter);
- the largest sphere that can pass through, along each axis (PLD, free-sphere diameter);
- the share of the cell a probe can reach;
- the widest channel: its radius profile and tortuosity;
- volume fraction, surface area and two-point statistics of the pore space, through separate functions.

| DDR framework | Pore space open to a 1.5 Å probe |
|---|---|
| ![DDR structure](./images/DDR_structure.gif) | ![Pore space accessible to a 1.5 Å probe](./images/DDR_pore_cleaned.gif) |

## Install

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). From the root of the repository:

```
uv sync
uv run pytest
```

`uv run pytest` runs the fast tests. The long validation runs are separate: `uv run pytest -m slow`.

A few tests need structures that are not in this repository. Without them, most are skipped and one,
`test_TP5_supercell_by_tiling`, fails on purpose, so that a missing check is not mistaken for a pass.

Without uv, use an editable install: `pip install -e .`. A normal `pip install .` leaves out the `config/` folder,
and `describe()` then fails because it cannot find its settings.

## Use

```python
from ase.io import read
from atommks.descriptors import describe

atoms = read("datasets/iza_zeolites/DDR.cif")
d = describe(atoms, kind="bulk")

d["lcd"]                             # 7.6043   largest included sphere (Å)
d["pld_a"], d["pld_b"], d["pld_c"]   # 3.58572, 3.58572, 2.57107   free sphere along a, b, c (Å)
d["best_axis"]                       # "a"
d["channel"]["tortuosity"]           # 1.1339
d["accessible_fraction"]["1.5"]      # 0.077292   share of the cell open to a 1.5 Å probe
d["flags"]                           # []   anything listed here makes a value suspect
```

- **Slabs:** use `kind="slab"`. The slab must lie in the plane of a and b, with the vacuum along c. The results are
  then `lcd_slab`, `pld_through` (the free sphere through the slab) and `thickness`.
- **No channel** is reported as `None`, never as a number.
- **All output keys** are listed at the top of [descriptors.py](atommks/descriptors.py).

Volume fraction and surface area come from the distance field directly:

```python
from atommks.geometry import distance_field
from atommks.measures import surface_area, volume_fraction

F, grid = distance_field(atoms, h=0.1)
volume_fraction(F, 0.0)   # 0.603   share of the cell outside the atoms
surface_area(F, 0.0)      # 0.563   Å² per Å³
```

## Settings and limits

The defaults are in [config/ch4_validation.toml](config/ch4_validation.toml). To change them, copy the file, edit the
copy and pass it in:

```python
from atommks import ch4_config

cfg = ch4_config.load("my_settings.toml")
d = describe(atoms, cfg=cfg)
```

- **Elements.** Only Si, O (1.35 Å) and H (1.20 Å) have radii. Any other element raises a `KeyError`; add it to
  `radii_A`.
- **Very wide pores.** Distances are searched up to `r_cut_A` (12 Å), so by default no diameter above 21.3 Å can be
  measured. `describe()` adds a flag starting with `r_cut:` when a structure reaches this limit. The diameters equal to
  the limit are then lower bounds; raise `r_cut_A` and run again.
- **Grid spacing.** The default is 0.1 Å. Keep it for structures other than zeolites: at 0.2 Å, some metal-organic
  frameworks came out up to 0.15 Å too narrow.

## How it works

Everything is read from one periodic distance field: at each grid point, the distance to the nearest atom surface.

| Module | What it does |
|---|---|
| [geometry.py](atommks/geometry.py) | Distance field for any cell shape; largest included sphere |
| [percolation.py](atommks/percolation.py) | Tests whether a pore really runs through the periodic crystal |
| [bottleneck.py](atommks/bottleneck.py) | Free-sphere diameters, solved exactly at each window instead of read off the grid |
| [channel.py](atommks/channel.py) | Widest channel: path, radius profile, tortuosity |
| [slab.py](atommks/slab.py) | Finds the slab and its vacuum; through-slab diameter |
| [descriptors.py](atommks/descriptors.py) | `describe()`, which runs all of the above |
| [measures.py](atommks/measures.py) | Volume fraction, surface area, accessible surface area |
| [twopoint.py](atommks/twopoint.py) | Two-point statistics of the pore space |

**Validation.** On the 231 zeolite frameworks in `datasets/iza_zeolites`, the free-sphere diameters agree with
[Zeo++](http://www.zeoplusplus.org/) 0.3 within 0.15 Å on all 693 axes, and within 0.01 Å on 687 of them (0.1 Å grid,
same radii). The refinement method was developed on these same frameworks.

The scripts in `scripts/ch4/` produced the validation and analysis runs. They are kept as a record: most of them read
data that is not in this repository.

## Nanoporous MKS benchmark studies

Four end-to-end structure–property studies evaluating `atomMKS` two-point statistics, 3D Lennard-Jones potential energy
surfaces, and periodic winding-vector PES percolation across 8,805 COFs, MOFs, and 2D nanoporous graphene slabs live in
[studies/nanoporous_mks/](studies/nanoporous_mks/) (full illustrated report in
[studies/nanoporous_mks/REPORT.md](studies/nanoporous_mks/REPORT.md), executed notebooks in
`studies/nanoporous_mks/notebooks/`).

## The 2024 version

`porosity.py`, `grid_generator.py` and `helpers.py` are the original code, kept unchanged so that old and new results
can be compared. **Don't use them for new work.** They assume a box-shaped cell, and they have two known faults: a fully
blocked structure is given a pore diameter of about 1 Å, and a fully open one is reported as not connected.

Their command-line scripts still start with the extra packages installed:

```
uv run --extra legacy --with click python scripts/gen_gridStructures.py --help
uv run --extra legacy --with click python scripts/gen_poreMetrics.py --help
```

The [tutorial notebook](./tutorial/tutorial_atomMKS.ipynb), the database service (`apps/`, `Dockerfile`) and the web
interface (`ui_service/`) also belong to that version. The Docker image no longer builds from the current code, because it
uses Python 3.10. Commit `02f2c51` is the last one before the rewrite.

## Contact and licence

Questions and issues: [apaar92@gmail.com](mailto:apaar92@gmail.com). Released under the [MIT licence](LICENSE).
