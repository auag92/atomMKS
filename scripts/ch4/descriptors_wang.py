"""Queue A3 (Ch4 spec §6.3): describe() for the 4,194 structures of Wang et al. 2026 (data/derived/wang_structures_v1/), for A5 (E-transport) and B3.

Run from code/atomMKS (background, logged, resumable):
    uv run python scripts/ch4/descriptors_wang.py [OUT] [--procs=6] [--busy-procs=3] [--sample=N --seed=S] ["--only=ID;ID"]
Default OUT: <workspace>/data/derived/wang_descriptors_v1 (refuses a dirty tree).
Everything else: descriptor_run.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import descriptor_run  # noqa: E402

NOTES = """
- **Inputs:** `data/derived/wang_structures_v1/Zeolites/` (B1b's extraction). 4,145 PCOD-format files read with `read_pcod` (symmetry operations applied, duplicates within 1e-3 dropped), `8212223.cif` (pymatgen P1) and the 48 IZA-code files with ASE. IDs as in `zeoscreen.diffusion.label_id` (`h` + number; IZA codes in lower case).
- **Checks** (`checks` in each JSON): atom count and composition, and the atom count against B1b's `structure_checks.csv` (`matches_b1b`; all 4,194 matched when the readers were tested). `8184719` has a wrong Z in its file (192 atoms, Z = 32): kept, as in B1b. IZA rows GON, NPO, PAR (FD 6-18% off the table's FDSi) and the interrupted frameworks CHI, PAR, RON, SSO are described as read; see `wang_structures_v1/README.md`.
- **Spec §6.7:** the channel profile is along the axis with the largest PLD_i. B1b found 135 of these channels (3.3%) along a cell diagonal on its energy grid; here they appear as `off_axis` true, with the profile one full period of the diagonal channel.
- **Keys** (spec §4.5): see the docstring of `code/atomMKS/atommks/descriptors.py`. Diameters in Å; `None`/`null` = no channel. `distance_histogram` is the histogram of 2F over voxels with F > 0, **not** a pore-size distribution (spec §3). Profiles (`channel.profile`) are radii F in Å at `channel.spacing` (0.1 Å) of arc length.
- **Refined diameters:** LCD and PLD_i are refined off the grid (queue A1b; `pld_grid` keeps the grid-only values from the same field).
- **Channel** (spec §4.4, `atommks/channel.py`): along `best_axis`. For bulk, a closed loop one period long, not the spec's open segment (whose length is not one period in tilted cells); arc length after a light smoothing of the voxel path (the 26-neighbour staircase overstates a straight channel's length by up to 18% in skewed cells). `winding_vector` is the lattice vector (input basis) the loop advances by; `off_axis` is true when it is not a single cell axis; `tortuosity` = length / |winding vector| (= the spec's length / |a_i| for on-axis channels, which is kept as `tortuosity_axis`). If the channel's period has no component +-1 along the best axis, the profile is taken along another axis with the same PLD (`extraction_axis`) or the crystal is re-celled along it (`recelled`). `check_ok`: |2 min(profile) - PLD| <= 2h.
- **CPU times** are per structure, one thread, from `time.process_time()`, on a shared 8-core machine; see run.log for wall times and the worker count used."""

if __name__ == "__main__":
    descriptor_run.main("wang", NOTES)
