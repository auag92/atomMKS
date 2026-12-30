"""Queue A3 (Ch4 spec §6.3): describe() for the 2,932 labelled PCOD hypothetical zeolites (data/raw/pcod_structures/), for the Chapter 5 uptake contrast.

Run from code/atomMKS (background, logged, resumable):
    uv run python scripts/ch4/descriptors_pcod.py [OUT] [--procs=6] [--busy-procs=3] [--sample=N --seed=S] ["--only=ID;ID"]
Default OUT: <workspace>/data/derived/pcod_descriptors_v1 (refuses a dirty tree).
Everything else: descriptor_run.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import descriptor_run  # noqa: E402

NOTES = """
- **Inputs:** the 2,932 IDs of `data/derived/zeoscreen_labels_v1/labels_pcod.csv` (structures with a Simon methane label), `data/raw/pcod_structures/<number>.cif`, read with `read_pcod` (spec §6.3: ASE rejects the space-group names; the symmetry operations listed in each file are applied).
- **Checks** (`checks` in each JSON, spec §6.3): atom count against 3 Z (`count_eq_3z`) and density against the label file (`density_ok`: within 0.1%). When the readers were tested, all 2,932 densities agreed within 0.1% and two files have Z at half the true value (`h8184719`, `h8190353`; B1 found both): they are kept, because their densities match Simon's, so his simulations used the same cells.
- **Keys** (spec §4.5): see the docstring of `code/atomMKS/atommks/descriptors.py`. Diameters in Å; `None`/`null` = no channel. `distance_histogram` is the histogram of 2F over voxels with F > 0, **not** a pore-size distribution (spec §3). Profiles (`channel.profile`) are radii F in Å at `channel.spacing` (0.1 Å) of arc length.
- **Refined diameters:** LCD and PLD_i are refined off the grid (queue A1b; `pld_grid` keeps the grid-only values from the same field).
- **Channel** (spec §4.4, `atommks/channel.py`): along `best_axis`. For bulk, a closed loop one period long, not the spec's open segment (whose length is not one period in tilted cells); arc length after a light smoothing of the voxel path (the 26-neighbour staircase overstates a straight channel's length by up to 18% in skewed cells). `winding_vector` is the lattice vector (input basis) the loop advances by; `off_axis` is true when it is not a single cell axis; `tortuosity` = length / |winding vector| (= the spec's length / |a_i| for on-axis channels, which is kept as `tortuosity_axis`). If the channel's period has no component +-1 along the best axis, the profile is taken along another axis with the same PLD (`extraction_axis`) or the crystal is re-celled along it (`recelled`). `check_ok`: |2 min(profile) - PLD| <= 2h.
- **CPU times** are per structure, one thread, from `time.process_time()`, on a shared 8-core machine; see run.log for wall times and the worker count used."""

if __name__ == "__main__":
    descriptor_run.main("pcod", NOTES)
