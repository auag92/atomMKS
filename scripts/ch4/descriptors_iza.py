"""Queue A3 (Ch4 spec §6.3): describe() for the 231 IZA frameworks (data/raw/iza_bulk_structures/).

Run from code/atomMKS (background, logged, resumable):
    uv run python scripts/ch4/descriptors_iza.py [OUT] [--procs=6] [--busy-procs=3] [--sample=N --seed=S] ["--only=ID;ID"]
Default OUT: <workspace>/data/derived/iza_descriptors_v1 (refuses a dirty tree).
Everything else: descriptor_run.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import descriptor_run  # noqa: E402

NOTES = """
- **Inputs:** `data/raw/iza_bulk_structures/` (231 CIFs, identical to `code/atomMKS/datasets/iza_zeolites/`), read with ASE (symmetry applied; A2 checked the P1 round trip and atom counts). RON contains H (radius 1.20 Å).
- **Keys** (spec §4.5): see the docstring of `code/atomMKS/atommks/descriptors.py`. Diameters in Å; `None`/`null` = no channel. `distance_histogram` is the histogram of 2F over voxels with F > 0, **not** a pore-size distribution (spec §3). Profiles (`channel.profile`) are radii F in Å at `channel.spacing` (0.1 Å) of arc length.
- **Refined diameters:** LCD and PLD_i are refined off the grid (queue A1b; `pld_grid` keeps the grid-only values from the same field).
- **Channel** (spec §4.4, `atommks/channel.py`): along `best_axis`. For bulk, a closed loop one period long, not the spec's open segment (whose length is not one period in tilted cells); arc length after a light smoothing of the voxel path (the 26-neighbour staircase overstates a straight channel's length by up to 18% in skewed cells). `winding_vector` is the lattice vector (input basis) the loop advances by; `off_axis` is true when it is not a single cell axis; `tortuosity` = length / |winding vector| (= the spec's length / |a_i| for on-axis channels, which is kept as `tortuosity_axis`). If the channel's period has no component +-1 along the best axis, the profile is taken along another axis with the same PLD (`extraction_axis`) or the crystal is re-celled along it (`recelled`). `check_ok`: |2 min(profile) - PLD| <= 2h.
- **CPU times** are per structure, one thread, from `time.process_time()`, on a shared 8-core machine; see run.log for wall times and the worker count used."""

if __name__ == "__main__":
    descriptor_run.main("iza", NOTES)
