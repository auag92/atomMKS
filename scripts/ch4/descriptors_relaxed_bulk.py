"""Queue A4 (Ch4 spec §6.3b, step 1): describe(kind="bulk") for the 217 relaxed parents of the slabs
(data/raw/relaxed_bulk_structures/zz_<FW>ff.cif). These are the parents for Table S3.

Run from code/atomMKS (background, logged, resumable):
    uv run python scripts/ch4/descriptors_relaxed_bulk.py [OUT] [--procs=3] [--busy-procs=3] ["--only=ID;ID"]
Default OUT: <workspace>/data/derived/relaxed_bulk_descriptors_v1 (refuses a dirty tree).
Everything else: descriptor_run.py (IDs are framework codes, e.g. ABW).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import descriptor_run  # noqa: E402

NOTES = """
- **Inputs:** `data/raw/relaxed_bulk_structures/` (217 CIFs `zz_<FW>ff.cif`, pymatgen P1, Si and O only), copied byte-identical from `archive/…/pore-analytics/structures/relaxed-bulk-structures/` (see `data/README.md`). These are the force-field-relaxed frameworks the 845 slabs were cut from (spec §6.3b), not the idealised IZA files. Read with ASE. ID = framework code.
- **Settings:** identical to `iza_descriptors_v1` (same `describe(kind="bulk")`, same config); see that README for the keys, the refinement and the channel definition. Diameters in Å; `None`/`null` = no channel along that axis. `pld_i` is the largest sphere on a path whose winding vector has a non-zero i component (spec §3, §4.2).
- **Use:** Table S3 of `data/derived/slab_results_v1/` compares each axis-cut slab's `pld_through` with the parent's `pld_<axis>`.
- **CPU times** are per structure, one thread, from `time.process_time()`, on a shared 8-core machine (A5 ran at the same time); see run.log for wall times and the worker count used."""

if __name__ == "__main__":
    descriptor_run.main("relaxed", NOTES)
