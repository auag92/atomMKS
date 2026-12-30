"""Provenance helpers shared by the Chapter 4 scripts (imported as a sibling module).

Rule (queue rule 2, spec §6.3): results in data/derived/ come from a clean atomMKS commit.
`check_tree` refuses a dirty working tree unless the output goes outside data/derived/ and the
caller passed --allow-dirty (for trial runs in a scratch folder).
"""

import hashlib
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]  # code/atomMKS
WORKSPACE = PKG.parents[1]  # /home/ubuntu/projects/phd
DERIVED = WORKSPACE / "data" / "derived"


def git(*args):
    return subprocess.run(["git", "-C", str(PKG), *args], capture_output=True, text=True).stdout.strip()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest_sha256(paths):
    """SHA-256 of the sorted 'sha256  name' lines, as `sha256sum * | sha256sum` gives in the folder."""
    lines = "".join(f"{sha256(p)}  {Path(p).name}\n" for p in sorted(paths, key=lambda p: Path(p).name))
    return hashlib.sha256(lines.encode()).hexdigest()


def check_tree(out_dir, allow_dirty=False):
    """Return (head, state). Exit if the tree is dirty and the output is in data/derived/."""
    head, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))
    inside = Path(out_dir).resolve().is_relative_to(DERIVED.resolve())
    if dirty and (inside or not allow_dirty):
        sys.exit(f"refusing to write {out_dir}: code/atomMKS has uncommitted changes "
                 f"(commit first; --allow-dirty works only for outputs outside data/derived/)")
    return head, ("dirty working tree" if dirty else "clean")


def record(script, cfg, head, state, **extra):
    """The provenance block every Chapter 4 output carries."""
    return {"script": f"code/atomMKS/{Path(script).resolve().relative_to(PKG)}",
            "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_head": head, "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"), "working_tree": state,
            "config": cfg.summary(),
            "versions": {p: version(p) for p in ("numpy", "scipy", "ase")} | {"python": sys.version.split()[0]},
            **extra}
