"""Chapter 4 validation settings, read from one TOML file.

The file is code/atomMKS/config/ch4_validation.toml unless the environment variable
ATOMMKS_CH4_CONFIG names another one. Tests and Chapter 4 scripts take every radius, grid
spacing, reference value and tolerance from here, so a choice can be changed in one place and
the analysis rerun. Outputs record `sha256` and `reference_mode` from this object.
"""
import hashlib
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config" / "ch4_validation.toml"
MODES = ("geometry_1.35", "iza_page")


@dataclass(frozen=True)
class Ch4Config:
    path: Path
    sha256: str
    raw: dict

    @property
    def radii(self):
        return dict(self.raw["geometry"]["radii_A"])

    @property
    def r_cut(self):
        return float(self.raw["geometry"]["r_cut_A"])

    @property
    def h_production(self):
        return float(self.raw["geometry"]["h_production_A"])

    @property
    def h_validation(self):
        return float(self.raw["geometry"]["h_validation_A"])

    @property
    def h_convergence(self):
        return tuple(float(h) for h in self.raw["geometry"]["h_convergence_A"])

    @property
    def bisection_tol(self):
        return float(self.raw["geometry"]["bisection_tol_r_A"])

    @property
    def min_vacuum(self):
        """Slab free vacuum below which prepare_slab pads c along the normal (Å)."""
        return float(self.raw["slab"]["min_vacuum_A"])

    @property
    def orthogonal_angle_tol(self):
        """A cell is orthogonal when every angle is within this of 90 degrees."""
        return float(self.raw["cells"]["orthogonal_angle_tol_deg"])

    @property
    def audit_angle_tol(self):
        return float(self.raw["cells"]["audit_angle_tol_deg"])

    @property
    def zeopp_high_accuracy(self):
        return str(self.raw["zeopp"]["high_accuracy"])

    @property
    def tol(self):
        return dict(self.raw["tolerances"])

    @property
    def reference_mode(self):
        return self.raw["reference"]["mode"]

    @property
    def iza_page(self):
        """{framework: (included, free_a, free_b, free_c)} exactly as the IZA pages print them."""
        return {fw: tuple(v) for fw, v in self.raw["reference"]["iza_page"].items()}

    @property
    def reference(self):
        """{framework: (included, free_a, free_b, free_c)} under the configured mode."""
        offset = float(self.raw["reference"]["iza_offset_A"]) if self.reference_mode == "geometry_1.35" else 0.0
        return {fw: tuple(round(x - offset, 4) for x in v) for fw, v in self.iza_page.items()}

    def summary(self):
        """The fields every output should record."""
        return {"config_path": str(self.path), "config_sha256": self.sha256, "reference_mode": self.reference_mode,
                "iza_offset_A": self.raw["reference"]["iza_offset_A"], "radii_A": self.radii}


def load(path=None):
    path = Path(path or os.environ.get("ATOMMKS_CH4_CONFIG") or DEFAULT_PATH)
    data = path.read_bytes()
    raw = tomllib.loads(data.decode())
    mode = raw["reference"]["mode"]
    if mode not in MODES:
        raise ValueError(f"{path}: reference.mode must be one of {MODES}, not {mode!r}")
    return Ch4Config(path=path, sha256=hashlib.sha256(data).hexdigest(), raw=raw)
