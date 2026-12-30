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
    def refinement(self):
        """Off-grid refinement settings (queue A1b): see config [refinement]."""
        return dict(self.raw["refinement"])

    @property
    def pld_refine(self):
        return bool(self.raw["refinement"]["pld_refine"])

    def lcd_kwargs(self):
        """Keyword arguments for geometry.lcd."""
        r = self.raw["refinement"]
        return {"n_starts": int(r["lcd_top_voxels"]), "local_maxima": bool(r["lcd_local_maxima"]),
                "max_seeds": int(r["lcd_max_seeds"])}

    def pld_kwargs(self):
        """Keyword arguments for bottleneck.free_sphere_diameters (besides atoms, F, grid)."""
        from .bottleneck import RefineSettings
        return {"radii": self.radii, "r_cut": self.r_cut, "tol": self.bisection_tol, "refine": self.pld_refine,
                "settings": RefineSettings.from_config(self)}

    def channel_settings(self):
        """atommks.channel.ChannelSettings from config [channel] (queue A3)."""
        from .channel import ChannelSettings
        return ChannelSettings.from_config(self)

    @property
    def probe_radii(self):
        return tuple(float(r) for r in self.raw["descriptors"]["probe_radii_A"])

    @property
    def histogram_edges(self):
        """Bin edges (Å) of the distance-value histogram of 2F (config [descriptors])."""
        import numpy as np
        lo, hi = (float(x) for x in self.raw["descriptors"]["histogram_range_A"])
        step = float(self.raw["descriptors"]["histogram_bin_A"])
        return np.round(np.arange(lo, hi + step / 2, step), 10)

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
                "iza_offset_A": self.raw["reference"]["iza_offset_A"], "radii_A": self.radii,
                "refinement": self.raw.get("refinement"), "channel": self.raw.get("channel"),
                "descriptors": self.raw.get("descriptors")}


def load(path=None):
    path = Path(path or os.environ.get("ATOMMKS_CH4_CONFIG") or DEFAULT_PATH)
    data = path.read_bytes()
    raw = tomllib.loads(data.decode())
    mode = raw["reference"]["mode"]
    if mode not in MODES:
        raise ValueError(f"{path}: reference.mode must be one of {MODES}, not {mode!r}")
    return Ch4Config(path=path, sha256=hashlib.sha256(data).hexdigest(), raw=raw)
