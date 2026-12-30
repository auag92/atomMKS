"""The Chapter 4 settings file: one place for radii, spacings, references and tolerances."""
import pytest

from atommks import ch4_config


def test_default_config_is_the_1_35_geometry():
    cfg = ch4_config.load(ch4_config.DEFAULT_PATH)
    assert cfg.reference_mode == "geometry_1.35"
    assert cfg.radii == {"Si": 1.35, "O": 1.35, "H": 1.20}
    assert cfg.reference["LTA"] == (10.99, 4.15, 4.15, 4.15)  # IZA page minus 0.06
    assert cfg.iza_page["LTA"] == (11.05, 4.21, 4.21, 4.21)


def test_switching_mode_changes_only_the_reference(tmp_path):
    text = ch4_config.DEFAULT_PATH.read_text().replace('mode = "geometry_1.35"', 'mode = "iza_page"')
    alt = tmp_path / "alt.toml"
    alt.write_text(text)
    cfg = ch4_config.load(alt)
    assert cfg.reference == cfg.iza_page
    assert cfg.sha256 != ch4_config.load(ch4_config.DEFAULT_PATH).sha256


def test_environment_variable_selects_the_file(tmp_path, monkeypatch):
    alt = tmp_path / "alt.toml"
    alt.write_text(ch4_config.DEFAULT_PATH.read_text().replace("iza_offset_A = 0.06", "iza_offset_A = 0.1"))
    monkeypatch.setenv("ATOMMKS_CH4_CONFIG", str(alt))
    assert ch4_config.load().reference["MFI"][0] == pytest.approx(6.26)


def test_unknown_mode_is_refused(tmp_path):
    alt = tmp_path / "alt.toml"
    alt.write_text(ch4_config.DEFAULT_PATH.read_text().replace('mode = "geometry_1.35"', 'mode = "zeopp"'))
    with pytest.raises(ValueError):
        ch4_config.load(alt)


def test_refinement_section_feeds_lcd_and_pld():
    """Queue A1b: [refinement] holds the off-grid refinement switches; lcd and PLD read them from here."""
    cfg = ch4_config.load(ch4_config.DEFAULT_PATH)
    r = cfg.refinement
    kw = cfg.pld_kwargs()
    assert kw["refine"] is r["pld_refine"] and kw["tol"] == cfg.bisection_tol and kw["radii"] == cfg.radii
    assert kw["settings"].k_spheres == r["pld_k_spheres"]
    assert kw["settings"].search_radius_h == r["pld_search_radius_h"]
    assert kw["settings"].search_radius_min_A == r["pld_search_radius_min_A"]
    assert cfg.lcd_kwargs() == {"n_starts": r["lcd_top_voxels"], "local_maxima": r["lcd_local_maxima"],
                                "max_seeds": r["lcd_max_seeds"]}
    assert cfg.summary()["refinement"] == r
