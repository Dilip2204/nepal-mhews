"""Measured-vegetation samplers: the pure logic. No network."""

from __future__ import annotations

import numpy as np
import pytest
from app.ingestion import landcover_worldcover as wc
from app.ingestion import vegetation_remote_sensing as vrs


# ---------------------------------------------------------------------------
# NDVI and the Sentinel-2 offset trap
# ---------------------------------------------------------------------------

# Real digital numbers from scene S2C_44RNT_20251108 at glc_379 (a grass slope).
RED_DN = np.array([861.0, 900.0, 1100.0])
NIR_DN = np.array([2258.0, 2300.0, 2500.0])


def test_ndvi_is_taken_from_dn_when_element84_already_removed_the_offset():
    """earthsearch:boa_offset_applied=True: use the DNs as they are."""
    nd = vrs.ndvi_from_dn(RED_DN, NIR_DN, offset_applied=True, baseline="05.11")
    assert np.all((nd > 0.3) & (nd < 0.5))
    assert nd[0] == pytest.approx((2258 - 861) / (2258 + 861))


def test_applying_the_advertised_offset_again_is_what_produced_ndvi_above_one():
    """Pin the trap itself. Subtracting the -0.1 offset a second time sends red
    reflectance negative and NDVI past 1 - the 1.39 measured on 2026-10-30. The sampler
    must never do this; this shows why."""
    red = RED_DN * 1e-4 - 0.1
    nir = NIR_DN * 1e-4 - 0.1
    wrong = (nir - red) / (nir + red)
    assert wrong[0] > 1.0
    good = vrs.ndvi_from_dn(RED_DN, NIR_DN, offset_applied=True, baseline="05.11")
    assert np.all(np.abs(good) <= 1.0)


def test_the_offset_is_removed_once_when_the_provider_has_not():
    """Baseline >= 04.00 without harmonisation: subtract the 1000 DN offset once."""
    nd = vrs.ndvi_from_dn(RED_DN + 1000, NIR_DN + 1000, offset_applied=False, baseline="05.11")
    ref = vrs.ndvi_from_dn(RED_DN, NIR_DN, offset_applied=True, baseline="05.11")
    np.testing.assert_allclose(nd, ref)


def test_old_baselines_have_no_offset_to_remove():
    nd = vrs.ndvi_from_dn(RED_DN, NIR_DN, offset_applied=False, baseline="03.01")
    ref = vrs.ndvi_from_dn(RED_DN, NIR_DN, offset_applied=True, baseline="03.01")
    np.testing.assert_allclose(nd, ref)


def test_impossible_ndvi_becomes_absent_never_clipped():
    nd = vrs.ndvi_from_dn(np.array([0.0, -5.0, 100.0]), np.array([100.0, 50.0, 0.0]),
                          offset_applied=True, baseline="05.11")
    assert np.isnan(nd).all()


def test_scene_ranking_puts_coverage_before_cloud():
    """A cloud-free scene from a swath edge left forest sites with no NDVI at all."""
    edge = {"id": "edge", "properties": {"s2:mgrs_tile": "44RQR", "eo:cloud_cover": 0.0,
                                         "s2:nodata_pixel_percentage": 60.0}}
    full = {"id": "full", "properties": {"s2:mgrs_tile": "44RQR", "eo:cloud_cover": 0.5,
                                         "s2:nodata_pixel_percentage": 0.0}}
    best = vrs.best_scenes_by_tile([edge, full], per_tile=1)
    assert [i["id"] for i in best["44RQR"]] == ["full"]


# ---------------------------------------------------------------------------
# Footprints
# ---------------------------------------------------------------------------


def test_lattice_spans_the_240m_footprint_for_sites_and_cells_alike():
    lats, lons = np.array([28.2, 29.4]), np.array([85.5, 81.4])
    la, lo = vrs.lattice(lats, lons, 9)
    assert la.shape == (2, 81)
    span_m = (la[0].max() - la[0].min()) * 111_320.0
    assert span_m == pytest.approx(240.0, rel=1e-6)
    span_e = (lo[0].max() - lo[0].min()) * 111_320.0 * np.cos(np.radians(28.2))
    assert span_e == pytest.approx(240.0, rel=1e-3)


# ---------------------------------------------------------------------------
# WorldCover
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lat,lon,tile", [(28.2, 85.5, "N27E084"), (29.38, 81.36, "N27E081"),
                                          (26.9, 87.5, "N24E087"), (27.0, 84.0, "N27E084")])
def test_worldcover_tile_naming(lat, lon, tile):
    assert wc.tile_for(lat, lon) == tile


def test_class_fractions_exclude_nodata_and_never_fill():
    s = np.array([[10, 10, 30, 0],        # 2 tree, 1 grass, 1 nodata -> over 3 valid
                  [0, 0, 0, 0]], dtype=np.uint8)
    f = wc.class_fractions(s)
    assert f["worldcover_tree_fraction"][0] == pytest.approx(2 / 3)
    assert f["worldcover_grass_fraction"][0] == pytest.approx(1 / 3)
    assert f["worldcover_valid_fraction"][0] == pytest.approx(0.75)
    assert np.isnan(f["worldcover_tree_fraction"][1]), "an all-nodata footprint is absent"


def test_every_worldcover_class_is_counted_exactly_once():
    codes = [c for group in wc.CLASS_GROUPS.values() for c in group]
    assert sorted(codes) == [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
    s = np.array([[10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]], dtype=np.uint8)
    total = sum(float(v[0]) for k, v in wc.class_fractions(s).items() if k != "worldcover_valid_fraction")
    assert total == pytest.approx(1.0)


def test_the_ndvi_window_rolls_to_the_latest_completed_dry_season():
    """An annual re-run must measure the newest season, never freeze on one year."""
    from datetime import date
    assert vrs.dry_season_window(date(2027, 2, 10)) == ("2026-10-15T00:00:00Z", "2027-01-31T23:59:59Z")
    # mid-season: the current season is incomplete, so keep the previous complete one
    assert vrs.dry_season_window(date(2027, 1, 20)) == ("2025-10-15T00:00:00Z", "2026-01-31T23:59:59Z")
