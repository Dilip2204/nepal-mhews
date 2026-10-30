"""Tests for the Open-Meteo grid cache. No network, no sleeps."""

from __future__ import annotations

import json

import pytest
from app.ingestion.weather_grid_cache import (
    CACHED,
    DEFAULT_TTL_S,
    LIVE,
    MAX_STALE_S,
    STALE,
    GridCache,
    cell_centre,
    grid_key,
    plan_fetch,
)


class _Site:
    def __init__(self, lat, lon, sid="s"):
        self.latitude = lat
        self.longitude = lon
        self.site_id = sid


# ---------------------------------------------------------------------------
# Grid snapping.
# ---------------------------------------------------------------------------


def test_sites_in_the_same_cell_share_a_key():
    """Two sites 3 km apart fall in one Open-Meteo cell and must collapse to one call."""
    a = grid_key(28.21, 85.52)
    b = grid_key(28.23, 85.54)
    assert a == b


def test_sites_in_different_cells_do_not_collapse():
    """Snapping must not merge sites Open-Meteo genuinely resolves apart."""
    assert grid_key(28.21, 85.52) != grid_key(28.35, 85.52)
    assert grid_key(28.21, 85.52) != grid_key(28.21, 85.68)


def test_cell_centre_round_trips_into_its_own_cell():
    for lat, lon in [(28.21, 85.52), (26.9, 80.1), (29.99, 88.49), (-1.05, -0.05)]:
        key = grid_key(lat, lon)
        clat, clon = cell_centre(key)
        assert grid_key(clat, clon) == key


def test_grid_key_rejects_a_nonsense_resolution():
    with pytest.raises(ValueError):
        grid_key(28.0, 85.0, resolution=0.0)


# ---------------------------------------------------------------------------
# Cache freshness and the staleness cap.
# ---------------------------------------------------------------------------


def _cache(tmp_path, **kw):
    return GridCache(path=tmp_path / "wx.json", **kw)


def test_a_fresh_entry_is_served_and_counts_as_cached(tmp_path):
    c = _cache(tmp_path)
    c.put("k", {"v": 1}, now=1000.0)
    assert c.get_fresh("k", now=1000.0 + 10) == {"v": 1}
    payload, age, prov = c.get_any("k", now=1000.0 + 10)
    assert payload == {"v": 1}
    assert age == pytest.approx(10.0)
    assert prov == CACHED


def test_past_the_ttl_it_is_no_longer_fresh_but_is_still_usable(tmp_path):
    c = _cache(tmp_path, ttl_s=100.0, max_stale_s=1000.0)
    c.put("k", {"v": 1}, now=0.0)
    assert c.get_fresh("k", now=150.0) is None
    payload, age, prov = c.get_any("k", now=150.0)
    assert payload == {"v": 1}
    assert prov == STALE


def test_past_the_staleness_cap_the_answer_is_absence(tmp_path):
    """The safety property.

    An hours-old rainfall figure during an active storm under-reports rain, which raises
    the computed factor of safety and SUPPRESSES an alert. Past the cap the cache must
    say "nothing", so the caller skips the site instead of trusting a stale number.
    """
    c = _cache(tmp_path, ttl_s=100.0, max_stale_s=1000.0)
    c.put("k", {"v": 1}, now=0.0)
    assert c.get_any("k", now=1000.1) is None
    assert c.get_any("k", now=99999.0) is None


def test_a_clock_that_goes_backwards_does_not_yield_a_payload(tmp_path):
    """A negative age means the clock moved; refuse rather than serve something odd."""
    c = _cache(tmp_path)
    c.put("k", {"v": 1}, now=5000.0)
    assert c.get_any("k", now=4000.0) is None
    assert c.get_fresh("k", now=4000.0) is None


def test_a_missing_key_is_simply_absent(tmp_path):
    c = _cache(tmp_path)
    assert c.get_fresh("nope") is None
    assert c.get_any("nope") is None


# ---------------------------------------------------------------------------
# Persistence.
# ---------------------------------------------------------------------------


def test_the_cache_survives_a_restart(tmp_path):
    c = _cache(tmp_path)
    c.put("k", {"v": 42}, now=1000.0)
    c.save()
    again = _cache(tmp_path)
    assert again.get_fresh("k", now=1000.0) == {"v": 42}


def test_a_corrupt_cache_file_is_an_empty_cache_not_a_crash(tmp_path):
    """A telemetry cycle must never die because a cache file got mangled."""
    p = tmp_path / "wx.json"
    p.write_text("{not json at all", encoding="utf-8")
    c = GridCache(path=p)
    assert c.get_fresh("k") is None
    c.put("k", {"v": 1}, now=0.0)
    c.save()
    assert json.loads(p.read_text())["entries"]["k"]["payload"] == {"v": 1}


def test_prune_drops_only_what_is_past_the_retention_cap(tmp_path):
    c = _cache(tmp_path, ttl_s=10.0, max_stale_s=100.0, retain_s=100.0)
    c.put("old", {"v": 1}, now=0.0)
    c.put("new", {"v": 2}, now=90.0)
    assert c.prune(now=101.0) == 1
    assert c.get_any("old", now=101.0) is None
    assert c.get_any("new", now=101.0) is not None


# ---------------------------------------------------------------------------
# plan_fetch - the part that actually saves the quota.
# ---------------------------------------------------------------------------


def test_plan_fetch_collapses_duplicate_cells(tmp_path):
    c = _cache(tmp_path)
    sites = [_Site(28.21, 85.52), _Site(28.23, 85.54), _Site(28.35, 85.52)]
    cell_of, needed = plan_fetch(sites, c, now=0.0)

    assert len(cell_of) == 3
    assert cell_of[0] == cell_of[1] != cell_of[2]
    # three sites, two distinct cells -> two calls, not three
    assert len(needed) == 2
    assert len(set(needed)) == 2


def test_plan_fetch_skips_cells_already_fresh(tmp_path):
    c = _cache(tmp_path, ttl_s=100.0)
    sites = [_Site(28.21, 85.52), _Site(28.35, 85.52)]
    cell_of, _ = plan_fetch(sites, c, now=0.0)
    c.put(cell_of[0], {"v": 1}, now=0.0)

    _, needed = plan_fetch(sites, c, now=50.0)
    assert needed == [cell_of[1]]

    # once both are fresh, a cycle costs zero calls
    c.put(cell_of[1], {"v": 2}, now=50.0)
    _, needed = plan_fetch(sites, c, now=60.0)
    assert needed == []


def test_plan_fetch_refetches_once_the_ttl_lapses(tmp_path):
    c = _cache(tmp_path, ttl_s=100.0)
    s = [_Site(28.21, 85.52)]
    cell_of, _ = plan_fetch(s, c, now=0.0)
    c.put(cell_of[0], {"v": 1}, now=0.0)
    assert plan_fetch(s, c, now=50.0)[1] == []
    assert plan_fetch(s, c, now=150.0)[1] == [cell_of[0]]


def test_the_real_catalogue_fits_inside_the_free_tier():
    """Guard the quota arithmetic, WEIGHTED the way Open-Meteo documents it.

    An earlier version of this test counted one call-unit per location and passed while
    production was exhausting the free tier daily: the single 16-variable, 31-day request
    costs ~3.5 units per location. The tiered request must fit inside the daily budget;
    the old single request must be shown NOT to, so this test fails if the split is
    ever undone.
    """
    from app.ingestion.expanded_weather import _TIER_SHAPE
    from app.ingestion.open_meteo_quota import DAILY_BUDGET, DAILY_LIMIT, request_weight

    sites = pytest.importorskip("app.engine.sites_catalog").load_sites_of_interest()
    cells = len({grid_key(s.latitude, s.longitude) for s in sites})
    assert cells < len(sites), "snapping must actually reduce the call count"

    fast_refreshes_per_day = 19   # TTL 1 h against ~38-minute cycles -> every 2nd cycle
    tiered = (request_weight(cells, *_TIER_SHAPE["fast"]) * fast_refreshes_per_day
              + request_weight(cells, *_TIER_SHAPE["slow"]) * 1)
    assert tiered < DAILY_BUDGET, f"{cells} cells -> {tiered:.0f} units/day"

    single = request_weight(cells, 16, 31) * 24
    assert single > DAILY_LIMIT, "the single request should not fit - why the split exists"


def test_the_staleness_cap_is_longer_than_the_ttl_but_still_bounded():
    assert MAX_STALE_S > DEFAULT_TTL_S
    assert MAX_STALE_S <= 6 * 3600, "stale weather past a few hours must not be served"
    assert LIVE != CACHED != STALE


def test_corridor_weather_arrays_mapping(tmp_path):
    """Grid cache maps arbitrary 240m terrain cells to their 0.1° weather box arrays."""
    import numpy as np

    c = _cache(tmp_path)
    # Put two distinct 0.1° cells
    k1 = grid_key(28.15, 85.25)
    k2 = grid_key(28.35, 85.45)
    c.put(k1, {"metrics": {"rain_72h_mm": 45.0, "api_rain_30d_mm": 60.0, "pdd_days_7d": 2.5, "temp_2m_c": 12.0}})
    c.put(k2, {"metrics": {"rain_72h_mm": 15.0, "api_rain_30d_mm": 20.0, "pdd_days_7d": 0.5, "temp_2m_c": 4.0}})

    # Sample a mixture of cells
    lats = np.array([28.12, 28.16, 28.34, 28.38])
    lons = np.array([85.22, 85.28, 85.42, 85.49])

    res = c.get_corridor_weather_arrays(lats, lons)
    assert res["rainfall_72h_mm"].shape == (4,)
    assert res["api_30d_mm"].shape == (4,)

    # The first two coordinates share cell k1
    assert res["rainfall_72h_mm"][0] == 45.0
    assert res["rainfall_72h_mm"][1] == 45.0
    # The last two coordinates share cell k2
    assert res["rainfall_72h_mm"][2] == 15.0
    assert res["rainfall_72h_mm"][3] == 15.0

    summary = res["metrics_summary"]
    assert summary["min_rain_72h_mm"] == 15.0
    assert summary["max_rain_72h_mm"] == 45.0
    assert summary["unique_weather_boxes"] == 2


# ---------------------------------------------------------------------------
# Tiers, provenance, and the DB-snapshot separation.
# ---------------------------------------------------------------------------

from app.ingestion import weather_grid_cache as wgc  # noqa: E402

DAY = 86400.0


def test_both_tiers_are_required_before_a_site_gets_weather(tmp_path):
    c = _cache(tmp_path)
    cell = grid_key(28.21, 85.52)
    c.put(wgc.tier_key(cell, wgc.FAST), {"current": {"temperature_2m": 1.0}}, now=10 * DAY)
    assert c.get_tiers(cell, now=10 * DAY + 5) is None
    c.put(wgc.tier_key(cell, wgc.SLOW), {"daily": {}}, now=10 * DAY)
    payload, age, prov = c.get_tiers(cell, now=10 * DAY + 5)
    assert payload["current"]["temperature_2m"] == 1.0
    assert prov == CACHED


def test_slow_history_from_a_previous_utc_day_is_labelled_stale(tmp_path):
    """Yesterday's 30-day payload is missing yesterday's own total."""
    c = _cache(tmp_path)
    cell = grid_key(28.21, 85.52)
    c.put(wgc.tier_key(cell, wgc.SLOW), {"daily": {}}, now=10 * DAY + 3600)
    c.put(wgc.tier_key(cell, wgc.FAST), {"current": {}}, now=11 * DAY + 600)
    assert not c.tier_is_fresh(cell, wgc.SLOW, now=11 * DAY + 700)
    _, _, prov = c.get_tiers(cell, now=11 * DAY + 700)
    assert prov == STALE


def test_slow_history_is_fresh_for_the_rest_of_its_utc_day(tmp_path):
    c = _cache(tmp_path)
    cell = grid_key(28.21, 85.52)
    c.put(wgc.tier_key(cell, wgc.SLOW), {"daily": {}}, now=10 * DAY + 60)
    assert c.tier_is_fresh(cell, wgc.SLOW, now=10 * DAY + 23 * 3600)
    assert not c.tier_is_fresh(cell, wgc.SLOW, now=11 * DAY + 1)


def test_a_fetch_this_cycle_is_labelled_live(tmp_path):
    c = _cache(tmp_path)
    cell = grid_key(28.21, 85.52)
    c.put(wgc.tier_key(cell, wgc.FAST), {"current": {}}, now=10 * DAY)
    c.put(wgc.tier_key(cell, wgc.SLOW), {"daily": {}}, now=10 * DAY)
    assert c.get_tiers(cell, now=10 * DAY)[2] == LIVE


def test_legacy_bootstrap_entries_are_relabelled_and_stripped_on_load(tmp_path):
    """The earlier bootstrap stored a fabricated current block with no source label."""
    p = tmp_path / "wx.json"
    p.write_text(json.dumps({"entries": {"282:855:0.1": {
        "fetched_utc": 100.0,
        "payload": {"current": {"precipitation": 2.0}, "elevation": 2000.0,
                    "metrics": {"rain_72h_mm": 144.0}},
        "metrics": {"rain_72h_mm": 144.0}}}}), encoding="utf-8")
    c = GridCache(path=p)
    e = c._entries["282:855:0.1"]
    assert e["source"] == wgc.DB_SNAPSHOT_SYNTHETIC
    assert e["payload"] is None
    assert e["metrics"]["rain_72h_mm"] == 144.0


def test_two_processes_saving_the_same_file_do_not_erase_each_other(tmp_path):
    """Two in-memory copies of one file used to mean last-writer-wins data loss."""
    p = tmp_path / "wx.json"
    a = GridCache(path=p)
    b = GridCache(path=p)
    a.put("282:855:0.1|fast", {"v": "a"}, now=1000.0)
    b.put("283:855:0.1|fast", {"v": "b"}, now=1000.0)
    a.save()
    b.save()
    on_disk = json.loads(p.read_text())["entries"]
    assert set(on_disk) == {"282:855:0.1|fast", "283:855:0.1|fast"}


def test_save_keeps_the_newer_entry_for_a_key(tmp_path):
    p = tmp_path / "wx.json"
    a = GridCache(path=p)
    b = GridCache(path=p)
    a.put("k|fast", {"v": "new"}, now=2000.0)
    a.save()
    b.put("k|fast", {"v": "old"}, now=1000.0)
    b.save()
    assert json.loads(p.read_text())["entries"]["k|fast"]["payload"] == {"v": "new"}


def test_grid_prefers_real_tiered_data_and_reports_where_each_box_came_from(tmp_path):
    import numpy as np
    c = _cache(tmp_path)
    real, snap = grid_key(28.15, 85.25), grid_key(28.35, 85.45)
    c.put(wgc.tier_key(real, wgc.SLOW), {"daily": {"precipitation_sum": [10.0, 0.0]}}, now=1000.0)
    c._entries[snap] = {"fetched_utc": 1000.0, "payload": None,
                        "metrics": {"rain_72h_mm": 7.0}, "source": wgc.DB_SNAPSHOT_SYNTHETIC}
    res = c.get_corridor_weather_arrays(np.array([28.16, 28.36]), np.array([85.26, 85.46]),
                                        fallback_api=-1.0, now=1010.0)
    prov = res["metrics_summary"]["box_provenance"]
    assert prov == {"open_meteo": 1, "db_snapshot": 1, "nearest_box": 0, "fallback": 0}
    assert res["api_30d_mm"][0] == pytest.approx(8.8)   # 10 mm, one day ago: 10 x 0.88
    assert res["rainfall_72h_mm"][1] == 7.0


def test_grid_ignores_entries_older_than_its_age_cap(tmp_path):
    import numpy as np
    c = _cache(tmp_path)
    k = grid_key(28.15, 85.25)
    c._entries[k] = {"fetched_utc": 0.0, "payload": None,
                     "metrics": {"rain_72h_mm": 99.0}, "source": wgc.DB_SNAPSHOT_SYNTHETIC}
    res = c.get_corridor_weather_arrays(np.array([28.16]), np.array([85.26]),
                                        fallback_rain=3.0, now=wgc.GRID_MAX_AGE_S + 10.0)
    assert res["rainfall_72h_mm"][0] == 3.0
    assert res["metrics_summary"]["box_provenance"]["fallback"] == 1


def test_bootstrap_keeps_nulls_absent_and_labels_its_entries(tmp_path):
    """No plausible defaults, no synthetic payload, the snapshot's own timestamp."""
    import sqlite3
    db = tmp_path / "t.db"
    con = sqlite3.connect(str(db))
    con.executescript("""
        CREATE TABLE sites (site_id TEXT, latitude REAL, longitude REAL, elevation_m REAL);
        CREATE TABLE telemetry_snapshots (site_id TEXT, timestamp_utc REAL,
            rain_72h_mm REAL, api_rain_30d_mm REAL, temp_2m_c REAL, pdd_days_7d REAL,
            surface_pressure_hpa REAL, wind_speed_kmh REAL, cloud_cover_pct REAL,
            relative_humidity_pct REAL, snow_water_equivalent_mm REAL, seismic_pga_g REAL);
        INSERT INTO sites VALUES ('s1', 28.21, 85.52, 3000.0);
        INSERT INTO telemetry_snapshots VALUES ('s1', 5000.0,
            0.0, NULL, -4.5, NULL, NULL, 0.0, NULL, NULL, NULL, NULL);
    """)
    con.commit(); con.close()

    c = _cache(tmp_path)
    assert c.bootstrap_from_db(db) == 1
    e = c._entries[grid_key(28.21, 85.52)]
    assert e["source"] == wgc.DB_SNAPSHOT_SYNTHETIC
    assert e["payload"] is None
    assert e["fetched_utc"] == 5000.0
    # real zeros survive; NULLs stay absent instead of becoming 12.0 / 1013.2 / 50.0
    assert e["metrics"] == {"rain_72h_mm": 0.0, "temp_2m_c": -4.5, "wind_speed_kmh": 0.0}


def test_refresh_adopts_what_another_process_fetched(tmp_path):
    p = tmp_path / "wx.json"
    orchestrator, api = GridCache(path=p), GridCache(path=p)
    orchestrator.put("282:855:0.1|fast", {"v": "fresh"}, now=2000.0)
    orchestrator.save()
    assert api.get_fresh("282:855:0.1|fast", now=2001.0) is None
    assert api.refresh() == 1
    assert api.get_fresh("282:855:0.1|fast", now=2001.0) == {"v": "fresh"}


def test_refresh_never_replaces_newer_data_with_older(tmp_path):
    p = tmp_path / "wx.json"
    a, b = GridCache(path=p), GridCache(path=p)
    a.put("k|fast", {"v": "old"}, now=1000.0); a.save()
    b.put("k|fast", {"v": "new"}, now=2000.0)
    b.refresh()
    assert b.get_fresh("k|fast", now=2001.0) == {"v": "new"}
