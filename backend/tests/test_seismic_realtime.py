"""Tests for real-time multi-source seismic fusion, deduplication, wake-up watcher, and site/grid parity.

All tests are strictly offline (no network calls, isolated tmp_path) and exercise real
captured payloads from the 2026-11-24 M5.3 Taplejung/Sikkim earthquake across USGS, EMSC, and GEOFON.
"""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from app.ingestion import expanded_weather as ew
from app.ingestion import seismic_realtime as sr


# Real payload shapes observed on 2026-11-24 for the M5.3 Taplejung / Sikkim border quake
USGS_REAL_JSON = json.dumps({
    "type": "FeatureCollection",
    "features": [{
        "type": "Feature",
        "id": "us6000ud3i",
        "geometry": {"type": "Point", "coordinates": [87.9467, 27.8328, 10.0]},
        "properties": {
            "mag": 5.3,
            "place": "67 km WNW of Mangan, India",
            "time": 1795483962417,
            "status": "reviewed",
        },
    }],
})

EMSC_REAL_JSON = json.dumps({
    "type": "FeatureCollection",
    "features": [{
        "type": "Feature",
        "id": "20261124_0000019",
        "geometry": {"type": "Point", "coordinates": [87.9580, 27.8560, -10.0]},
        "properties": {
            "source_id": "2094176",
            "time": "2026-11-24T01:32:42.25Z",
            "flynn_region": "NEPAL",
            "lat": 27.8560,
            "lon": 87.9580,
            "depth": 10.0,
            "auth": "GFZ",
            "mag": 5.3,
            "unid": "20261124_0000019",
        },
    }],
})

GEOFON_REAL_TEXT = (
    "#EventID|Time|Latitude|Longitude|Depth/km|Author|Catalog|Contributor|"
    "ContributorID|MagType|Magnitude|MagAuthor|EventLocationName|EventType\n"
    "gfz2026wzoo|2026-11-24T01:32:42.25|27.856|87.958|10.0|||GFZ|gfz2026wzoo|mb|5.22||Nepal|earthquake\n"
)


@pytest.fixture(autouse=True)
def _clean_ws_buffer():
    sr.clear_ws_buffer()
    yield
    sr.clear_ws_buffer()


def test_parse_all_three_real_catalog_formats():
    u = sr.parse_usgs_geojson(USGS_REAL_JSON, min_magnitude=3.2)
    e = sr.parse_emsc_geojson(EMSC_REAL_JSON, min_magnitude=3.2)
    g = sr.parse_geofon_text(GEOFON_REAL_TEXT, min_magnitude=3.2)

    assert len(u) == 1 and u[0]["event_id"] == "us6000ud3i" and u[0]["source"] == "USGS"
    assert len(e) == 1 and e[0]["event_id"] == "20261124_0000019" and e[0]["source"] == "EMSC"
    assert len(g) == 1 and g[0]["event_id"] == "gfz2026wzoo" and g[0]["source"] == "GEOFON"

    # Depths must always be positive even though EMSC geometry.coordinates[2] is -10.0
    assert u[0]["depth_km"] == 10.0
    assert e[0]["depth_km"] == 10.0
    assert g[0]["depth_km"] == 10.0
    assert abs(u[0]["time"] - e[0]["time"]) < 500
    assert abs(e[0]["time"] - g[0]["time"]) < 500


def test_emsc_negative_coord_depth_fallback_normalizes_positive():
    # EMSC message with properties.depth omitted and negative geometry.coordinates[2]
    payload = json.dumps({
        "action": "create",
        "data": {
            "id": "emsc_neg_depth",
            "geometry": {"type": "Point", "coordinates": [85.5, 28.2, -14.5]},
            "properties": {"mag": 4.6, "time": "2026-11-24T05:00:00Z", "flynn_region": "NEPAL"},
        },
    })
    ev = sr.parse_emsc_ws_message(payload, min_magnitude=3.2)
    assert ev is not None
    assert ev["depth_km"] == 14.5
    assert ev["source"] == "EMSC_WS"


def test_emsc_ws_filters_delete_and_outside_nepal():
    outside = json.dumps({
        "action": "create",
        "data": {
            "id": "chile_1",
            "geometry": {"type": "Point", "coordinates": [-71.5, -33.0, -30.0]},
            "properties": {"mag": 6.2, "time": "2026-11-24T05:00:00Z", "flynn_region": "CHILE"},
        },
    })
    deleted = json.dumps({
        "action": "delete",
        "data": {
            "id": "nepal_del",
            "geometry": {"type": "Point", "coordinates": [85.5, 28.2, -10.0]},
            "properties": {"mag": 5.0, "time": "2026-11-24T05:00:00Z", "flynn_region": "NEPAL"},
        },
    })
    assert sr.parse_emsc_ws_message(outside, min_magnitude=3.2) is None
    assert sr.parse_emsc_ws_message(deleted, min_magnitude=3.2) is None
    assert sr.parse_emsc_geojson("") == []
    assert sr.parse_geofon_text("") == []


def test_deduplication_collapses_same_origin_with_usgs_authority():
    raw = (
        sr.parse_emsc_geojson(EMSC_REAL_JSON)
        + sr.parse_geofon_text(GEOFON_REAL_TEXT)
        + sr.parse_usgs_geojson(USGS_REAL_JSON)
    )
    merged = sr.merge_and_deduplicate_events(raw)
    assert len(merged) == 1
    ev = merged[0]
    assert ev["event_id"] == "us6000ud3i"
    assert ev["source"] == "USGS"
    assert set(ev["sources"]) == {"USGS", "GEOFON", "EMSC"}
    assert ev["lat"] == 27.8328 and ev["lon"] == 87.9467 and ev["mag"] == 5.3


def test_deduplication_preserves_preliminary_feeds_and_distinct_aftershocks():
    emsc = sr.parse_emsc_geojson(EMSC_REAL_JSON)
    geofon = sr.parse_geofon_text(GEOFON_REAL_TEXT)
    aftershock = [{
        "event_id": "emsc_aftershock_1",
        "source": "EMSC",
        "sources": ["EMSC"],
        "mag": 4.4,
        "place": "NEPAL",
        "lat": 27.84,
        "lon": 87.95,
        "depth_km": 10.0,
        "time": emsc[0]["time"] + 600_000,  # 10 minutes later -> distinct event
    }]
    # Before USGS publishes, GEOFON + EMSC collapse to 1 event; aftershock stays separate
    merged = sr.merge_and_deduplicate_events(emsc + geofon + aftershock)
    assert len(merged) == 2
    assert merged[0]["mag"] >= merged[1]["mag"]  # deterministic magnitude-descending sort
    assert set(merged[0]["sources"]) == {"GEOFON", "EMSC"}
    assert merged[1]["event_id"] == "emsc_aftershock_1"


def test_significant_change_detection_rules():
    usgs_ev = sr.parse_usgs_geojson(USGS_REAL_JSON)
    emsc_ev = sr.parse_emsc_geojson(EMSC_REAL_JSON)

    # 1. Brand-new M5.3 from empty baseline -> triggers wake
    reason = sr.detect_significant_seismic_change([], emsc_ev, min_wake_magnitude=3.5)
    assert reason is not None and "NEW M5.3" in reason

    # 2. Same event repeated -> no wake
    assert sr.detect_significant_seismic_change(usgs_ev, usgs_ev, min_wake_magnitude=3.5) is None

    # 3. EMSC -> USGS refinement within 2.8 km and same mag 5.3 -> no duplicate wake storm
    assert sr.detect_significant_seismic_change(emsc_ev, usgs_ev, min_wake_magnitude=3.5) is None

    # 4. Preliminary M4.7 upgraded to M5.3 (Δmag = 0.6 >= 0.3) -> wakes to refresh PGA
    prelim = [dict(emsc_ev[0], mag=4.7)]
    reason_mag = sr.detect_significant_seismic_change(prelim, usgs_ev, min_wake_magnitude=3.5)
    assert reason_mag is not None and "MAG UPDATE" in reason_mag

    # 5. Preliminary location shifted by > 15 km -> wakes to refresh PGA
    shifted = [dict(emsc_ev[0], lat=27.60, lon=87.95)]
    reason_loc = sr.detect_significant_seismic_change(shifted, usgs_ev, min_wake_magnitude=3.5)
    assert reason_loc is not None and "EPICENTER UPDATE" in reason_loc

    # 6. Event expiring out of lookback window -> does NOT trigger emergency wake
    assert sr.detect_significant_seismic_change(usgs_ev, [], min_wake_magnitude=3.5) is None

    # 7. Sub-threshold tremor M3.3 -> does NOT trigger wake
    tiny = [dict(emsc_ev[0], mag=3.3)]
    assert sr.detect_significant_seismic_change([], tiny, min_wake_magnitude=3.5) is None


def test_multisource_fetch_survives_usgs_outage_and_includes_ws_buffer(monkeypatch):
    now = 1795484200.0  # ~4 min after origin

    def boom(**kw):
        raise TimeoutError("USGS timed out")

    monkeypatch.setattr(sr, "fetch_usgs_events", boom)
    monkeypatch.setattr(sr, "fetch_geofon_events", lambda **kw: [])
    monkeypatch.setattr(sr, "fetch_emsc_events", lambda **kw: sr.parse_emsc_geojson(EMSC_REAL_JSON))

    ws_ev = sr.parse_emsc_ws_message(json.dumps({
        "action": "create",
        "data": {
            "id": "ws_live_1",
            "geometry": {"type": "Point", "coordinates": [85.32, 28.21, -12.0]},
            "properties": {"mag": 4.9, "time": "2026-11-24T01:36:00Z", "flynn_region": "LANGTANG"},
        },
    }))
    sr.record_ws_push_event(ws_ev, lookback_hours=36, now_epoch=now)

    merged = sr.fetch_multisource_seismic_nepal(
        min_magnitude=3.2, lookback_hours=36, include_nemrc=False, now_epoch=now,
    )
    assert len(merged) == 2
    assert "USGS" in sr.LAST_FETCH_META["per_source_errors"]
    assert {e["event_id"] for e in merged} == {"20261124_0000019", "ws_live_1"}


def test_watcher_wakes_immediately_on_ws_push_and_on_poll():
    # A. Instant wake on WebSocket push during a long sleep
    watcher = sr.SeismicWakeWatcher(
        poll_interval_sec=5.0, wake_min_magnitude=3.5, cooldown_sec=0.0, ws_enabled=False,
    )
    push_ev = {
        "event_id": "ws_fast_test",
        "source": "EMSC_WS",
        "sources": ["EMSC_WS"],
        "mag": 5.1,
        "place": "GORKHA",
        "lat": 28.25,
        "lon": 84.75,
        "depth_km": 10.0,
        "time": int(time.time() * 1000),
    }

    def _inject():
        time.sleep(0.15)
        watcher.notify_push_event(push_ev)

    t = threading.Thread(target=_inject, daemon=True)
    t.start()
    t0 = time.monotonic()
    reason = watcher.sleep_with_seismic_watch(
        total_sleep_sec=10.0, baseline_events=[], fetch_fn=lambda: [],
    )
    elapsed = time.monotonic() - t0
    t.join(timeout=2.0)

    assert reason is not None and "NEW M5.1" in reason
    assert elapsed < 2.0, f"expected near-instant wake, took {elapsed:.2f}s"

    # B. Periodic poll wake (even with WebSocket off)
    sr.clear_ws_buffer()
    watcher2 = sr.SeismicWakeWatcher(
        poll_interval_sec=0.05, wake_min_magnitude=3.5, cooldown_sec=0.0, ws_enabled=False,
    )
    watcher2.poll_interval_sec = 0.05  # override 5s floor for fast unit test
    calls = {"n": 0}

    def _poll():
        calls["n"] += 1
        return [push_ev] if calls["n"] >= 2 else []

    reason2 = watcher2.sleep_with_seismic_watch(
        total_sleep_sec=2.0, baseline_events=[], fetch_fn=_poll,
    )
    assert reason2 is not None and "NEW M5.1" in reason2
    assert calls["n"] == 2

    # C. No new quake -> sleeps to deadline and returns None
    watcher3 = sr.SeismicWakeWatcher(
        poll_interval_sec=0.05, wake_min_magnitude=3.5, cooldown_sec=0.0, ws_enabled=False,
    )
    watcher3.poll_interval_sec = 0.05
    assert watcher3.sleep_with_seismic_watch(
        total_sleep_sec=0.15, baseline_events=[push_ev], fetch_fn=lambda: [push_ev],
    ) is None


def test_site_and_grid_pga_parity_on_multisource_events(monkeypatch):
    """Rule 1b.1: 491-site telemetry and 972,885-cell grid engine compute identical PGA."""
    from app.core.config import settings
    from app.engine import grid_alert_engine as G
    from tests.test_grid_alert_engine import _payload

    # Test BOTH preliminary EMSC/GEOFON fusion and final USGS-anchored fusion across both GMPE modes
    for mode, near_floor in (("sharma2009", 0.075), ("legacy", 0.10)):
        monkeypatch.setattr(settings, "seismic_gmpe_model", mode, raising=False)
        for raw_events in (
            sr.merge_and_deduplicate_events(sr.parse_emsc_geojson(EMSC_REAL_JSON) + sr.parse_geofon_text(GEOFON_REAL_TEXT)),
            sr.merge_and_deduplicate_events(
                sr.parse_emsc_geojson(EMSC_REAL_JSON)
                + sr.parse_geofon_text(GEOFON_REAL_TEXT)
                + sr.parse_usgs_geojson(USGS_REAL_JSON)
            ),
        ):
            pts = [
                SimpleNamespace(site_id="near", latitude=27.84, longitude=87.89, elevation_m=3200.0, slope_deg=38.0),
                SimpleNamespace(site_id="mid", latitude=27.50, longitude=87.40, elevation_m=1800.0, slope_deg=32.0),
                SimpleNamespace(site_id="far", latitude=28.22, longitude=85.36, elevation_m=2400.0, slope_deg=40.0),
            ]
            calm, _ = _payload(storm=False)
            lat = np.array([p.latitude for p in pts], dtype=np.float64)
            lon = np.array([p.longitude for p in pts], dtype=np.float64)
            now_eval = 1795484200.0
            grid_pga = G.pga_for_points(lat, lon, raw_events, now_epoch=now_eval)
            for i, p in enumerate(pts):
                site_telem = ew.build_site_telemetry(p, calm, raw_events, now_epoch=now_eval)
                assert site_telem is not None
                assert grid_pga[i] == site_telem.seismic_pga_g, f"parity mismatch ({mode}) at {p.site_id}"
            assert grid_pga[0] > near_floor and grid_pga[2] == 0.0


# --- 2026-12-09: the feed check starts no threads and has a deadline ------------------------
# On 2026-12-08 at 22:02Z the host ran out of memory. A ThreadPoolExecutor worker started by
# this check died while starting (MemoryError), and Thread.start() waited for it forever: the
# engine froze in its sleep loop for 11.7 h. The check now asks each feed in turn, in the
# caller's thread, inside one deadline. All feeds are mocked; nothing leaves the process.

def _feeds(monkeypatch, usgs=None, emsc=None, geofon=None):
    monkeypatch.setattr(sr, "fetch_usgs_events", usgs or (lambda **kw: []))
    monkeypatch.setattr(sr, "fetch_emsc_events", emsc or (lambda **kw: sr.parse_emsc_geojson(EMSC_REAL_JSON)))
    monkeypatch.setattr(sr, "fetch_geofon_events", geofon or (lambda **kw: []))


def test_feed_check_starts_no_threads(monkeypatch):
    _feeds(monkeypatch)

    def no_threads(self, *a, **k):
        raise AssertionError("the seismic feed check must not start a thread")

    monkeypatch.setattr(threading.Thread, "start", no_threads)
    merged = sr.fetch_multisource_seismic_nepal(include_nemrc=False, include_ws_buffer=False,
                                                now_epoch=1795484200.0)
    assert {e["event_id"] for e in merged} == {"20261124_0000019"}
    assert sr.LAST_FETCH_META["per_source_errors"] == {}


def test_a_memory_error_in_one_feed_is_reported_and_the_others_still_count(monkeypatch):
    def oom(**kw):
        raise MemoryError()

    _feeds(monkeypatch, usgs=oom)
    merged = sr.fetch_multisource_seismic_nepal(include_nemrc=False, include_ws_buffer=False,
                                                now_epoch=1795484200.0)
    assert {e["event_id"] for e in merged} == {"20261124_0000019"}
    assert sr.LAST_FETCH_META["per_source_errors"]["USGS"].startswith("MemoryError")
    assert sr.LAST_FETCH_META["per_source_counts"]["EMSC"] == 1


def test_feeds_not_reached_by_the_deadline_are_skipped_not_awaited(monkeypatch):
    asked = []

    def slow(**kw):
        asked.append("USGS")
        time.sleep(0.3)
        return []

    _feeds(monkeypatch, usgs=slow,
           emsc=lambda **kw: asked.append("EMSC") or [],
           geofon=lambda **kw: asked.append("GEOFON") or [])
    t0 = time.monotonic()
    sr.fetch_multisource_seismic_nepal(include_nemrc=False, include_ws_buffer=False, deadline_s=0.2)
    assert time.monotonic() - t0 < 1.0
    assert asked == ["USGS"]
    errs = sr.LAST_FETCH_META["per_source_errors"]
    assert set(errs) == {"EMSC", "GEOFON"} and all(v.startswith("skipped:") for v in errs.values())


def test_the_default_deadline_is_three_request_timeouts(monkeypatch):
    clock = iter([0.0, 0.0, 2.9, 3.1, 3.2])            # t0, then one reading before each feed
    monkeypatch.setattr(sr.time, "monotonic", lambda: next(clock))
    _feeds(monkeypatch)
    sr.fetch_multisource_seismic_nepal(include_nemrc=False, include_ws_buffer=False, timeout=1.0)
    assert set(sr.LAST_FETCH_META["per_source_errors"]) == {"GEOFON"}   # 3.1 s >= 3 x 1.0 s


def test_the_sleep_loop_survives_a_failed_check_and_still_ends_on_time():
    watcher = sr.SeismicWakeWatcher(wake_min_magnitude=3.5, cooldown_sec=0.0, ws_enabled=False)
    watcher.poll_interval_sec = 0.05                    # the constructor floors it at 5 s
    calls = []

    def oom():
        calls.append(1)
        raise MemoryError()

    t0 = time.monotonic()
    assert watcher.sleep_with_seismic_watch(total_sleep_sec=0.3, baseline_events=[], fetch_fn=oom) is None
    assert 0.25 <= time.monotonic() - t0 < 2.0
    assert len(calls) >= 2                              # it kept polling after the first failure
