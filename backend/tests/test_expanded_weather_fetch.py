"""The Open-Meteo fetch loop: tiers, quota ledger, 429 handling. HTTP is mocked."""

from __future__ import annotations

import io
import json
import urllib.error
from types import SimpleNamespace

import pytest
from app.ingestion import expanded_weather as ew
from app.ingestion import open_meteo_quota as q
from app.ingestion import weather_grid_cache as wgc

NOW = 1_793_380_000.0  # 2026-10-30 ~10:40 UTC


def _sites():
    # three sites in two 0.1-degree cells
    return [
        SimpleNamespace(site_id="a", latitude=28.21, longitude=85.52, elevation_m=3000.0, slope_deg=35.0),
        SimpleNamespace(site_id="b", latitude=28.23, longitude=85.54, elevation_m=3100.0, slope_deg=30.0),
        SimpleNamespace(site_id="c", latitude=28.35, longitude=85.52, elevation_m=2800.0, slope_deg=40.0),
    ]


def _fast_payload():
    hours = (ew.FAST_PAST_DAYS + ew.FORECAST_DAYS) * 24
    return {
        "elevation": 3000.0,
        "current": {"time": "2026-10-30T10:30", "temperature_2m": 5.0, "precipitation": 0.4,
                    "relative_humidity_2m": 80, "surface_pressure": 700.0,
                    "wind_speed_10m": 6.0, "wind_gusts_10m": 11.0, "cloud_cover": 60,
                    "snow_depth": 0.0, "soil_temperature_0cm": 4.0,
                    "soil_moisture_0_to_7cm": 0.3, "soil_moisture_7_to_28cm": 0.32},
        "hourly": {"time": [f"2026-10-{23 + h // 24:02d}T{h % 24:02d}:00" for h in range(hours)],
                   "precipitation": [0.5] * hours, "temperature_2m": [4.0] * hours},
    }


def _slow_payload():
    days = ew.SLOW_PAST_DAYS + ew.FORECAST_DAYS
    return {"elevation": 3000.0,
            "daily": {"time": [f"d{d}" for d in range(days)],
                      "precipitation_sum": [3.0] * days,
                      "temperature_2m_max": [9.0] * days,
                      "temperature_2m_min": [-1.0] * days}}


class FakeOpenMeteo:
    """Answers tier requests; can be told to reject with the provider's real 429 body."""

    def __init__(self, reject_with=None):
        self.calls = []
        self.reject_with = reject_with

    def __call__(self, url, timeout=30):
        self.calls.append(url)
        if self.reject_with:
            body = io.BytesIO(json.dumps({"error": True, "reason": self.reject_with}).encode())
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, body)
        n = url.split("latitude=", 1)[1].split("&", 1)[0].count(",") + 1
        one = _slow_payload() if "&daily=" in url else _fast_payload()
        return [json.loads(json.dumps(one)) for _ in range(n)] if n > 1 else one


@pytest.fixture
def env(tmp_path, monkeypatch):
    cache = wgc.GridCache(path=tmp_path / "wx.json")
    ledger = q.QuotaLedger(path=tmp_path / "quota.json")
    monkeypatch.setattr(ew, "get_weather_cache", lambda: cache)
    monkeypatch.setattr(ew, "get_quota_ledger", lambda: ledger)
    monkeypatch.setattr(ew, "fetch_live_usgs_seismic_nepal", lambda **kw: [])
    monkeypatch.setattr(ew.time, "time", lambda: NOW)
    monkeypatch.setattr(ew.time, "sleep", lambda s: None)
    monkeypatch.setattr(q.time, "time", lambda: NOW)
    fake = FakeOpenMeteo()
    monkeypatch.setattr(ew, "_http_get_json", fake)
    return SimpleNamespace(cache=cache, ledger=ledger, fake=fake, monkeypatch=monkeypatch)


def test_a_cold_start_fetches_each_cell_once_per_tier(env):
    out = ew.fetch_batch_expanded_weather(_sites())
    assert set(out) == {"a", "b", "c"}
    # two distinct cells -> one FAST request and one SLOW request, two locations each
    assert len(env.fake.calls) == 2
    assert sum("&daily=" in u for u in env.fake.calls) == 1
    for u in env.fake.calls:
        assert u.split("latitude=", 1)[1].split("&", 1)[0].count(",") == 1


def test_every_site_reports_live_provenance_on_a_fresh_fetch(env):
    out = ew.fetch_batch_expanded_weather(_sites())
    assert {t.weather_provenance for t in out.values()} == {wgc.LIVE}
    assert {t.weather_age_s for t in out.values()} == {0.0}


def test_spending_is_recorded_at_the_documented_weight(env):
    ew.fetch_batch_expanded_weather(_sites())
    fast_vars, fast_days = ew._TIER_SHAPE[wgc.FAST]
    slow_vars, slow_days = ew._TIER_SHAPE[wgc.SLOW]
    expected = q.request_weight(2, fast_vars, fast_days) + q.request_weight(2, slow_vars, slow_days)
    assert env.ledger.spent(86400.0, now=NOW) == pytest.approx(expected)


def test_a_warm_cache_costs_zero_calls(env):
    ew.fetch_batch_expanded_weather(_sites())
    env.fake.calls.clear()
    out = ew.fetch_batch_expanded_weather(_sites())
    assert env.fake.calls == []
    assert set(out) == {"a", "b", "c"}


def test_a_daily_429_stops_fetching_at_once_and_blocks_later_cycles(env):
    env.fake.reject_with = "Daily API request limit exceeded. Please try again tomorrow."
    out = ew.fetch_batch_expanded_weather(_sites())
    assert len(env.fake.calls) == 1, "must not keep hammering after a rejection"
    assert out == {}, "nothing cached yet, so absence - never invented weather"
    assert env.ledger.blocked_for(now=NOW) > 0
    assert "daily" in env.ledger.block_reason

    env.fake.calls.clear()
    ew.fetch_batch_expanded_weather(_sites())
    assert env.fake.calls == [], "a blocked ledger must not send"


def test_a_rejected_request_is_not_counted_as_spent(env):
    env.fake.reject_with = "Daily API request limit exceeded."
    ew.fetch_batch_expanded_weather(_sites())
    assert env.ledger.spent(86400.0, now=NOW) == 0.0


def test_an_exhausted_budget_sends_nothing(env):
    env.ledger.record(env.ledger.daily_budget, now=NOW - 60)
    out = ew.fetch_batch_expanded_weather(_sites())
    assert env.fake.calls == []
    assert out == {}


def test_cached_tiers_are_served_and_labelled_stale_while_blocked(env):
    ew.fetch_batch_expanded_weather(_sites())          # warm both tiers at NOW
    later = NOW + 2 * 3600                              # FAST past its 1 h TTL, inside 3 h cap
    env.monkeypatch.setattr(ew.time, "time", lambda: later)
    env.monkeypatch.setattr(q.time, "time", lambda: later)
    env.fake.reject_with = "Daily API request limit exceeded."
    out = ew.fetch_batch_expanded_weather(_sites())
    assert set(out) == {"a", "b", "c"}
    assert {t.weather_provenance for t in out.values()} == {wgc.STALE}


def test_past_the_staleness_cap_sites_go_absent_not_stale(env):
    ew.fetch_batch_expanded_weather(_sites())
    much_later = NOW + wgc.MAX_STALE_S + 60
    env.monkeypatch.setattr(ew.time, "time", lambda: much_later)
    env.monkeypatch.setattr(q.time, "time", lambda: much_later)
    env.fake.reject_with = "Daily API request limit exceeded."
    assert ew.fetch_batch_expanded_weather(_sites()) == {}


def test_db_snapshot_entries_are_never_read_as_live_weather(env):
    """Regression test for the 72x rain understatement.

    A synthetic DB-snapshot entry under the plain cell key, freshly stamped, used to make
    the fetcher skip the real request and parse rain_72h from current precipitation.
    Now the fetcher reads tier keys only: it must still fetch, and the telemetry must
    come from the real payload.
    """
    for s in _sites():
        key = wgc.grid_key(s.latitude, s.longitude)
        env.cache._entries[key] = {"fetched_utc": NOW, "payload": None,
                                   "metrics": {"rain_72h_mm": 144.0},
                                   "source": wgc.DB_SNAPSHOT_SYNTHETIC}
    out = ew.fetch_batch_expanded_weather(_sites())
    assert len(env.fake.calls) == 2, "the snapshot must not count as a fresh fetch"
    # the fake payload has 0.5 mm in every hour -> 72 h = 36 mm, not 144 and not 144/72
    assert out["a"].rain_72h_mm == pytest.approx(36.0)


def test_a_block_recorded_by_another_process_is_respected(env):
    """The API must not send while the orchestrator's ledger records a provider block."""
    other = q.QuotaLedger(path=env.ledger.path)
    other.note_rejection("Daily API request limit exceeded.", now=NOW)
    other.sync()
    ew.fetch_batch_expanded_weather(_sites())
    assert env.fake.calls == []


def test_tiers_fetched_by_another_process_are_used_not_refetched(env):
    """Fresh tiers saved by the orchestrator must stop the API spending quota on them."""
    other = wgc.GridCache(path=env.cache.path)
    for s in _sites():
        cell = wgc.grid_key(s.latitude, s.longitude)
        other.put(wgc.tier_key(cell, wgc.FAST), _fast_payload(), now=NOW)
        other.put(wgc.tier_key(cell, wgc.SLOW), _slow_payload(), now=NOW)
    other.save()
    out = ew.fetch_batch_expanded_weather(_sites())
    assert env.fake.calls == []
    assert set(out) == {"a", "b", "c"}
