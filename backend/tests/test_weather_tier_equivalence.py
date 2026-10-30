"""Proof that splitting the Open-Meteo request changes nothing the physics sees.

The orchestrator used to fetch one payload holding 31 days of hourly AND daily data. It
now fetches a FAST payload (current + 8 days of hourly) and a SLOW payload (31 days of
daily) and recombines them. If the parser's output differed between the two, every site's
factor of safety would silently shift. These tests build a full payload, cut it into the
two tiers exactly as Open-Meteo returns them, and require every telemetry field to match.

The payloads are SYNTHETIC but carry Open-Meteo's real structure: hourly arrays that end
with a 24-hour forecast day, a 15-minute-resolution ``current.time``, and daily arrays
whose last element is the forecast day. Whether the provider really returns the same
hourly values for past_days=7 as for the tail of past_days=30 is a claim about the
provider, checked live by ``backend/scripts/verify_weather_tier_split.py``.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from app.ingestion import expanded_weather as ew
from app.ingestion.weather_grid_cache import extract_metrics_from_payload, merge_tier_payloads

PAST_FULL = 30
FORECAST = 1


def _full_payload(rng, now: datetime, grid_elev=2400.0, rain_hours=None,
                  temp_base=6.0, hourly_gaps=0):
    """A full single-request payload: 31 days of hourly and daily data plus current."""
    day0 = (now - timedelta(days=PAST_FULL)).replace(hour=0, minute=0, second=0, microsecond=0)
    n_h = (PAST_FULL + FORECAST) * 24
    times = [(day0 + timedelta(hours=h)).strftime("%Y-%m-%dT%H:00") for h in range(n_h)]
    precip = np.round(np.clip(rng.gamma(0.3, 2.0, n_h) - 0.4, 0, None), 1)
    if rain_hours is not None:
        precip = np.zeros(n_h)
        for h, mm in rain_hours.items():
            precip[h] = mm
    diurnal = 7.0 * np.sin(2 * np.pi * (np.arange(n_h) % 24 - 9) / 24.0)
    temps = np.round(temp_base + diurnal + rng.normal(0, 1.5, n_h), 1).astype(object)
    for g in rng.choice(n_h, size=hourly_gaps, replace=False) if hourly_gaps else []:
        temps[g] = None

    n_d = PAST_FULL + FORECAST
    daily_precip = [round(float(sum(precip[d * 24:(d + 1) * 24])), 1) for d in range(n_d)]
    t_num = [t if t is not None else np.nan for t in temps]
    daily_tmax = [round(float(np.nanmax(t_num[d * 24:(d + 1) * 24])), 1) for d in range(n_d)]
    daily_tmin = [round(float(np.nanmin(t_num[d * 24:(d + 1) * 24])), 1) for d in range(n_d)]

    return {
        "latitude": 28.2, "longitude": 85.5, "elevation": grid_elev,
        "timezone": "GMT", "utc_offset_seconds": 0,
        "current": {
            "time": now.strftime("%Y-%m-%dT%H:%M"),
            "temperature_2m": round(float(rng.normal(temp_base, 3)), 1),
            "relative_humidity_2m": int(rng.integers(30, 100)),
            "precipitation": round(float(rng.gamma(0.5, 1.0)), 1),
            "surface_pressure": round(float(rng.normal(760, 8)), 1),
            "wind_speed_10m": round(float(rng.gamma(2, 3)), 1),
            "wind_gusts_10m": round(float(rng.gamma(3, 4)), 1),
            "cloud_cover": int(rng.integers(0, 101)),
            "snow_depth": round(float(max(0.0, rng.normal(0.05, 0.1))), 2),
            "soil_temperature_0cm": round(float(rng.normal(temp_base, 4)), 1),
            "soil_moisture_0_to_7cm": round(float(rng.uniform(0.05, 0.45)), 3),
            "soil_moisture_7_to_28cm": round(float(rng.uniform(0.05, 0.45)), 3),
        },
        "hourly": {"time": times, "precipitation": [float(x) for x in precip],
                   "temperature_2m": list(temps)},
        "daily": {"time": [(day0 + timedelta(days=d)).strftime("%Y-%m-%d") for d in range(n_d)],
                  "precipitation_sum": daily_precip,
                  "temperature_2m_max": daily_tmax,
                  "temperature_2m_min": daily_tmin},
    }


def _split(full):
    """Cut a full payload into the FAST and SLOW payloads Open-Meteo would return."""
    keep = (ew.FAST_PAST_DAYS + ew.FORECAST_DAYS) * 24
    top = {k: v for k, v in full.items() if k not in ("current", "hourly", "daily")}
    fast = dict(top, current=dict(full["current"]),
                hourly={k: list(v[-keep:]) for k, v in full["hourly"].items()})
    slow = dict(top, daily={k: list(v) for k, v in full["daily"].items()})
    return fast, slow


def _site(elev=2900.0, slope=34.0, lat=28.21, lon=85.52):
    return SimpleNamespace(site_id="t", latitude=lat, longitude=lon,
                           elevation_m=elev, slope_deg=slope)


QUAKES = [{"lat": 28.0, "lon": 85.3, "mag": 4.6, "depth_km": 12.0, "time": 0}]


def _assert_identical(site, full, merged):
    a = ew.build_site_telemetry(site, full, QUAKES, now_epoch=1_000.0)
    b = ew.build_site_telemetry(site, merged, QUAKES, now_epoch=1_000.0)
    assert (a is None) == (b is None)
    if a is None:
        return
    da, db = dataclasses.asdict(a), dataclasses.asdict(b)
    diff = {k: (da[k], db[k]) for k in da if da[k] != db[k]}
    assert not diff, f"split changed the parser's output: {diff}"


@pytest.mark.parametrize("hour,minute", [(0, 0), (0, 45), (6, 15), (11, 30), (17, 0), (23, 45)])
def test_split_is_lossless_at_every_time_of_day(hour, minute):
    now = datetime(2026, 10, 30, hour, minute, tzinfo=timezone.utc)
    rng = np.random.default_rng(1000 + hour * 60 + minute)
    full = _full_payload(rng, now)
    _assert_identical(_site(), full, merge_tier_payloads(*_split(full)))


@pytest.mark.parametrize("seed", range(40))
def test_split_is_lossless_across_random_weather(seed):
    rng = np.random.default_rng(seed)
    now = datetime(2026, 10, 30, int(rng.integers(0, 24)), int(rng.choice([0, 15, 30, 45])),
                   tzinfo=timezone.utc)
    full = _full_payload(rng, now, grid_elev=float(rng.uniform(800, 5200)),
                         temp_base=float(rng.uniform(-18, 22)),
                         hourly_gaps=int(rng.integers(0, 6)))
    site = _site(elev=float(rng.uniform(600, 5600)), slope=float(rng.uniform(10, 60)))
    _assert_identical(site, full, merge_tier_payloads(*_split(full)))


def test_split_is_lossless_for_a_cloudburst_in_the_last_three_hours():
    now = datetime(2026, 10, 30, 14, 15, tzinfo=timezone.utc)
    now_idx = PAST_FULL * 24 + 14
    full = _full_payload(np.random.default_rng(7), now,
                         rain_hours={now_idx: 48.0, now_idx - 1: 31.0, now_idx - 2: 12.5})
    merged = merge_tier_payloads(*_split(full))
    _assert_identical(_site(), full, merged)
    telem = ew.build_site_telemetry(_site(), merged, [], now_epoch=1.0)
    assert telem.rain_72h_mm == pytest.approx(91.5)
    assert telem.rain_peak_1h_mm == pytest.approx(48.0)
    assert telem.dahal_hasegawa_cloudburst is True


def test_split_is_lossless_through_a_freeze_thaw_month():
    # Site and model grid at the same altitude, so the lapse-rate correction is zero and
    # a 0.5 C mean with a +/-7 C diurnal swing genuinely straddles freezing every day.
    now = datetime(2026, 10, 30, 9, 0, tzinfo=timezone.utc)
    full = _full_payload(np.random.default_rng(11), now, grid_elev=4800.0, temp_base=0.5)
    merged = merge_tier_payloads(*_split(full))
    _assert_identical(_site(elev=4800.0), full, merged)
    assert ew.build_site_telemetry(_site(elev=4800.0), merged, [], 1.0).freeze_thaw_cycles_30d > 0


def test_rain_that_has_not_fallen_yet_is_not_counted():
    """Rain only in the forecast hours: the trailing 72 h must read zero, both ways."""
    now = datetime(2026, 10, 30, 8, 0, tzinfo=timezone.utc)
    now_idx = PAST_FULL * 24 + 8
    full = _full_payload(np.random.default_rng(3), now,
                         rain_hours={now_idx + 2: 60.0, now_idx + 9: 40.0})
    merged = merge_tier_payloads(*_split(full))
    _assert_identical(_site(), full, merged)
    assert ew.build_site_telemetry(_site(), merged, [], 1.0).rain_72h_mm == 0.0
    # and the grid's metrics no longer count the forecast either
    assert extract_metrics_from_payload(merged)["rain_72h_mm"] == 0.0


def test_grid_metrics_agree_with_the_site_parser():
    """The valley grid and the alerting path must read the same rain from one payload."""
    for seed in range(15):
        rng = np.random.default_rng(500 + seed)
        now = datetime(2026, 10, 30, int(rng.integers(0, 24)), 0, tzinfo=timezone.utc)
        full = _full_payload(rng, now)
        merged = merge_tier_payloads(*_split(full))
        m = extract_metrics_from_payload(merged)
        t = ew.build_site_telemetry(_site(), merged, [], 1.0)
        assert m["rain_72h_mm"] == pytest.approx(t.rain_72h_mm, abs=0.01)
        assert m["rain_peak_1h_mm"] == pytest.approx(t.rain_peak_1h_mm, abs=0.01)
        assert m["api_rain_30d_mm"] == pytest.approx(t.api_rain_30d_mm, abs=0.01)


def test_grid_metrics_omit_what_the_payload_lacks():
    """No plausible defaults: a missing input leaves its metric absent."""
    m = extract_metrics_from_payload({"current": {"temperature_2m": 4.0}})
    assert m == {"temp_2m_c": 4.0}
    assert extract_metrics_from_payload({}) == {}


def test_the_fast_tier_carries_enough_hourly_history_for_every_window():
    """The parser's longest hourly window is 168 h, so FAST must hold at least 7 days."""
    assert ew.FAST_PAST_DAYS * 24 >= 168
    assert ew.SLOW_PAST_DAYS >= 30
