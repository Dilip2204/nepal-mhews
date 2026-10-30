"""Expanded Real-Time Multi-Parameter Weather, Land-Surface & Seismic Ingestion Engine.

Batches live data fetches across all 491+ sites of interest from Open-Meteo
and USGS FDSN, ingesting:
  - Trailing 72h cumulative precipitation & 1h peak cloudburst intensity (sliced to current UTC hour)
  - Trailing 30-day Antecedent Precipitation Index (`api_rain_30d_mm`, decay k=0.88)
  - 2m air temperature, 0cm land-surface temperature (`lst_mean_c`), & 7-day PDD snowmelt index
  - Daily diurnal temperature swing (`diurnal_lst_range_c`) & 30-day freeze-thaw 0°C crossings
  - Root-zone volumetric soil moisture (`rootzone_moisture_vwc`, m^3/m^3) & snow depth -> SWE (`snow_water_equivalent_mm`)
  - Surface barometric pressure, synoptic pressure deficit, cloud cover, 10m wind/gusts, & relative humidity
  - USGS real-time seismic ShakeMap / magnitude triggers

Zero-Fabrication Rule:
  - On transient network failure, failed chunks are omitted from the returned dict rather
    than populated with invented `2.5 mm / 8.0 °C` weather numbers, allowing callers to fall
    back transparently to the last timestamped DB snapshot or report absence.
"""

import json
import logging
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from app.ingestion.hydro_imerg import compute_antecedent_precipitation_index
from app.ingestion.open_meteo_quota import get_quota_ledger, request_weight
from app.ingestion.weather_grid_cache import (
    FAST,
    LIVE,
    SLOW,
    SLOW_MAX_STALE_S,
    STALE,
    GridCache,
    cell_centre,
    get_weather_grid_cache,
    grid_key,
    tier_key,
)
from app.ingestion.weather_grid_cache import (
    resolve_hourly_now_index as _resolve_hourly_now_index,
)

logger = logging.getLogger("nepal_mhews.expanded_weather")

def get_weather_cache() -> GridCache:
    """The process-wide grid cache, shared with the valley grid.

    There used to be two singletons over the same file, each saving its own in-memory
    copy - last writer won, so one could silently erase the other's fetched data.
    """
    return get_weather_grid_cache()


@dataclass
class LiveSiteTelemetry:
    site_id: str
    latitude: float
    longitude: float
    elevation_m: float
    slope_deg: float
    timestamp_utc: float
    rain_72h_mm: float
    rain_peak_1h_mm: float
    api_rain_30d_mm: float
    temp_2m_c: float
    lst_mean_c: float
    diurnal_lst_range_c: float
    freeze_thaw_cycles_30d: int
    pdd_days: float
    snow_water_equivalent_mm: float
    rootzone_moisture_vwc: float
    surface_albedo: float
    surface_pressure_hpa: float
    pressure_deficit_hpa: float
    cloud_cover_pct: float
    wind_speed_10m_kmh: float
    wind_gusts_kmh: float
    relative_humidity_pct: float
    wind_surcharge_kpa: float
    dahal_hasegawa_cloudburst: bool
    cyclonic_depression_flag: bool
    seismic_pga_g: float
    seismic_mag: float
    #: Age of the Open-Meteo payload this reading was built from, in seconds. 0.0 means
    #: it was fetched in this cycle. Defaulted so existing constructors keep working.
    weather_age_s: float = 0.0
    #: LIVE | CACHED | STALE - see app/ingestion/weather_grid_cache.py. A consumer that
    #: cares about freshness must read this rather than assume the reading is current.
    weather_provenance: str = LIVE


def compute_standard_barometric_pressure(elevation_m: float) -> float:
    """Standard international barometric formula for pressure at elevation h (m)."""
    h = max(0.0, float(elevation_m))
    return 1013.25 * math.pow(1.0 - 2.25577e-5 * h, 5.25588)


def compute_wind_snow_surcharge_kpa(wind_speed_kmh: float, slope_deg: float, elevation_m: float) -> float:
    """Calculate physical snowdrift overburden surcharge load q_s (kPa) on lee avalanche slopes.

    Above 3800m (alpine/nival zone), high winds (>30 km/h) transport loose snow onto
    steep release slopes (30°-55°), adding dangerous slab surcharge.
    """
    if elevation_m < 3800.0 or slope_deg < 28.0 or slope_deg > 60.0:
        return 0.0
    if wind_speed_kmh <= 25.0:
        return 0.0
    excess_wind = min(wind_speed_kmh - 25.0, 75.0)
    return float(np.clip(0.08 * math.pow(excess_wind / 20.0, 1.4), 0.0, 1.2))


def fetch_live_usgs_seismic_nepal(min_magnitude: float = 3.0, lookback_hours: int = 48) -> List[Dict[str, Any]]:
    """Query USGS FDSN Earthquake Catalog for Nepal bounding box [26N, 31N, 80E, 89E]."""
    now_epoch = time.time()
    start_time_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_epoch - lookback_hours * 3600))
    url = (
        f"https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson"
        f"&minmagnitude={min_magnitude}"
        f"&minlatitude=26.0&maxlatitude=31.0"
        f"&minlongitude=80.0&maxlongitude=89.0"
        f"&starttime={start_time_iso}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Nepal-MHEWS/1.0"})
    events: List[Dict[str, Any]] = []
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            for feat in data.get("features", []):
                coords = feat.get("geometry", {}).get("coordinates", [0, 0, 0])
                props = feat.get("properties", {})
                mag_val = props.get("mag")
                if mag_val is None:
                    continue
                events.append(
                    {
                        "mag": float(mag_val),
                        "place": props.get("place", "Nepal Region"),
                        "lon": float(coords[0]),
                        "lat": float(coords[1]),
                        "depth_km": float(coords[2]),
                        "time": props.get("time", 0),
                    }
                )
    except Exception as exc:
        logger.debug("USGS FDSN seismic fetch unavailable: %s", exc)
    return events




# ---------------------------------------------------------------------------
# Open-Meteo request shapes.
#
# One request used to fetch everything: 11 current variables, hourly rain/temperature
# and daily rain/Tmax/Tmin over 31 days. Open-Meteo weights calls by variable count and
# time span, which made that ~3.5 call-units per location - see open_meteo_quota.py for
# the arithmetic and the measured consequence (the free tier exhausted every day).
#
# The request is split by how fast its contents change. Past days do not change, so
# the 30-day daily history is fetched once per UTC day; only current conditions and the
# trailing hours are refreshed through the day. The parser below receives the two halves
# recombined into the exact payload shape it always read, so its arithmetic is
# untouched - tests/test_weather_tier_equivalence.py replays real payloads to prove it.
# ---------------------------------------------------------------------------

FAST_CURRENT_VARS = (
    "temperature_2m", "relative_humidity_2m", "precipitation", "surface_pressure",
    "wind_speed_10m", "wind_gusts_10m", "cloud_cover", "snow_depth",
    "soil_temperature_0cm", "soil_moisture_0_to_7cm", "soil_moisture_7_to_28cm",
)
FAST_HOURLY_VARS = ("precipitation", "temperature_2m")
#: The parser's longest hourly window is 168 h (7-day positive degree days).
FAST_PAST_DAYS = 7
SLOW_DAILY_VARS = ("precipitation_sum", "temperature_2m_max", "temperature_2m_min")
#: 30 days of daily rain feed the antecedent precipitation index and freeze-thaw count.
SLOW_PAST_DAYS = 30
FORECAST_DAYS = 1

#: (variables, days) per tier, as Open-Meteo weights them. Duplicate names across the
#: current and hourly blocks are counted twice: over-counting stops us early, never late.
_TIER_SHAPE = {
    FAST: (len(FAST_CURRENT_VARS) + len(FAST_HOURLY_VARS), FAST_PAST_DAYS + FORECAST_DAYS),
    SLOW: (len(SLOW_DAILY_VARS), SLOW_PAST_DAYS + FORECAST_DAYS),
}


def _tier_url(tier: str, lats: List[float], lons: List[float]) -> str:
    loc = f"latitude={','.join(map(str, lats))}&longitude={','.join(map(str, lons))}"
    if tier == FAST:
        return (
            f"https://api.open-meteo.com/v1/forecast?{loc}"
            f"&current={','.join(FAST_CURRENT_VARS)}"
            f"&hourly={','.join(FAST_HOURLY_VARS)}"
            f"&past_days={FAST_PAST_DAYS}&forecast_days={FORECAST_DAYS}&timezone=UTC"
        )
    return (
        f"https://api.open-meteo.com/v1/forecast?{loc}"
        f"&daily={','.join(SLOW_DAILY_VARS)}"
        f"&past_days={SLOW_PAST_DAYS}&forecast_days={FORECAST_DAYS}&timezone=UTC"
    )


def _http_get_json(url: str, timeout: int = 30) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "Nepal-MHEWS/1.0 (Disaster-Research)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _rejection_reason(err: urllib.error.HTTPError) -> str:
    """The provider's own words for a 429, e.g. 'Daily API request limit exceeded...'."""
    try:
        return str(json.loads(err.read().decode("utf-8")).get("reason") or err.reason)
    except Exception:
        return str(getattr(err, "reason", "") or err)


def build_site_telemetry(
    site_obj: Any,
    data: Dict[str, Any],
    seismic_events: List[Dict[str, Any]],
    now_epoch: float,
    weather_age_s: float = 0.0,
    weather_provenance: str = LIVE,
) -> Optional[LiveSiteTelemetry]:
    """Turn one Open-Meteo payload into a site's telemetry. Pure: no I/O.

    Returns ``None`` when the payload lacks a current temperature, the same condition
    under which the site was skipped before this was extracted from the fetch loop.
    """
    cur = data.get("current") or {}
    hourly = data.get("hourly") or {}
    daily = data.get("daily") or {}

    precip_hourly = [float(x or 0.0) for x in (hourly.get("precipitation") or [])]
    # Missing hours are kept as None IN PLACE. Dropping them used to shift every later
    # entry off the time axis, so one gap weeks ago slid the 7-day window by an hour -
    # eventually into the forecast.
    raw_temp_hourly = [
        float(x) if x is not None else None
        for x in (hourly.get("temperature_2m") or [])
    ]
    hourly_times = hourly.get("time") or []
    grid_elevation = float(data.get("elevation", site_obj.elevation_m))

    # Adiabatic lapse-rate (-6.5°C/km) from NWP grid elevation to true 30m DEM altitude
    elev_diff_km = (site_obj.elevation_m - grid_elevation) / 1000.0
    temp_lapse_offset = -6.5 * elev_diff_km
    temp_hourly = [t + temp_lapse_offset if t is not None else None for t in raw_temp_hourly]

    # Trailing 72-hour cumulative precipitation ending at current UTC hour
    now_idx = _resolve_hourly_now_index(hourly_times, cur.get("time"), len(precip_hourly))
    past_72_rain = (
        precip_hourly[max(0, now_idx - 71) : now_idx + 1] if precip_hourly else []
    )
    cur_precip = float(cur.get("precipitation") or 0.0)
    rain_72h = float(sum(past_72_rain)) if past_72_rain else cur_precip
    rain_peak_1h = float(max(past_72_rain)) if past_72_rain else cur_precip

    # Trailing 7-day Positive Degree Days (168 hours ending at current UTC hour)
    t_now_idx = _resolve_hourly_now_index(hourly_times, cur.get("time"), len(temp_hourly))
    past_7d_temps = [
        t for t in temp_hourly[max(0, t_now_idx - 167) : t_now_idx + 1] if t is not None
    ] if temp_hourly else []
    pdd_days = (
        sum(max(0.0, t) for t in past_7d_temps) / 24.0 if past_7d_temps else 0.0
    )

    # 30-day Antecedent Precipitation Index (API, decay k=0.88) & 30d Freeze-Thaw Cycles
    daily_precip_all = [
        float(x or 0.0) for x in (daily.get("precipitation_sum") or [])
    ]
    # Exclude tomorrow's forecast day (last element when forecast_days=1)
    past_30d_daily_rain = (
        daily_precip_all[:-1][-30:]
        if len(daily_precip_all) > 1
        else daily_precip_all[-30:]
    )
    api_30d = (
        compute_antecedent_precipitation_index(past_30d_daily_rain, decay_k=0.88)
        if past_30d_daily_rain
        else rain_72h
    )

    tmax_raw = [x for x in (daily.get("temperature_2m_max") or []) if x is not None]
    tmin_raw = [x for x in (daily.get("temperature_2m_min") or []) if x is not None]
    n_days = min(len(tmax_raw), len(tmin_raw))
    past_days_n = max(0, n_days - 1) if n_days > 1 else n_days
    freeze_thaw_30d = 0
    diurnal_range_c = 10.0
    if past_days_n > 0:
        tmax_30 = [float(tmax_raw[k]) + temp_lapse_offset for k in range(past_days_n)][-30:]
        tmin_30 = [float(tmin_raw[k]) + temp_lapse_offset for k in range(past_days_n)][-30:]
        freeze_thaw_30d = sum(
            1 for t_lo, t_hi in zip(tmin_30, tmax_30) if t_lo < 0.0 < t_hi
        )
        recent_swings = [
            max(1.5, hi - lo) for lo, hi in zip(tmin_30[-3:], tmax_30[-3:])
        ]
        if recent_swings:
            diurnal_range_c = float(np.mean(recent_swings))

    if cur.get("temperature_2m") is None:
        return None
    temp_2m = float(cur["temperature_2m"]) + temp_lapse_offset
    raw_soil_t = cur.get("soil_temperature_0cm")
    lst_mean_c = (
        float(raw_soil_t) + temp_lapse_offset if raw_soil_t is not None else temp_2m
    )

    # Root-zone volumetric water content (m^3/m^3)
    vwc_raw = cur.get("soil_moisture_7_to_28cm")
    if vwc_raw is None:
        vwc_raw = cur.get("soil_moisture_0_to_7cm")
    rootzone_vwc = float(np.clip(float(vwc_raw), 0.02, 0.55)) if vwc_raw is not None else 0.18

    # Real snow depth (m) -> Snow Water Equivalent (mm, ~300 kg/m^3 settled mountain snow density)
    snow_depth_m = max(0.0, float(cur.get("snow_depth") or 0.0))
    swe_mm = round(snow_depth_m * 300.0, 1)

    # Physical broadband surface albedo from snowpack & elevation zone
    if swe_mm >= 15.0:
        albedo = 0.62
    elif swe_mm > 1.0:
        albedo = 0.42
    elif site_obj.elevation_m >= 4300.0:
        albedo = 0.25
    else:
        albedo = 0.17

    std_pres = compute_standard_barometric_pressure(site_obj.elevation_m)
    surf_pres = float(cur.get("surface_pressure") or std_pres)
    pres_deficit = surf_pres - std_pres

    cloud_pct = float(cur.get("cloud_cover") or 0.0)
    wind_spd = float(cur.get("wind_speed_10m") or 0.0)
    wind_gst = float(cur.get("wind_gusts_10m") or wind_spd)
    rh_pct = float(cur.get("relative_humidity_2m") or 50.0)

    wind_surcharge = compute_wind_snow_surcharge_kpa(
        wind_spd, site_obj.slope_deg, site_obj.elevation_m
    )
    cloudburst_flag = rain_peak_1h >= 25.0
    cyclonic_flag = pres_deficit <= -10.0 and cloud_pct >= 75.0

    # Localized seismic PGA from real USGS FDSN catalog (0.0g quiescent baseline when no event <120 km)
    site_pga = 0.0
    site_mag = 0.0
    for ev in seismic_events:
        dist_km = math.hypot(
            (site_obj.longitude - ev["lon"])
            * 111.0
            * math.cos(math.radians(site_obj.latitude)),
            (site_obj.latitude - ev["lat"]) * 111.0,
        )
        if dist_km < 120.0 and ev["mag"] > site_mag:
            site_mag = ev["mag"]
            hypo_dist = math.hypot(dist_km, max(ev.get("depth_km", 10.0), 5.0))
            est_pga = (
                math.pow(
                    10.0,
                    0.24 * ev["mag"] - math.log10(hypo_dist) - 0.0025 * hypo_dist,
                )
                * 0.12
            )
            site_pga = max(site_pga, float(np.clip(est_pga, 0.0, 0.65)))

    return LiveSiteTelemetry(
        site_id=site_obj.site_id,
        latitude=site_obj.latitude,
        longitude=site_obj.longitude,
        elevation_m=site_obj.elevation_m,
        slope_deg=site_obj.slope_deg,
        timestamp_utc=now_epoch,
        rain_72h_mm=round(rain_72h, 2),
        rain_peak_1h_mm=round(rain_peak_1h, 2),
        api_rain_30d_mm=round(api_30d, 2),
        temp_2m_c=round(temp_2m, 2),
        lst_mean_c=round(lst_mean_c, 2),
        diurnal_lst_range_c=round(diurnal_range_c, 2),
        freeze_thaw_cycles_30d=int(freeze_thaw_30d),
        pdd_days=round(pdd_days, 2),
        snow_water_equivalent_mm=swe_mm,
        rootzone_moisture_vwc=round(rootzone_vwc, 3),
        surface_albedo=round(albedo, 3),
        surface_pressure_hpa=round(surf_pres, 1),
        pressure_deficit_hpa=round(pres_deficit, 1),
        cloud_cover_pct=round(cloud_pct, 1),
        wind_speed_10m_kmh=round(wind_spd, 1),
        wind_gusts_kmh=round(wind_gst, 1),
        relative_humidity_pct=round(rh_pct, 1),
        wind_surcharge_kpa=round(wind_surcharge, 3),
        dahal_hasegawa_cloudburst=cloudburst_flag,
        cyclonic_depression_flag=cyclonic_flag,
        seismic_pga_g=round(site_pga, 4),
        seismic_mag=round(site_mag, 1),
        weather_age_s=round(weather_age_s, 1),
        weather_provenance=weather_provenance,
    )


def fetch_batch_expanded_weather(
    sites: List[Any],
    batch_size: int = 50,
) -> Dict[str, LiveSiteTelemetry]:
    """Fetch live multi-variable weather and land-surface state for SiteInfo objects.

    One request per grid cell rather than per site, split into a FAST and a SLOW tier,
    and spent through the persisted quota ledger so the free tier is never exceeded by
    this process. A site is reported only when both tiers are inside their staleness
    caps; otherwise it is absent, never filled.
    """
    results: Dict[str, LiveSiteTelemetry] = {}
    now_epoch = time.time()

    # Step 1: real-time regional earthquakes from USGS FDSN
    seismic_events = fetch_live_usgs_seismic_nepal(min_magnitude=3.2, lookback_hours=36)

    # Step 2: work out the minimum set of (tier, cell) requests.
    cache = get_weather_cache()
    ledger = get_quota_ledger()
    # Other processes (the API serves per-site requests through this same function)
    # share the quota and the cache. See what they spent and fetched before planning.
    cache.refresh()
    ledger.sync()
    cell_of = [grid_key(s.latitude, s.longitude) for s in sites]
    cells = list(dict.fromkeys(cell_of))

    def usable(cell: str, tier: str) -> bool:
        if tier == SLOW:
            return cache.get_any(tier_key(cell, SLOW), now=now_epoch,
                                 ttl_s=SLOW_MAX_STALE_S, max_stale_s=SLOW_MAX_STALE_S) is not None
        return cache.get_any(tier_key(cell, FAST), now=now_epoch) is not None

    fast_need = [c for c in cells if not cache.tier_is_fresh(c, FAST, now=now_epoch)]
    slow_need = [c for c in cells if not cache.tier_is_fresh(c, SLOW, now=now_epoch)]
    # Cells with nothing usable go first: a site needs both tiers to report at all.
    plan = (
        [(FAST, c) for c in fast_need if not usable(c, FAST)]
        + [(SLOW, c) for c in slow_need if not usable(c, SLOW)]
        + [(FAST, c) for c in fast_need if usable(c, FAST)]
        + [(SLOW, c) for c in slow_need if usable(c, SLOW)]
    )
    # Printed, not logged: the orchestrator's stdout IS the operational log and it runs at
    # WARNING level, so an info-level line would be invisible exactly where it is needed.
    print(
        f"      Open-Meteo: {len(sites)} sites -> {len(cells)} cells; "
        f"{len(fast_need)} fast + {len(slow_need)} slow refreshes due; {ledger.summary()}",
        flush=True,
    )

    # Step 3: fetch, batch by batch, inside the budget.
    fetched = {FAST: 0, SLOW: 0}
    stop_reason = ""
    i = 0
    while i < len(plan):
        tier = plan[i][0]
        batch: List[str] = []
        while i < len(plan) and plan[i][0] == tier and len(batch) < batch_size:
            batch.append(plan[i][1])
            i += 1
        units = request_weight(len(batch), *_TIER_SHAPE[tier])

        now = time.time()
        if ledger.blocked_for(now) > 0:
            stop_reason = (f"provider block, {ledger.blocked_for(now) / 60:.0f} min left "
                           f"({ledger.block_reason})")
            break
        ok, why = ledger.check(units, now)
        if not ok:
            stop_reason = why
            break
        wait = ledger.minute_wait(units, now)
        if wait == float("inf"):
            stop_reason = f"a {units:.0f}-unit batch exceeds the per-minute budget"
            break
        if wait > 0:
            time.sleep(wait)

        centres = [cell_centre(c) for c in batch]
        url = _tier_url(tier, [round(a, 4) for a, _b in centres], [round(b, 4) for _a, b in centres])
        try:
            raw = _http_get_json(url)
        except urllib.error.HTTPError as http_err:
            if http_err.code == 429:
                reason = _rejection_reason(http_err)
                ledger.note_rejection(reason)
                ledger.sync()   # publish the block to the other processes at once
                stop_reason = f"HTTP 429: {reason}"
                break
            logger.warning("Open-Meteo %s batch of %d cells failed (HTTP %s); skipped",
                           tier, len(batch), http_err.code)
            continue
        except Exception as exc:
            logger.warning("Open-Meteo %s batch of %d cells failed (%s); skipped",
                           tier, len(batch), exc)
            continue

        ledger.record(units)
        ledger.sync()           # publish the spend before the next batch is judged
        responses = raw if isinstance(raw, list) else [raw]
        if len(responses) != len(batch):
            logger.warning("Open-Meteo %s batch returned %d payloads for %d cells; not cached",
                           tier, len(responses), len(batch))
            continue
        for cell, payload in zip(batch, responses):
            cache.put(tier_key(cell, tier), payload, now=now_epoch)
        fetched[tier] += len(batch)

    cache.prune(now_epoch)
    cache.save()
    ledger.save()
    if stop_reason:
        print(f"      Open-Meteo: stopped fetching - {stop_reason}; other cells fall back "
              f"to cache inside its staleness caps", flush=True)

    # Step 4: telemetry for every site from its own cell's two tiers.
    #
    # A site whose cell lacks either tier inside its cap is SKIPPED. Absent is a correct
    # outcome; a comforting old rainfall figure during a storm is not.
    stale_served = 0
    for site_obj, cell in zip(sites, cell_of):
        got = cache.get_tiers(cell, now=now_epoch)
        if got is None:
            continue
        data, weather_age_s, weather_provenance = got
        if weather_provenance == STALE:
            stale_served += 1
        telem = build_site_telemetry(site_obj, data, seismic_events, now_epoch,
                                     weather_age_s, weather_provenance)
        if telem is not None:
            results[site_obj.site_id] = telem

    print(
        f"      Open-Meteo: fetched {fetched[FAST]} fast + {fetched[SLOW]} slow cells; "
        f"{len(results)}/{len(sites)} sites have telemetry ({stale_served} STALE); "
        f"{ledger.summary()}",
        flush=True,
    )
    if stale_served:
        logger.warning(
            "Open-Meteo: %d of %d sites built from STALE weather (labelled as such)",
            stale_served, len(sites),
        )
    return results


if __name__ == "__main__":
    from app.engine.sites_catalog import load_sites_of_interest

    sites = load_sites_of_interest()[:5]
    print(f"Testing batch weather fetch for {len(sites)} sites...")
    res = fetch_batch_expanded_weather(sites)
    for sid, telem in res.items():
        print(
            f"{sid:18s}: Rain72h={telem.rain_72h_mm:5.1f}mm | API30d={telem.api_rain_30d_mm:5.1f}mm | "
            f"Temp={telem.temp_2m_c:5.1f}C | dT={telem.diurnal_lst_range_c:4.1f}C | "
            f"VWC={telem.rootzone_moisture_vwc:4.2f} | SWE={telem.snow_water_equivalent_mm:4.1f}mm"
        )
