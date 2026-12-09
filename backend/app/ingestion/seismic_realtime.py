"""Real-time Multi-Source Seismic Ingestion, Deduplication & Wake-Up Watcher for Nepal.

Why this module exists
----------------------
Previously, Himalayan-MHEWS polled ONLY USGS FDSN once per 30-minute weather cycle
(`time.sleep(1800)`). During the 2026-11-24 M5.3 Taplejung/Sikkim earthquake
(origin 01:32:42 UTC):
  - Cycle #316 ran at 01:41:24 UTC (+8m 42s), 2m 34s BEFORE USGS published `us6000ud3i`
    (01:43:58 UTC, +11m 16s), so Cycle #316 saw 0 earthquakes.
  - The orchestrator then slept blindly for 30 minutes until Cycle #317 at 02:11:53 UTC
    (+39m 11s), even though evaluating all 491 sites and 972,885 grid cells took only 11.3s.

What this module implements (AGENTS.md Rules 1b.1–1b.3)
-------------------------------------------------------
1. **Multi-source fusion (`fetch_multisource_seismic_nepal`):**
   Queries USGS FDSN, EMSC SeismicPortal FDSN, GFZ GEOFON FDSN (and optionally Nepal
   DMG/NEMRC via `dhm_nemrc.py` when `NEMRC_ENABLED=1`) in turn, in the calling thread,
   with short per-request timeouts and one deadline for the whole check (no worker threads:
   see the 2026-12-08 note in the function),
   plus merges any real-time EMSC SeismicPortal WebSocket push notifications already
   buffered in memory.
2. **Deterministic origin deduplication (`merge_and_deduplicate_events`):**
   Events within ±90 s origin time, ≤ 100 km epicentral distance, and ≤ 1.5 mag units
   are collapsed into a single physical earthquake. Higher-authority catalogs take
   precedence once published (`USGS > GEOFON > EMSC > NEMRC`), while faster preliminary
   feeds (`EMSC_WS`, `EMSC`, `GEOFON`) trigger immediately before USGS publishes.
   The deduplicated list is sorted deterministically and passed identically to the
   491 catalogue sites and all 972,885 valley-grid cells (Rule 1b.1 parity).
3. **Fail-Loud Non-Fabrication (Rule 1b.3):**
   Unreachable or HTTP-204 feeds simply return `[]` with explicit source status logging;
   negative depths from EMSC GeoJSON (`coordinates[2] = -10.0`) are normalized via
   `properties.depth` / `abs(...)`. No synthetic events are ever invented.
4. **Dual-channel wake-up watcher (`SeismicWakeWatcher`):**
   - Channel A: persistent background daemon listening to EMSC SeismicPortal WebSocket
     (`wss://www.seismicportal.eu/standing_order/websocket`) for <1 s push wake-ups.
   - Channel B: 30-second multi-source FDSN polling during the orchestrator's sleep window.
   Wakes the orchestrator immediately on any new M >= `wake_min_magnitude` event in Nepal's
   bounding box, or any significant revision (|Δmag| >= 0.3 or epicenter shift >= 15 km),
   with anti-storm cooldown protection.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("nepal_mhews.seismic_realtime")

# Nepal & Himalayan seismic monitoring box (matches expanded_weather.py)
NEPAL_MIN_LAT = 26.0
NEPAL_MAX_LAT = 31.0
NEPAL_MIN_LON = 80.0
NEPAL_MAX_LON = 89.0

USGS_FDSN_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
EMSC_FDSN_URL = "https://www.seismicportal.eu/fdsnws/event/1/query"
EMSC_WS_URL = "wss://www.seismicportal.eu/standing_order/websocket"
GEOFON_FDSN_URL = "https://geofon.gfz-potsdam.de/fdsnws/event/1/query"

USER_AGENT = "Nepal-MHEWS/1.0 (Himalayan Multi-Hazard Early Warning System)"

# Source authority when merging duplicate reports of the same physical earthquake.
# Faster feeds (EMSC/GEOFON) act immediately; USGS supersedes them once reviewed.
SOURCE_PRIORITY: Dict[str, int] = {
    "USGS": 3,
    "GEOFON": 2,
    "EMSC": 1,
    "EMSC_WS": 1,
    "NEMRC": 0,
}

# Origin deduplication tolerances
DEDUP_TIME_WINDOW_MS = 90_000   # ±90 seconds
DEDUP_DIST_KM = 100.0           # ≤100 km (accommodates preliminary automatic locations)
DEDUP_MAX_MAG_DIFF = 1.5        # ≤1.5 magnitude units

# Significant revision thresholds for re-waking the orchestrator on an existing event
WAKE_MAG_DELTA = 0.3
WAKE_SHIFT_KM = 15.0

# Thread-safe in-memory buffer for real-time EMSC WebSocket push events
_WS_LOCK = threading.Lock()
_WS_RECENT_EVENTS: List[Dict[str, Any]] = []

# Diagnostics from the most recent multi-source fetch
LAST_FETCH_META: Dict[str, Any] = {
    "timestamp_utc": 0.0,
    "sources_queried": [],
    "per_source_counts": {},
    "per_source_errors": {},
    "merged_count": 0,
    "fetch_duration_s": 0.0,
}


# ---------------------------------------------------------------------------
# Pure parsing & geometry helpers
# ---------------------------------------------------------------------------

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two (lat, lon) points in kilometers."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def _in_nepal_bbox(lat: float, lon: float) -> bool:
    return (
        NEPAL_MIN_LAT <= lat <= NEPAL_MAX_LAT
        and NEPAL_MIN_LON <= lon <= NEPAL_MAX_LON
    )


def _parse_time_to_epoch_ms(val: Any) -> int:
    """Convert USGS epoch-ms or ISO-8601 UTC string to integer epoch milliseconds."""
    if val is None:
        return 0
    if isinstance(val, (int, float)):
        if not math.isfinite(float(val)) or float(val) <= 0:
            return 0
        # Heuristic: values < 1e11 are epoch seconds, otherwise epoch ms
        num = float(val)
        return int(round(num * 1000.0)) if num < 1e11 else int(round(num))
    s = str(val).strip()
    if not s:
        return 0
    try:
        # Handle trailing Z and optional fractional seconds (e.g. EMSC / GEOFON)
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(round(dt.timestamp() * 1000.0))
    except Exception:
        return 0


def _normalize_depth_km(raw_depth: Any, fallback: float = 10.0) -> Tuple[float, bool]:
    """Return (positive_depth_km, depth_measured).

    EMSC GeoJSON encodes `geometry.coordinates[2]` as negative elevation (`-10.0`)
    while `properties.depth` is positive (`10.0`). Both normalize cleanly to `10.0`.
    """
    if raw_depth is None or raw_depth == "":
        return float(fallback), False
    try:
        d = abs(float(raw_depth))
        if not math.isfinite(d) or d > 700.0:
            return float(fallback), False
        return round(d, 2), True
    except (TypeError, ValueError):
        return float(fallback), False


def _http_get_text(url: str, timeout: float = 8.0) -> Tuple[int, str]:
    """Perform an HTTP GET returning (status_code, body_text). Treats HTTP 204 as empty."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        if status == 204:
            return 204, ""
        body = resp.read().decode("utf-8", errors="replace")
        return int(status), body


# ---------------------------------------------------------------------------
# Feed-specific parsers (pure, unit-testable)
# ---------------------------------------------------------------------------

def parse_usgs_geojson(body: str, min_magnitude: float = 0.0) -> List[Dict[str, Any]]:
    """Parse USGS FDSN GeoJSON FeatureCollection into normalized event dicts."""
    if not body or not body.strip():
        return []
    data = json.loads(body)
    events: List[Dict[str, Any]] = []
    for feat in data.get("features", []) or []:
        coords = (feat.get("geometry") or {}).get("coordinates") or []
        props = feat.get("properties") or {}
        mag_raw = props.get("mag")
        if mag_raw is None or len(coords) < 2:
            continue
        try:
            mag = float(mag_raw)
            lon = float(coords[0])
            lat = float(coords[1])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(mag) and math.isfinite(lat) and math.isfinite(lon)):
            continue
        if mag < min_magnitude or not _in_nepal_bbox(lat, lon):
            continue
        depth_km, depth_measured = _normalize_depth_km(coords[2] if len(coords) >= 3 else None)
        t_ms = _parse_time_to_epoch_ms(props.get("time"))
        ev_id = str(feat.get("id") or f"usgs_{t_ms}")
        events.append({
            "event_id": ev_id,
            "source": "USGS",
            "sources": ["USGS"],
            "mag": round(mag, 2),
            "place": str(props.get("place") or "Nepal Region"),
            "lon": round(lon, 4),
            "lat": round(lat, 4),
            "depth_km": depth_km,
            "depth_measured": depth_measured,
            "time": t_ms,
        })
    return events


def parse_emsc_geojson(
    body: str,
    min_magnitude: float = 0.0,
    source_label: str = "EMSC",
) -> List[Dict[str, Any]]:
    """Parse EMSC SeismicPortal FDSN JSON FeatureCollection into normalized event dicts."""
    if not body or not body.strip():
        return []
    data = json.loads(body)
    events: List[Dict[str, Any]] = []
    for feat in data.get("features", []) or []:
        ev = _parse_emsc_feature(feat, min_magnitude=min_magnitude, source_label=source_label)
        if ev is not None:
            events.append(ev)
    return events


def _parse_emsc_feature(
    feat: Dict[str, Any],
    min_magnitude: float = 0.0,
    source_label: str = "EMSC",
) -> Optional[Dict[str, Any]]:
    """Parse a single EMSC GeoJSON Feature (shared by REST and WebSocket)."""
    if not isinstance(feat, dict):
        return None
    coords = (feat.get("geometry") or {}).get("coordinates") or []
    props = feat.get("properties") or {}
    mag_raw = props.get("mag")
    lat_raw = props.get("lat") if props.get("lat") is not None else (coords[1] if len(coords) >= 2 else None)
    lon_raw = props.get("lon") if props.get("lon") is not None else (coords[0] if len(coords) >= 2 else None)
    if mag_raw is None or lat_raw is None or lon_raw is None:
        return None
    try:
        mag = float(mag_raw)
        lat = float(lat_raw)
        lon = float(lon_raw)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(mag) and math.isfinite(lat) and math.isfinite(lon)):
        return None
    if mag < min_magnitude or not _in_nepal_bbox(lat, lon):
        return None

    # Prefer properties.depth (positive km); fall back to abs(coordinates[2])
    raw_depth = props.get("depth")
    if raw_depth is None and len(coords) >= 3:
        raw_depth = coords[2]
    depth_km, depth_measured = _normalize_depth_km(raw_depth)
    t_ms = _parse_time_to_epoch_ms(props.get("time"))
    ev_id = str(feat.get("id") or props.get("unid") or props.get("source_id") or f"emsc_{t_ms}")
    place = str(props.get("flynn_region") or props.get("place") or "Nepal Region")
    return {
        "event_id": ev_id,
        "source": source_label,
        "sources": [source_label],
        "mag": round(mag, 2),
        "place": place,
        "lon": round(lon, 4),
        "lat": round(lat, 4),
        "depth_km": depth_km,
        "depth_measured": depth_measured,
        "time": t_ms,
    }


def parse_emsc_ws_message(raw_text: str, min_magnitude: float = 0.0) -> Optional[Dict[str, Any]]:
    """Parse one EMSC SeismicPortal WebSocket JSON message.

    Returns a normalized event dict for `create`/`update` actions inside Nepal's
    bounding box and above `min_magnitude`, or `None` otherwise.
    """
    if not raw_text or not raw_text.strip():
        return None
    try:
        msg = json.loads(raw_text)
    except Exception:
        return None
    if not isinstance(msg, dict):
        return None
    action = str(msg.get("action") or "").lower()
    if action not in ("create", "update"):
        return None
    feat = msg.get("data")
    if not isinstance(feat, dict):
        return None
    return _parse_emsc_feature(feat, min_magnitude=min_magnitude, source_label="EMSC_WS")


def parse_geofon_text(body: str, min_magnitude: float = 0.0) -> List[Dict[str, Any]]:
    """Parse GFZ GEOFON FDSN pipe-delimited text output into normalized event dicts."""
    if not body or not body.strip():
        return []
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if not lines:
        return []

    # Default FDSN text schema columns, overridden by actual header if present
    col_map: Dict[str, int] = {
        "eventid": 0,
        "time": 1,
        "latitude": 2,
        "longitude": 3,
        "depth/km": 4,
        "magnitude": 10,
        "eventlocationname": 12,
    }
    start_idx = 0
    if lines[0].startswith("#"):
        hdr = [c.strip().lower() for c in lines[0].lstrip("#").split("|")]
        col_map = {name: i for i, name in enumerate(hdr)}
        start_idx = 1

    id_i = col_map.get("eventid", 0)
    time_i = col_map.get("time", 1)
    lat_i = col_map.get("latitude", 2)
    lon_i = col_map.get("longitude", 3)
    dep_i = col_map.get("depth/km", col_map.get("depth", 4))
    mag_i = col_map.get("magnitude", 10)
    loc_i = col_map.get("eventlocationname", 12)

    events: List[Dict[str, Any]] = []
    for ln in lines[start_idx:]:
        if ln.startswith("#"):
            continue
        parts = ln.split("|")
        if max(id_i, time_i, lat_i, lon_i, mag_i) >= len(parts):
            continue
        try:
            lat = float(parts[lat_i])
            lon = float(parts[lon_i])
            mag = float(parts[mag_i])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(mag) and math.isfinite(lat) and math.isfinite(lon)):
            continue
        if mag < min_magnitude or not _in_nepal_bbox(lat, lon):
            continue
        raw_dep = parts[dep_i] if dep_i < len(parts) else None
        depth_km, depth_measured = _normalize_depth_km(raw_dep)
        t_ms = _parse_time_to_epoch_ms(parts[time_i])
        ev_id = parts[id_i].strip() or f"geofon_{t_ms}"
        place = (parts[loc_i].strip() if loc_i < len(parts) and parts[loc_i].strip() else "Nepal Region")
        events.append({
            "event_id": ev_id,
            "source": "GEOFON",
            "sources": ["GEOFON"],
            "mag": round(mag, 2),
            "place": place,
            "lon": round(lon, 4),
            "lat": round(lat, 4),
            "depth_km": depth_km,
            "depth_measured": depth_measured,
            "time": t_ms,
        })
    return events


# ---------------------------------------------------------------------------
# Network fetchers (each isolated & non-blocking)
# ---------------------------------------------------------------------------

def fetch_usgs_events(
    min_magnitude: float = 3.2,
    lookback_hours: int = 36,
    timeout: float = 8.0,
    now_epoch: Optional[float] = None,
) -> List[Dict[str, Any]]:
    now = time.time() if now_epoch is None else float(now_epoch)
    start_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - lookback_hours * 3600))
    url = (
        f"{USGS_FDSN_URL}?format=geojson"
        f"&minmagnitude={min_magnitude}"
        f"&minlatitude={NEPAL_MIN_LAT}&maxlatitude={NEPAL_MAX_LAT}"
        f"&minlongitude={NEPAL_MIN_LON}&maxlongitude={NEPAL_MAX_LON}"
        f"&starttime={start_iso}"
    )
    _, body = _http_get_text(url, timeout=timeout)
    return parse_usgs_geojson(body, min_magnitude=min_magnitude)


def fetch_emsc_events(
    min_magnitude: float = 3.2,
    lookback_hours: int = 36,
    timeout: float = 8.0,
    now_epoch: Optional[float] = None,
) -> List[Dict[str, Any]]:
    now = time.time() if now_epoch is None else float(now_epoch)
    start_iso = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now - lookback_hours * 3600))
    url = (
        f"{EMSC_FDSN_URL}?format=json"
        f"&minmag={min_magnitude}"
        f"&minlat={NEPAL_MIN_LAT}&maxlat={NEPAL_MAX_LAT}"
        f"&minlon={NEPAL_MIN_LON}&maxlon={NEPAL_MAX_LON}"
        f"&start={start_iso}"
    )
    _, body = _http_get_text(url, timeout=timeout)
    return parse_emsc_geojson(body, min_magnitude=min_magnitude, source_label="EMSC")


def fetch_geofon_events(
    min_magnitude: float = 3.2,
    lookback_hours: int = 36,
    timeout: float = 8.0,
    now_epoch: Optional[float] = None,
) -> List[Dict[str, Any]]:
    now = time.time() if now_epoch is None else float(now_epoch)
    start_iso = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now - lookback_hours * 3600))
    url = (
        f"{GEOFON_FDSN_URL}?format=text"
        f"&minmag={min_magnitude}"
        f"&minlat={NEPAL_MIN_LAT}&maxlat={NEPAL_MAX_LAT}"
        f"&minlon={NEPAL_MIN_LON}&maxlon={NEPAL_MAX_LON}"
        f"&start={start_iso}"
    )
    _, body = _http_get_text(url, timeout=timeout)
    return parse_geofon_text(body, min_magnitude=min_magnitude)


def fetch_nemrc_events(
    min_magnitude: float = 3.2,
    lookback_hours: int = 36,
    now_epoch: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Fetch local DMG/NEMRC earthquakes via the existing defensive adapter when enabled."""
    from app.core.config import settings
    if not getattr(settings, "nemrc_enabled", False):
        return []
    from app.ingestion.dhm_nemrc import get_dhm_nemrc_snapshot
    now = time.time() if now_epoch is None else float(now_epoch)
    cutoff = now - lookback_hours * 3600
    snap = get_dhm_nemrc_snapshot()
    events: List[Dict[str, Any]] = []
    for ev in snap.nemrc_events or []:
        ts = getattr(ev, "timestamp_utc", None)
        mag = getattr(ev, "magnitude_ml", None)
        lat = getattr(ev, "latitude", None)
        lon = getattr(ev, "longitude", None)
        if ts is None or mag is None or lat is None or lon is None:
            continue
        if float(ts) < cutoff or float(mag) < min_magnitude:
            continue
        if not _in_nepal_bbox(float(lat), float(lon)):
            continue
        events.append({
            "event_id": str(ev.event_id),
            "source": "NEMRC",
            "sources": ["NEMRC"],
            "mag": round(float(mag), 2),
            "place": str(ev.epicenter or "Nepal Region"),
            "lon": round(float(lon), 4),
            "lat": round(float(lat), 4),
            "depth_km": 10.0,
            "depth_measured": False,
            "time": int(round(float(ts) * 1000.0)),
        })
    return events


# ---------------------------------------------------------------------------
# WebSocket in-memory event buffer
# ---------------------------------------------------------------------------

def record_ws_push_event(
    event: Dict[str, Any],
    lookback_hours: int = 36,
    now_epoch: Optional[float] = None,
) -> None:
    """Store an EMSC WebSocket push event in the thread-safe buffer and prune stale rows."""
    now = time.time() if now_epoch is None else float(now_epoch)
    cutoff_ms = int(round((now - lookback_hours * 3600) * 1000.0))
    ev_id = str(event.get("event_id", ""))
    with _WS_LOCK:
        kept = [
            e for e in _WS_RECENT_EVENTS
            if int(e.get("time", 0)) >= cutoff_ms and str(e.get("event_id", "")) != ev_id
        ]
        if int(event.get("time", 0)) >= cutoff_ms or int(event.get("time", 0)) == 0:
            kept.append(dict(event))
        _WS_RECENT_EVENTS[:] = kept


def get_ws_buffered_events(
    min_magnitude: float = 3.2,
    lookback_hours: int = 36,
    now_epoch: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Return fresh buffered WebSocket push events matching filters."""
    now = time.time() if now_epoch is None else float(now_epoch)
    cutoff_ms = int(round((now - lookback_hours * 3600) * 1000.0))
    with _WS_LOCK:
        fresh = [
            dict(e) for e in _WS_RECENT_EVENTS
            if int(e.get("time", 0)) >= cutoff_ms and float(e.get("mag", 0.0)) >= min_magnitude
        ]
        # Prune expired entries opportunistically
        _WS_RECENT_EVENTS[:] = [
            e for e in _WS_RECENT_EVENTS if int(e.get("time", 0)) >= cutoff_ms
        ]
    return fresh


def clear_ws_buffer() -> None:
    """Clear buffered WebSocket events (used by tests)."""
    with _WS_LOCK:
        _WS_RECENT_EVENTS.clear()


# ---------------------------------------------------------------------------
# Origin deduplication & multi-source fusion
# ---------------------------------------------------------------------------

def _same_physical_origin(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """True when two reports describe the same earthquake origin."""
    ta, tb = int(a.get("time", 0)), int(b.get("time", 0))
    if ta > 0 and tb > 0 and abs(ta - tb) > DEDUP_TIME_WINDOW_MS:
        return False
    if abs(float(a["mag"]) - float(b["mag"])) > DEDUP_MAX_MAG_DIFF:
        return False
    dist_km = _haversine_km(float(a["lat"]), float(a["lon"]), float(b["lat"]), float(b["lon"]))
    return dist_km <= DEDUP_DIST_KM


def merge_and_deduplicate_events(events: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collapse duplicate reports across USGS/GEOFON/EMSC/NEMRC into one deterministic list.

    Higher-authority sources (`USGS > GEOFON > EMSC > NEMRC`) anchor each cluster so that
    reviewed USGS solutions automatically supersede preliminary EMSC/GEOFON reports while
    preserving all reporting sources in `event["sources"]`.
    """
    if not events:
        return []

    def _rank_key(ev: Dict[str, Any]) -> Tuple[int, int, float, str]:
        src = str(ev.get("source") or "USGS")
        return (
            -SOURCE_PRIORITY.get(src, 0),
            -int(ev.get("time", 0)),
            -float(ev.get("mag", 0.0)),
            str(ev.get("event_id", "")),
        )

    ordered = sorted((dict(e) for e in events), key=_rank_key)
    clusters: List[Dict[str, Any]] = []

    for ev in ordered:
        src = str(ev.get("source") or "USGS")
        ev_sources = list(ev.get("sources") or [src])
        matched: Optional[Dict[str, Any]] = None
        for cl in clusters:
            if _same_physical_origin(cl, ev):
                matched = cl
                break
        if matched is None:
            item = dict(ev)
            item["source"] = src
            item["sources"] = list(dict.fromkeys(ev_sources))
            clusters.append(item)
        else:
            for s in ev_sources:
                if s not in matched["sources"]:
                    matched["sources"].append(s)

    # Deterministic final ordering so build_site_telemetry & grid_alert_engine.pga_for_points
    # iterate in identical order (Rule 1b.1 site/grid parity).
    clusters.sort(
        key=lambda e: (
            -float(e.get("mag", 0.0)),
            -int(e.get("time", 0)),
            str(e.get("event_id", "")),
        )
    )
    return clusters


def fetch_multisource_seismic_nepal(
    min_magnitude: float = 3.2,
    lookback_hours: int = 36,
    timeout: float = 8.0,
    include_ws_buffer: bool = True,
    include_nemrc: Optional[bool] = None,
    now_epoch: Optional[float] = None,
    deadline_s: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Fetch and deduplicate Nepal earthquakes from USGS, EMSC, GEOFON (+NEMRC), in turn.

    Each request keeps its own `timeout`; the whole check has one deadline (`deadline_s`,
    default 3 x `timeout`). A source not yet asked when the deadline passes is reported in
    `LAST_FETCH_META["per_source_errors"]`, never waited for.
    """
    t0 = time.monotonic()
    now = time.time() if now_epoch is None else float(now_epoch)

    if include_nemrc is None:
        try:
            from app.core.config import settings
            include_nemrc = bool(getattr(settings, "nemrc_enabled", False))
        except Exception:
            include_nemrc = False

    fetchers: List[Tuple[str, Callable[[], List[Dict[str, Any]]]]] = [
        ("USGS", lambda: fetch_usgs_events(min_magnitude=min_magnitude, lookback_hours=lookback_hours, timeout=timeout, now_epoch=now)),
        ("EMSC", lambda: fetch_emsc_events(min_magnitude=min_magnitude, lookback_hours=lookback_hours, timeout=timeout, now_epoch=now)),
        ("GEOFON", lambda: fetch_geofon_events(min_magnitude=min_magnitude, lookback_hours=lookback_hours, timeout=timeout, now_epoch=now)),
    ]
    if include_nemrc:
        fetchers.append(
            ("NEMRC", lambda: fetch_nemrc_events(min_magnitude=min_magnitude, lookback_hours=lookback_hours, now_epoch=now))
        )

    raw_all: List[Dict[str, Any]] = []
    per_source_counts: Dict[str, int] = {}
    per_source_errors: Dict[str, str] = {}

    # In turn, in this thread, inside one deadline (2026-12-09). This used to start a
    # ThreadPoolExecutor on every call, i.e. new threads every 30 s from the engine's sleep
    # loop. On 2026-12-08 at 22:02Z the host ran out of memory; a worker died while starting
    # ("Exception ignored in thread started by ... MemoryError") and Thread.start(), which
    # waits for a new thread with no time limit, froze the engine for 11.7 h. Here a failure
    # (MemoryError included) is an exception in the caller's own thread, which both callers
    # already catch and log. The three REST feeds answer in well under a second each.
    budget_s = float(deadline_s) if deadline_s is not None else 3.0 * float(timeout)
    deadline = t0 + budget_s
    for name, fn in fetchers:
        if time.monotonic() >= deadline:
            per_source_counts[name] = 0
            per_source_errors[name] = f"skipped: the {budget_s:.0f} s deadline for this check had passed"
            continue
        try:
            evs = fn()
            per_source_counts[name] = len(evs)
            raw_all.extend(evs)
        except Exception as exc:
            per_source_counts[name] = 0
            per_source_errors[name] = f"{type(exc).__name__}: {exc}"
            logger.debug("Seismic feed %s unavailable: %s", name, exc)

    if include_ws_buffer:
        ws_evs = get_ws_buffered_events(
            min_magnitude=min_magnitude,
            lookback_hours=lookback_hours,
            now_epoch=now,
        )
        per_source_counts["EMSC_WS"] = len(ws_evs)
        raw_all.extend(ws_evs)

    merged = merge_and_deduplicate_events(raw_all)

    LAST_FETCH_META.update({
        "timestamp_utc": now,
        "sources_queried": [name for name, _ in fetchers] + (["EMSC_WS"] if include_ws_buffer else []),
        "per_source_counts": per_source_counts,
        "per_source_errors": per_source_errors,
        "merged_count": len(merged),
        "fetch_duration_s": round(time.monotonic() - t0, 3),
    })
    return merged


# ---------------------------------------------------------------------------
# Significant change detection & real-time wake-up watcher
# ---------------------------------------------------------------------------

def detect_significant_seismic_change(
    prev_events: Sequence[Dict[str, Any]],
    curr_events: Sequence[Dict[str, Any]],
    min_wake_magnitude: float = 3.5,
    mag_delta: float = WAKE_MAG_DELTA,
    shift_km: float = WAKE_SHIFT_KM,
) -> Optional[str]:
    """Return a human-readable wake reason if `curr_events` has a new or revised M >= threshold quake.

    Triggers on:
      1. A brand-new event with `mag >= min_wake_magnitude` not present in `prev_events`.
      2. An existing event whose magnitude crossed `min_wake_magnitude` OR changed by >= `mag_delta`
         OR whose epicenter shifted by >= `shift_km` (e.g. preliminary EMSC -> reviewed USGS).

    Does NOT trigger when old events expire out of the lookback window or when timestamps tick
    without a material magnitude/location change.
    """
    for ev in curr_events:
        mag = float(ev.get("mag", 0.0))
        if mag < min_wake_magnitude:
            continue

        matched_prev: Optional[Dict[str, Any]] = None
        for old in prev_events:
            if _same_physical_origin(ev, old):
                matched_prev = old
                break

        src = str(ev.get("source") or "SEISMIC")
        place = str(ev.get("place") or "Nepal Region")
        if matched_prev is None:
            return (
                f"NEW M{mag:.1f} ({src}) near {place} "
                f"at ({float(ev['lat']):.3f}N, {float(ev['lon']):.3f}E, depth {float(ev.get('depth_km', 10.0)):.1f} km)"
            )

        old_mag = float(matched_prev.get("mag", 0.0))
        if old_mag < min_wake_magnitude:
            return f"MAG CROSSED THRESHOLD M{old_mag:.1f}->M{mag:.1f} ({src}) near {place}"
        if abs(mag - old_mag) >= mag_delta:
            return f"MAG UPDATE M{old_mag:.1f}->M{mag:.1f} ({src}) near {place}"

        dist_shift = _haversine_km(
            float(ev["lat"]), float(ev["lon"]),
            float(matched_prev["lat"]), float(matched_prev["lon"]),
        )
        if dist_shift >= shift_km:
            return f"EPICENTER UPDATE ({dist_shift:.1f} km shift, M{mag:.1f}, {src}) near {place}"

    return None


class SeismicWakeWatcher:
    """Background EMSC WebSocket listener + periodic multi-source FDSN poll wake-up controller."""

    def __init__(
        self,
        poll_interval_sec: float = 30.0,
        wake_min_magnitude: float = 3.5,
        cooldown_sec: float = 45.0,
        ws_enabled: bool = True,
        lookback_hours: int = 36,
        min_fetch_magnitude: float = 3.2,
    ) -> None:
        self.poll_interval_sec = max(5.0, float(poll_interval_sec))
        self.wake_min_magnitude = float(wake_min_magnitude)
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.ws_enabled = bool(ws_enabled)
        self.lookback_hours = int(lookback_hours)
        self.min_fetch_magnitude = float(min_fetch_magnitude)

        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._ws_connected = False
        self._ws_messages_nepal = 0
        self._ws_last_error: Optional[str] = None
        self._ws_thread: Optional[threading.Thread] = None
        self._last_wakeup_monotonic: float = 0.0

    @property
    def ws_connected(self) -> bool:
        return bool(self._ws_connected)

    def start(self) -> None:
        """Start the optional EMSC SeismicPortal WebSocket listener daemon thread."""
        if not self.ws_enabled:
            return
        if self._ws_thread is not None and self._ws_thread.is_alive():
            return
        self._stop_event.clear()
        self._ws_thread = threading.Thread(
            target=self._run_ws_thread,
            name="mhews-emsc-ws-watcher",
            daemon=True,
        )
        self._ws_thread.start()

    def stop(self) -> None:
        """Signal background threads to stop cleanly."""
        self._stop_event.set()
        self._wake_event.set()
        self._ws_connected = False

    def _run_ws_thread(self) -> None:
        try:
            asyncio.run(self._ws_loop())
        except Exception as exc:
            self._ws_last_error = f"{type(exc).__name__}: {exc}"
            self._ws_connected = False

    async def _ws_loop(self) -> None:
        try:
            import websockets  # type: ignore
        except ImportError:
            self._ws_last_error = "websockets package not installed"
            return

        backoff = 5.0
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(
                    EMSC_WS_URL,
                    open_timeout=10,
                    ping_interval=30,
                    ping_timeout=15,
                    close_timeout=5,
                ) as ws:
                    self._ws_connected = True
                    self._ws_last_error = None
                    backoff = 5.0
                    logger.info("Connected to EMSC SeismicPortal real-time WebSocket")
                    while not self._stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        except asyncio.TimeoutError:
                            continue
                        if isinstance(raw, bytes):
                            raw = raw.decode("utf-8", errors="replace")
                        ev = parse_emsc_ws_message(raw, min_magnitude=self.min_fetch_magnitude)
                        if ev is not None:
                            record_ws_push_event(ev, lookback_hours=self.lookback_hours)
                            self._ws_messages_nepal += 1
                            if float(ev["mag"]) >= self.wake_min_magnitude:
                                self._wake_event.set()
            except Exception as exc:
                self._ws_connected = False
                self._ws_last_error = f"{type(exc).__name__}: {exc}"
                if self._stop_event.is_set():
                    break
                # Wait with early exit on stop_event
                end_wait = time.monotonic() + backoff
                while not self._stop_event.is_set() and time.monotonic() < end_wait:
                    await asyncio.sleep(0.5)
                backoff = min(backoff * 2.0, 60.0)

    def notify_push_event(self, ev: Dict[str, Any]) -> None:
        """Inject a push event programmatically (useful for testing & relays)."""
        record_ws_push_event(ev, lookback_hours=self.lookback_hours)
        if float(ev.get("mag", 0.0)) >= self.wake_min_magnitude:
            self._wake_event.set()

    def sleep_with_seismic_watch(
        self,
        total_sleep_sec: float,
        baseline_events: Sequence[Dict[str, Any]],
        fetch_fn: Optional[Callable[[], List[Dict[str, Any]]]] = None,
    ) -> Optional[str]:
        """Sleep up to `total_sleep_sec`, waking early if a new/revised Nepal earthquake appears.

        Returns the wake reason string if woken early, or `None` if the full interval elapsed.
        """
        if total_sleep_sec <= 0:
            return None

        poll_fn = fetch_fn or (
            lambda: fetch_multisource_seismic_nepal(
                min_magnitude=self.min_fetch_magnitude,
                lookback_hours=self.lookback_hours,
            )
        )
        deadline = time.monotonic() + float(total_sleep_sec)

        while not self._stop_event.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None

            step = min(self.poll_interval_sec, remaining)
            woken_by_push = self._wake_event.wait(timeout=step)
            if self._stop_event.is_set():
                return None
            if woken_by_push:
                self._wake_event.clear()

            # Enforce anti-storm cooldown if a wake just ran recently
            now_mono = time.monotonic()
            since_last_wake = now_mono - self._last_wakeup_monotonic
            if self._last_wakeup_monotonic > 0.0 and since_last_wake < self.cooldown_sec:
                wait_rem = min(self.cooldown_sec - since_last_wake, max(0.0, deadline - now_mono))
                if wait_rem > 0:
                    time.sleep(wait_rem)

            # Check if full sleep already expired during wait
            if time.monotonic() >= deadline and not woken_by_push:
                return None

            # Evaluate either buffered WebSocket push (fast path) or multi-source poll
            try:
                if woken_by_push:
                    ws_evs = get_ws_buffered_events(
                        min_magnitude=self.min_fetch_magnitude,
                        lookback_hours=self.lookback_hours,
                    )
                    reason = detect_significant_seismic_change(
                        baseline_events,
                        ws_evs,
                        min_wake_magnitude=self.wake_min_magnitude,
                    )
                    if reason is not None:
                        self._last_wakeup_monotonic = time.monotonic()
                        return reason

                curr_events = poll_fn()
                reason = detect_significant_seismic_change(
                    baseline_events,
                    curr_events,
                    min_wake_magnitude=self.wake_min_magnitude,
                )
                if reason is not None:
                    self._last_wakeup_monotonic = time.monotonic()
                    return reason
            except Exception as exc:
                logger.warning("Seismic wake poll check failed (%s); continuing watch", exc)

        return None

    def status_dict(self) -> Dict[str, Any]:
        return {
            "ws_enabled": self.ws_enabled,
            "ws_connected": self._ws_connected,
            "ws_messages_nepal": self._ws_messages_nepal,
            "ws_last_error": self._ws_last_error,
            "poll_interval_sec": self.poll_interval_sec,
            "wake_min_magnitude": self.wake_min_magnitude,
            "cooldown_sec": self.cooldown_sec,
        }
