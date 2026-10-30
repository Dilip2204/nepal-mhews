"""Grid-cell cache for Open-Meteo: one fetch per 0.1-degree cell, split by rate of change.

Why snapping to a grid is lossless, not an approximation
---------------------------------------------------------
Open-Meteo serves a gridded model. A request for an arbitrary coordinate returns the
value at the **nearest grid node**, and the response echoes that node back. Two sites
inside the same cell therefore receive byte-identical payloads, and the second request
buys nothing at all. Collapsing them is not a loss of resolution - the resolution was
never there.

MEASURED against the real 491-site catalogue, 2026-10-30, with the floor binning below::

    snap to 0.1 deg  (~11 km, Open-Meteo's native grid) -> 310 cells
    snap to 0.05 deg (~5.5 km)                          -> ~406 cells
    snap to 0.25 deg (~28 km, the ERA5 grid)            -> ~140 cells

0.1 deg is the one that costs nothing in information terms, so it is the default. The
coarser option is tempting and is **not** lossless: it merges sites Open-Meteo resolves.

Dedup alone was not enough - see ``open_meteo_quota.py``
--------------------------------------------------------
Open-Meteo weights each location by variable count and time span. The orchestrator's
original request (16 variables over 31 days) cost ~3.5 units per location, so even 310
cells refreshed hourly is ~26,300 units/day against a 10,000/day free tier. The request
is therefore split by how fast its contents change, and each half is cached separately:

    FAST tier  current conditions + 7 days of hourly rain/temperature  ~1.3 units/cell
               refreshed when older than an hour
    SLOW tier  30 days of daily rain and Tmax/Tmin                       ~2.2 units/cell
               refreshed once per UTC day, because past days do not change

Cache keys are ``"<cell>|fast"`` and ``"<cell>|slow"``. The alerting fetcher reads ONLY
those keys. That is deliberate and safety-relevant - see "DB snapshots" below.

Staleness is capped, and the cap is a safety decision
------------------------------------------------------
When a fetch fails, serving the last good payload beats dropping the site entirely. But
stale weather is not harmlessly stale: during an active cloudburst an hours-old payload
under-reports rainfall, which raises the computed factor of safety and *suppresses* an
alert - the one direction an early-warning system must not move. So each tier has a hard
cap past which this module reports absence, and everything it returns carries its age.

DB snapshots: labelled, and kept out of the live keyspace
----------------------------------------------------------
``bootstrap_from_db`` primes empty grid boxes for the valley grid from the last telemetry
this system itself computed. An earlier version stored those as a synthetic Open-Meteo
payload - ``current.precipitation = rain_72h / 72`` with no hourly array - under the SAME
keys the alerting fetcher reads. A fetcher that met one of those entries inside its TTL
would skip the real fetch and fall back to ``rain_72h = current precipitation``,
understating 72-hour rain up to 72-fold: a 144 mm storm read as 2 mm. It also replaced
missing values with plausible defaults (``or 12.0``, ``or 15.0``, ``or 50.0`` ...), which
additionally turned genuine zeros into those defaults.

Snapshot entries now carry ``source = "DB_SNAPSHOT_SYNTHETIC"``, their own snapshot
timestamp, no fabricated payload, and only the metrics the database actually held. They
live under the plain cell key, which the alerting fetcher never reads.
"""

from __future__ import annotations

import fcntl
import json
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DEFAULT_CACHE_PATH = DATA_DIR / "weather_grid_cache.json"

#: Open-Meteo's native grid spacing. Snapping finer than this cannot add information.
GRID_RESOLUTION_DEG = 0.1

#: FAST tier: how long a payload counts as fresh.
DEFAULT_TTL_S = 3600.0

#: FAST tier: hard limit on serving a stale payload after a failed fetch. Past this the
#: answer is "no data", because an old rainfall figure during a storm suppresses alerts.
MAX_STALE_S = 10800.0

#: SLOW tier (30-day daily history): usable for this long after its fetch. A payload from
#: the previous UTC day is missing yesterday's total, so it is labelled STALE, and past
#: this cap it is not used at all.
SLOW_MAX_STALE_S = 172800.0

#: The valley grid tolerates older data than the alerting path, but not arbitrarily old.
GRID_MAX_AGE_S = 86400.0

#: Provenance labels attached to whatever the cache hands back.
LIVE = "LIVE"
CACHED = "CACHED"
STALE = "STALE"

#: Request tiers.
FAST = "fast"
SLOW = "slow"

#: Where an entry came from.
OPEN_METEO = "OPEN_METEO"
DB_SNAPSHOT_SYNTHETIC = "DB_SNAPSHOT_SYNTHETIC"


# ---------------------------------------------------------------------------
# Keys.
# ---------------------------------------------------------------------------


def grid_key(lat: float, lon: float, resolution: float = GRID_RESOLUTION_DEG) -> str:
    """Snap a coordinate to its grid cell and return a stable string key.

    Uses floor-based binning rather than rounding so that cell boundaries are stable and
    a coordinate never lands in a cell whose centre is further away than its neighbour's.
    """
    if resolution <= 0:
        raise ValueError("resolution must be positive")
    ilat = math.floor(float(lat) / resolution)
    ilon = math.floor(float(lon) / resolution)
    return f"{ilat}:{ilon}:{resolution:g}"


def cell_centre(key: str) -> Tuple[float, float]:
    """The representative coordinate to actually query for a cell (or tier) key."""
    ilat_s, ilon_s, res_s = base_cell(key).split(":")
    res = float(res_s)
    return ((int(ilat_s) + 0.5) * res, (int(ilon_s) + 0.5) * res)


def tier_key(cell: str, tier: str) -> str:
    return f"{cell}|{tier}"


def base_cell(key: str) -> str:
    return key.split("|", 1)[0]


def _utc_day(t: float) -> int:
    return int(t // 86400.0)


# ---------------------------------------------------------------------------
# Payload helpers.
# ---------------------------------------------------------------------------


def resolve_hourly_now_index(hourly_times: List[str], current_time_iso: Optional[str],
                             n_len: int) -> int:
    """Index in ``hourly_times`` of the latest elapsed UTC hour (``<= current.time``).

    Open-Meteo appends the forecast day to the hourly arrays, so "the last 72 entries" is
    NOT the last 72 hours - roughly a third of it is the future. Every trailing window
    must end here instead.
    """
    if n_len <= 0:
        return 0
    if hourly_times and current_time_iso:
        cur_prefix = current_time_iso[:13]  # 'YYYY-MM-DDTHH'
        best_idx = None
        for idx, ts_str in enumerate(hourly_times[:n_len]):
            if ts_str[:13] <= cur_prefix:
                best_idx = idx
            else:
                break
        if best_idx is not None:
            return best_idx
    # With forecast_days=1 (24 future hours appended), latest completed hour is ~n_len - 25
    return max(0, min(n_len - 1, n_len - 25 if n_len > 25 else n_len - 1))


def merge_tier_payloads(fast: Optional[Dict[str, Any]],
                        slow: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Recombine the two tiers into the single payload shape the parser expects.

    ``current`` and ``hourly`` come from FAST (they share its timestamp, which the
    now-index needs), ``daily`` from SLOW.
    """
    fast = fast or {}
    slow = slow or {}
    merged = {k: v for k, v in slow.items() if k not in ("current", "hourly", "daily")}
    merged.update({k: v for k, v in fast.items() if k not in ("current", "hourly", "daily")})
    merged["current"] = fast.get("current") or {}
    merged["hourly"] = fast.get("hourly") or {}
    merged["daily"] = slow.get("daily") or {}
    return merged


def extract_metrics_from_payload(payload: Dict[str, Any]) -> Dict[str, float]:
    """Scalar metrics for the valley grid, computed only from what the payload holds.

    A metric whose inputs are missing is OMITTED rather than defaulted, so the caller's
    own fallback applies and is visible as a fallback. Trailing windows end at the
    current hour, never in the forecast.
    """
    if not isinstance(payload, dict):
        return {}
    if "metrics" in payload and isinstance(payload["metrics"], dict):
        return payload["metrics"]

    cur = payload.get("current") or {}
    hourly = payload.get("hourly") or {}
    daily = payload.get("daily") or {}
    out: Dict[str, float] = {}

    precip_hourly = [float(x or 0.0) for x in (hourly.get("precipitation") or [])]
    hourly_times = hourly.get("time") or []
    if precip_hourly:
        now_idx = resolve_hourly_now_index(hourly_times, cur.get("time"), len(precip_hourly))
        window = precip_hourly[max(0, now_idx - 71): now_idx + 1]
        if window:
            out["rain_72h_mm"] = round(float(sum(window)), 2)
            out["rain_peak_1h_mm"] = round(float(max(window)), 2)

    daily_precip = [float(x or 0.0) for x in (daily.get("precipitation_sum") or [])]
    daily_30 = daily_precip[:-1][-30:] if len(daily_precip) > 1 else daily_precip[-30:]
    if daily_30:
        # The SAME function the alerting path uses. A hand-rolled copy here weighted the
        # most recent day k^0 instead of k^1 and ran 13.6% (1/0.88) above the site value.
        from app.ingestion.hydro_imerg import compute_antecedent_precipitation_index
        out["api_rain_30d_mm"] = compute_antecedent_precipitation_index(daily_30, decay_k=0.88)

    temps = [float(x) if x is not None else None for x in (hourly.get("temperature_2m") or [])]
    if temps:
        t_idx = resolve_hourly_now_index(hourly_times, cur.get("time"), len(temps))
        window_t = [t for t in temps[max(0, t_idx - 167): t_idx + 1] if t is not None]
        if window_t:
            out["pdd_days_7d"] = round(sum(max(0.0, t) for t in window_t) / 24.0, 2)

    for src, dst, nd in (("temperature_2m", "temp_2m_c", 2),
                         ("surface_pressure", "surface_pressure_hpa", 1),
                         ("wind_speed_10m", "wind_speed_kmh", 1),
                         ("cloud_cover", "cloud_cover_pct", 1),
                         ("relative_humidity_2m", "relative_humidity_pct", 1)):
        if cur.get(src) is not None:
            out[dst] = round(float(cur[src]), nd)
    return out


# ---------------------------------------------------------------------------
# The cache.
# ---------------------------------------------------------------------------


class GridCache:
    """A persistent map from grid-cell key to the last payload fetched for it.

    Thread-safe, tolerant of a corrupt or absent file, and safe to share between
    processes: ``save`` merges with what is on disk under a file lock, keeping the newer
    entry per key, so the orchestrator and the API cannot erase each other's data.
    """

    def __init__(self, path: Path = DEFAULT_CACHE_PATH,
                 ttl_s: float = DEFAULT_TTL_S,
                 max_stale_s: float = MAX_STALE_S,
                 resolution: float = GRID_RESOLUTION_DEG,
                 retain_s: float = GRID_MAX_AGE_S) -> None:
        """``max_stale_s`` is the READ cap for the alerting path. ``retain_s`` is how long
        an entry is KEPT, because the valley grid tolerates older data than alerting
        does. Retention is never shorter than the read cap."""
        self.path = Path(path)
        self.ttl_s = float(ttl_s)
        self.max_stale_s = float(max_stale_s)
        self.resolution = float(resolution)
        self.retain_s = max(float(retain_s), self.max_stale_s)
        self._lock = threading.Lock()
        self._entries: Dict[str, Dict[str, Any]] = {}
        self._dirty = False
        self.load()

    # -- persistence ------------------------------------------------------

    def _read_disk(self) -> Dict[str, Dict[str, Any]]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            entries = raw.get("entries") if isinstance(raw, dict) else None
            return entries if isinstance(entries, dict) else {}
        except (OSError, ValueError):
            return {}

    def load(self) -> None:
        self._entries = self._read_disk()
        self._migrate_legacy()

    def refresh(self) -> int:
        """Adopt entries another process saved more recently. Read-only on disk.

        The API and the orchestrator each hold a copy of this cache. Without this, the
        API never saw tiers the orchestrator had just fetched, and spent quota fetching
        them again.
        """
        disk = self._read_disk()
        changed = 0
        with self._lock:
            for k, v in disk.items():
                cur = self._entries.get(k)
                if cur is None or float(v.get("fetched_utc", 0.0)) > float(cur.get("fetched_utc", 0.0)):
                    self._entries[k] = v
                    changed += 1
        if changed:
            self._migrate_legacy()
        return changed

    def _migrate_legacy(self) -> None:
        """Relabel entries written by the earlier bootstrap, which carried no ``source``.

        Those stored a synthetic payload with a ``metrics`` dict inside it - a field a
        real Open-Meteo response never has. They are DB snapshots, so they are labelled
        as such and their fabricated ``current`` block is dropped.
        """
        changed = False
        for v in self._entries.values():
            if v.get("source") is not None:
                continue
            payload = v.get("payload")
            if isinstance(payload, dict) and isinstance(payload.get("metrics"), dict):
                v["metrics"] = v.get("metrics") or payload["metrics"]
                v["payload"] = None
                v["source"] = DB_SNAPSHOT_SYNTHETIC
            else:
                v["source"] = OPEN_METEO
            changed = True
        if changed:
            self._dirty = True

    def _cap_for(self, key: str) -> float:
        """Retention cap for a key: SLOW history is kept longer than everything else."""
        return max(SLOW_MAX_STALE_S, self.retain_s) if key.endswith("|" + SLOW) else self.retain_s

    def save(self) -> None:
        """Merge with the file under an exclusive lock, then write atomically.

        A failure here must never fail a telemetry cycle.
        """
        with self._lock:
            if not self._dirty:
                return
            mine = dict(self._entries)
            self._dirty = False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path.with_suffix(".lock"), "a+") as lockf:
                fcntl.flock(lockf, fcntl.LOCK_EX)
                try:
                    merged = self._read_disk()
                    for k, v in mine.items():
                        d = merged.get(k)
                        if d is None or float(v.get("fetched_utc", 0.0)) >= float(d.get("fetched_utc", 0.0)):
                            merged[k] = v
                    # Retention is judged against the newest entry held, not the wall
                    # clock: deterministic, and an entry another process already pruned
                    # cannot be resurrected from disk indefinitely.
                    ref = max((float(v.get("fetched_utc", 0.0)) for v in merged.values()),
                              default=0.0)
                    merged = {k: v for k, v in merged.items()
                              if ref - float(v.get("fetched_utc", 0.0)) <= self._cap_for(k)}
                    tmp = self.path.with_suffix(".json.tmp")
                    tmp.write_text(json.dumps({"written_utc": time.time(), "entries": merged}),
                                   encoding="utf-8")
                    tmp.replace(self.path)
                finally:
                    fcntl.flock(lockf, fcntl.LOCK_UN)
            with self._lock:
                for k, v in merged.items():
                    cur = self._entries.get(k)
                    if cur is None or float(v.get("fetched_utc", 0.0)) > float(cur.get("fetched_utc", 0.0)):
                        self._entries[k] = v
        except OSError:
            pass

    # -- access -----------------------------------------------------------

    def put(self, key: str, payload: Any, now: Optional[float] = None,
            metrics: Optional[Dict[str, float]] = None, source: str = OPEN_METEO) -> None:
        with self._lock:
            if metrics is not None:
                m = metrics
            elif "|" in key:
                m = {}  # a single tier is half a payload; metrics are built from both at read
            else:
                m = extract_metrics_from_payload(payload) if isinstance(payload, dict) else {}
            self._entries[key] = {
                "fetched_utc": (time.time() if now is None else float(now)),
                "payload": payload,
                "metrics": m,
                "source": source,
            }
            self._dirty = True

    def fetched_at(self, key: str) -> Optional[float]:
        hit = self._entries.get(key)
        return float(hit.get("fetched_utc", 0.0)) if hit else None

    def get_fresh(self, key: str, now: Optional[float] = None,
                  ttl_s: Optional[float] = None) -> Optional[Any]:
        """The payload if it is inside the TTL, else None."""
        hit = self._entries.get(key)
        if not hit:
            return None
        ttl = self.ttl_s if ttl_s is None else float(ttl_s)
        age = (time.time() if now is None else float(now)) - float(hit.get("fetched_utc", 0.0))
        return hit.get("payload") if 0 <= age <= ttl else None

    def get_any(self, key: str, now: Optional[float] = None,
                ttl_s: Optional[float] = None,
                max_stale_s: Optional[float] = None) -> Optional[Tuple[Any, float, str]]:
        """Best available payload as ``(payload, age_s, provenance)``.

        Returns ``None`` rather than a payload older than the staleness cap - see the
        module docstring for why that cutoff is a safety property and not a tuning knob.
        """
        hit = self._entries.get(key)
        if not hit:
            return None
        ttl = self.ttl_s if ttl_s is None else float(ttl_s)
        cap = self.max_stale_s if max_stale_s is None else float(max_stale_s)
        age = (time.time() if now is None else float(now)) - float(hit.get("fetched_utc", 0.0))
        if age < 0 or age > cap:
            return None
        return (hit.get("payload"), age, CACHED if age <= ttl else STALE)

    def tier_is_fresh(self, cell: str, tier: str, now: Optional[float] = None) -> bool:
        """FAST: younger than the TTL. SLOW: fetched on the current UTC day."""
        t = time.time() if now is None else float(now)
        fetched = self.fetched_at(tier_key(cell, tier))
        if fetched is None or t - fetched < 0:
            return False
        if tier == SLOW:
            return _utc_day(fetched) == _utc_day(t)
        return t - fetched <= self.ttl_s

    def get_tiers(self, cell: str, now: Optional[float] = None
                  ) -> Optional[Tuple[Dict[str, Any], float, str]]:
        """Both tiers for a cell, merged, as ``(payload, fast_age_s, provenance)``.

        ``None`` unless BOTH tiers are inside their staleness caps. Provenance is STALE
        when either tier is stale (FAST past its TTL, or SLOW from a previous UTC day).
        """
        t = time.time() if now is None else float(now)
        fast = self.get_any(tier_key(cell, FAST), now=t)
        slow = self.get_any(tier_key(cell, SLOW), now=t, ttl_s=SLOW_MAX_STALE_S,
                            max_stale_s=SLOW_MAX_STALE_S)
        if fast is None or slow is None:
            return None
        fast_payload, fast_age, fast_prov = fast
        slow_fetched = self.fetched_at(tier_key(cell, SLOW)) or 0.0
        slow_stale = _utc_day(slow_fetched) != _utc_day(t)
        if fast_prov == STALE or slow_stale:
            prov = STALE
        elif fast_age == 0.0:
            prov = LIVE
        else:
            prov = CACHED
        return merge_tier_payloads(fast_payload, slow[0]), fast_age, prov

    # -- valley grid ------------------------------------------------------

    def bootstrap_from_db(self, db_path: Optional[Path] = None) -> int:
        """Prime empty grid boxes from the last telemetry this system computed.

        These are NOT weather observations. They are the newest per-site values in the
        telemetry database, stored under the plain cell key with
        ``source = DB_SNAPSHOT_SYNTHETIC`` and the snapshot's own timestamp. Only values
        the database actually holds are kept; a NULL stays absent. The alerting fetcher
        reads tier keys only, so it can never mistake one of these for live weather.
        """
        p = Path(db_path) if db_path is not None else (DATA_DIR / "perpetual_telemetry.db")
        if not p.exists():
            return 0
        try:
            import sqlite3
            with sqlite3.connect(str(p), timeout=5.0) as con:
                rows = con.execute("""
                    SELECT s.latitude, s.longitude, t.rain_72h_mm, t.api_rain_30d_mm,
                           t.temp_2m_c, t.pdd_days_7d, t.surface_pressure_hpa,
                           t.wind_speed_kmh, t.cloud_cover_pct, t.relative_humidity_pct,
                           t.snow_water_equivalent_mm, t.seismic_pga_g, t.timestamp_utc,
                           t.site_id
                    FROM (
                        SELECT site_id, MAX(timestamp_utc) AS max_ts
                        FROM telemetry_snapshots GROUP BY site_id
                    ) latest
                    JOIN telemetry_snapshots t
                      ON t.site_id = latest.site_id AND t.timestamp_utc = latest.max_ts
                    JOIN sites s ON s.site_id = latest.site_id
                """).fetchall()
        except Exception:
            return 0
        names = ("rain_72h_mm", "api_rain_30d_mm", "temp_2m_c", "pdd_days_7d",
                 "surface_pressure_hpa", "wind_speed_kmh", "cloud_cover_pct",
                 "relative_humidity_pct", "snow_water_equivalent_mm", "seismic_pga_g")
        added = 0
        with self._lock:
            for r in rows:
                k = grid_key(float(r[0]), float(r[1]), self.resolution)
                if k in self._entries or tier_key(k, FAST) in self._entries:
                    continue
                m = {name: float(val) for name, val in zip(names, r[2:12]) if val is not None}
                self._entries[k] = {
                    "fetched_utc": float(r[12]),
                    "payload": None,
                    "metrics": m,
                    "source": DB_SNAPSHOT_SYNTHETIC,
                    "snapshot_site_id": r[13],
                }
                added += 1
            if added:
                self._dirty = True
        return added

    def _box_metrics(self, cell: str, now: float
                     ) -> Tuple[Optional[Dict[str, float]], str, Optional[float]]:
        """Best metrics for one box: real tiered data, then a plain-key entry."""
        fast = self.get_any(tier_key(cell, FAST), now=now, max_stale_s=GRID_MAX_AGE_S)
        slow = self.get_any(tier_key(cell, SLOW), now=now, max_stale_s=SLOW_MAX_STALE_S)
        if fast is not None or slow is not None:
            merged = merge_tier_payloads(fast[0] if fast else None, slow[0] if slow else None)
            m = extract_metrics_from_payload(merged)
            if m:
                return m, OPEN_METEO, (fast[1] if fast else slow[1])
        hit = self._entries.get(cell)
        if hit:
            age = now - float(hit.get("fetched_utc", 0.0))
            if 0 <= age <= GRID_MAX_AGE_S:
                m = hit.get("metrics") or extract_metrics_from_payload(hit.get("payload") or {})
                if m:
                    return m, str(hit.get("source") or OPEN_METEO), age
        return None, "", None

    def get_corridor_weather_arrays(
        self,
        lats: np.ndarray,
        lons: np.ndarray,
        fallback_rain: float = 0.0,
        fallback_api: float = 12.0,
        fallback_pdd: float = 0.0,
        fallback_temp: float = 15.0,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Map 240 m terrain coordinates to the weather of their 0.1-degree box.

        Per box, in order: real tiered Open-Meteo data; a labelled DB snapshot; the
        nearest box that has either; the caller's fallback. ``metrics_summary`` reports
        how many boxes came from each, so a grid built mostly on fallbacks is visible as
        such. Entries older than ``GRID_MAX_AGE_S`` are not used.
        """
        t = time.time() if now is None else float(now)
        lats_arr = np.asarray(lats, dtype=np.float64)
        lons_arr = np.asarray(lons, dtype=np.float64)
        if lats_arr.size == 0:
            return {
                "rainfall_72h_mm": np.array([], dtype=np.float64),
                "api_30d_mm": np.array([], dtype=np.float64),
                "pdd_snowmelt_mm": np.array([], dtype=np.float64),
                "temp_2m_c": np.array([], dtype=np.float64),
                "metrics_summary": {
                    "mean_rain_72h_mm": fallback_rain,
                    "min_rain_72h_mm": fallback_rain,
                    "max_rain_72h_mm": fallback_rain,
                    "mean_api_30d_mm": fallback_api,
                    "mean_temp_2m_c": fallback_temp,
                    "unique_weather_boxes": 0,
                    "box_provenance": {},
                },
            }

        res = self.resolution
        ilat = np.floor(lats_arr / res).astype(np.int64)
        ilon = np.floor(lons_arr / res).astype(np.int64)
        unique_boxes, inverse_idx = np.unique(
            np.column_stack([ilat, ilon]), axis=0, return_inverse=True)
        inverse_idx = np.asarray(inverse_idx).reshape(-1)

        box_rains = np.full(len(unique_boxes), fallback_rain, dtype=np.float64)
        box_apis = np.full(len(unique_boxes), fallback_api, dtype=np.float64)
        box_pdds = np.full(len(unique_boxes), fallback_pdd, dtype=np.float64)
        box_temps = np.full(len(unique_boxes), fallback_temp, dtype=np.float64)

        # Every cell that has usable data, for the nearest-box step.
        donors: Dict[str, Dict[str, float]] = {}
        for key in {base_cell(k) for k in self._entries}:
            m, _src, _age = self._box_metrics(key, t)
            if m:
                donors[key] = m
        donor_keys = list(donors)
        donor_xy = (np.array([cell_centre(k) for k in donor_keys], dtype=np.float64)
                    if donor_keys else None)

        prov = {"open_meteo": 0, "db_snapshot": 0, "nearest_box": 0, "fallback": 0}
        for idx, (b_lat, b_lon) in enumerate(unique_boxes):
            k = f"{int(b_lat)}:{int(b_lon)}:{res:g}"
            m, src, _age = self._box_metrics(k, t)
            if m:
                prov["db_snapshot" if src == DB_SNAPSHOT_SYNTHETIC else "open_meteo"] += 1
            elif donor_xy is not None:
                clat, clon = cell_centre(k)
                d2 = (donor_xy[:, 0] - clat) ** 2 + (donor_xy[:, 1] - clon) ** 2
                m = donors[donor_keys[int(np.argmin(d2))]]
                prov["nearest_box"] += 1
            else:
                prov["fallback"] += 1
                continue
            box_rains[idx] = float(m.get("rain_72h_mm", fallback_rain))
            box_apis[idx] = float(m.get("api_rain_30d_mm", fallback_api))
            box_pdds[idx] = float(m.get("pdd_days_7d", fallback_pdd))
            box_temps[idx] = float(m.get("temp_2m_c", fallback_temp))

        cell_rain = box_rains[inverse_idx]
        cell_api = box_apis[inverse_idx]
        cell_pdd = box_pdds[inverse_idx]
        cell_temp = box_temps[inverse_idx]
        return {
            "rainfall_72h_mm": cell_rain,
            "api_30d_mm": cell_api,
            "pdd_snowmelt_mm": cell_pdd,
            "temp_2m_c": cell_temp,
            "metrics_summary": {
                "mean_rain_72h_mm": round(float(np.mean(cell_rain)), 2),
                "min_rain_72h_mm": round(float(np.min(cell_rain)), 2),
                "max_rain_72h_mm": round(float(np.max(cell_rain)), 2),
                "mean_api_30d_mm": round(float(np.mean(cell_api)), 2),
                "mean_temp_2m_c": round(float(np.mean(cell_temp)), 2),
                "unique_weather_boxes": len(unique_boxes),
                "box_provenance": prov,
            },
        }

    # -- housekeeping -----------------------------------------------------

    def prune(self, now: Optional[float] = None) -> int:
        """Drop entries past their staleness cap. Returns how many went."""
        t = (time.time() if now is None else float(now))
        with self._lock:
            dead = [k for k, v in self._entries.items()
                    if t - float(v.get("fetched_utc", 0.0)) > self._cap_for(k)]
            for k in dead:
                del self._entries[k]
            if dead:
                self._dirty = True
        return len(dead)

    def stats(self, now: Optional[float] = None) -> Dict[str, Any]:
        t = (time.time() if now is None else float(now))
        fresh = stale = 0
        by_kind: Dict[str, int] = {}
        for k, v in self._entries.items():
            kind = k.split("|", 1)[1] if "|" in k else str(v.get("source") or OPEN_METEO)
            by_kind[kind] = by_kind.get(kind, 0) + 1
            age = t - float(v.get("fetched_utc", 0.0))
            if age <= self.ttl_s:
                fresh += 1
            elif age <= self.max_stale_s:
                stale += 1
        return {"entries": len(self._entries), "fresh": fresh, "stale": stale,
                "by_kind": by_kind, "ttl_s": self.ttl_s, "max_stale_s": self.max_stale_s}


def plan_fetch(sites, cache: GridCache, now: Optional[float] = None,
               tier: Optional[str] = None):
    """Work out the minimum set of cells to query for a list of sites.

    Returns ``(cell_of_site, cells_to_fetch)``: the grid cell per site in the order given,
    and the distinct cells not already fresh. With ``tier`` set, freshness is judged on
    that tier's key and rule (FAST: TTL; SLOW: same UTC day).
    """
    cell_of = [grid_key(s.latitude, s.longitude) for s in sites]
    needed: list = []
    seen = set()
    for key in cell_of:
        if key in seen:
            continue
        seen.add(key)
        if tier is None:
            if cache.get_fresh(key, now=now) is None:
                needed.append(key)
        elif not cache.tier_is_fresh(key, tier, now=now):
            needed.append(key)
    return cell_of, needed


_GLOBAL_WEATHER_CACHE: Optional[GridCache] = None
_GLOBAL_CACHE_LOCK = threading.Lock()


def get_weather_grid_cache() -> GridCache:
    """The one process-wide cache. The alerting fetcher and the valley grid share it.

    Primes empty grid boxes from labelled DB snapshots when the cache starts empty.
    """
    global _GLOBAL_WEATHER_CACHE
    if _GLOBAL_WEATHER_CACHE is None:
        with _GLOBAL_CACHE_LOCK:
            if _GLOBAL_WEATHER_CACHE is None:
                cache = GridCache()
                if not cache._entries:
                    cache.bootstrap_from_db()
                _GLOBAL_WEATHER_CACHE = cache
    return _GLOBAL_WEATHER_CACHE
