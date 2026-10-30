"""Open-Meteo free-tier quota accounting, built from the provider's documented rules.

What the provider documents (open-meteo.com/en/pricing and /en/terms, fetched 2026-10-30)
------------------------------------------------------------------------------------------
* Free, non-commercial tier: "Less than 10'000 API calls per day, 5'000 per hour and 600
  per minute."
* Calls are WEIGHTED: "Requests for data covering more than 10 weather variables or
  extending over a period of more than 2 weeks for a single location are considered
  multiple API calls. To calculate the number of API calls accurately, fractional counts
  are used. For example, a request for 2 weeks of data with 15 weather variables will be
  calculated as 1.5 API calls, while 4 weeks of data equals 3.0 API calls."
* A multi-location request is charged once per location.

Why this module exists - an arithmetic error worth recording
-------------------------------------------------------------
The first fix for the HTTP 429s collapsed 491 sites onto 310 grid cells and cached for an
hour, on the assumption of one call-unit per location. That projected ~7,400 units/day and
looked safe. It was wrong. The orchestrator's request asks for 16 variables over 31 days::

    weight = (16 / 10) x (31 / 14) = 3.54 units per location

    before the cache:  491 locations x 3.54 x 48/day = ~83,500 units/day
    cache alone:       310 cells     x 3.54 x 24/day = ~26,300 units/day  (still 2.6x over)

The measured coverage collapse fits the weighted figure: ~1,740 units per cycle exhausts
10,000 after about six cycles, which is when coverage fell. And the server confirmed which
limit it was: ``{"reason":"Daily API request limit exceeded. Please try again tomorrow."}``.

So the request is now split by how fast its contents change (see expanded_weather.py),
and every request goes through this ledger, which refuses to spend past a budget instead
of discovering the limit by being rejected.

Budgets sit below the provider limits on purpose
------------------------------------------------
The API process (``hydro_imerg.fetch_live_hydromet_observations``) calls Open-Meteo from
the same IP and does not use this ledger, so the orchestrator must leave it headroom.

What a 429 means here
---------------------
A rejection is the provider stating a fact about the shared IP's usage, which may include
calls this ledger never saw. The ledger reads the stated reason and stops sending until
that limit can plausibly have reset - a daily rejection is re-probed hourly, because
whether the provider's "day" is a calendar day or a rolling window is not documented.
Rejected requests are not recorded as spent.
"""

from __future__ import annotations

import fcntl
import json
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DEFAULT_LEDGER_PATH = DATA_DIR / "open_meteo_quota.json"

#: Provider limits for the free tier, as documented.
DAILY_LIMIT = 10_000.0
HOURLY_LIMIT = 5_000.0
MINUTE_LIMIT = 600.0

#: What this process allows itself. ~10% under each limit, leaving room for the API
#: process that shares the IP and for the rounding in the provider's own accounting.
DAILY_BUDGET = 9_000.0
HOURLY_BUDGET = 4_500.0
MINUTE_BUDGET = 500.0

#: How long to stop sending after each kind of rejection, in seconds.
BLOCK_AFTER_DAILY_S = 3600.0      # re-probe hourly: the provider's "day" is undocumented
BLOCK_AFTER_MINUTE_S = 65.0
BLOCK_AFTER_UNKNOWN_S = 900.0


def request_weight(n_locations: int, n_variables: int, n_days: float) -> float:
    """The documented fractional call count for one request.

    >>> request_weight(1, 15, 14)   # the provider's own example
    1.5
    >>> request_weight(1, 15, 28)   # "4 weeks of data equals 3.0 API calls"
    3.0
    """
    if n_locations <= 0:
        return 0.0
    return float(n_locations) * max(1.0, n_variables / 10.0) * max(1.0, n_days / 14.0)


def classify_rejection(reason: str, now: Optional[float] = None) -> Tuple[str, float]:
    """Map the provider's 429 reason onto (limit name, seconds to stay blocked)."""
    t = time.time() if now is None else float(now)
    r = (reason or "").lower()
    if "daily" in r:
        return "daily", BLOCK_AFTER_DAILY_S
    if "hourly" in r:
        # until the top of the next hour, plus a small margin
        return "hourly", (3600.0 - (t % 3600.0)) + 30.0
    if "minutely" in r or "minute" in r:
        return "minutely", BLOCK_AFTER_MINUTE_S
    return "unknown", BLOCK_AFTER_UNKNOWN_S


class QuotaLedger:
    """A persisted rolling log of call-units spent, plus any provider-imposed block.

    The windows are ROLLING (last 60 s / 3600 s / 86400 s), not calendar-aligned. A
    rolling budget is the stricter of the two: if every rolling 24 h window stays under
    budget, so does every calendar day, whichever one the provider uses.
    """

    def __init__(self, path: Path = DEFAULT_LEDGER_PATH,
                 daily_budget: float = DAILY_BUDGET,
                 hourly_budget: float = HOURLY_BUDGET,
                 minute_budget: float = MINUTE_BUDGET) -> None:
        self.path = Path(path)
        self.daily_budget = float(daily_budget)
        self.hourly_budget = float(hourly_budget)
        self.minute_budget = float(minute_budget)
        self._lock = threading.Lock()
        self._log: List[Tuple[float, float]] = []
        self.blocked_until = 0.0
        self.block_reason = ""
        self.load()

    # -- persistence ------------------------------------------------------

    def _read_disk(self) -> Tuple[List[Tuple[float, float]], float, str]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            log = [(float(t), float(u)) for t, u in (raw.get("log") or [])]
            return log, float(raw.get("blocked_until", 0.0)), str(raw.get("block_reason", ""))
        except (OSError, ValueError, TypeError, AttributeError):
            return [], 0.0, ""

    def load(self) -> None:
        self._log, self.blocked_until, self.block_reason = self._read_disk()

    def sync(self) -> None:
        """Merge with the ledger on disk under an exclusive lock and write the union back.

        The orchestrator and the API both spend from the same per-IP quota. Each loads
        this file, so without a merge each saw only its own spending and each save erased
        the other's - and a provider block hit by one was invisible to the other. The
        union of both logs is kept (an identical (time, units) pair is one spend), and the
        later block wins. A failure here must never fail a telemetry cycle.
        """
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path.with_suffix(".lock"), "a+") as lockf:
                fcntl.flock(lockf, fcntl.LOCK_EX)
                try:
                    disk_log, disk_block, disk_reason = self._read_disk()
                    with self._lock:
                        merged = set(self._log) | set(disk_log)
                        self._log = sorted(merged)
                        self._prune(time.time())
                        if disk_block > self.blocked_until:
                            self.blocked_until, self.block_reason = disk_block, disk_reason
                        payload = {"written_utc": time.time(), "log": self._log,
                                   "blocked_until": self.blocked_until,
                                   "block_reason": self.block_reason}
                    tmp = self.path.with_suffix(".json.tmp")
                    tmp.write_text(json.dumps(payload), encoding="utf-8")
                    tmp.replace(self.path)
                finally:
                    fcntl.flock(lockf, fcntl.LOCK_UN)
        except OSError:
            pass

    def save(self) -> None:
        """Kept for callers; saving IS merging, so it never erases another process's log."""
        self.sync()

    # -- accounting -------------------------------------------------------

    def _prune(self, now: float) -> None:
        self._log = [(t, u) for t, u in self._log if now - t <= 86400.0]

    def spent(self, window_s: float, now: Optional[float] = None) -> float:
        t = time.time() if now is None else float(now)
        return float(sum(u for ts, u in self._log if 0.0 <= t - ts <= window_s))

    def record(self, units: float, now: Optional[float] = None) -> None:
        t = time.time() if now is None else float(now)
        with self._lock:
            self._log.append((t, float(units)))
            self._prune(t)

    def blocked_for(self, now: Optional[float] = None) -> float:
        """Seconds of provider-imposed block remaining; 0.0 when free to send."""
        t = time.time() if now is None else float(now)
        return max(0.0, self.blocked_until - t)

    def note_rejection(self, reason: str, now: Optional[float] = None) -> float:
        """Record a 429 and block accordingly. Returns the block length in seconds."""
        t = time.time() if now is None else float(now)
        kind, secs = classify_rejection(reason, t)
        with self._lock:
            self.blocked_until = max(self.blocked_until, t + secs)
            self.block_reason = f"{kind}: {reason}".strip()
        return secs

    def check(self, units: float, now: Optional[float] = None) -> Tuple[bool, str]:
        """Would spending ``units`` now stay inside the daily and hourly budgets?"""
        t = time.time() if now is None else float(now)
        day = self.spent(86400.0, t)
        if day + units > self.daily_budget:
            return False, (f"daily budget: {day:.0f} spent in the last 24h, "
                           f"+{units:.0f} would pass {self.daily_budget:.0f}")
        hour = self.spent(3600.0, t)
        if hour + units > self.hourly_budget:
            return False, (f"hourly budget: {hour:.0f} spent in the last hour, "
                           f"+{units:.0f} would pass {self.hourly_budget:.0f}")
        return True, ""

    def minute_wait(self, units: float, now: Optional[float] = None) -> float:
        """Seconds to wait before spending ``units`` keeps the last minute under budget.

        Returns ``float('inf')`` when even an empty minute could not hold the request,
        so the caller splits it rather than waiting forever.
        """
        t = time.time() if now is None else float(now)
        if units > self.minute_budget:
            return float("inf")
        recent = sorted((ts, u) for ts, u in self._log if 0.0 <= t - ts <= 60.0)
        total = sum(u for _, u in recent)
        if total + units <= self.minute_budget:
            return 0.0
        # wait until enough of the oldest spending ages out of the 60 s window
        for ts, u in recent:
            total -= u
            if total + units <= self.minute_budget:
                return max(0.0, (ts + 60.0) - t + 0.5)
        return 60.5

    def summary(self, now: Optional[float] = None) -> str:
        t = time.time() if now is None else float(now)
        s = (f"quota {self.spent(86400.0, t):.0f}/{self.daily_budget:.0f} per 24h, "
             f"{self.spent(3600.0, t):.0f}/{self.hourly_budget:.0f} per hour")
        b = self.blocked_for(t)
        if b > 0:
            s += f"; provider block {b/60:.0f} min more ({self.block_reason})"
        return s


_LEDGER: Optional[QuotaLedger] = None


def get_quota_ledger() -> QuotaLedger:
    """Process-wide ledger, created lazily so importing this module touches no disk."""
    global _LEDGER
    if _LEDGER is None:
        _LEDGER = QuotaLedger()
    return _LEDGER
