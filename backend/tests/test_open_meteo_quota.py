"""Tests for the Open-Meteo quota ledger. No network, no sleeps."""

from __future__ import annotations

import json

import pytest
from app.ingestion import open_meteo_quota as q


# ---------------------------------------------------------------------------
# The documented weighting. The first two cases are the provider's own examples.
# ---------------------------------------------------------------------------


def test_request_weight_matches_the_providers_worked_examples():
    assert q.request_weight(1, 15, 14) == pytest.approx(1.5)
    assert q.request_weight(1, 15, 28) == pytest.approx(3.0)


def test_small_requests_cost_exactly_one_call_per_location():
    assert q.request_weight(1, 2, 4) == pytest.approx(1.0)
    assert q.request_weight(1, 10, 14) == pytest.approx(1.0)
    assert q.request_weight(50, 3, 7) == pytest.approx(50.0)


def test_the_old_orchestrator_request_was_three_and_a_half_calls_per_site():
    """16 variables over 31 days - the request that blew the free tier."""
    assert q.request_weight(1, 16, 31) == pytest.approx(3.543, abs=0.01)
    per_day = q.request_weight(491, 16, 31) * 48
    assert per_day > 80_000  # ~8x the free tier: why the 429s happened


def test_an_empty_request_costs_nothing():
    assert q.request_weight(0, 16, 31) == 0.0


# ---------------------------------------------------------------------------
# Rejections.
# ---------------------------------------------------------------------------


def test_the_real_daily_rejection_text_is_classified_as_daily():
    """The exact body the server returned on 2026-10-30."""
    kind, secs = q.classify_rejection(
        "Daily API request limit exceeded. Please try again tomorrow.")
    assert kind == "daily"
    assert secs == q.BLOCK_AFTER_DAILY_S


def test_an_hourly_rejection_blocks_until_the_next_hour():
    kind, secs = q.classify_rejection("Hourly API request limit exceeded.", now=3600.0 * 5 + 600)
    assert kind == "hourly"
    assert secs == pytest.approx(3000.0 + 30.0)


def test_a_minutely_rejection_blocks_briefly():
    assert q.classify_rejection("Minutely API request limit exceeded")[0] == "minutely"


def test_an_unrecognised_rejection_still_blocks():
    kind, secs = q.classify_rejection("something else entirely")
    assert kind == "unknown"
    assert secs > 0


def test_a_rejection_blocks_sending_and_the_block_expires(tmp_path):
    led = q.QuotaLedger(path=tmp_path / "l.json")
    assert led.blocked_for(now=1000.0) == 0.0
    led.note_rejection("Daily API request limit exceeded.", now=1000.0)
    assert led.blocked_for(now=1000.0) == pytest.approx(q.BLOCK_AFTER_DAILY_S)
    assert led.blocked_for(now=1000.0 + q.BLOCK_AFTER_DAILY_S + 1) == 0.0


def test_a_shorter_rejection_never_shortens_an_existing_block(tmp_path):
    led = q.QuotaLedger(path=tmp_path / "l.json")
    led.note_rejection("Daily limit", now=0.0)
    led.note_rejection("Minutely limit", now=10.0)
    assert led.blocked_for(now=100.0) > 3000.0


# ---------------------------------------------------------------------------
# Budgets.
# ---------------------------------------------------------------------------


def test_spending_inside_the_daily_budget_is_allowed(tmp_path):
    led = q.QuotaLedger(path=tmp_path / "l.json", daily_budget=1000, hourly_budget=1000)
    led.record(400, now=0.0)
    ok, why = led.check(500, now=10.0)
    assert ok and why == ""


def test_spending_past_the_daily_budget_is_refused_with_a_reason(tmp_path):
    led = q.QuotaLedger(path=tmp_path / "l.json", daily_budget=1000, hourly_budget=5000)
    led.record(800, now=0.0)
    ok, why = led.check(300, now=10.0)
    assert not ok
    assert "daily budget" in why


def test_the_daily_window_rolls(tmp_path):
    """Spending from more than 24 h ago no longer counts."""
    led = q.QuotaLedger(path=tmp_path / "l.json", daily_budget=1000, hourly_budget=5000)
    led.record(900, now=0.0)
    assert not led.check(200, now=3600.0)[0]
    assert led.check(200, now=86400.0 + 1)[0]


def test_the_hourly_budget_is_enforced_separately(tmp_path):
    led = q.QuotaLedger(path=tmp_path / "l.json", daily_budget=100_000, hourly_budget=500)
    led.record(450, now=0.0)
    ok, why = led.check(100, now=60.0)
    assert not ok and "hourly budget" in why
    assert led.check(100, now=3601.0)[0]


def test_minute_wait_is_zero_when_there_is_room(tmp_path):
    led = q.QuotaLedger(path=tmp_path / "l.json", minute_budget=500)
    led.record(100, now=0.0)
    assert led.minute_wait(300, now=1.0) == 0.0


def test_minute_wait_waits_for_the_oldest_spend_to_age_out(tmp_path):
    led = q.QuotaLedger(path=tmp_path / "l.json", minute_budget=500)
    led.record(300, now=0.0)
    led.record(150, now=20.0)
    # 450 spent, 100 more needs the 300 from t=0 to leave the window at t=60
    wait = led.minute_wait(100, now=30.0)
    assert 30.0 <= wait <= 31.0


def test_a_request_bigger_than_a_whole_minute_cannot_be_waited_for(tmp_path):
    led = q.QuotaLedger(path=tmp_path / "l.json", minute_budget=500)
    assert led.minute_wait(600, now=0.0) == float("inf")


def test_the_projected_steady_state_fits_the_daily_budget():
    """Guard the arithmetic the two-tier split rests on.

    310 cells. Fast tier: 11 current + 2 hourly variables over 8 days, refreshed every
    second ~38-minute cycle (~19x a day). Slow tier: 3 daily variables over 31 days,
    once per UTC day. Counted conservatively (duplicate variable names counted twice).
    """
    fast = q.request_weight(310, 13, 8) * 19
    slow = q.request_weight(310, 3, 31) * 1
    assert fast + slow < q.DAILY_BUDGET, f"{fast + slow:.0f} units/day"
    # and the old single request would not fit even with the cache
    assert q.request_weight(310, 16, 31) * 24 > q.DAILY_LIMIT


def test_budgets_sit_below_the_provider_limits():
    assert q.DAILY_BUDGET < q.DAILY_LIMIT
    assert q.HOURLY_BUDGET < q.HOURLY_LIMIT
    assert q.MINUTE_BUDGET < q.MINUTE_LIMIT


# ---------------------------------------------------------------------------
# Persistence.
# ---------------------------------------------------------------------------


def test_the_ledger_and_its_block_survive_a_restart(tmp_path, monkeypatch):
    p = tmp_path / "l.json"
    led = q.QuotaLedger(path=p)
    now = 1_000_000.0
    monkeypatch.setattr(q.time, "time", lambda: now)
    led.record(250, now=now)
    led.note_rejection("Daily limit", now=now)
    led.save()

    again = q.QuotaLedger(path=p)
    assert again.spent(86400.0, now=now + 1) == pytest.approx(250)
    assert again.blocked_for(now=now + 1) > 0


def test_a_corrupt_ledger_is_an_empty_ledger_not_a_crash(tmp_path):
    p = tmp_path / "l.json"
    p.write_text("{definitely not json", encoding="utf-8")
    led = q.QuotaLedger(path=p)
    assert led.spent(86400.0) == 0.0
    assert led.blocked_for() == 0.0


def test_save_prunes_spending_older_than_a_day(tmp_path, monkeypatch):
    p = tmp_path / "l.json"
    led = q.QuotaLedger(path=p)
    led.record(100, now=0.0)
    monkeypatch.setattr(q.time, "time", lambda: 200_000.0)
    led.record(50, now=200_000.0)
    led.save()
    assert len(json.loads(p.read_text())["log"]) == 1


# ---------------------------------------------------------------------------
# Several processes, one quota. The orchestrator and the API both spend from it.
# ---------------------------------------------------------------------------


def test_two_processes_see_each_others_spending(tmp_path, monkeypatch):
    monkeypatch.setattr(q.time, "time", lambda: 5000.0)
    p = tmp_path / "l.json"
    orchestrator, api = q.QuotaLedger(path=p), q.QuotaLedger(path=p)
    orchestrator.record(100, now=4990.0); orchestrator.sync()
    api.record(50, now=4995.0); api.sync()
    orchestrator.sync()
    assert orchestrator.spent(86400.0, now=5000.0) == pytest.approx(150)
    assert api.spent(86400.0, now=5000.0) == pytest.approx(150)


def test_syncing_repeatedly_never_double_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(q.time, "time", lambda: 5000.0)
    led = q.QuotaLedger(path=tmp_path / "l.json")
    led.record(100, now=4990.0)
    for _ in range(3):
        led.sync()
    assert led.spent(86400.0, now=5000.0) == pytest.approx(100)


def test_a_block_hit_by_one_process_stops_the_other(tmp_path, monkeypatch):
    monkeypatch.setattr(q.time, "time", lambda: 5000.0)
    p = tmp_path / "l.json"
    orchestrator, api = q.QuotaLedger(path=p), q.QuotaLedger(path=p)
    orchestrator.note_rejection("Daily API request limit exceeded.", now=5000.0)
    orchestrator.sync()
    assert api.blocked_for(now=5000.0) == 0.0     # not yet synced
    api.sync()
    assert api.blocked_for(now=5000.0) > 0
    assert "daily" in api.block_reason
