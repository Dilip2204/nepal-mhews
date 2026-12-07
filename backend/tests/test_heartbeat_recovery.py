"""heartbeat_monitor.py announces a recovery: after a failed check, the first healthy check sends
one RECOVERED message on the same channels, naming when the first failed check ran.

Added 2026-12-07 after a FAILED email (a slow cycle, not a dead engine) was left without an
all-clear. Status and state files live in tmp_path; dispatch is captured, nothing is sent.
"""

import importlib.util
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "heartbeat_monitor.py"
_spec = importlib.util.spec_from_file_location("heartbeat_monitor_under_test", _SCRIPT)
hb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hb)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    status = tmp_path / "perpetual_status.json"
    state = tmp_path / "heartbeat_state.json"
    sent = []

    def fake_dispatch(subject, body, severity="CRITICAL", force=False,
                      event="SYSTEM_HEARTBEAT_FAILURE", site_name="MHEWS Perpetual Orchestrator"):
        sent.append(SimpleNamespace(subject=subject, body=body, severity=severity,
                                    event=event, site_name=site_name))
        return "captured"

    monkeypatch.setattr(hb, "dispatch_notification", fake_dispatch)

    def write_status(cycle, age_min=1.0):
        now = time.time()
        status.write_text(json.dumps({
            "cycle_count": cycle, "uptime_seconds": 1000.0, "last_cycle_duration_sec": 60.0,
            "monitored_sites_total": 491, "last_cycle_timestamp_utc": now - age_min * 60,
            "alert_summary": {"GREEN": 491, "YELLOW": 0, "ORANGE": 0, "RED": 0},
        }))
        os.utime(status, (now - age_min * 60, now - age_min * 60))

    def run(*extra):
        return hb.main(["--status-file", str(status), "--state-file", str(state), "--quiet", *extra])

    def saved():
        return json.loads(state.read_text())

    return SimpleNamespace(status=status, state=state, sent=sent, write_status=write_status,
                           run=run, saved=saved)


def test_healthy_runs_send_nothing(rig):
    rig.write_status(100)
    assert rig.run() == 0
    rig.write_status(101)
    assert rig.run() == 0
    assert rig.sent == []
    assert rig.saved()["healthy"] is True and rig.saved()["unhealthy_since_utc"] is None


def test_failure_then_recovery_sends_one_failed_and_one_recovered(rig):
    rig.write_status(280)
    rig.run()
    rig.write_status(280, age_min=45.3)            # the 2026-12-07 01:15Z check
    assert rig.run() == 1
    first_since = rig.saved()["unhealthy_since_utc"]
    assert rig.saved()["healthy"] is False and first_since

    rig.write_status(280, age_min=50.0)            # still stale: FAILED again, same first time
    assert rig.run() == 1
    assert rig.saved()["unhealthy_since_utc"] == first_since

    rig.write_status(281)                          # cycle lands
    assert rig.run() == 0
    assert [m.subject for m in rig.sent] == [
        "MHEWS perpetual engine heartbeat FAILED",
        "MHEWS perpetual engine heartbeat FAILED",
        "MHEWS perpetual engine heartbeat RECOVERED",
    ]
    rec = rig.sent[-1]
    assert rec.event == "SYSTEM_HEARTBEAT_RECOVERED" and rec.severity == "INFO"
    assert "RECOVERED" in rec.site_name
    assert f"first failed check was at {first_since}" in rec.body
    assert "heartbeat: HEALTHY" in rec.body
    assert rig.saved()["healthy"] is True and rig.saved()["unhealthy_since_utc"] is None

    rig.write_status(282)                          # and only once
    rig.run()
    assert len(rig.sent) == 3


def test_a_missing_status_file_is_remembered_so_its_recovery_is_announced(rig):
    rig.write_status(10)
    rig.run()
    rig.status.unlink()
    assert rig.run() == 2
    assert rig.saved()["healthy"] is False and "cycle_count" not in rig.saved()
    rig.write_status(1)                            # engine restarted: counter back to 1
    assert rig.run() == 0                          # no stall verdict against the old cycle
    assert [m.subject.rsplit(" ", 1)[1] for m in rig.sent] == ["FAILED", "RECOVERED"]


def test_first_run_and_old_state_files_never_announce_a_recovery(rig):
    rig.write_status(5)
    rig.run()                                      # no state file yet
    rig.state.write_text(json.dumps({"cycle_count": 5, "checked_at": time.time(),
                                     "checked_utc": "x", "healthy": True}))   # pre-change layout
    rig.write_status(6)
    rig.run()
    assert rig.sent == []


def test_old_state_file_that_recorded_a_failure_still_gets_its_recovery(rig):
    rig.state.write_text(json.dumps({"cycle_count": 5, "checked_at": time.time(),
                                     "checked_utc": "x", "healthy": False}))  # pre-change layout
    rig.write_status(6)
    rig.run()
    assert len(rig.sent) == 1 and "unknown" in rig.sent[0].body


def test_no_notify_and_no_state_send_no_recovery(rig):
    rig.write_status(7, age_min=60)
    rig.run("--no-notify")
    rig.write_status(8)
    rig.run("--no-notify")
    assert rig.sent == []
    rig.write_status(8, age_min=60)
    rig.run("--no-state")
    rig.write_status(9)
    rig.run("--no-state")
    assert [m.subject.rsplit(" ", 1)[1] for m in rig.sent] == ["FAILED"]


def test_configured_channels_carry_the_event_and_name():
    got = []
    notifier = SimpleNamespace(_configured_channels=lambda: [("email", lambda p: got.append(p) or True)])
    assert hb._try_configured_channels(notifier, "s", "b") == "email"
    assert hb._try_configured_channels(notifier, "s", "b", event="SYSTEM_HEARTBEAT_RECOVERED",
                                       site_name="X, heartbeat RECOVERED") == "email"
    assert (got[0]["event"], got[0]["site_name"]) == ("SYSTEM_HEARTBEAT_FAILURE", "MHEWS Perpetual Orchestrator")
    assert (got[1]["event"], got[1]["site_name"]) == ("SYSTEM_HEARTBEAT_RECOVERED", "X, heartbeat RECOVERED")
    assert got[0]["alert_level"] == got[1]["alert_level"] == "SYSTEM"
