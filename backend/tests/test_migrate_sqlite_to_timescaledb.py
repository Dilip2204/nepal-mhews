"""The SQLite -> TimescaleDB migration's planning logic. No database needed."""

from __future__ import annotations

import importlib.util
import sqlite3
from datetime import timezone
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "migrate_sqlite_to_timescaledb.py"


@pytest.fixture(scope="module")
def mig():
    spec = importlib.util.spec_from_file_location("migrate_sqlite_to_timescaledb", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_script_is_python_not_bash():
    """The old shebang was #!/usr/bin/env bash, so ./migrate... failed outright."""
    assert SCRIPT.read_text().splitlines()[0] == "#!/usr/bin/env python3"


def test_every_source_column_is_copied_or_reported(mig):
    mapping, lost = mig.plan_columns(
        ["id", "timestamp_utc", "site_id", "rain_72h_mm", "api_rain_30d_mm", "only_here"],
        ["ts", "site_id", "rain_72h_mm", "api_rain_30d_mm", "geom"])
    assert ("timestamp_utc", "ts") in mapping
    assert ("api_rain_30d_mm", "api_rain_30d_mm") in mapping
    assert lost == ["only_here"]
    assert all(src != "id" for src, _ in mapping), "the surrogate key is not copied"


def test_column_matching_is_case_insensitive(mig):
    """The CSV says ndvi_Drop; the table says ndvi_drop. The old script read the wrong
    key and replaced every event's NDVI drop with 0.0."""
    mapping, lost = mig.plan_columns(["event_id", "ndvi_Drop"], ["event_id", "ndvi_drop"])
    assert ("ndvi_Drop", "ndvi_drop") in mapping
    assert lost == []


def test_geometry_is_derived_never_copied(mig):
    mapping, lost = mig.plan_columns(["geom", "site_id"], ["geom", "site_id"])
    assert ("geom", "geom") not in mapping
    assert lost == ["geom"]


def test_unaccepted_losses_block_and_accepted_ones_do_not(mig):
    losses = {"telemetry_snapshots": ["lst_mean_c"], "ground_truth_events": ["source_url"]}
    assert mig.unaccepted_losses(losses, set()) == [
        "ground_truth_events.source_url", "telemetry_snapshots.lst_mean_c"]
    assert mig.unaccepted_losses(losses, {"ground_truth_events.source_url"}) == [
        "telemetry_snapshots.lst_mean_c"]


def test_boolean_flags_are_coerced_from_sqlite_integers(mig):
    assert mig.to_target_type(1, "boolean") is True
    assert mig.to_target_type(0, "boolean") is False
    assert mig.to_target_type(None, "boolean") is None
    assert mig.to_target_type(3.5, "double precision") == 3.5


def test_epoch_conversion_keeps_absence_absent(mig):
    assert mig.epoch_to_utc(0).tzinfo == timezone.utc
    assert mig.epoch_to_utc(None) is None
    assert mig.epoch_to_utc("") is None
    assert mig.epoch_to_utc("not a number") is None


def test_a_ground_truth_row_missing_a_required_value_is_skipped_not_filled(mig):
    """The old script stamped an undated event with the migration time and filled
    slope 35, relief 100, fault 10 km, label 1."""
    mapping = [("event_id", "event_id"), ("verified_timestamp_utc", "verified_timestamp"),
               ("slope_deg", "slope_deg"), ("label", "label")]
    required = {"event_id", "verified_timestamp", "slope_deg", "label"}
    values, missing = mig.prepare_ground_truth_row(
        {"event_id": "e1", "verified_timestamp_utc": "", "slope_deg": "", "label": "1"},
        mapping, required)
    assert values is None
    assert missing == ["slope_deg", "verified_timestamp"]


def test_a_complete_ground_truth_row_converts_its_timestamp(mig):
    mapping = [("event_id", "event_id"), ("verified_timestamp_utc", "verified_timestamp")]
    values, missing = mig.prepare_ground_truth_row(
        {"event_id": "e1", "verified_timestamp_utc": "1793000000"}, mapping,
        {"event_id", "verified_timestamp"})
    assert missing == []
    assert values["verified_timestamp"].year == 2026


def test_the_live_source_schema_maps_onto_the_planned_target(mig):
    """Every real SQLite column has a destination under the target DDL's column names.

    Uses the live SQLite schema read-only, plus the target column names the migration
    would introspect - here taken from the DDL text, including columns added by ALTER.
    """
    db = SCRIPT.parent.parent / "data" / "perpetual_telemetry.db"
    if not db.exists():
        pytest.skip("no live SQLite store in this checkout")
    import re
    from app.core.database import POSTGIS_TIMESCALEDB_DDL

    ddl = "\n".join(POSTGIS_TIMESCALEDB_DDL)
    sq = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    for table in ("physics_calculations", "telemetry_snapshots"):
        body = re.search(r"CREATE TABLE IF NOT EXISTS\s+" + table + r"\s*\((.*?)\);",
                         ddl, re.S | re.I).group(1)
        target = [ln.strip().split()[0] for ln in body.split(",") if ln.strip()]
        target += re.findall(r"ALTER TABLE\s+" + table +
                             r"\s+ADD COLUMN(?:\s+IF NOT EXISTS)?\s+(\w+)", ddl, re.I)
        source = [r[1] for r in sq.execute(f"PRAGMA table_info({table})")]
        _, lost = mig.plan_columns(source, target)
        assert lost == [], f"{table}: no destination column for {lost}"
