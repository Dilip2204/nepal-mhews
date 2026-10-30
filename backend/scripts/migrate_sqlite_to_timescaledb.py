#!/usr/bin/env python3
"""Copy the SQLite telemetry store into PostgreSQL + TimescaleDB + PostGIS - losslessly, or not at all.

Why this was rewritten (audited 2026-10-30)
-------------------------------------------
The previous version of this script would have damaged the history it was moving:

* It copied 8 of the 27 telemetry columns and 11 of the 15 physics columns. Antecedent
  rain, degree-days, soil saturation, InSAR creep, InSAR velocity and its provenance -
  the features a future sequence model would train on - were silently left behind.
* A row whose site was not in the catalogue was given Kathmandu's coordinates.
* A ground-truth event without a timestamp was stamped with the migration time, and
  missing fields became slope 35, relief 100, fault distance 10 km, label 1.
* It read the CSV column ``ndvi_drop``, but the CSV calls it ``ndvi_Drop``, so every
  event's NDVI drop was replaced by the 0.0 default.
* Every per-table exception was logged as a warning, after which it printed
  "Cutover Migration Completed Successfully!" regardless.
* Re-running it duplicated every time-series row (the hypertables have no unique key).
* Its shebang was ``#!/usr/bin/env bash``.

What this version guarantees
----------------------------
* Columns are matched by introspecting BOTH schemas. Every source column is either copied
  or named in the report as having no destination - and ``--apply`` refuses to run while
  any such column exists, unless the operator accepts that loss explicitly with
  ``--allow-column-loss table.column``.
* Nothing is invented. An unknown site gets a NULL geometry; a ground-truth row missing a
  value the target requires is skipped and listed, never filled.
* The time-series targets must be empty, so a re-run cannot duplicate history.
* Row counts are verified after the copy, and any error exits non-zero.
* The source is read up to a fixed timestamp cut-off taken at the start. If the
  orchestrator writes past it during the copy, the script fails and says so, because
  those rows would otherwise be lost.

Usage
-----
    python scripts/migrate_sqlite_to_timescaledb.py --check   # report only (the default)
    python scripts/migrate_sqlite_to_timescaledb.py --apply   # migrate

Exit status: 0 success, 1 error, 2 refused (lossy schema or non-empty target).
The target is ``--target-url`` or the ``DATABASE_URL`` environment variable; there is
deliberately no built-in default containing a password.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("mhews_migration")

DEFAULT_SQLITE = REPO_ROOT / "backend" / "data" / "perpetual_telemetry.db"
DEFAULT_GT_CSV = REPO_ROOT / "backend" / "data" / "processed" / "live_ground_truth_feedback.csv"
TIME_SERIES = ("physics_calculations", "telemetry_snapshots")

#: Source columns that are deliberately not copied as columns.
SKIPPED_SOURCE = {"id"}                 # SQLite surrogate key
#: Source column -> target column where the names differ.
RENAMED = {"timestamp_utc": "ts", "verified_timestamp_utc": "verified_timestamp"}
#: Target columns this script fills itself rather than copying.
DERIVED_TARGET = {"geom"}


class Refused(Exception):
    """The migration would lose or duplicate data; nothing was written."""


# ---------------------------------------------------------------------------
# Pure planning helpers (unit-tested without a database).
# ---------------------------------------------------------------------------


def plan_columns(source: Sequence[str], target: Iterable[str]
                 ) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Match source columns to target columns.

    Returns ``(mapping, lost)``: ``mapping`` is ``[(source_col, target_col), ...]`` and
    ``lost`` lists source columns with nowhere to go. Matching is case-insensitive,
    because the CSV says ``ndvi_Drop`` where the table says ``ndvi_drop``.
    """
    by_lower = {t.lower(): t for t in target}
    mapping: List[Tuple[str, str]] = []
    lost: List[str] = []
    for col in source:
        if col in SKIPPED_SOURCE:
            continue
        dest = RENAMED.get(col, col).lower()
        if dest in by_lower and by_lower[dest] not in DERIVED_TARGET:
            mapping.append((col, by_lower[dest]))
        else:
            lost.append(col)
    return mapping, lost


def unaccepted_losses(losses: Dict[str, List[str]], allowed: Set[str]) -> List[str]:
    """``table.column`` entries that would be lost and were not explicitly accepted."""
    return sorted(f"{t}.{c}" for t, cols in losses.items() for c in cols
                  if f"{t}.{c}" not in allowed)


def to_target_type(value, data_type: str):
    """Coerce a SQLite value for its Postgres column. SQLite keeps flags as 0/1 integers;
    psycopg2 will not put an integer into a BOOLEAN column."""
    if value is None:
        return None
    if data_type == "boolean":
        return bool(int(value))
    return value


def epoch_to_utc(value) -> Optional[datetime]:
    """SQLite stores epoch seconds; an empty or unparseable value stays absent."""
    if value in (None, ""):
        return None
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def prepare_ground_truth_row(row: Dict[str, str], mapping: List[Tuple[str, str]],
                             required: Set[str]) -> Tuple[Optional[Dict[str, object]], List[str]]:
    """Convert one CSV row. Returns ``(values, missing_required)``; never fills a gap."""
    out: Dict[str, object] = {}
    for src, dst in mapping:
        raw = row.get(src)
        if raw is None or str(raw).strip() == "":
            out[dst] = None
        elif dst == "verified_timestamp":
            out[dst] = epoch_to_utc(raw)
        else:
            out[dst] = raw
    missing = sorted(c for c in required if out.get(c) is None)
    return (None if missing else out), missing


# ---------------------------------------------------------------------------
# Database work.
# ---------------------------------------------------------------------------


def pg_columns(cur, table: str) -> Dict[str, Tuple[bool, str]]:
    """Target columns as ``{name: (nullable, data_type)}``, read AFTER the DDL has run,
    so columns added by ALTER TABLE are included."""
    cur.execute(
        "SELECT column_name, is_nullable, data_type FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name = %s", (table,))
    return {name: (nullable == "YES", dtype) for name, nullable, dtype in cur.fetchall()}


def sqlite_columns(sq: sqlite3.Connection, table: str) -> List[str]:
    return [r[1] for r in sq.execute(f"PRAGMA table_info({table})")]


def ensure_schema(pg) -> None:
    """Apply the project's DDL. Every failure is reported; none is swallowed."""
    from app.core.database import POSTGIS_TIMESCALEDB_DDL

    errors = []
    with pg.cursor() as cur:
        for stmt in POSTGIS_TIMESCALEDB_DDL:
            stmt = stmt.strip()
            if not stmt:
                continue
            cur.execute("SAVEPOINT ddl")
            try:
                cur.execute(stmt)
                cur.execute("RELEASE SAVEPOINT ddl")
            except Exception as exc:  # noqa: BLE001 - reported below, not swallowed
                cur.execute("ROLLBACK TO SAVEPOINT ddl")
                errors.append(f"{stmt.splitlines()[0][:90]} -> {str(exc).strip()}")
    if errors:
        pg.rollback()
        raise RuntimeError("schema setup failed:\n  " + "\n  ".join(errors))
    pg.commit()


def site_geometry() -> Dict[str, Tuple[float, float]]:
    from app.engine.sites_catalog import load_sites_of_interest
    return {s.site_id: (s.longitude, s.latitude) for s in load_sites_of_interest()}


def copy_time_series(sq, pg, table: str, mapping: List[Tuple[str, str]],
                     geo: Dict[str, Tuple[float, float]], cutoff: float,
                     has_geom: bool, types: Dict[str, str],
                     batch: int = 2000) -> Tuple[int, int]:
    """Stream one table across in batches. Returns ``(rows_copied, rows_without_site)``."""
    from psycopg2.extras import execute_values

    src_cols = [s for s, _ in mapping]
    dst_cols = [d for _, d in mapping]
    ts_pos = src_cols.index("timestamp_utc")
    site_pos = src_cols.index("site_id")
    cols_sql = ", ".join(dst_cols + (["geom"] if has_geom else []))
    template = "(" + ", ".join(["%s"] * len(dst_cols))
    template += ", ST_SetSRID(ST_MakePoint(%s, %s), 4326))" if has_geom else ")"

    copied = unknown = 0
    cursor = sq.execute(
        f"SELECT {', '.join(src_cols)} FROM {table} WHERE timestamp_utc <= ? "
        f"ORDER BY timestamp_utc", (cutoff,))
    with pg.cursor() as cur:
        while True:
            rows = cursor.fetchmany(batch)
            if not rows:
                break
            values = []
            for r in rows:
                ts_raw = r[ts_pos]
                r = [to_target_type(v, types.get(d, "")) for v, d in zip(r, dst_cols)]
                r[ts_pos] = epoch_to_utc(ts_raw)
                if has_geom:
                    lonlat = geo.get(r[site_pos])
                    if lonlat is None:
                        unknown += 1
                        lonlat = (None, None)   # NULL geometry - never a made-up place
                    r.extend(lonlat)
                values.append(tuple(r))
            execute_values(cur, f"INSERT INTO {table} ({cols_sql}) VALUES %s",
                           values, template=template, page_size=batch)
            copied += len(rows)
    return copied, unknown


def copy_sites(pg) -> int:
    from app.engine.sites_catalog import load_sites_of_interest

    sites = load_sites_of_interest()
    with pg.cursor() as cur:
        for s in sites:
            cur.execute("""
                INSERT INTO sites (site_id, name, hazard_type, latitude, longitude,
                                   elevation_m, slope_deg, profile_curvature, local_relief_m,
                                   fault_distance_km, basin_id, geom)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        ST_SetSRID(ST_MakePoint(%s, %s), 4326))
                ON CONFLICT (site_id) DO UPDATE SET
                    name = EXCLUDED.name, hazard_type = EXCLUDED.hazard_type,
                    latitude = EXCLUDED.latitude, longitude = EXCLUDED.longitude,
                    elevation_m = EXCLUDED.elevation_m, slope_deg = EXCLUDED.slope_deg,
                    profile_curvature = EXCLUDED.profile_curvature,
                    local_relief_m = EXCLUDED.local_relief_m,
                    fault_distance_km = EXCLUDED.fault_distance_km,
                    basin_id = EXCLUDED.basin_id, geom = EXCLUDED.geom
            """, (s.site_id, s.name, s.hazard_type, s.latitude, s.longitude,
                  s.elevation_m, s.slope_deg, s.profile_curvature, s.local_relief_m,
                  s.fault_distance_km, s.basin_id, s.longitude, s.latitude))
    return len(sites)


def copy_ground_truth(pg, csv_path: Path, mapping: List[Tuple[str, str]],
                      required: Set[str]) -> Tuple[int, List[str]]:
    """Returns ``(rows_written, skipped_descriptions)``. Idempotent on event_id."""
    dst_cols = [d for _, d in mapping]
    written, skipped = 0, []
    with open(csv_path, newline="", encoding="utf-8") as fh, pg.cursor() as cur:
        for n, row in enumerate(csv.DictReader(fh), start=2):
            values, missing = prepare_ground_truth_row(row, mapping, required)
            if values is None:
                skipped.append(f"line {n} ({row.get('event_id') or 'no event_id'}): "
                               f"missing {', '.join(missing)}")
                continue
            lon, lat = values.get("longitude"), values.get("latitude")
            cur.execute(
                f"INSERT INTO ground_truth_events ({', '.join(dst_cols)}, geom) "
                f"VALUES ({', '.join(['%s'] * len(dst_cols))}, "
                f"ST_SetSRID(ST_MakePoint(%s, %s), 4326)) "
                f"ON CONFLICT (event_id) DO NOTHING",
                [values[c] for c in dst_cols] + [lon, lat])
            written += cur.rowcount
    return written, skipped


def count_rows(pg, table: str) -> int:
    with pg.cursor() as cur:
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        return int(cur.fetchone()[0])


# ---------------------------------------------------------------------------
# Orchestration.
# ---------------------------------------------------------------------------


def run(source: Path, target_url: str, gt_csv: Path, apply: bool,
        allowed_losses: Set[str]) -> int:
    import psycopg2

    if not source.exists():
        logger.error("source SQLite database not found: %s", source)
        return 1
    clean = target_url.replace("postgresql+psycopg2://", "postgresql://")
    logger.info("target: %s", clean.split("@")[-1])
    try:
        pg = psycopg2.connect(clean, connect_timeout=5)
    except Exception as exc:  # noqa: BLE001
        logger.error("cannot connect to the target database: %s", exc)
        return 1

    try:
        ensure_schema(pg)
        sq = sqlite3.connect(f"file:{source}?mode=ro", uri=True)

        # Fixed cut-off: rows written after this are detected, not silently dropped.
        cutoff = max(float(sq.execute(f"SELECT COALESCE(MAX(timestamp_utc), 0) FROM {t}")
                           .fetchone()[0]) for t in TIME_SERIES)
        logger.info("source cut-off: %s", epoch_to_utc(cutoff))

        plans, losses, src_counts, tgt_counts, has_geom, types = {}, {}, {}, {}, {}, {}
        with pg.cursor() as cur:
            for t in TIME_SERIES:
                tcols = pg_columns(cur, t)
                plans[t], losses[t] = plan_columns(sqlite_columns(sq, t), tcols)
                has_geom[t] = "geom" in tcols
                types[t] = {c: dtype for c, (_n, dtype) in tcols.items()}
                src_counts[t] = int(sq.execute(
                    f"SELECT COUNT(*) FROM {t} WHERE timestamp_utc <= ?", (cutoff,)).fetchone()[0])
                tgt_counts[t] = count_rows(pg, t)
            gt_cols = pg_columns(cur, "ground_truth_events")
        gt_required = {c for c, (nullable, _t) in gt_cols.items()
                       if not nullable and c not in DERIVED_TARGET}
        gt_header: List[str] = []
        if gt_csv.exists():
            with open(gt_csv, newline="", encoding="utf-8") as fh:
                gt_header = next(csv.reader(fh), [])
            plans["ground_truth_events"], losses["ground_truth_events"] = plan_columns(
                gt_header, gt_cols)

        for t in plans:
            logger.info("%-22s copies %2d columns%s", t, len(plans[t]),
                        f"; source rows {src_counts[t]:,}, target rows {tgt_counts[t]:,}"
                        if t in src_counts else "")
            if losses[t]:
                logger.warning("%-22s NO DESTINATION for: %s", t, ", ".join(losses[t]))

        blocked = unaccepted_losses(losses, allowed_losses)
        nonempty = [t for t in TIME_SERIES if tgt_counts[t] > 0]
        if not apply:
            logger.info("--check only: nothing written.")
            if blocked:
                logger.warning("an --apply now would REFUSE: %d column(s) would be lost", len(blocked))
            if nonempty:
                logger.warning("an --apply now would REFUSE: target already has rows in %s", nonempty)
            return 2 if (blocked or nonempty) else 0
        if blocked:
            raise Refused("these source columns have no destination column and would be "
                          "lost: " + ", ".join(blocked) + ". Add them to the target schema, "
                          "or accept the loss explicitly with --allow-column-loss.")
        if nonempty:
            raise Refused(f"target already holds rows in {nonempty}; the hypertables have no "
                          "unique key, so copying again would duplicate history. Start from "
                          "an empty database.")

        n_sites = copy_sites(pg)
        copied = {}
        for t in TIME_SERIES:
            copied[t], unknown = copy_time_series(sq, pg, t, plans[t], site_geometry(),
                                                  cutoff, has_geom[t], types[t])
            if unknown:
                logger.warning("%s: %d rows reference a site not in the catalogue; their "
                               "geometry is NULL", t, unknown)
        gt_written, gt_skipped = (0, [])
        if gt_header:
            gt_written, gt_skipped = copy_ground_truth(
                pg, gt_csv, plans["ground_truth_events"], gt_required)

        for t in TIME_SERIES:
            got = count_rows(pg, t)
            if got != src_counts[t] or copied[t] != src_counts[t]:
                raise RuntimeError(f"verification failed for {t}: source {src_counts[t]:,}, "
                                   f"copied {copied[t]:,}, target now holds {got:,}")
        after = max(float(sq.execute(f"SELECT COALESCE(MAX(timestamp_utc), 0) FROM {t}")
                          .fetchone()[0]) for t in TIME_SERIES)
        if after > cutoff:
            raise RuntimeError(
                "the source received new rows during the copy (newest "
                f"{epoch_to_utc(after)} > cut-off {epoch_to_utc(cutoff)}). Stop the "
                "orchestrator before migrating; nothing has been committed.")
        pg.commit()
    except Refused as exc:
        pg.rollback()
        logger.error("REFUSED - nothing written. %s", exc)
        return 2
    except Exception as exc:  # noqa: BLE001
        pg.rollback()
        logger.error("FAILED - rolled back, nothing written. %s", exc)
        return 1
    finally:
        pg.close()

    logger.info("migrated: %d sites, %s physics rows, %s telemetry rows, %d ground-truth events",
                n_sites, f"{copied['physics_calculations']:,}",
                f"{copied['telemetry_snapshots']:,}", gt_written)
    for s in gt_skipped:
        logger.warning("ground truth skipped (a required value is missing, so it was not "
                       "invented): %s", s)
    logger.info("row counts verified against the source.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="report only (default)")
    mode.add_argument("--apply", action="store_true", help="perform the migration")
    ap.add_argument("--source-sqlite", type=Path, default=DEFAULT_SQLITE)
    ap.add_argument("--ground-truth-csv", type=Path, default=DEFAULT_GT_CSV)
    ap.add_argument("--target-url", default=os.environ.get("DATABASE_URL", ""),
                    help="PostgreSQL URL (default: the DATABASE_URL environment variable)")
    ap.add_argument("--allow-column-loss", default="",
                    help="comma-separated table.column entries whose loss you accept")
    args = ap.parse_args(argv)
    if not args.target_url:
        logger.error("no target: pass --target-url or set DATABASE_URL")
        return 1
    allowed = {x.strip() for x in args.allow_column_loss.split(",") if x.strip()}
    return run(args.source_sqlite, args.target_url, args.ground_truth_csv,
               apply=args.apply, allowed_losses=allowed)


if __name__ == "__main__":
    raise SystemExit(main())
