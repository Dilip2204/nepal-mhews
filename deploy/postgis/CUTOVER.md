# TimescaleDB + PostGIS cutover

Moves the telemetry store from SQLite (`backend/data/perpetual_telemetry.db`) to
PostgreSQL 16 + TimescaleDB + PostGIS. Every step below was checked against this host
(mqcomp9) on 2026-10-30.

## Is this urgent?

Not for the prototype. The SQLite store grows ~42 MB a week (~2 GB a year) and handles a
single host comfortably. The cutover matters for concurrent writers, multi-year queries,
and the NDRRMA handoff. Do it when an administrator is available - do not rush it.

## Why it is blocked, and what was fixed while it waited

**Blocked on an administrator.** As user `djena`, the Docker daemon refuses the
connection (`permission denied ... /var/run/docker.sock`). There is no rootless path on
this host: no podman, no subuid/subgid entries for `djena`, and TimescaleDB is not on
conda-forge (so a user-space install cannot provide it). The `postgres` binaries on the
PATH belong to Mentor Calibre's private bundle - do not use them.

**Fixed (2026-10-30), so the cutover is safe when it happens:**

| Was | Now |
|---|---|
| Postgres published on `0.0.0.0:5432` with the default password `mhews_secret` | `127.0.0.1` only; no default - compose refuses to start without `POSTGRES_PASSWORD` |
| Redis on `0.0.0.0:6379`, no authentication | `127.0.0.1` only, and not started at all (the app does not use it) |
| `docker compose up -d` started a 2nd API on port 8000, colliding with the live one | `backend`, `frontend`, `redis` sit behind the `full-stack` profile; a bare `up -d` starts only `db` |
| The migration copied 8 of 27 telemetry columns and 11 of 15 physics columns | Copies every column; refuses while any source column has no destination |
| Migration gave unknown sites Kathmandu's coordinates, stamped undated events with the migration time, and zeroed every NDVI drop (`ndvi_Drop` vs `ndvi_drop`) | Invents nothing: NULL geometry, skipped-and-listed rows, case-insensitive column match |
| Migration printed "Completed Successfully" after swallowed errors; a re-run duplicated all history | Fails loudly with a non-zero exit, verifies row counts, refuses a non-empty target |
| Postgres schema lacked the six land-surface telemetry columns | Added in `backend/app/core/database.py` (concurrent session, 2026-10-30) |

## Step 0 - the administrator decides how the database runs

Pick one. **Option B is the better choice on a shared server.**

**Option A - give `djena` Docker access.** Membership of the `docker` group is
equivalent to root on the whole host, so many administrators will (reasonably) refuse
this on a shared machine.

```bash
sudo usermod -aG docker djena
# then djena logs out and back in (or runs `newgrp docker` in the current shell), and checks:
docker info >/dev/null && echo "docker OK"
```

**Option B - the administrator runs the database; `djena` gets a connection string.**
The admin performs Steps 1-2 below as root (or installs TimescaleDB + PostGIS from the
official RPM repositories as a system service listening on `127.0.0.1:5432`) and hands
over the password. `djena` never gets Docker access.

## Step 1 - choose a password (whoever runs the database)

```bash
cd /data-mqs/users/djena/avalanche_detector/nepal-mhews
umask 077
printf 'POSTGRES_PASSWORD=%s\n' "$(openssl rand -base64 24 | tr -d '/+=')" > .env
```

`.env` at the repo root is gitignored (verified). Keep the password out of chat and tickets.

## Step 2 - start ONLY the database

```bash
cd /data-mqs/users/djena/avalanche_detector/nepal-mhews
docker compose up -d db
until [ "$(docker inspect -f '{{.State.Health.Status}}' nepal-mhews-db)" = healthy ]; do sleep 2; done
docker compose ps        # expect only nepal-mhews-db, bound to 127.0.0.1:5432
```

## Step 3 - stop the orchestrator

The migration reads up to a fixed cut-off and fails if the source grows during the copy,
because those rows would otherwise be lost. So stop the writer first.

```bash
# if it runs in tmux (today's setup):
tmux kill-session -t nepal-mhews-perpetual
# if it runs under systemd (after deploy/README.md):
sudo systemctl stop mhews-orchestrator
```

## Step 4 - dry run

```bash
cd /data-mqs/users/djena/avalanche_detector/nepal-mhews/backend
export DATABASE_URL="postgresql://mhews:$(grep ^POSTGRES_PASSWORD= ../.env | cut -d= -f2-)@127.0.0.1:5432/nepal_mhews"
.venv/bin/python scripts/migrate_sqlite_to_timescaledb.py --check
```

Exit 0 means a lossless copy into an empty target is possible. Exit 2 lists what would be
lost or duplicated. Expect it to report `ground_truth_events.source_url`: the target table
has no column for the source URL. Either add that column, or accept the loss explicitly
in Step 5 with `--allow-column-loss ground_truth_events.source_url`.

## Step 5 - migrate

```bash
.venv/bin/python scripts/migrate_sqlite_to_timescaledb.py --apply
echo "exit: $?"          # 0 = copied and row counts verified; anything else = nothing committed
```

## Step 6 - point the application at Postgres

**Required.** `backend/app/core/config.py` has a built-in default URL with the old
default password. The application probes it at every start and, when it fails, falls
back to SQLite **silently** - which is what has been happening on every start so far
(`/api/v1/database/metadata` reports `database_url_configured: true` alongside
`active_engine: SQLITE_LOCAL_FALLBACK`). With the new password that default will keep
failing, so set the URL explicitly. Add one line to `backend/.env`:

```
DATABASE_URL=postgresql+psycopg2://mhews:<the password from Step 1>@127.0.0.1:5432/nepal_mhews
```

Under systemd, `/etc/mhews/mhews.env` works too (both units read it).

## Step 7 - restart and verify

Restart the orchestrator and the API (tmux commands or `sudo systemctl restart
mhews-api mhews-orchestrator`), then confirm that BOTH report Postgres. A connection
problem does not produce an error you would notice - only these checks catch it.

```bash
curl -s http://127.0.0.1:8000/api/v1/database/metadata | python3 -c \
  "import sys,json; print(json.load(sys.stdin)['active_engine'])"     # must print POSTGIS_TIMESCALEDB
grep "Storage Engine" backend/logs/perpetual_engine.log | tail -1     # must say POSTGIS_TIMESCALEDB
```

If either still says `SQLITE_LOCAL_FALLBACK`, the URL or password is wrong. The app has
not failed - it has quietly kept using SQLite.

## Rollback

Remove the `DATABASE_URL` line and restart. The system returns to SQLite, which still
holds everything up to the cutover; rows written after the cutover exist only in Postgres.
