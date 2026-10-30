# Deploying Himalayan-MHEWS as services

Today the API and the orchestrator run as `while true` loops inside tmux sessions. They
do not survive a reboot, the API is reachable on `0.0.0.0:8000` with no TLS, and the API
runs with `--reload`, which restarted it 377 times as files changed (each restart
retrains the susceptibility model and rebuilds the grid cache). This directory replaces
that with systemd units and an nginx front.

| File | What it is | Needs root to install |
|---|---|---|
| `systemd/mhews-api.service` | uvicorn on `127.0.0.1:8000`, no `--reload`, restarts forever | yes |
| `systemd/mhews-orchestrator.service` | the perpetual loop; still appends to `backend/logs/perpetual_engine.log` | yes |
| `nginx/mhews.conf` | HTTPS, gzip, security headers, 20 req/s per client (burst 60) | yes |
| `postgis/CUTOVER.md` | the separate, optional TimescaleDB move | partly |

Both unit files pass `systemd-analyze verify` on this host (systemd 239). nginx is not
installed here, so `nginx/mhews.conf` has only been checked for structure: **`sudo nginx
-t` in Step 4 is mandatory**, not a formality.

## Step 1 - stop the tmux loops (`djena`)

Two copies of the API cannot both hold port 8000, and two orchestrators would each
spend the weather quota.

```bash
tmux kill-session -t nepal-mhews-api
tmux kill-session -t nepal-mhews-perpetual
```

## Step 2 - install the units (root)

```bash
sudo mkdir -p /etc/mhews                         # optional overrides go in /etc/mhews/mhews.env
sudo cp /data-mqs/users/djena/avalanche_detector/nepal-mhews/deploy/systemd/mhews-*.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now mhews-orchestrator mhews-api
systemctl status mhews-api mhews-orchestrator --no-pager
```

Secrets stay in `backend/.env`, which the application reads itself. Do not point
systemd at that file: systemd parses it differently, and a failing unit prints its
environment into the journal.

### Until nginx is running, remote users lose the API - expected

The API unit binds `127.0.0.1` so that nginx becomes the only public door. If you
install the units before nginx, the dashboard stops working from other machines. To
keep the old behaviour in the meantime:

```bash
sudo mkdir -p /etc/systemd/system/mhews-api.service.d
sudo tee /etc/systemd/system/mhews-api.service.d/temporary-public.conf >/dev/null <<'EOF'
[Service]
ExecStart=
ExecStart=/data-mqs/users/djena/avalanche_detector/nepal-mhews/backend/.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1 --no-server-header
EOF
sudo systemctl daemon-reload && sudo systemctl restart mhews-api
```

Delete that drop-in (and `daemon-reload`, `restart`) as soon as Step 4 is done.

## Step 3 - a certificate (root)

**Public DNS name pointing at this host, port 80 reachable from the internet:**

```bash
sudo dnf install -y nginx certbot
sudo mkdir -p /var/www/letsencrypt
sudo certbot certonly --webroot -w /var/www/letsencrypt -d <your.domain>
```

(Install `nginx/mhews.conf` with the domain filled in first - certbot's challenge is
served by its port-80 block.)

**Internal-only host (no public DNS - likely for this server):** Let's Encrypt cannot
issue for it. Use your organisation's internal CA if there is one; otherwise a
self-signed certificate (browsers will warn until it is trusted):

```bash
sudo mkdir -p /etc/letsencrypt/live/<your.name>
sudo openssl req -x509 -newkey rsa:3072 -sha256 -days 825 -nodes \
  -keyout /etc/letsencrypt/live/<your.name>/privkey.pem \
  -out    /etc/letsencrypt/live/<your.name>/fullchain.pem \
  -subj "/CN=<your.name>" -addext "subjectAltName=DNS:<your.name>"
```

## Step 4 - nginx (root)

```bash
sudo cp /data-mqs/users/djena/avalanche_detector/nepal-mhews/deploy/nginx/mhews.conf /etc/nginx/conf.d/
sudo sed -i 's/mhews\.example\.org/<your.domain>/g' /etc/nginx/conf.d/mhews.conf   # 5 occurrences
sudo nginx -t                                   # must say "syntax is ok" and "test is successful"
sudo systemctl enable --now nginx
sudo firewall-cmd --permanent --add-service=http --add-service=https && sudo firewall-cmd --reload
```

If `nginx -t` rejects `listen 443 ssl http2`, the installed nginx is 1.25.1 or newer:
change those two lines to `listen 443 ssl;` / `listen [::]:443 ssl;` and add `http2 on;`.

## Step 5 - verify

```bash
curl -fsS https://<your.domain>/health && echo " <- API through nginx"
curl -fsS http://127.0.0.1:8000/health && echo " <- API directly"
tail -n 5 /data-mqs/users/djena/avalanche_detector/nepal-mhews/backend/logs/perpetual_engine.log
journalctl -u mhews-api -n 50 --no-pager
```

Then reboot once, on purpose, and check both services come back by themselves. That is
the property this whole directory exists to provide; it is worth one tested reboot.

## Logs

* API: `journalctl -u mhews-api -f` (no longer `logs/api.log`).
* Orchestrator: `tail -f backend/logs/perpetual_engine.log`, as before - the unit keeps
  appending to it, because that file is the operational record people already read.

## Rollback to tmux

```bash
sudo systemctl disable --now mhews-api mhews-orchestrator
tmux new-session -d -s nepal-mhews-api 'cd /data-mqs/users/djena/avalanche_detector/nepal-mhews/backend && export PYTHONPATH=. && export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 && while true; do .venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload >> logs/api.log 2>&1 || true; sleep 2; done'
tmux new-session -d -s nepal-mhews-perpetual 'cd /data-mqs/users/djena/avalanche_detector/nepal-mhews && export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 PYTHONPATH=/data-mqs/users/djena/avalanche_detector/nepal-mhews/backend && while true; do echo "=== Starting Perpetual Orchestrator: $(date -u) ===" >> backend/logs/perpetual_engine.log; backend/.venv/bin/python -u backend/app/engine/perpetual_orchestrator.py >> backend/logs/perpetual_engine.log 2>&1 || true; echo "=== Perpetual engine crashed or exited. Restarting in 10s... ===" >> backend/logs/perpetual_engine.log; sleep 10; done'
```

These are the exact commands the tmux sessions were running on 2026-10-30.

## Switching to a dedicated `mhews` user

Both units run as `djena`, because `djena` owns the venv and every data file on the NFS
tree. A separate service account is the better long-term setup, but it is a migration,
not a one-line edit:

1. `sudo useradd --system --no-create-home --shell /sbin/nologin mhews`
2. Give it write access to `backend/data/` and `backend/logs/` and read access to the rest
   of the tree. On NFS with root-squash, the ownership change must be made by the NFS
   server's administrator - `chown` from this host as root may be refused.
3. Set `User=mhews` / `Group=mhews` in both units, `daemon-reload`, restart.
4. Watch one full orchestrator cycle in the log; a permission problem shows up there first.
