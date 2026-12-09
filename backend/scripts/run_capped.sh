#!/usr/bin/env bash
# run_capped.sh: run a research, replay, backfill or training job under a memory cap on mqcomp9.
#
# Why (2026-12-08): six replay processes held about 200 GB each and filled the 2 TB host for
# about 3 h. The kernel OOM-killed six of another user's simulation jobs, and the live engine
# froze on a MemoryError for 11.7 h. Nothing on this host stops one user's job from taking
# everything, so every heavy job must cap itself.
#
# What it does, then exec's the command:
#   1. Per-process data cap (RLIMIT_DATA, soft and hard, inherited by child processes). An
#      allocation past the cap raises MemoryError inside the job only. It counts heap and
#      private writable mappings, not read-only file mmaps, so np.load(mmap_mode="r") is free.
#      The cap is PER PROCESS: N parallel processes may use N x cap.
#   2. oom_score_adj = 1000, so if the host still runs short, the kernel kills this job first,
#      before colleagues' jobs (condor: 800) and before the engine and API (0).
#   3. Refuses to start when the host's MemAvailable is below the cap plus a 10 % reserve.
#   4. Sets the thread caps of AGENTS.md 8.1 (=4) if the caller has not set them.
#
# Note: `systemd-run --user -p MemoryMax=` does NOT work here. The host is on cgroup v1 with no
# delegation, and a 1 GB "limit" let a test write 2 GB (checked 2026-12-09).
#
# Usage:
#   backend/scripts/run_capped.sh [--gb N] [--force] -- <command> [args...]
#   default N: $MHEWS_JOB_MEM_GB, else 32. N > 128 or too little MemAvailable needs --force.
set -euo pipefail

gb="${MHEWS_JOB_MEM_GB:-32}"
force=0
while [ $# -gt 0 ]; do
  case "$1" in
    --gb) gb="${2:?--gb needs a number}"; shift 2 ;;
    --gb=*) gb="${1#--gb=}"; shift ;;
    --force) force=1; shift ;;
    --) shift; break ;;
    -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
    *) break ;;
  esac
done
[ $# -gt 0 ] || { echo "run_capped: no command given (usage: run_capped.sh [--gb N] [--force] -- cmd ...)" >&2; exit 2; }
case "$gb" in ''|*[!0-9]*) echo "run_capped: --gb must be a whole number of GB, got '$gb'" >&2; exit 2 ;; esac
[ "$gb" -ge 1 ] || { echo "run_capped: --gb must be at least 1" >&2; exit 2; }

if [ "$gb" -gt 128 ] && [ "$force" -ne 1 ]; then
  echo "run_capped: REFUSED: ${gb} GB per process is over the 128 GB limit; check the job's memory use first, or pass --force" >&2
  exit 3
fi

meminfo="${RUN_CAPPED_MEMINFO:-/proc/meminfo}"   # overridable for tests only
avail_kb=$(awk '/^MemAvailable:/ {print $2}' "$meminfo")
total_kb=$(awk '/^MemTotal:/ {print $2}' "$meminfo")
need_kb=$(( gb * 1024 * 1024 + total_kb / 10 ))
if [ "$avail_kb" -lt "$need_kb" ] && [ "$force" -ne 1 ]; then
  echo "run_capped: REFUSED: host MemAvailable $(( avail_kb / 1048576 )) GB < ${gb} GB cap + 10 % reserve ($(( total_kb / 10485760 )) GB); wait, lower --gb, or pass --force" >&2
  exit 4
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" \
       MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"

echo 1000 > /proc/self/oom_score_adj 2>/dev/null || echo "run_capped: warning: could not raise oom_score_adj" >&2
ulimit -d $(( gb * 1024 * 1024 ))   # KB; sets soft and hard, so the job cannot raise it

echo "run_capped: cap ${gb} GB/process (RLIMIT_DATA), oom_score_adj $(cat /proc/self/oom_score_adj), host MemAvailable $(( avail_kb / 1048576 )) GB, threads ${OMP_NUM_THREADS}: $*" >&2
exec "$@"
