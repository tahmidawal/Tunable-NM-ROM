#!/usr/bin/env bash
# local-slot.sh — machine-wide admission for local GPU jobs on the GB10 box.
#
# Usage:  bash local-slot.sh <program> [args...]
#   Runs `jaxrun <program> [args...]` only when fewer than MAX_SLOTS jaxrun jobs are active on the machine,
#   waiting (polling every 30 s) otherwise. Admission is serialised across all callers with flock, and the
#   lock is held until the new job's scope is visible, so two callers cannot both take the last slot.
#
# A jaxrun job is a transient systemd user scope `run-*.scope` with a finite MemoryMax (jaxrun execs
# `systemd-run --user --scope -p MemoryMax=...`). Counting those scopes, not command lines, avoids false
# positives from processes whose arguments merely contain the word "jaxrun" (e.g. agent prompts) and
# still counts a job after jaxrun has replaced itself with systemd-run.
#
# Environment: the caller must already have sourced /etc/profile.d/jax-mem.sh and set
# JAX_DEFAULT_MATMUL_PRECISION=highest (CLAUDE.md). MAX_SLOTS defaults to 3 (the CLAUDE.md limit).
set -euo pipefail
MAX_SLOTS=${MAX_SLOTS:-3}
LOCK=${LOCAL_SLOT_LOCK:-/tmp/jaxrun-local-slot.lock}

active() {
  local n=0 u
  for u in $(systemctl --user list-units --type=scope --state=active --no-legend --plain 'run-*.scope' | awk '{print $1}'); do
    [ "$(systemctl --user show -p MemoryMax --value "$u")" != infinity ] && n=$((n + 1))
  done
  echo "$n"
}

[ "$#" -ge 1 ] || { echo "usage: local-slot.sh <program> [args...]" >&2; exit 2; }
exec 9>"$LOCK"
while :; do
  flock 9
  before=$(active)
  if [ "$before" -lt "$MAX_SLOTS" ]; then
    jaxrun "$@" &
    pid=$!
    for _ in $(seq 60); do            # hold the lock until the scope appears (or the job ends), max 30 s
      [ "$(active)" -gt "$before" ] && break
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.5
    done
    flock -u 9
    wait "$pid"
    exit $?
  fi
  flock -u 9
  echo "local-slot: $before of $MAX_SLOTS local jaxrun jobs active; waiting" >&2
  sleep 30
done
