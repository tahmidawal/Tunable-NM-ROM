#!/bin/bash
# Diagnostic only. Do not log any launcher's prompt or unrelated arguments.
set -euo pipefail
date -Ins
printf 'Raw pgrep count: '
pgrep -c -f 'jaxrun' || test "$?" = 1
for pid in $(pgrep -f 'jaxrun' || test "$?" = 1); do
    ps -p "$pid" -o pid=,comm=,etime= || continue
    if [[ $(cat "/proc/$pid/comm" 2>/dev/null) == codex ]]; then
        tr '\0' '\n' < "/proc/$pid/cmdline" | grep -E '^/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-[a-z0-9-]+$' || :
    fi
done
printf 'Active transient run scopes\n'
systemctl --user list-units --state=running --no-legend 'run-*.scope'
