#!/bin/bash
# Only counts and lane names. Avoid logging prompts or unrelated process arguments.
date --iso-8601=seconds
echo "Raw command-line matches"
pgrep -c -f 'jaxrun'
echo "Matching Codex worktrees"
for pid in $(pgrep -x codex); do
    if grep -zq 'jaxrun' "/proc/$pid/cmdline"; then
        echo "$pid $(basename "$(readlink "/proc/$pid/cwd")")"
    fi
done
echo "Active systemd run scopes with finite MemoryMax"
n=0
for u in $(systemctl --user list-units --type=scope --state=active --no-legend --plain 'run-*.scope' | awk '{print $1}'); do
    if [[ $(systemctl --user show -p MemoryMax --value "$u") != infinity ]]; then n=$((n+1)); fi
done
echo "$n"
