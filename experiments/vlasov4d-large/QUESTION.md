# How should the four lanes count local jobs?

Resolved by the coordinator on 2026-12-18. The [brief addendum](BRIEF.md#addendum) supersedes the launch check described below.
May we use a shared check of active local jobs that excludes the Codex commands carrying the brief, or should the four lanes be relaunched with the briefs on stdin so the literal guard can pass?

The brief requires a local GPU smoke before submission, and permits a smoke only when `pgrep -c -f 'jaxrun'` returns fewer than three matches. The full text of each brief is a command-line argument of its Codex process. All four long-lived launchers therefore match continuously. The lane wrappers all check the same raw count. Even with no GPU smoke running, at least two launchers must exit before any remaining lane can pass. Waiting for an actual smoke to finish cannot fix this. See [the process check](checks/local-guard.txt), collected with [a read-only diagnostic](cluster/local_check.sh).

**Recommended option.** Resume the lanes with an explicit correction to the count. Keep the one-per-lane and three-machine-wide limits. Serialize admission across the lanes, count active memory-limited scopes and wrappers in the process of starting, and hold a slot for the full lifetime of each smoke. This handles false positives from the prompts and the fact that the installed wrapper replaces itself with `systemd-run`. A raw substring count can also miss real jobs after that replacement.

**Alternative.** Relaunch using stdin for the brief or a short instruction to read the committed brief by path. Keep the literal count, with a check of actual active scopes as an additional safeguard. A third option is to resume at most two lanes at once with the present launcher.

No guard was bypassed. No process was killed, no local Python was launched and no Tufts job was submitted. The [pilot registration](DESIGN.md) is frozen. The next step is the local physics smoke, then classical qualification, independent verification and addition of generated evidence to the design. The rest of the production protocol must be frozen before training. All cohorts remain unopened.
