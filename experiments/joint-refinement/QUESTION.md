Resolved by the coordinator on 2026-12-18.

# Local smoke admission for joint refinement

May this lane replace the raw process count in the brief with the coordinator's shared [local-slot.sh](../../../2026-12-18-conv-consolidated/experiments/conv-consolidated/local-slot.sh) for every local invocation?

The [guard check](checks/local-guard.txt) finds all four Codex launchers because their prompts contain the literal command name. No memory-limited run scope was active at the check. The required count is below three. The first smoke waited and never reached Python. The guard can also miss running jobs once the installed wrapper replaces itself with systemd-run. Production requires successful local smoke tests first.

* **Recommended** — use the coordinator's shared script at `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-conv-consolidated/experiments/conv-consolidated/local-slot.sh`. Keep the lane lock, memory profile, absolute interpreter and highest precision. The shared lock serializes admission by active memory-limited scopes and preserves the three-job machine ceiling. This correction is recorded in the Vlasov large lane's brief. Joint refinement has no such addendum yet.
* **Alternative** — relaunch agents with the brief on stdin or refer to the committed brief by path, so their prompts stop matching the raw count. Keep the original guard plus a check for active scopes.

The design and drivers are committed and mirrored. All input snapshots staged locally. No GPU run has started, no held-out case has been drawn, and the full allocation remains available.
