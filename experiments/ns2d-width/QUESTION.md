Resolved by the coordinator on 2026-12-18.

# May NS2D use the coordinator’s shared local job check?

May I replace the literal `pgrep -c -f 'jaxrun'` admission check in this lane with the coordinator’s shared `local-slot.sh`, keeping the one-job lane limit and three-job machine limit?

The four Codex launch commands include the brief in their argument lists. The required check counts those commands even while no smoke is running. It stayed at or above the limit through repeated retries. The [last attempt](checks/admission.log) exited before launching Python. Local smoke testing is mandatory before production.

**Recommended option.** Apply the coordinator correction already recorded in the Vlasov lane to this lane too. Use the shared wrapper at `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-conv-consolidated/experiments/conv-consolidated/local-slot.sh` after sourcing the memory policy and setting highest precision. The wrapper uses a shared lock and counts active memory-limited systemd scopes, including jobs whose launcher has already replaced itself. Keep an independent lane lock on file descriptor eight. The shared wrapper uses file descriptor nine. This requires authorization for its shared lock file in addition to withdrawing the command-line check.

**Alternative.** Resume the agents with briefs on stdin or a short prompt pointing to the committed file, so the literal check can clear. This still risks missing running jobs after the launcher replaces itself.

The design and implementation are committed. The next steps are the model smoke, the small replay and synthetic selection checks, and then the two development allocations. No GPU job started and no evaluation case was opened by the new code.
