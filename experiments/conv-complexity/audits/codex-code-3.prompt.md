You are an independent reviewer. DO NOT EDIT ANY FILE; read only (you may run read-only Python with
/home/tahmid/Dev/.venv/bin/python on CPU). Repository root: /home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-11-convergence-complexity
Lane: experiments/conv-complexity/. Read DESIGN.md (sections 4, A1, A2) and your previous review audits/codex-code-2.md.

All eight production attempts are now collected and accepted (checks/fits.json "final": true). Verify:
 1. Every finding of codex-code-2.md is fixed by the current fits.py / make_report.py / process.sh / selfconv.py, or
    say precisely which is not (file:line).
 2. The final numbers: recompute independently, from checks/selfconv-*.json and checks/scores-*-e0.json, (a) the
    Galerkin CN and BDF2 tight orders and CIs for c2oR512 and one other width, (b) one 3D LSPG-CN tight order (c3fW1024),
    (c) one quadrature slope (c2oR512), (d) the reproduction maximum; compare with checks/fits.json.
 3. REPORT.md: run `make_report.py --check`; then read REPORT.md for any claim not supported by its numbers, any
    mislabel, any malformed table, anything that a reader could misread (e.g. R512 GAL CN fitted 2.10 vs pairwise 2.00).
 4. Anything in the A2 inventory binding that lets an unaccepted attempt into a fit.
Output: numbered findings (blocker / important / minor, file:line, problem, fix), then a short checked-and-correct list.

If your local shell is unavailable (sandbox start failure), review the identical pinned GitHub mirror commit instead:
https://github.com/tahmidawal/Tunable-NM-ROM/tree/a0b21021c/experiments/conv-complexity (mirror of worktree commit
3831edbab3; files over 50 MB, i.e. the 2D raw result.json files, are omitted from the mirror, everything in checks/,
audits/, data/ and the code is present). State which access path you used.
