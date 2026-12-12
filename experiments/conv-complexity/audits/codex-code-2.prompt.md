You are an independent code and results reviewer for a numerical-analysis experiment. DO NOT EDIT ANY FILE. Read only;
you may run read-only Python with /home/tahmid/Dev/.venv/bin/python (CPU) to recompute numbers. Report findings as text.

Repository root: /home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-11-convergence-complexity
Lane: experiments/conv-complexity/. Read DESIGN.md first, including Amendment A1 (A1.1-A1.9); it governs. Your earlier
review is audits/codex-code-1.md; A1 claims to fix every finding in it.

Context. Reduced-order model (span of a trained bank, R' coefficients, off-mesh quadrature) for viscous Burgers 2D/3D.
This lane fits: Q1 full-order solver orders and cost exponents; Q2 model error vs mesh; Q3 model time order by
self-convergence; Q4 width floors and total error vs dt; Q5 cost exponents; Q6 quadrature convergence.
Production attempts (allowlist): 2D c2oR128/256/384/512 (c2order.py), 3D c3fW256/512/768/1024
(experiments/jcp-combined/c3run.py, unchanged). Some are still running; whatever is under runs/<attempt>/archive and
checks/ is what exists now (at the time of writing c2oR128, c3fW256, c3fW512 are processed).

Files to review (new or changed since review 1):
  fits.py            all fits -> checks/fits.json (rewritten for A1)
  make_report.py     REPORT.md generated from fits.json only
  process.sh         per-attempt pipeline: collect, GPU-preflight log check, gate, E0 score, self-convergence
  gscore2d.py        2D G-score gate (replaces score.py --check for c2order archives)
  selfconv.py, collect_sources.py, c2order.py, cluster/* (changed under A1; re-check the A1 fixes)
Outputs to audit: checks/fits.json, checks/gscore-*.json, checks/scores-*-3d_first_order.json, checks/selfconv-*.json,
REPORT.md.

Check in particular, with file:line references:
 1. fits.py conformance with DESIGN.md section 4 and A1: registered vs sensitivity labels; single-job alpha (A1.5);
    contamination qualification (A1.3: both endpoints, median d >= 10 x max contamination, fs contamination 0,
    'tighter' bounded by tight-tighter, >= 2 qualified pairs); the common valid-case population (A1.4); floors with the
    anchor residual d/3 (A1.6); reproduction matched by float dt; query time label (A1.7); cost vs dt from the 3D timing
    panels; allowlist/duplicate refusal (A1.8). Does q3_order fit only *qualified* pairs but possibly non-contiguous
    ones (e.g. the two coarsest when the fine ones are solver-limited) and is that what A1.3 says? Is the bootstrap
    stat correct (median over cases per pair, then slope)?
 2. new_scores()/table(): key parsing of score.py's 2D (setting|form|scheme|dt|level[|rule=..]|coh|case) and 3D
    (setting|rule|path|...|case) score keys; silent drops or mis-assignment of arms; quadrature-panel runs mixed into
    main arms?
 3. q1_fom(): the registered space/time/threshold rules exactly as DESIGN.md states them; the cost-to-accuracy front.
 4. q4 width_rate: 'rate_up_to_min' logic; whether the 2D/3D floor tables use the right arm and dt.
 5. q5 cost_vs_dt_3d: parsing of result.json timing panels (subject strings, B vs A invocations); steps = 0.25/dt -
    is the final time 0.25? Verify in c3run.py/c3common.
 6. make_report.py: any sentence whose claim is not supported by the number it prints, any hard-coded number, any
    statement that would be wrong once all 8 attempts are in (e.g. "R'=512 floor above R'=384" printed
    unconditionally), wrong LaTeX, wrong filter (e.g. 'LSPG|' matching), glossary gaps.
 7. process.sh: does it stop on every failure (set -e with pipelines, the `! grep` line), does it verify
    jax_backend=gpu correctly, can it process a non-production or partially pulled attempt?
 8. Recompute independently from checks/selfconv-c2oR128.json the GAL CN and GAL BDF2 tight observed orders and
    compare with fits.json; recompute one 3D reproduction number from checks/scores-c3fW256-3d_e0.json against
    data/rom3d_time.json.
 9. Results sanity: are the reported conclusions (FOM second order; model error flat in h; GAL time order 2; LSPG order
    loss at small dt; floors vs R') supported, and is anything over-claimed?

Output format: numbered findings, each with severity (blocker / important / minor), file:line, what is wrong, a concrete
failure scenario, and a suggested fix. Then a short list of things checked and found correct. Be concrete; no padding.
