# conv-complexity lane (2026-12-11)

Convergence orders and cost exponents of the tunable span model and of the full-order solvers, for Burgers 2D and 3D,
requested at the 2026-12-11 meeting (Hari: empirical $O(h^p)$ and $O(n^\alpha)$, width stability, quadrature convergence).

- Branch `exp/2026-12-11-convergence-complexity` from `exp/2026-12-05-unified-consolidated` @ `8e092f8b0`; mirrored to
  `origin/codeonly/exp/2026-12-11-convergence-complexity` by `sync_github.sh` after every commit (never push the branch).
- Pre-registration: `DESIGN.md`. Cluster namespace `/cluster/tufts/paralab/tawal01/conv-cx/`.
- Pipeline: `cluster/stage.py <attempt>` → `cluster/submit.sh <attempt>` → when the job prints ALL-DONE,
  `process.sh <attempt>` (collect with pre-deletion log/manifest checks → gate: 2D `gscore2d.py`, 3D `score.py --refs
  3d_first_order --check` → E0 scores `score.py --refs 2d_e0|3d_e0` → `selfconv.py` → `accept.py`, which writes
  `checks/accept-<attempt>.json` only if everything holds) → `finalize.sh` (`fits.py` → `make_report.py` → `--check`).
  `collect_sources.py` extracts the archived evidence into `data/` (run once; pinned by sha256).
- Results: `REPORT.md` (generated from `checks/fits.json`); reviews `audits/codex-code-{1,2,3}.md`.
- Drivers: 2D `c2order.py` (this lane, on jcp-combined `c2common`); 3D jcp-combined `c3run.py` (unchanged).
