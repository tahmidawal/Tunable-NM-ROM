# Brief: convergence and complexity study for 3D Navier–Stokes

- Worktree: `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-17-conv-ns3d`
  (branch `exp/2026-12-17-conv-ns3d`, forked from the Burgers convergence lane at `4dd136b97`)
- LANE = `conv-ns3d` (write only in `experiments/conv-ns3d/`; sync script already there)
- Cluster namespace NS = `/cluster/tufts/paralab/tawal01/conv-ns3d/`; job-name prefix `n3_`

## Goal

Run the same convergence and cost study that was done for Burgers 2D/3D (Q1–Q6) on the paper's 3D Navier–Stokes
problem with the CURRENT model (coordinate-network bank, span solve with the test rule, off-mesh quadrature). Main
target: the paper's ORIGINAL (smoother) NS family. The HARDER family is optional, only if budget remains and the
original family is finished. Done = registered DESIGN.md, accepted production jobs, generated REPORT.md answering
Q1–Q6 with numbers and intervals, LAB-LOG-ENTRY.md.

## What exists (take inventory first; record it in DESIGN.md)

- Paper (read-only): `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/04-navier-stokes.tex`,
  `07-cost.tex`, setup in `appendices.tex`. Reference = dealiased Fourier pseudo-spectral on 64³, CN/AB time
  stepping; error = max over t ≤ T = 0.2 of relative L2 error.
- Code in this worktree: `experiments/unified-head-span/` (`ns/`, `hard/`, `cost/`, `CONSOLIDATED.md`,
  `*-PROTOCOL.md`; the 2026-12-06 lanes E1 hard all-times, E2 dense head, E3 NS cost held-out are merged here),
  `experiments/jcp-combined/` (3D drivers `c3run.py`, `c3common.py`).
- `experiments/ns3d/` is excluded from this sparse checkout (large); read it with `git show` or from
  `worktrees/2026-10-01-ns3d-coordnet-bank` if you need it. Do not widen the sparse checkout to it.
- Trained banks and checkpoints may live on the cluster or in other worktrees; locate them via the manifests
  (`BANK-MANIFEST.json`, `*-PROVENANCE.json`). Read-only. If a needed checkpoint cannot be found or read, stop and ask.
- Cohorts: use development/benchmark cases. Do NOT open any sealed cohort. Use a held-out cohort only if your
  registered DESIGN.md says so in advance.

## Specifics for the study questions

- Q1: pseudo-spectral reference — space convergence is spectral (show error vs modes, do not fit a power law
  to it); time order of CN/AB; also the second-order and coarse-grid comparators the paper already uses in §7.
- Q2: decode the model on output meshes 32³ … 256³ (at least 4 meshes) against references on those meshes;
  verify the references at the fine meshes are converged (compare against 2× finer or show the spectral tail).
  256³ references fit on an H200; budget them.
- Q3–Q4: at least three bank widths (the paper's widths where checkpoints exist); tight and production tolerances.
- Q5: time per query vs n for the reference solver and the model (evolve vs decode split), one GPU type per ladder;
  reuse the §7 timing harness from the E3 lane where it fits.

Follow the common rules below exactly.
