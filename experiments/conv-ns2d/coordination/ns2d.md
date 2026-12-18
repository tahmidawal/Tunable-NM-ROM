# Brief: convergence and complexity study for 2D Navier–Stokes

- Worktree: `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-17-conv-ns2d`
  (branch `exp/2026-12-17-conv-ns2d`, forked from the Burgers convergence lane at `4dd136b97`)
- LANE = `conv-ns2d` (write only in `experiments/conv-ns2d/`; sync script already there)
- Cluster namespace NS = `/cluster/tufts/paralab/tawal01/conv-ns2d/`; job-name prefix `n2_`

## Goal

Run the same convergence and cost study that was done for Burgers 2D/3D (Q1–Q6 below) on
two-dimensional incompressible Navier–Stokes, using the project's CURRENT model: the ordered coordinate-network
bank with the span (coefficient) solve, the energy/test rule for the number of tests, and off-mesh quadrature, as
used for Navier–Stokes 3D in the paper. Done = registered DESIGN.md, accepted production jobs, generated REPORT.md
answering Q1–Q6 with numbers and intervals, LAB-LOG-ENTRY.md.

## What exists (start by taking inventory; record it in DESIGN.md)

- `experiments/ns2d/` in this worktree: a September 2026 2D NS lane (FOM `ns2d_fom.py`, older decoder-based ROM,
  reports, lab-log entries). It predates the current span model; reuse its solver/data generation where sound.
- The current Navier–Stokes pipeline is 3D: `experiments/unified-head-span/` (`ns/`, `hard/`, `cost/`,
  `CONSOLIDATED.md`, the protocols `*-PROTOCOL.md`) and `experiments/jcp-combined/`. The paper's NS section:
  `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/04-navier-stokes.tex`
  and `07-cost.tex` (read-only), with setup in `appendices.tex`.
- Older 3D coordinate-network bank work: worktree `worktrees/2026-10-01-ns3d-coordnet-bank`.

Decide, and justify in DESIGN.md, the 2D problem: by default a 2D periodic analogue of the paper's original 3D
family (a few vortices, a viscosity range, short horizon), with a dealiased Fourier pseudo-spectral reference with
CN/AB time stepping. If the current method needs to be ported from 3D to 2D (bank training, span solve, quadrature),
port it inside your lane with tests, and verify the port reproduces a known quantity before production. If that
port turns out to be much larger than the study itself, stop and ask (QUESTION.md) with an estimate.

## Specifics for the study questions

- Q1: pseudo-spectral reference (space convergence is spectral: show the error-vs-modes decay and state it is not
  a power law), CN/AB time order ~2; also a second-order finite-difference solver and a coarse-grid solver as
  comparators if one exists or is cheap to add.
- Q2: model decoded on output meshes spanning at least 8× in resolution per side (e.g. 64² … 1024²) against
  references at those meshes.
- Q3–Q4: at least three bank widths; LSPG and Galerkin where the 3D code supports both; tight and production
  tolerances.
- Q5: time per query vs n for reference solver and model (evolve vs decode split), same GPU type within a ladder.

Follow the common rules below exactly.
