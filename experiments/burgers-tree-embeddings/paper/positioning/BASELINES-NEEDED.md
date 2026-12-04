# Baselines a referee will expect on our benchmark

Written 2026-12-04. Benchmark: 2D scalar viscous Burgers on the unit square, zero walls, end time 0.25,
viscosity 0.001 (and 0.00025), held-out initial fields, error against a 1024^2 spectral reference.

Nothing was run for this document. Repository heads and licences were read on 2026-12-04 with `git ls-remote` and
the GitHub API. What already exists is taken from `release/adaptive-patch-tree/docs/COMPARISON.md` and from the
private baselines repository (`/home/tahmid/Dev/patch-tree-baselines/README.md`, `SURVEY.md`).

## 1. Short answer

**Indispensable (the paper is not reviewable without them):**

1. **The same adaptive tree without decoder leaves** (polynomial degree 2 and 3, and one higher degree), same GPU,
   equal error. Exists. It is the control for every claim.
2. **A shared-decoder domain-decomposition NM-ROM on our cases** (Zanardi et al. 2024 / Diaz et al. 2024 code).
   The closest method; in preparation by another session.
3. **A linear local space in our own solver** (POD of the training leaves, per level, in place of the decoder).
   Not started. It is the DGDD / "train small, model big" idea inside our tree and answers "is the nonlinear
   decoder needed, or would 8 to 16 POD modes per leaf do?". Kim & Choi make exactly this comparison (decoder
   against POD in the same coupling); a referee who knows that paper will ask for it.
4. **The sealed test cohort**, scored once with frozen settings. Not a baseline, but the first thing a referee
   will ask after reading "development cases only".

**Expected, and already available or nearly:** global NM-ROM with the authors' code (done; fails on unseen initial
fields), POD with and without hyper-reduction (done), CROM and Neural Galerkin with the authors' codes (pending),
a classical adaptive code (Basilisk, done), a uniform spectral solver (done).

**Can be argued without running:** Kim & Choi 2026 (no code), LSEM (no code, non-intrusive, 1D), DGDD and
Multi-EDNN (no code; items 3 and 5 below stand in), Carlberg-type h-refinement, the training-free adaptive ROMs.

## 2. Table

| Method | Why a referee asks | Public code (repository, licence, head) | State in this project | What running it on our cases takes | Can it be argued without running? |
|---|---|---|---|---|---|
| **Adaptive polynomial DG tree** (ours without decoder) | The control | `paralab/adaptive-patch-tree` (own) | **Done**, same job and GPU as the decoder tree | Add a higher degree (4 or 5) on the adaptive tree so that "p-refinement would do the same" is answered; the summaries have degree 5 only on a fixed uniform tree | No |
| **DD NM-ROM with one shared interior decoder** (Zanardi et al. 2024; Diaz et al. 2024) | Closest prior method; same equation family and viscosity | https://github.com/LLNL/DD-NM-ROM , MIT, `6c3373aca92f` (pushed 2026-10-01). README: "steady and unsteady problems for the Burgers' equation"; `examples/unsteady/` has training and test scripts | **Being prepared by a separate session** | See section 3 | No |
| **Kim & Choi 2026** (no interface bases) | Newest and strongest member of that family | **None.** "currently undergoing internal review ... for public release" | Not available | Reimplementation = a shared sparse decoder per subdomain + global Gauss-Newton LSPG with block-Jacobi PCG on a finite-volume backward-Euler Burgers model. One to two weeks; high risk of an unfair reimplementation | **Yes**, with the Zanardi baseline run: say the code is unreleased, describe the difference (no port models), and do not rank against its published numbers |
| **Local POD leaves in our tree** (linear counterpart; DGDD / Chung et al. / Kim & Choi's own POD comparison) | Separates "local and adaptive" from "nonlinear" | None needed (DGDD has no public code; scaleupROM, https://github.com/LLNL/scaleupROM , MIT, is steady and MFEM-based) | **Not started** | In our code a POD leaf is a decoder leaf with `g(z, xi) = sum_k z_k phi_k(xi)`: POD of the normalised training leaves per level (levels 3 to 6), 8 and 16 modes; mass matrix constant; no network. Representation table (stage-0 style) first: a day. Solve: a few days, reusing the mixed solver | No |
| **Global NM-ROM** (Kim, Choi, Widemann, Zohdi 2022) | The method family named in earlier titles of this project | https://github.com/LLNL/NM-ROM , MIT, `e53a32ca6a20` | **Done** with the authors' code (three data-only patches): fails on unseen initial fields (autoencoder reconstructs development initial fields to 38-72%; Galerkin 33-76%; LSPG does not converge at step one) | Nothing more. Report as a failed run with the diagnosis, not as an error number for LSPG | n/a |
| **POD-Galerkin / LSPG, with and without hyper-reduction** | Standard linear baseline | pyMOR, BSD-2 (`0c949b38`), plus own LSPG | **Done** (no hyper-reduction: 0.4-1.5% in 36-128 s; with DEIM: 21 of 48 runs diverged) | Nothing more | n/a |
| **CROM** (Chen et al. 2023) | Coordinate-decoder ROM; named in the brief and by any ML referee | `dc3042/CROM_offline_training` `39333f76`, `peterchencyc/CROM_online_deployment` `ccb8a660`; **no licence** (run privately, do not redistribute) | Authors' code patched, smoke-tested; training with the authors' schedule did not finish in 10 hours; shortened run pending. Own CROM-style implementation: 2.6-2.8% in 49 s | Finish the shortened training; report both the authors' code result and the own implementation, labelled | Partly: CROM's paper states it "does not generalize to arbitrary unseen scenarios"; with the own-implementation row this is enough if the authors' code cannot be trained in budget, said openly |
| **Neural Galerkin** (Bruna et al. 2024) and randomized sparse variant | Training-free projection method; the origin of our local system | https://github.com/pehersto/ng , GPL-3.0, `d6cf79a3ed21`; https://github.com/julesberman/RSNG , MIT, `d2397935777e` (1D only) | Authors' code + one patch: pulse 26-29%, smooth 6.2%, 314-741 s; ridge and two pulses pending | Finish the two pending cases. RSNG: not needed if NG is reported | Yes for RSNG |
| **Multi-EDNN** (Kim & Zaki 2025) | Element-wise tangent solves with flux coupling | None found | Not available | A faithful run would need their flux-reconstruction EDNN; not worth building | **Yes**: no code, smooth low-Reynolds tests only, every network fitted to each initial field. Our all-decoder tree (stage 1) is the nearest thing we can show: neural leaves everywhere, local solves, flux coupling, no polynomial leaves |
| **DGDD** (Riffaud et al. 2021) | Polynomial + reduced cells with fluxes | None found | Not available | Covered by the local-POD-leaf item with a fixed (non-switching) assignment as one extra row: "static partition chosen from the initial field" against "switching" | Yes, once that row exists |
| **LSEM** (Chung et al. 2026) | Shared latent elements | None stated | Not available | Not comparable in kind (learned dynamics, 1D) | **Yes** |
| **Carlberg 2015 / Etter & Carlberg 2020** | Adaptive refinement of a ROM | None found | Not available | Would need a global POD-LSPG with basis splitting; the fully refined limit is the full model | **Yes**: different object (algebraic tree on one global basis), no wall-time gain shown in either paper; the POD rows already bound what a global linear basis can do here |
| **Training-free adaptive ROMs** (AADEIM, Peherstorfer 2020; Zucatti & Zahr 2023) | They need no training and so have no "unseen initial field" problem | AADEIM: none found. Zucatti & Zahr: none found | Not available | Reimplementation of AADEIM on a uniform finite-difference Burgers model: about a week | Yes, with care: say they exist, that they were not run, and that their reported gains are about one order of magnitude (AADEIM) and up to 5 (Zucatti & Zahr) against uniform-grid full models, which is the regime where our adaptive polynomial tree already gains more. If one more baseline can be afforded after items 1 to 4, this is the one |
| **Classical adaptive codes** | "Why not just use AMR?" | Basilisk (GPL v3), AMReX (BSD-3-style), Trixi.jl (MIT, https://github.com/trixi-framework/Trixi.jl) | Basilisk **done** on Burgers (one CPU core); AMReX not attempted on Burgers | Optional: a p4est/Trixi.jl DGSEM-AMR run on one CPU core against our one-core polynomial tree, to show the polynomial tree is a fair classical baseline and not a weak one | Mostly: Basilisk plus the one-core rows are enough for a first submission |
| **Uniform spectral solver** | Fastest method on this box | own (`bench/`) | **Done**; faster than both trees at 1% | Nothing; keep it in the table | n/a |
| **WAMRViT** (Zhuang et al. 2026) and neural-operator surrogates | An ML referee may ask for a learned-dynamics surrogate on a quadtree | https://github.com/tonyzyl/wamrvit , MIT, `224c93e2b11f` | Not attempted | Training a transformer surrogate on our data: days of GPU; different goal (no equation at inference, no error control) | **Yes**: one sentence of related work |

## 3. The DD NM-ROM baseline: what else is needed beyond "preparing the code"

The released method differs from our benchmark in ways that decide whether the comparison is fair. The session
preparing it should settle and write down each of these before any number is quoted.

1. **Equation.** Their unsteady example is the two-component Burgers system `(u, v)` with centred finite
   differences and backward Euler (Zanardi et al., section 4). Ours is the scalar equation
   `u_t + u (u_x + u_y) = nu Lap u`. Either run their system with `v = u` initial data (the scalar equation is its
   restriction) or change the residual; say which, and use the same choice as the global NM-ROM baseline did
   (baselines repository, `nmrom_ae/`; not checked here).
2. **Boundary conditions and domain.** They train on a periodic 2 x 2 tiling and deploy with Neumann walls. Ours
   has zero Dirichlet walls. Wall subdomains see fields the periodic training never contained.
3. **Training data.** Their decoder is trained on subdomain snapshots of *their* full model. Use our 504 training
   cases (re-solved with their full model, or our reference fields restricted to their grid) so both methods see
   the same information. Report the number of training fields and the training time for both.
4. **Subdomain size and latent size.** Their decoder serves one block size (50 x 50 nodes). Choose the block so
   that a block is comparable to one of our decoder levels (for example 8 x 8 or 16 x 16 blocks of the unit
   square at a full-model grid fine enough for viscosity 0.001), and sweep the latent size as they do (12 to 36
   interior, 6 to 14 port). State unknowns per subdomain next to our 10.
5. **Full-model resolution.** Centred differences at viscosity 0.001 need a grid that resolves the front
   (its width is of the order of the viscosity divided by the jump, a few thousandths of the domain); their 100
   nodes per unit length is coarse for that. The baseline's error should
   be measured against **our** 1024^2 spectral reference, and its own full-model error reported separately, or the
   baseline will be charged with its full model's discretisation error (or credited with hiding it).
6. **What to report.** Error against the common reference at the five output times (worst), warm time on the same
   GPU or the same CPU core as the comparison row, unknowns, and failures (non-convergence of SQP counts as a
   failure, as for the global NM-ROM). Their speed-up against their own domain-decomposed implicit model is a
   different quantity and must not be put in the same column as our times.
7. **Fairness note for the text.** Their method has no refinement and no polynomial fallback; ours has no
   hyper-reduction and neither has theirs in the unsteady paper. If their code diverges or stalls on our fields,
   that is a result, to be shown with the diagnosis, in the same way as the global NM-ROM row.

## 4. Ablations in our own code that do the work of unavailable baselines

These cost less than any external code and answer the referee questions of `NOVELTY.md` directly.

| Ablation | Stands in for | Exists? |
|---|---|---|
| All leaves decoder, fixed uniform tree | "no polynomial fallback" (Zanardi / Kim & Choi style every-cell-reduced; Multi-EDNN style) | Yes (stage 1) |
| Mixed leaves, fixed uniform tree | "switching without h-adaptivity" | Yes (stage 1b) |
| Mixed leaves, adaptive tree | the method | Yes (steps B, C) |
| Polynomial only, adaptive tree | the classical control | Yes |
| **POD leaves** (8 and 16 modes per level) in place of the decoder | DGDD, Chung et al., Kim & Choi's POD comparison | **No** |
| **Static assignment** of decoder leaves from the initial field, no switching | DGDD's a-priori partition | **No** (cheap: disable `adapt` switching) |
| **Per-level decoders**, and **shared decoder without `c`** | whether size conditioning matters (claim 1) | **No** (three trainings of about 30 minutes each, plus the representation table) |
| **Non-dyadic viscosity** (for example 0.0007 or 0.0005) | whether `c` interpolates (claim 6) | **No** |
| **Out-of-family initial field** and the **sealed cohort** | claim 5 | **No** |

## 5. What can be said in the paper without further runs

- Against Kim & Choi 2026, LSEM, Multi-EDNN and DGDD: a description of the difference in kind, the statement that
  no code is public (checked 2026-12-04), and no ranking.
- Against CROM and Neural Galerkin, if the pending runs do not finish: the rows already measured (own CROM-style
  implementation 2.6-2.8% in 49 s; Neural Galerkin 26-29% on the pulse in 314-741 s with the authors' code),
  labelled exactly as in `docs/COMPARISON.md`, with "pending" stated for the rest.
- Against the adaptive and training-free ROM literature: that those methods target a different regime (speed-up of
  a fixed fine-grid model) and were not run.
- Not sayable without item 2 of section 1: anything of the form "more accurate / cheaper than shared-decoder
  domain-decomposition NM-ROMs".
