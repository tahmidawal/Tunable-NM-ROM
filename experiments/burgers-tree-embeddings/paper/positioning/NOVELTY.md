# Novelty, claim by claim

Written 2026-12-04, from `PRIOR-WORK.md` (same reading-status caveats: R1 = read by me, R2 = delegated targeted
read, R3 = abstract or memory only). Written to be adversarial: for each candidate contribution, the strongest
"this is not new" argument a referee could make comes first.

**Summary.**

- **No single ingredient is new.** Shared decoder across subdomains, tangent-space projection, polynomial and
  reduced cells in one DG scheme, local flux-coupled solves for neural elements, full/reduced switching during a
  run, tree adaptivity: each has a published precedent.
- **Three things were not found anywhere** and survive with medium confidence: (A) one trained decoder used at
  several element sizes through a non-dimensional size input, (B) element-wise two-way switching between a
  polynomial and a trained nonlinear element from a sensor on the solver's own state, (C) split and merge of
  trained nonlinear elements on an adaptive tree with conservative transfers.
- **The combination** (a trained nonlinear local representation as an optional element type inside a standard
  adaptive DG tree) was not found. Confidence that the combination is new: medium-high. Confidence that a referee
  will accept it as a significant contribution on the present evidence: low to medium, because the measured gain
  over the same tree without the decoder is small (section 4).

---

## 1. Table

| # | Candidate contribution | Closest prior art | What exactly remains new | Confidence it is new | What is needed to defend it |
|---|---|---|---|---|---|
| 1 | One decoder shared by all leaves **and all sizes**, conditioned on `c = log2(viscosity / leaf width)` | Shared across same-size subdomains: Zanardi 2024, Kim & Choi 2026, LSEM 2026. Across sizes, linear: reduced basis element method (Maday & Rønquist; geometric maps). Across tree levels, level index as input: ACORN 2021 (one static signal), WAMRViT 2026 (learned dynamics). | A trained nonlinear local solution space reused over four refinement levels through a physical, non-dimensional size input, inside an equation-based solver. Kim & Choi list different subdomain sizes as future work. | **Medium** | Ablation: one conditioned decoder against four per-level decoders against the same decoder without `c`. A viscosity that is **not** a power-of-four multiple of the trained one (so `c` falls between trained values). One sentence citing the reduced basis element method as the linear precedent. |
| 2 | Per-leaf tangent-space projection of a DG residual with flux coupling; 10 x 10 local solves, explicit, no global system | Projection: Lee & Carlberg 2020 eq. 3.8; Neural Galerkin; EDNN. Per element with flux coupling and no global solve: **Multi-EDNN 2025**. Trained reduced cells in an explicit flux-coupled DG scheme: **DGDD 2021** (linear). | Only the conjunction: a *trained, low-dimensional* nonlinear element (10 unknowns) evolved by a local projection with numerical fluxes. Compared with Kim & Choi and Zanardi: local explicit solves in place of a global implicit least-squares solve. | **Low** as a stand-alone claim; **medium** as "the first trained-decoder instance" | State it as an instantiation, cite all four. Say "strong-form DG residual", not "weak form" (see `PRIOR-WORK.md` section 1). A stability statement: time-step limit, damping, and the two blow-ups in the summaries. |
| 3 | Sensor-driven switching between polynomial and decoder leaves, both directions, from the solver's own state | Coexistence: DGDD 2021 (static; switching "based on an error indicator" named as future work). Dynamic full-order region: Zucatti & Zahr 2023 (needs full solves), Mondal et al. 2026 (learned policy, 2 to 3 subdomains), LeGresley & Alonso 2003 (R3), Gao & Zahr 2023 (steady, growth only). Sensor: Persson & Peraire 2006. | Per-element, two-way, no full-model solve and no learned policy, with a nonlinear trained element as the reduced side. | **Medium** | Ablation already in hand: all-decoder (stage 1, fails at level 4) against mixed (stage 1b). Add: switching statistics over time, and sensitivity of error to `tol_up`/`tol_dn` (experiment 7 has it). Quote DGDD's future-work sentence and say this is one realisation of it. |
| 4 | Split and merge of decoder leaves on a 2:1 tree with mean-conserving transfer; split indicator `eta` = share of the right-hand side outside the tangent space; merge validated by a latent fit | Tree refinement of a reduced space: Carlberg 2015, Etter & Carlberg 2020 (linear, algebraic tree). Tree mechanics: multiresolution DG (Hovhannisyan et al. 2014), all standard. Split/merge of a shared network's blocks: ACORN (static fit). Conservative regridding with learned leaves: WAMRViT (learned dynamics). `eta`: the normal component of the right-hand side, used in rank-adaptive low-rank methods (**from memory, not verified**). | h-adaptivity of a trained nonlinear-manifold representation inside an equation-based solver. Not found in any form. | **Medium-high** that it has not been done; **low** that `eta` is new | Round-trip tests exist (0.02 to 0.04% field change, 6.9e-18 integral drift). Add: adaptive against fixed-uniform decoder tree at equal error. Search the low-rank literature before calling `eta` new. |
| 5 | Training on patches so that unseen initial fields work | **Zanardi 2024 and Kim & Choi 2026 do exactly this for 2D viscous Burgers.** Also Local Implicit Grids 2020 (geometry), Bar-Sinai 2019 (learned stencils), LSEM 2026, Chung et al. 2024 (linear). | Nothing in the idea. Possibly in the evidence: fields with fronts at arbitrary positions and orientations at viscosity 0.001, error below 1%, against one sinusoidal family with 2 to 7% (Kim & Choi) or 1.2% (Zanardi). That comparison is across different problems and is not a controlled one. | **Low** (idea); **medium** (evidence), only after the sealed cohort and an out-of-family test | Score the sealed test cohort. Add one family of initial field absent from training. Run a same-size shared-decoder baseline (DD-NM-ROM code) on our cases. |
| 6 | Zero-shot use at another viscosity through the non-dimensional input | Analytic rescaling of pretrained blocks per patch size: Patch LegONet 2026 (R3). Geometric parameters in component ROMs. | Very little: at viscosity 0.00025 the inputs `c` at levels 5 to 8 are **identical** to the trained ones at levels 3 to 6, and the local structure of a viscous Burgers front depends on the leaf only through that ratio. It is a consistency check of the non-dimensionalisation. | **Low** | Do not present as generalisation. Present as "the decoder depends on the leaf only through `viscosity / width`", and test a non-dyadic viscosity. |
| 7 | The whole: a standard adaptive DG tree in which a leaf may carry a trained nonlinear representation; the tree without decoder leaves is the classical solver, so refinement and the polynomial fallback bound the damage of a poor decoder | DGDD (static, linear); Carlberg 2015 ("a completely refined reduced-order model is mathematically equivalent to the original full-order model"); hp-adaptive DG (the decoder as a third option beside h and p). | The combination, and the framing of a learned element as an *optional element type* of an adaptive solver, rather than a reduced model of a fixed full model. | **Medium-high** | The feature matrix of `PRIOR-WORK.md` section 3 in the paper. A convergence figure: error against tolerance with and without decoder leaves. |
| 8 | Evaluation against the solver the method is built on, at equal error, same hardware, with failures listed | The closest papers report speed-up against their own implicit full model on a uniform grid (Kim & Choi: 12 to 33; Zanardi: 663) and do not compare with an adaptive solver. | An honest measurement: 1.4 to 4.2 times fewer unknowns on front cases; time between equal and 1.35 times faster on one GPU, slower elsewhere and on smooth fields. | **High** that it is unusual; it is not a novelty of method | Keep the existing tables. Say plainly that uniform spectral solvers are faster on this box problem. |
| 9 | Negative results: per-leaf point reduction (three variants) fails; right-hand side from a nodal polynomial interpolant of the decoder is unstable at fronts; all-decoder trees fail when a front enters a flat leaf | Hyper-reduction for nonlinear decoders: Kim et al. 2022 (masked shallow decoder built for it); CROM (few integration points, global latent). Ill-conditioned tangent solves: Finzi et al. 2023. | Documented failure modes for a hypernetwork coordinate decoder at element scale. | **Medium** | Report as findings, with the experiment-2 table. |
| 10 | Conservation by construction: the constant is a tangent direction (`a`), fluxes are single-valued | Anderson & Farazmand 2022 enforce invariants by constraints; DG conservation is standard. | Minor design point. | **Low-medium** | One sentence and the measured 5.9e-7 (quadrature-limited). |

---

## 2. The referee's strongest arguments, and the honest replies

### 2.1 "This is Zanardi et al. / Kim & Choi with a different solver."
*Argument.* One decoder shared by all subdomains, trained on patches from small simulations, latents advanced by
the governing equation, random unseen initial fields, 2D viscous Burgers, no hyper-reduction: all of this is in
arXiv 2412.00507 (same viscosity) and 2611.17773. Replacing the least-squares solve by a Galerkin projection and
the finite-volume grid by DG elements is a change of discretisation.

*Reply.* Agreed for the shared-decoder idea; the paper must say so in its first page and must not list it as a
contribution. The differences that are not cosmetic: (i) their subdomains have one size ("subdomains of the same
size and resolution are repeatedly used"); mixing sizes is their stated future work, and it is what the tree
needs; (ii) their decomposition is fixed and every subdomain is reduced, with error concentrated at fronts
(Zanardi, section 4); ours can leave the decoder where it does not fit and refine; (iii) each of their steps is a
global nonlinear least-squares solve over all subdomain latents; ours is local. What the reply cannot say: that we
are more accurate or faster than they are. Different problem set-ups, no shared benchmark, and their speed-ups are
against an implicit uniform-grid model while ours is against an adaptive explicit one.

### 2.2 "Polynomial and reduced cells coupled by DG fluxes is DGDD (2021)."
*Argument.* Riffaud et al. already replace polynomial shape functions by trained modes in some cells, keep
polynomials at shocks, couple by fluxes, march explicitly.

*Reply.* Agreed; DGDD is the formulation we generalise and must be cited as such. In DGDD the partition is chosen
by hand before the run, the modes belong to one location, and the test is the trained flow at new scalar
parameters. Here the assignment changes during the run from a sensor, the learned space is one network usable in
any leaf, and the mesh adapts. DGDD names indicator-driven switching as future work.

### 2.3 "A decoder leaf is a non-polynomial DG space (Yuan & Shu 2006), or a data-driven enrichment (Franck et al. 2024)."
*Argument.* DG never required polynomials. Fitted exponential spaces give better constants; a trained prior in the
basis has been done with error estimates.

*Reply.* Those spaces are linear: fixed functions with free coefficients, and the usual DG analysis applies.
A decoder leaf is a 10-parameter nonlinear family; the unknowns move the front inside the leaf rather than
weighting fixed shapes, which is why 10 numbers can do the work of a much finer polynomial tiling. The price is
that none of the linear theory applies: no stability or convergence proof, a state-dependent and possibly
ill-conditioned 10 x 10 matrix, and measured blow-ups. The paper should state this as the trade and cite both.

### 2.4 "Per-element neural networks with local tangent solves and flux coupling is Multi-EDNN (2025)."
*Argument.* Kim & Zaki evolve one network per element by a local least-squares solve and couple through Riemann
fluxes without a global system.

*Reply.* Agreed for the structure. Their networks are untrained and their unknowns are all the weights, so each
new initial field needs a fit of every network and each local solve has the size of a weight vector; they test
smooth flows on fixed large elements. Ours has 10 unknowns per element under a trained prior, with fronts and
adaptivity. They also say they do not know which test functions suit a network trial space; the tangent vectors
are the Galerkin answer (as in Neural Galerkin).

### 2.5 "The tangent-space projection is thirty years old (moving finite elements) and ill-conditioned."
*Reply.* True in substance (stated from memory for Miller & Miller). The paper should not present the projection
as a contribution, should report the damping and scale floor it uses, and should show the "front enters a flat
leaf" failure.

### 2.6 "Switching between full and reduced models during a run exists (Zucatti & Zahr; Mondal et al.; LeGresley & Alonso)."
*Reply.* Yes. The narrow statement that survives: element-wise, both directions, decided from the current
discrete state with no full solve and no trained policy, in a method where the reduced side is a trained
nonlinear element. Do not write "first adaptive hybrid".

### 2.7 "Unseen initial conditions here means more samples of the training families."
*Reply.* Correct, and the closest works do the same with a narrower family. Until the sealed cohort and an
out-of-family case are scored, the paper can only say "held-out cases of the training families".

### 2.8 "The zero-shot viscosity result is a change of units."
*Reply.* Correct. See row 6.

### 2.9 "It is not a reduced-order model, and it is not faster than classical solvers."
*Argument.* Unknowns grow with the number of leaves; there is no hyper-reduction; an adaptive polynomial DG code
gives the same error in about the same time; a uniform spectral code is faster on this box.

*Reply.* Agreed on every point, and the two internal reviews of 2026-12-03 said the same. The paper should not use
"reduced-order model" for the method. What the data support: at equal error the decoder tree needs 1.4 to 4.2
times fewer unknowns and a smallest leaf about 4 times larger on front cases (1/16 against 1/64 to 1/128 at
viscosity 0.001), hence about 3 to 4 times fewer time steps in the base setting (147 to 194 against 573 to 794).
This turns into at most a 1.35-fold time gain on one GPU, because a decoder leaf costs 320 network points with
derivatives up to second order per right-hand side.

### 2.10 "One equation, one domain, thresholds tuned on the cases reported."
*Reply.* Agreed. Sealed cohort, a second equation or a 3D case, and thresholds fixed beforehand are needed before
any general statement.

---

## 3. The most defensible framing

> We study a standard adaptive discontinuous-Galerkin quadtree solver in which a leaf may, where a sensor on the
> solver's own state asks for it, replace its polynomial by a trained nonlinear local representation: one decoder
> for all leaves and four refinement levels, conditioned on the ratio of viscosity to leaf width, with ten unknowns
> per leaf advanced by a local projection of the equation and coupled through the usual numerical fluxes. The
> shared-decoder idea and the projection are taken from recent domain-decomposition nonlinear-manifold models and
> from Neural Galerkin schemes; what is added is the use of one decoder across element sizes and its integration
> with h-adaptivity, element-wise switching and conservative transfers. On 2D viscous Burgers with held-out initial
> fields the learned leaves reduce the number of unknowns at equal error by 1.4 to 4.2 times against the same
> solver without them; the gain in time is small and hardware-dependent, and we report where the approach fails.

A shorter form for the abstract: "a trained nonlinear element type for adaptive DG trees, and a measured answer to
when it pays".

---

## 4. Claims that must not be made

1. **"First nonlinear-manifold model with a decoder shared across subdomains", "first bottom-up NM-ROM", or
   "first to handle unseen initial conditions with a shared local decoder".** Zanardi et al. 2024; Kim & Choi 2026.
2. **"First DG method mixing polynomial and learned or reduced elements".** DGDD 2021.
3. **"First local or element-wise Neural Galerkin / tangent-space solver with flux coupling".** Multi-EDNN 2025.
4. **"First trained network inside a DG basis".** Franck et al. 2024.
5. **"First adaptive hybrid full-order / reduced-order method" or "first online switching".** Zucatti & Zahr 2023;
   Mondal et al. 2026; earlier work.
6. **"A reduced-order model", "quadtree NM-ROM", or any statement that cost is independent of resolution.**
   Unknowns grow with leaves; no hyper-reduction; per-leaf point reduction failed.
7. **"Faster than classical solvers" or "faster than adaptive DG" without the qualifiers** (front cases, one A100,
   viscosity 0.001, thresholds chosen on the development cases; slower on smooth fields and on the local GPU; a
   uniform spectral solver is faster on this problem).
8. **"Generalises to unseen viscosity".** It is a rescaling inside the trained input range.
9. **"Generalises to arbitrary initial conditions".** Three families, development cases only, sealed cohort not
   scored.
10. **"All tree levels".** Decoder leaves exist at four levels; other levels are polynomial.
11. **"Weak-form DG projection" or "high-order accurate".** The decoder residual is strong-form with network
    second derivatives; there is no order of accuracy, and the solver's rate error is a few per cent of the true
    rate (stage 1c).
12. **"Stable" or "robust" without qualification.** Blow-ups are on record (ridge at level 4 and at viscosity
    0.00025 with `tol_up = 1e-3`; all collocation variants).
13. **"Conservative" without "up to quadrature of the network field".**
14. **Any accuracy or speed ranking against Kim & Choi, Zanardi et al. or LSEM** until one of them is run on our
    cases. Numbers from their papers are for other problems.
15. **"The sensor", "2:1 balance", "fine-face fluxes", "L2 transfer" as contributions.** All standard
    (Persson & Peraire 2006; multiresolution DG; mortar methods).
