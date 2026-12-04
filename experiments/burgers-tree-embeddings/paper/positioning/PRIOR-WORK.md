# Prior work: where the adaptive decoder tree sits

Written 2026-12-04. Research and reading only; no experiment was run for this document.

**The one-paragraph answer.** No paper was found that does what the method does as a whole. Every single
ingredient has a precedent, and three papers come close enough that a referee will name them:

1. **Zanardi et al. 2024** (arXiv 2412.00507) and its journal-length successor **Kim & Choi 2026**
   (arXiv 2611.17773): one trained decoder shared by all subdomains, trained on small-domain patches, used with
   equation-based dynamics on unseen random initial fields of 2D viscous Burgers.
2. **Riffaud et al. 2021** (DGDD, JCP 437): a DG scheme in which some cells are polynomial and others carry a
   trained reduced space, coupled only through numerical fluxes, explicit Runge-Kutta.
3. **Kim & Zaki 2025** (Multi-EDNN, JCP 531): one neural network per element, evolved by a local tangent-space
   solve, elements coupled only through Riemann fluxes, no global system.

What none of them has: one decoder used at several element sizes (conditioned on size), an online-adaptive tree,
element-wise switching between polynomial and decoder driven by the solver's own state, and split/merge of the
learned elements.

Files in this folder:
- `PRIOR-WORK.md` (this file): the reviewed account.
- `survey/SURVEY-A..D-*.md`: the full per-paper source notes of the four literature searches (about 230 works),
  with reading depth, quotes, code links and BibTeX for each. Unedited; see the caution at the top of each.
- `NOVELTY.md`, `RELATED-WORK-DRAFT.md`, `refs.bib`, `BASELINES-NEEDED.md`.

---

## 0. How things were read (honest status)

| Mark | Meaning |
|---|---|
| **R1** | Read by the author of this file, in the sections listed. |
| **R2** | Read by a delegated searcher: PDF downloaded, the named sections read by targeted passes (not cover to cover). Key quotes for DGDD and Multi-EDNN were re-checked by me in the extracted text. |
| **R3** | Abstract, metadata or a secondary description only. Do not characterise in print before reading. |

No paper outside R1 was read cover to cover. Where a statement below rests on R2 or R3 it says so.
Searches were web and arXiv searches on one day; "not found" means not found by those searches, nothing more.
The arXiv listing service stopped answering part-way, so two late-2026 preprints (Patch LegONet, WAMRViT) were
checked from their PDF first pages only.

---

## 1. The method, as verified in the code (not as described in the brief)

Checked against `nonlinear/model.py`, `nonlinear/msolve.py`, `nonlinear/train.py`, `nonlinear/build_data.py`,
`nonlinear/adaptive/atsolve.py`, the two `SUMMARY.md` files, `release/adaptive-patch-tree/docs/METHOD.md` and
`docs/COMPARISON.md`.

| Item | What the code does | Where |
|---|---|---|
| Leaf field | `u = a + s * g(z, xi; c)`, 8 latents + offset + scale = 10 numbers per decoder leaf; polynomial leaf = degree 3 per axis, 16 numbers | `model.py`, `msolve.py` |
| Decoder | A hypernetwork maps `(z, c)` to the first-layer weights and biases of a coordinate MLP (48 `tanh` ridge features of the local coordinate) and to FiLM scales and shifts of two shared hidden layers (width 128). 260,049 decoder weights. One network for all leaves and levels. | `model.py` (`hyper`, `decode`), `out/train_k8.json` |
| Size feature | `c = (log2(nu * 2^level) + C0) / 1.5`, i.e. `log2(viscosity / leaf width)` shifted and scaled | `model.py` (`cfeat`) |
| Training | Autoencoder on leaves cut from training solutions at levels 3 to 6 together; one small CNN encoder per level; loss = weighted mean squared error of the leaf normalised by its own mean and standard deviation; two symmetry augmentations; 40,000 steps, 31 minutes, single precision. 504 training cases (479 train, 25 validation), 5,424 fields, about 0.97 million leaves. Viscosity 0.001 only. | `train.py`, `build_data.py`, `out/data_meta.json`, `out/train_k8.json` |
| Encoders | Used only as the initial guess of a latent fit (Levenberg-Marquardt); not part of the time stepping | `atsolve.py` (`fit`, `_fit_kernel`) |
| Evolution, decoder leaf | `(J^T W J + damping) d(theta)/dt = J^T W r + face terms`, `J = du/d(z, a, s)`: a 10 x 10 solve per leaf | `msolve.py` (`rate`), `atsolve.py` |
| **Form of the residual** | **Strong form**: `r = -u (u_x + u_y) + nu Lap u` at 16 x 16 Gauss nodes, plus face terms (the Lax-Friedrichs flux minus the leaf's own flux, and an interior-penalty diffusion term with penalty 10/h). Network derivatives (gradient, Laplacian) are needed at every node. Polynomial leaves in the mixed solver use the same formula with the Legendre basis as test functions. | `msolve.py` docstring and `rate` |
| Time stepping | Explicit RK4, one global step, no global system | `msolve.py` (`advance`), `atsolve.py` |
| Level jumps | Flux integrated on the fine face; the coarse leaf is evaluated on the matching half face; same numerical flux from both sides | `atsolve.py` docstring; `tests.py` (two-sided mismatch 0.0) |
| Switch polynomial to decoder | Highest-degree shell of the polynomial coefficients above `tol_up`, and the leaf's `c` inside the trained range; otherwise the leaf splits | `atsolve.py` (`adapt`) |
| Switch decoder to polynomial | The part of the decoder leaf's nodal field that a degree-3 polynomial cannot hold is below `tol_dn` | `atsolve.py` (`adapt`) |
| Split a decoder leaf | `eta` = share of the right-hand side outside the tangent space, above `tol_split` (optionally growing per level) | `atsolve.py` (`adapt`), `msolve.py` (`res`) |
| Children of a split decoder leaf | L2 projection to polynomial children, or a latent fit per child when the child still needs a decoder | `atsolve.py` (`split_decoder`, `regrid`) |
| Merge | Four quiet siblings to a polynomial parent by L2 projection, or to a decoder parent when a latent fit of their union is accurate (`tol_merge`), with a cooldown after a rejected fit | `atsolve.py` (`adapt`) |
| Conservation of transfers | Every switch, split and merge corrects the mean; measured integral drift through a switch/split/merge cycle 6.9e-18 | `adaptive/SUMMARY.md` tests |
| Conservation of the scheme | The constant is in the tangent space (direction `a`) and the face flux is single-valued; measured: rate of the total integral plus wall flux 1.5e-11 (polynomial only), 5.9e-7 with decoder leaves (quadrature of the network field) | `adaptive/SUMMARY.md` tests |

**Points where the brief (or loose wording) overstates, to keep out of the paper:**

- "Projecting the DG **weak** form" is not what the code does. Decoder leaves use the strong form with flux
  corrections on faces. That is a legitimate DG variant, but it needs second derivatives of the network, and the
  summary reports that the gradient and Laplacian of the fitted decoder field are several times less accurate than
  its value (stage 1c).
- "All levels": decoder leaves are only allowed where `c` is inside the trained range, levels 3 to 6 at
  viscosity 0.001 (5 to 8 at 0.00025). Coarser and finer leaves are always polynomial.
- "Unseen initial fields" means development cases of the **same three families** of initial field as the training
  cases (plus a smooth control). The sealed test cohort has not been scored.
- The viscosity 0.00025 result is a rescaling inside the trained range of `c`, not a generalisation test
  (lab log, reviews of 2026-12-03).
- No hyper-reduction: per-leaf point reduction failed in every form tried (experiment 2). The cost of a decoder
  leaf is 320 network points plus derivatives per right-hand side.
- Timing: decoder tree against adaptive polynomial tree is between equal and 1.35 times faster on front cases on
  an A100 at viscosity 0.001, about equal at 0.00025, slower on the smooth case in all runs, 2 to 7 times slower on
  the local GPU (step B), and sensitive to thresholds chosen on the development cases. Unknowns: 1.4 to 4.2 times
  fewer on front cases. Uniform spectral solvers are faster than both trees on this box problem.
- `adaptive/SUMMARY.md` ends with an empty "Verdict" heading. Nothing was taken from it.

---

## 2. The closest works

Each entry: what it does; exact overlap; exact difference; tests (T = time-dependent and advection-dominated,
IC = unseen initial conditions, AMR = mesh adaptivity during the solve); code.

### 2.1 Zanardi, Diaz, Chung, Panesi, Choi 2024: "Scalable nonlinear manifold reduced order model for dynamical systems"
arXiv 2412.00507, NeurIPS 2024 workshop (Machine Learning and the Physical Sciences). https://arxiv.org/abs/2412.00507
**Read: R1, whole paper (4 pages).** No journal version found.

- **What it does.** Domain-decomposition NM-ROM for the time-dependent 2D viscous Burgers system at
  viscosity 0.001, centred finite differences, backward Euler. Three autoencoders in total: one for the interior
  state of **every** subdomain, one for vertical ports, one for horizontal ports ("one for the interior states
  g_i = g for all i, and two others for the vertical and horizontal ports", section 4). They are shallow, wide,
  sparse networks from latent vector to grid values. Trained on a 2 x 2 periodic domain (2,000 sampled initial
  states), deployed on a 10 x 10 domain with 100 subdomains and different outer boundary conditions. Online: a
  least-squares residual problem with equality constraints on port latents, solved each step by a global
  inexact Lagrange-Newton SQP method. No hyper-reduction.
- **Overlap.** One trained decoder for all subdomains; trained on patches of small-domain solutions; per-subdomain
  latents advanced by the governing equations, not by a learned model; initial fields in the test that were not
  in training; same equation family and the same viscosity as ours; unknowns grow with the number of subdomains;
  no hyper-reduction.
- **Difference.** (i) One subdomain size and resolution; the decoder is tied to a 50 x 50 node block, has no size
  input and is not a coordinate network. (ii) Fixed uniform decomposition: no tree, no split or merge. (iii) Every
  subdomain is always a decoder subdomain; the paper notes "increased error is observed at the shock wave fronts".
  (iv) Implicit time stepping with one global constrained solve per step, against local 10 x 10 solves and explicit
  RK4. (v) Coupling by compatibility constraints on duplicated interface unknowns, against numerical fluxes.
  (vi) The initial fields are one family: |mu_i sin(2 pi x) sin(2 pi y)| per unit cell with a random amplitude and
  an on/off switch; the deployment case is drawn from the same family.
- **Tests.** T: yes (viscosity 0.001, end time 2). IC: yes, inside that family; one deployment case shown, error
  1.21e-2, speed-up 663 against the domain-decomposed implicit full model. AMR: no.
- **Code.** https://github.com/LLNL/DD-NM-ROM, MIT, HEAD `6c3373aca92f` (pushed 2026-10-01); the README says it
  covers "steady and unsteady problems for the Burgers' equation".

### 2.2 Kim & Choi 2026: "Compatible by Construction: Bottom-Up Nonlinear Model Reduction without Interface Bases"
arXiv 2611.17773 (13 Nov 2026), preprint submitted to Elsevier. https://arxiv.org/abs/2611.17773
**Read: R1.** Sections 1 to 6 in full; appendices A.1, A.5, A.6 and B; the data-availability statement. Not read:
appendices A.2 to A.4 (discretisations), C (solver settings) and D (extra results).

- **What it does.** The journal-length successor of 2.1. Non-overlapping subdomains; each global unknown has one
  owner; **one decoder g shared by all subdomains** maps a subdomain's reduced coordinates to all of its grid
  values (no separate interface model, no duplicated unknowns, no constraints). Online: at every implicit step the
  full time-discrete residual is minimised over all subdomain latents jointly (least-squares Petrov-Galerkin),
  Gauss-Newton with a block-Jacobi preconditioned conjugate-gradient solve; the reduced Jacobian is assembled from
  local pieces. Decoder: one hidden layer and a sparse output layer per field. Trained on a 3 x 3 domain,
  deployed on 15 x 15 (225 subdomains). Compared against local POD in the same coupling.
- **Overlap.** Shared decoder, trained on patches of small-domain solutions pooled over subdomains, times and
  cases; latents determined by the governing equations; neighbour coupling retained through the original
  discretisation ("The coupling through numerical fluxes and stabilization terms in the original discretization
  remains intact", section 4.1); 2D viscous Burgers with random initial fields; no hyper-reduction ("We evaluate
  the full residual in this work", section 4.3).
- **Difference.** (i) "all subdomains within a given experiment have the same number of owned degrees of freedom"
  (section 2); "subdomains of the same size and resolution are repeatedly used" (section 3). The authors list
  "connecting representations across nonuniform subdomain sizes and resolutions" as future work (section 6). That
  sentence is the gap our size-conditioned decoder addresses, in their words. (ii) Discrete decoder (latents to
  2,500 grid values per field), finite volumes; ours is a coordinate decoder inside a DG element. (iii) Global
  implicit solve each step; ours is local and explicit. (iv) No adaptivity, no polynomial fallback, no switching.
  (v) Compression regime: 40 to 100 latents for 5,000 unknowns per subdomain, errors 2.0% to 7.2%; ours is 10
  numbers against 16 for a polynomial leaf, errors below 1%. (vi) Speed is reported against their own implicit
  full model (12 to 33 times); nothing is compared with an adaptive solver.
- **Tests.** T: yes, 2D Burgers at viscosity 0.005 (five times ours), end time 1; also incompressible
  Navier-Stokes at viscosity 1e-4 with parameterised forcing. IC: yes for Burgers, within one family (a random
  amplitude, sign and on/off per subdomain multiplying sin(2 pi x) sin(2 pi y); 1,600 training cases; 10 large
  test cases). AMR: no.
- **Code.** Not public: "currently undergoing internal review ... for public release" (data availability).
- **Why it matters.** It makes "one shared decoder, trained small, equation-based, unseen random initial fields,
  2D Burgers" an established result of another group, published three weeks before this document. It also states
  that the bottom-up idea itself is not its contribution ("The focus of this work is therefore not the
  introduction of the bottom-up strategy itself", section 1) and credits 2.1 for it.

### 2.3 Riffaud, Bergmann, Farhat, Grimberg, Iollo 2021: "The DGDD method for reduced-order modeling of conservation laws"
J. Comput. Phys. 437:110336, doi 10.1016/j.jcp.2021.110336.
**Read: R2** (abstract, sections 1 to 4.2, start of 5, conclusions); three passages re-checked by me in the text.

- **What it does.** The domain is split into "micro-cells" (ordinary DG polynomial cells: the full model) and
  "macro-cells" (agglomerated cells whose solution is an offset plus POD modes). The reduced model is the DG
  formulation with POD modes in place of polynomial shape functions; full and reduced cells are coupled only
  through the numerical flux; explicit TVD Runge-Kutta; hyper-reduction of volume and face integrals.
- **Overlap.** This is the formulation precedent for our mixed tree: polynomial cells and trained-reduced cells in
  one DG scheme, flux-only coupling, explicit time stepping, the full model kept where the reduced space does not
  work (shocks).
- **Difference.** (i) The partition is fixed in advance: "the partitioning is based in this work on a priori
  knowledge of the solution" (section 4.1). Element-wise switching by an error indicator is named as future
  work: "the decomposition of the domain can be made based on an error indicator ... to switch from low-fidelity
  to high-fidelity" (section 6). (ii) Each macro-cell has its own linear POD basis tied to its place in the
  domain; nothing is shared between cells or sizes, so nothing transfers to an unseen initial field. (iii) No mesh
  adaptivity. (iv) Inviscid Euler only.
- **Tests.** T: yes (isentropic vortex, nozzle and transonic aerofoil with shocks). IC: no (reproduction, or unseen
  scalar parameters). AMR: no.
- **Code.** None found.

### 2.4 Kim & Zaki 2025: "Multi evolutional deep neural networks (Multi-EDNN)"
J. Comput. Phys. 531:113910, doi 10.1016/j.jcp.2025.113910, arXiv 2407.12293.
**Read: R2**, by two searchers independently (abstract, sections 1, 3.1 to 3.3, experiment list, conclusions);
two quoted sentences re-checked by me.

- **What it does.** The domain is partitioned into elements with "individual EDNNs to each element ... The
  networks then exchange the solution and fluxes at their interfaces, similar to flux-reconstruction methods"
  (abstract). All weights of each element's network are the unknowns; they evolve by the EDNN rule (a
  least-squares solve for the weight velocities at collocation points) with a right-hand side built from corrected
  fluxes; interface values come from a Riemann solver. "the element-specific parameters are nearly decoupled"
  (section 1). No training data: each network is fitted to the initial condition, then evolved.
- **Overlap.** Element-local nonlinear trial functions; a local tangent-space solve per element; coupling only
  through numerical fluxes; explicit Runge-Kutta; no global system.
- **Difference.** (i) No trained decoder and no latent: every new initial field needs a fit of all weights of all
  networks, and the local solve has the size of the weight vector, against our 10. (ii) Nothing shared across
  elements or sizes. (iii) Flux-reconstruction (differential) form at collocation points. They state why they
  avoid a Galerkin form: "It is unclear which set of test functions would be appropriate for a deep neural network
  solution approximation" (section 1); ours uses the tangent vectors. (iv) Fixed partition into large elements;
  no refinement, no sensor, no polynomial elements. (v) Smooth, low-Reynolds tests only.
- **Tests.** T: only smooth (1D linear advection of a Gaussian over 21 elements, 2D heat, compressible Couette,
  2D Taylor-Green at Reynolds 1 to 100). No Burgers, no fronts. IC: not applicable. AMR: no.
- **Code.** None found.

### 2.5 Chung, Choi, Miller, Springer, Sullivan 2026: "Latent space element method" (LSEM)
arXiv 2601.01741 (5 Jan 2026). https://arxiv.org/abs/2601.01741
**Read: R1.** Sections 1 and 2 in full, section 3.1 (Burgers) in full, the set-up of 3.2 (KdV). Not read: KdV
results and the conclusion.

- **What it does.** Each element is a LaSDI surrogate: an autoencoder for the local state plus an **identified**
  latent ODE. Neighbours are coupled by **learned** directional interaction terms in latent space ("avoiding
  Schwarz iterations and interface residual evaluations"). Elements overlap; a smooth window (partition of unity)
  blends them. One autoencoder per reference subdomain type, reused over tilings; trained on four elements,
  deployed on twelve.
- **Overlap.** Tiled elements, each with a few latents (5 or 7) and one shared trained autoencoder; train small,
  deploy large; new arrangements of pulses at test time.
- **Difference.** Non-intrusive by design: neither the latent dynamics nor the coupling uses the equation, a flux
  or a projection, so there is no consistency or conservation mechanism. Uniform element size, overlapping
  windows, no adaptivity, no polynomial elements. 1D only.
- **Tests.** T: 1D **inviscid** Burgers with first-order upwind full model (a single Gaussian pulse, shifted;
  relative error 0.51% on the training set-up and 0.41% on a three-pulse domain three times larger, 32 times faster
  than the full model) and 1D KdV with random soliton arrangements. IC: new pulse or soliton arrangements. AMR: no.
- **Code.** None stated.

### 2.6 Diaz, Choi, Heinkenschloss 2024: "A fast and accurate domain decomposition nonlinear manifold reduced order model"
CMAME 425:116943, doi 10.1016/j.cma.2024.116943, arXiv 2305.15163. Workshop version: arXiv 2312.00713 (NeurIPS 2023
workshop; **it is the short version of this paper, not a follow-up**; the time-dependent follow-up is 2.1).
**Read: R1** for the abstract, section 1 and sections 7.1 to 7.3; sections 2 to 6 (formulation, solver, theory,
hyper-reduction) not read by me, their content is taken from the abstract and from the restatements in 2.1 and
2.2. The workshop version: R2, whole paper.

- **What it does.** Algebraic domain decomposition of the full model; a shallow sparse autoencoder **per
  subdomain** for interior and interface states; a constrained least-squares problem solved by SQP; collocation
  hyper-reduction; a priori and a posteriori error estimates. "Our work is the first to couple autoencoders with
  DD in the reduced-order modeling context" (section 1).
- **Overlap.** Local nonlinear-manifold reduced spaces coupled into one intrusive solver; the motivation of
  cheaper local training.
- **Difference.** Decoders are subdomain-specific, not shared. **Steady** 2D Burgers only (viscosity 0.1, a
  two-parameter exact solution, "top-down" training on full-domain snapshots). Global solve. No adaptivity.
- **Tests.** T: no. IC: not applicable. AMR: no.
- **Code.** https://github.com/LLNL/DD-NM-ROM (MIT), same repository as 2.1.

### 2.7 Chung et al. 2024: "Train small, model big" and the DD-FEM line
CMAME 427:117041, doi 10.1016/j.cma.2024.117041, arXiv 2401.10245; follow-up arXiv 2410.21534. **Read: R2**
(abstracts and keyword passages). Also Hoang, Choi, Carlberg 2021 (DD-LSPG, CMAME 384:113997), R2.

- **What it does.** POD bases trained on a few small reference components; every subdomain of a large assembly
  reuses its reference basis; subdomains glued by an interior-penalty DG formulation; Galerkin projection.
- **Overlap.** A trained local space reused in all elements of a type, glued by DG interface terms, deployed on
  domains never seen in training. Kim & Choi's Table 1 places it as the DG-coupled member of this family.
- **Difference.** Linear spaces; all reference components the same size; steady problems (Poisson, Stokes, steady
  Navier-Stokes); global reduced solve; no full-order cells, no switching, no adaptivity.
- **Code.** https://github.com/LLNL/scaleupROM (MIT). Not confirmed in the paper text that it is the paper's code.

### 2.8 Two very recent preprints a referee may raise
- **Zhuang, Zambrano, Duraisamy 2026**, "Dynamic Quadtree Tokenization and Transformer for Adaptive Mesh PDE
  Forecasting" (WAMRViT), arXiv 2610.04044. **R1 abstract; R2 introduction and section 2.** Tokens are the leaves
  of a 2:1-balanced quadtree; in the default variant one embedding and one output projection are shared by all
  leaves, with the refinement level as a positional input; the tree is refined and coarsened during rollout with
  mean-conserving transfer. The time advance is a learned transformer: no governing equation at inference. Same
  data structure and the same refine/transfer loop as ours, opposite philosophy for the dynamics. Code:
  https://github.com/tonyzyl/wamrvit (MIT).
- **Zhang, Wu, Wang, Lin 2026**, "Patch LegONet", arXiv 2611.13205. **R1 abstract.** Pretrained operator blocks
  acting on Legendre coefficients are reused on smaller physical patches; "Differential operators are rescaled
  analytically to account for each patch's physical size"; "Patches can move, merge, or be removed during rollout
  while the pretrained patch blocks remain frozen"; Allen-Cahn and viscous Burgers. Reuse of one pretrained local
  model across scales with dynamic patches, but the representation is polynomial and what is learned is the
  operator, not the representation. Not read beyond the abstract: read before citing.

---

## 3. Feature matrix for the closest works

"yes*" = with the qualification given in section 2.

| Work | Trained local space, one model for all cells | ... used at several cell sizes | Space nonlinear in its unknowns | Dynamics from the equation | Local solves only, flux coupling | Polynomial and learned cells coexist | Switching during the run | Tree or mesh adapts during the run | T | IC |
|---|---|---|---|---|---|---|---|---|---|---|
| **This method** | yes | yes (levels 3 to 6, via `c`) | yes | yes | yes | yes | yes | yes | yes | yes* (same families) |
| Zanardi et al. 2024 | yes | no | yes | yes | no (global SQP, constraints) | no | no | no | yes | yes* (one family) |
| Kim & Choi 2026 | yes | no (future work) | yes | yes | no (global Gauss-Newton) | no | no | no | yes | yes* (one family) |
| DGDD 2021 | no (POD per region) | no | no | yes | yes | yes | no (future work) | no | yes | no |
| Multi-EDNN 2025 | no (untrained, per element) | no | yes | yes | yes | no | no | no | smooth only | n/a |
| LSEM 2026 | yes | no | yes | **no** (learned) | n/a | no | no | no | 1D | yes* |
| Diaz et al. 2024 | no (per subdomain) | no | yes | yes (steady) | no | no | no | no | no | n/a |
| Chung et al. 2024 | yes (linear) | no | no | yes (steady) | no (global, DG penalty) | no | no | no | no | n/a |
| Carlberg 2015 | n/a (global basis) | n/a | no | yes | no | refined limit = full model | basis splitting | algebraic tree | 1D | no |
| Zucatti & Zahr 2023 | n/a (global, on the fly) | n/a | no | yes | no | yes | yes (error-driven cell set) | no | yes | n/a |
| Mondal et al. 2026 | no | no | no | yes (operator inference) | no (Schwarz) | yes | yes (learned policy) | no | 1D | yes |
| Franck et al. 2024 | yes (one PINN prior) | n/a | no | yes | yes | enriched basis | no | no | near-steady | perturbations |
| ACORN 2021 | yes | yes (level input) | n/a | no (static signal) | n/a | no | n/a | yes (while fitting) | n/a | no |
| WAMRViT 2026 | yes | yes (level input) | n/a | no (learned) | n/a | no | n/a | yes | yes | yes |
| Multiresolution DG | n/a | n/a | no | yes | yes | n/a | n/a | yes | yes | n/a |

No row other than the first has "yes" in all of columns 1 to 8.

---

## 4. The wider field, by cluster

One paragraph per cluster with the works a referee is most likely to name. Full entries, quotes, test details,
code links and BibTeX for every work are in the `survey/` files. Reading status is R2 unless marked.

### 4.1 Global nonlinear-manifold ROMs (SURVEY-A, sections A and C)
- **Lee & Carlberg 2020** (JCP 404:108973). Manifold Galerkin: latent velocity = least-squares projection of the
  full right-hand side on the decoder tangent space (their eq. 3.8). **Our 10 x 10 leaf solve is this formula
  applied per element in an L2 inner product.** Global convolutional decoder, fixed grid; tests vary scalar
  parameters with a fixed initial condition. No code referenced.
- **Kim, Choi, Widemann, Zohdi 2022** (NM-ROM, JCP 451:110841). Global shallow masked decoder with hyper-reduction;
  1D and 2D Burgers; the only parameter is the amplitude of one initial bump (trained at 4 amplitudes, tested at a
  fifth). Code https://github.com/LLNL/NM-ROM (MIT, `e53a32ca6a20`). In our own benchmark this code "fails on
  unseen initial fields" (`docs/COMPARISON.md`; baselines repository `nmrom_ae/DIAGNOSIS.md`).
- **CROM, Chen et al. ICLR 2023** (arXiv 2206.02607). Coordinate decoder `g(x, q)` with one global latent; each
  step: evaluate at a few points, step the PDE there, invert the network by Gauss-Newton. "The time integration
  itself uses the original PDE". Claims "dynamically adaptive resolutions", meaning the integration samples
  change while the representation stays. Their stated limit: it "does not generalize to arbitrary unseen
  scenarios" (section 6). Tests use one initial condition or scalar parameters. Code: two repositories, **no
  licence**.
- **SNF-ROM, Puri et al. 2025** (JCP 532:113957). Smooth neural-field decoder, Galerkin projection by automatic
  differentiation; includes 2D viscous Burgers at viscosity 0.001; scalar parameters only. Code
  https://github.com/CMU-CBML/NeuralROMs.jl (MIT).
- **CoLoRA, Berman & Peherstorfer 2024** (arXiv 2402.14646; venue not verified). Pretrained coordinate network
  whose few low-rank coefficients are the online latents, set by a hypernetwork or evolved by Neural Galerkin.
  Our decoder recipe (hypernetwork + few latents + tangent projection) at global scale. 2D Burgers with viscosity
  as the parameter. Code without licence.

### 4.2 Neural Galerkin and evolutional networks (SURVEY-A, section D)
- **Du & Zaki 2021** (EDNN, Phys. Rev. E 104:045303), **Anderson & Farazmand 2022** (SISC 44:A176),
  **Bruna, Peherstorfer, Vanden-Eijnden 2024** (Neural Galerkin, JCP 496:112588): network parameters evolved by
  projecting the equation on the tangent space (Dirac-Frenkel); no training data; one global network; each new
  initial field needs a fit. Neural Galerkin states the system as `M(theta) theta' = F(theta)` with the tangent
  vectors as test functions; **our leaf system is exactly this with `theta = (z, a, s)`**. Code
  https://github.com/pehersto/ng (GPL-3.0, `d6cf79a3ed21`).
- **Berman & Peherstorfer 2023** (randomized sparse Neural Galerkin, NeurIPS; arXiv 2310.04867): updates a random
  subset of parameters per step; 1D viscous Burgers at 1e-3. Code https://github.com/julesberman/RSNG (MIT).
- **Finzi et al. 2023** (Neural IVP, ICLR): documents ill-conditioning of these solves. Our damping
  (`damp`, `sfloor`) and the "latent overshoot when a front enters a flat leaf" failure are the same issue.
- **Kim & Zaki 2025** (Multi-EDNN): section 2.4.
- **MAD-NG, Li et al. 2025** (arXiv 2512.21633): a latent code per initial condition plus Neural Galerkin; unseen
  initial conditions need fine-tuning.
- **INSR, Chen et al. ICML 2023**: each time step is an optimisation of the network weights; "slower to compute
  than traditional representations" (abstract).
- Classical ancestor a numerical analyst may raise: **moving finite elements** (Miller & Miller 1981; **R3, from
  memory**): node positions and amplitudes evolve by minimising the residual over their time derivatives, which
  is a tangent-space projection on a nonlinear parametrisation, designed for steep fronts, and known to need
  regularisation when the tangent vectors degenerate.

### 4.3 Adaptive refinement of reduced spaces (SURVEY-B, sections 1 to 3)
- **Carlberg 2015** (IJNME 102:1192, arXiv 1404.0442): splits basis vectors online along a tree built offline by
  k-means over the unknowns, chosen by a dual-weighted residual indicator; the fully split model equals the full
  model; coarsening is a periodic reset. **Etter & Carlberg 2020** (CMAME 364:112931): general refinement trees
  plus online compression. Both: one global linear basis, an algebraic (not spatial) tree, a global implicit
  solve; neither shows a wall-time gain. Tests: 1D inviscid Burgers with fixed initial condition (Carlberg);
  FitzHugh-Nagumo and a circuit (Etter & Carlberg).
- **Reduced models with adaptive-mesh snapshots**: Ullmann, Rotkvic, Lang 2016 (JCP 325:244; includes 2D Burgers
  at viscosity 0.001 with a scalar amplitude of the initial field, reproductive test); Gräßle & Hinze 2018;
  Gräßle, Hinze, Lang, Ullmann 2019; Little & Farhat 2024 (R3); Yano 2019 and Sleeman & Yano 2022 (DG reduced
  basis with mesh adaptation offline). **In all of these the mesh adapts offline, in the snapshots; the online
  reduced model has no mesh.** "Graf et al." in the brief was not found; the name most likely refers to Gräßle.
- **Krah et al. 2022**: POD of data on 2:1-balanced wavelet-adaptive block grids; data analysis, not a solver.
- Nothing found: a projection ROM on a quadtree with online refinement; an h-adaptive nonlinear-manifold ROM.

### 4.4 Local, dictionary and online-adaptive bases (SURVEY-B, section 4)
Amsallem, Zahr, Farhat 2012 (local bases in state space; R3); Peherstorfer 2020 (AADEIM: one global basis
updated every step from sparse full-model samples, no offline phase; Burgers-type transport tests); Abgrall,
Amsallem, Crisovan 2016 (dictionaries); Huang & Duraisamy 2023; Mohaghegh & Huang 2026. All are spatially global
bases that change in time or with the state. They are the relevant competitors for "handles a new initial field
without training on it" (AADEIM and Zucatti & Zahr need no training at all), not for the local construction.

### 4.5 Component and reduced-basis-element methods (SURVEY-B, section 5a)
- **Maday & Rønquist 2002, 2004** (R3): "reference domains are actually 'filled' with reduced basis functional
  spaces that are mapped to each subdomain together with the geometry". **Reusing one local reduced space in
  subdomains of different size and shape is the founding idea of the reduced basis element method.** Our `c`
  input is the nonlinear-decoder counterpart of a geometric parameter of an archetype component.
- Huynh, Knezevic, Patera 2013 (R3); **Antonietti, Pacciarini, Quarteroni 2016** (DG-coupled local reduced spaces,
  elliptic; R3); Smetana & Taddei 2023; Iollo, Sambataro, Taddei 2023; **Ebrahimi & Yano 2024, 2026** (online,
  component-wise choice among several reduced fidelities by an error indicator; steady); Ohlberger & Schindler
  2015 (DG-coupled local reduced spaces with online local enrichment; elliptic).
- All linear, steady or elliptic, fixed decompositions. None shares a space across the levels of a refinement
  hierarchy or treats a time-dependent advection-dominated problem.

### 4.6 Full-order and reduced regions in one run (SURVEY-B, section 5b)
- **DGDD** (section 2.3): static partition, DG fluxes.
- **Zucatti & Zahr 2023** (IJNMF 96:189): no training; the cells where the full model is solved are re-chosen
  every step by a reconstruction-error criterion and follow the shock (Sod, 2D implosion); the reduced part is a
  global on-the-fly POD; needs periodic full solves and filtering; speed-ups up to about 5.
- **Mondal, Tezaur, Gruber 2026** (arXiv 2609.17837): two-way switching of subdomains between full and reduced
  models during a transient, chosen by a reinforcement-learning policy, tested on withheld initial conditions; two
  or three fixed subdomains; Schwarz coupling. Its introduction says "The idea of dynamically switching between
  ROMs and FOMs online ... is relatively new, but has been explored in several previous works."
- Earlier: Lucia, King, Beran 2002-03 and LeGresley & Alonso 2003 ("dynamic domain decomposition"; both **R3**);
  Kerfriden et al. 2013, Radermacher & Reese 2014, Corigliano et al. 2015 (solids, mostly one-way); Gao & Zahr
  2023 (indicator-driven growth of a full-order region, steady); whole-domain switching in time (Feng, Fu, Wang
  2021; Riffaud 2025, R3); static Schwarz coupling (Barnett, Tezaur, Mota 2022; Wentland et al. 2025, which
  includes 2D viscous Burgers).
- **Consequence:** "regions switch between a full-order and a reduced representation during a transient" is not
  new. What was not found: switching per element, in both directions, from a sensor on the current state alone
  (no full solve, no learned policy), on an adaptive tree, with a shared local space.

### 4.7 Networks inside DG or finite-element spaces (SURVEY-C)
- **Franck, Michel-Dansac, Navoret 2024** (JCP 512:113144): the modal DG basis of each cell is enriched with a
  prior from one parametric PINN trained offline; explicit SSP Runge-Kutta DG; standard fluxes; error analysis
  after Yuan & Shu. **A trained network inside a DG basis for time-dependent conservation laws exists.** The
  space stays linear, the prior is a function of global position and physical parameters approximating a steady
  state, there are no per-element latents. Code https://github.com/Victor-MichelDansac/DG-PINNs (MIT).
- **Sun, Dong, Wang 2024** (local randomized neural networks with DG) and **Sun & Wang 2025** (the KdV and
  Burgers follow-up, CNSNS 150:108957): random-feature networks per space-time subdomain, glued by interior
  penalty, solved by one space-time least-squares problem; the follow-up treats **2D viscous Burgers at 0.1 and
  0.01 with residual-driven refinement of the decomposition**. Linear in the unknowns, nothing trained, one
  manufactured travelling front.
- **DGNN** (Chen, Xu, Ni, Zeng 2025, arXiv 2503.10021): one network per element trained on a DG weak-form loss;
  a PINN-style solver, not time-marched. hp-VPINN (Kharazmi et al. 2021), cPINN/XPINN (Jagtap et al. 2020),
  FBPINN (Moseley et al. 2023): domain-decomposed PINNs trained per problem.
- **Network-defined or network-enriched finite-element spaces**: Galerkin neural networks (Ainsworth & Dong 2021),
  partition-of-unity networks (Lee et al. 2021), HiDeNN, hybrid FEM-NN, learned Whitney forms; multiscale FEM
  with learned basis functions (Wang, Cheung, Leung, Chung, Efendiev, Wheeler 2020 and related). Spaces are
  linear once built; elliptic or steady in the main.
- **Classical non-polynomial DG**: **Yuan & Shu 2006** (JCP 218:295; R3, abstract): DG with exponential or
  trigonometric local spaces, stability and error estimates, better constants when the space fits the solution.
  **Lin, Lu, Ying, E 2012** (JCP 231:2140; R3): per-element bases from local eigenproblems glued by interior
  penalty. These are the references behind "a decoder leaf is only a non-polynomial DG space". They are linear
  spaces chosen or computed for one problem.
- **Front enrichment and shock tracking** (Zahr & Persson 2018; Shi, Persson, Zahr 2022; moving DG with interface
  conditions; extended DG): geometry unknowns solved together with the solution. **Beck et al. 2020** locate a
  shock inside a DG element with a network and name "enriched basis functions" as a possible use; not done there.
- **Learned discretisations and closures**: Bar-Sinai et al. 2019 (R3, abstract: one network, trained offline on
  high-resolution data, gives local state-dependent stencil coefficients in a conservative finite-volume method;
  1D Burgers, KdV, Kuramoto-Sivashinsky; the conceptual precedent for "train a small local model once, use it in
  every cell of a conservative solver"; how far its tests go beyond the training initial conditions was not
  checked in the text); Kochkov et al. 2021;
  learned indicators and viscosity in DG (Ray & Hesthaven 2018; Discacciati, Hesthaven, Ray 2020); learned
  corrections for low-order DG (de Lara & Ferrer). None represents the sub-cell solution by evolving latents.

### 4.8 Multiresolution and adaptive DG: the classical neighbours of the polynomial tree (SURVEY-D, part 1)
- Alpert, Beylkin, Gines, Vozovoi 2002 (adaptive solution in multiwavelet bases, including Burgers);
  **Hovhannisyan, Müller, Schäfer 2014** and **Gerhard & Müller 2016** (adaptive multiresolution DG: thresholding
  of multiwavelet details drives refinement and coarsening, a prediction step refines ahead of moving features,
  the adaptive solution keeps the accuracy of the uniform reference scheme); Vuik & Ryan 2014; Huang & Cheng 2020
  and Tao et al. 2022 (adaptive multiresolution DG with sparse grids).
- **Persson & Peraire 2006**: the sensor from the energy in the highest modes. **Our polynomial sensor is this
  sensor** and must be cited to it. Mortar or fine-face fluxes at non-conforming faces (Kopriva 1996); 2:1-balanced
  forests of trees (p4est, Burstedde et al. 2011); Trixi.jl; Basilisk and Gerris (Popinet).
- **Every ingredient of the polynomial tree is standard**: 2:1 balance, flux on the fine face, exact prolongation,
  L2 restriction, modal sensor, buffer ahead of fronts. `docs/METHOD.md` already says so. No novelty claim may
  rest on any of them.

### 4.9 Shared local decoders and trees in neural representations (SURVEY-D, part 2)
- **Local Implicit Grids** (Jiang et al. 2020; venue not verified): a decoder trained as an autoencoder on crops,
  then frozen and used with one latent per grid cell, fitted at test time, on unseen scenes. This is the direct
  ancestor of our training recipe (train on patches, tile, fit latents). One scale, static geometry.
- **ACORN** (Martel et al. 2021; venue not verified): one network for all blocks of an adaptive quadtree
  "regardless of position or scale", with the block's position and level as input, and split/merge during the
  fit. It over-fits one signal and conditions on absolute position, so it is not a reusable prior. **Note:** NGLOD
  (Takikawa et al. 2021) uses a separate small network per level of detail, not one network across levels.
- For PDE data: MeshfreeFlowNet; CoAE-MLSim and its transient version (shared subdomain autoencoders with learned
  iterations or learned latent time stepping; R3); neural implicit flow; DINo. All use learned dynamics or
  representation only.
- Learned mesh adaptation: reinforcement learning for refinement (Yang et al. 2021; Foucart et al. 2022); WAMRViT
  (section 2.8).
- Nothing found: an octree or quadtree autoencoder ROM; a DG method with per-element latents and a shared trained
  decoder; a decoder conditioned on a non-dimensional cell size such as `log2(viscosity / width)` (scale
  conditioning exists only as a level index).

---

## 5. What the search could not settle

- Papers not obtained in full and important enough to read before submission: **Yuan & Shu 2006**;
  **Maday & Rønquist 2004**; **Antonietti et al. 2016**; **Miller & Miller 1981**; Lucia et al. and LeGresley &
  Alonso; Riffaud 2025; Little & Farhat 2024; **Patch LegONet** (full text).
- Sections 2 to 6 of Diaz et al. 2024 and appendices C and D of Kim & Choi 2026 were not read.
- A possible relative not searched: rank-adaptive dynamical low-rank approximation, where the part of the
  right-hand side normal to the tangent space drives adaptation. Our split indicator `eta` is that quantity for a
  decoder leaf. Stated from memory, **not verified**; search before claiming `eta` as new.
- The DD-FEM overview that Kim & Choi cite (Choi et al. 2026) was not looked up; it may list more members of the
  family.
- Late-2026 preprints move fast (two of the closest works are from October and November 2026). Repeat the
  search for "shared decoder", "bottom-up NM-ROM", "latent element" and "adaptive" immediately before submission.
