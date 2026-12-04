<!-- Source material for PRIOR-WORK.md. Cluster: adaptive, local, component-based and hybrid full/reduced-order models. -->

> **Provenance and reading depth (read this first).** This file is the unedited report of a delegated literature
> search run on 2026-12-04 for the positioning task (one searcher per cluster; PDFs were downloaded and converted to
> text, then read as stated in each entry's "Read" field). It is kept as source material. **"Full text" in these
> entries usually means targeted reading of the named sections, not a cover-to-cover read**; anything marked
> "abstract only", "metadata only", "from prior knowledge" or "unverified" must be read before it is characterised in
> print. The PDFs were in a session scratch folder and are not kept. "Our method" in these entries is the searcher's
> paraphrase of the brief; the checked description of the method is in PRIOR-WORK.md section 1. Where this file and
> PRIOR-WORK.md disagree, PRIOR-WORK.md is the reviewed statement.

**Scope and reading depth.** No paper was read cover to cover. "Full text" below means I downloaded the PDF and read the abstract, introduction, the method sections named, and the experiment set-up by targeted reading. "Abstract only" means the abstract came from a publisher or index record (Crossref, OpenAlex, Semantic Scholar). Bibliographic fields were checked against Crossref or the arXiv API unless flagged. PDFs and text dumps are in a session scratch folder (not kept).

# A. Findings that constrain what can be claimed

1. **"A DG scheme where some cells carry polynomials and others carry a learned reduced space, coupled only through numerical fluxes, explicit RK" is not new.** Riffaud, Bergmann, Farhat, Grimberg, Iollo (JCP 2021, DGDD) do exactly this with POD modes on macro-cells.
   - Abstract: "couples subdomains of high-fidelity polynomial approximation to regions of low-dimensional resolution… The coupling… is then performed in a straightforward manner through numerical fluxes at discrete cell boundaries."
   - Their partition is static (§4.1): "the partitioning is based in this work on a priori knowledge of the solution."
   - Their conclusion (§6) names our switching mechanism as future work: "the decomposition of the domain can be made based on an error indicator… instead of using an a priori decomposition. Another perspective could be to derive some sort of element-wise error model to switch from low-fidelity to high-fidelity."
   - This is the single most important paper to cite and differentiate from.

2. **"Regions switch dynamically between full-order and reduced representations during a transient" is not new in general.**
   - Zucatti & Zahr (IJNMF 2023): cell-wise full-model region re-selected every step by a reconstruction-error criterion, on moving shocks (Sod, 2D implosion).
   - Mondal, Tezaur, Gruber (arXiv 2609.17837, 2026): two-way FOM↔ROM switching per subdomain during a transient, tested on unseen initial conditions; the selector is a learned RL policy, not an error indicator.
   - LeGresley & Alonso (AIAA 2003-250): "dynamic domain decomposition" for POD with shock movement.
   - Kerfriden et al. (CMAME 2013), Radermacher & Reese (2014), Corigliano et al. (2015): solid mechanics, mostly one-way ROM→FOM.
   - Gao & Zahr (arXiv 2310.05379): indicator-driven growth of a local-FE region inside a global ROM, steady problems only.
   - Whole-domain temporal switching by an error estimator: Feng, Fu, Wang (JSC 2021); Riffaud (JCP 2025).
   - A safe claim must be narrower: element-wise, two-way, driven by a sensor on the solver's own state with no full-model solve or learned policy, on an adaptive tree, with a shared nonlinear local space.

3. **"One trained decoder shared by all subdomains, trained on small-domain data, deployed on unseen initial conditions for 2D time-dependent viscous Burgers" is not new.** Zanardi, Diaz, Chung, Panesi, Choi (arXiv 2412.00507, NeurIPS 2024 ML4PS workshop) do this at ν = 10⁻³.
   - §4: "we constructed three distinct autoencoders: one for the interior states g_i^Ω = g^Ω ∀ i ∈ S^Ω, and two others for the vertical and horizontal ports."
   - Trained on 2×2 subdomains, deployed on 10×10 with randomly sampled initial conditions.
   - Differences from us: all subdomains are the same size (no size conditioning, no levels), no adaptivity, no FOM/ROM switching, backward Euler with a global constrained least-squares (SQP) solve, grid-based sparse autoencoders, and a one-amplitude-per-subdomain sinusoidal initial-condition family.

4. **"The same local reduced space reused across differently sized cells" is the founding idea of the reduced basis element method.** Maday & Rønquist (SISC 2004, abstract): "reference domains are actually 'filled' with reduced basis functional spaces that are mapped to each subdomain together with the geometry." SCRBE (Huynh, Knezevic, Patera) and Ebrahimi & Yano use archetype components with geometric parameters.
   - Our feature c = log2(ν/h) is the nonlinear-decoder analogue of a geometric parameter of an archetype component.
   - What I did not find: one space shared across the levels of an adaptive refinement hierarchy with online split/merge, or any such reuse for a time-dependent advection-dominated problem.

5. **"Split/merge of reduced spaces" exists algebraically.** Carlberg (2015) splits basis vectors along an offline k-means tree; Etter & Carlberg (2020) add online compression. Neither splits spatial cells that carry a reduced space, and neither demonstrates a wall-time gain: Carlberg §6 defers savings to future hyper-reduction, and Etter & Carlberg leave hyper-reduction to future work. Their fully refined limit equals the FOM, which is the same fail-safe logic as our polynomial fallback.

6. **Searches that returned no hit** (arXiv API and web): a projection ROM on a quadtree/octree with online refinement; an h-adaptive nonlinear-manifold ROM; a local nonlinear decoder conditioned on cell size or shared across levels; a DG method whose element-local trial space is a hypernetwork-conditioned decoder evolved by tangent-space projection. Absence from my searches is not proof of absence.

# B. Reports by cluster

## 1–2. Online refinement of reduced spaces

### B1. Carlberg 2015
- **Citation:** K. Carlberg, "Adaptive h-refinement for reduced-order models," Int. J. Numer. Methods Eng. 102(5):1192–1210, 2015 (online 2014). DOI 10.1002/nme.4800. arXiv:1404.0442. https://arxiv.org/abs/1404.0442
- **Read:** full text (abstract, §1–3, §5 algorithm, §6 experiments, conclusions).
- **What it does:**
  - Enriches a POD basis online by splitting a basis vector into several vectors with disjoint support in the state index set.
  - The splitting tree is built offline by recursive k-means on snapshot data.
  - Vectors to split are chosen by a dual-weighted-residual indicator for an output.
  - A fully split basis reproduces the FOM (Theorem 2).
  - Coarsening is a periodic reset to the original basis every n_reset steps.
- **Overlap:** tree-structured online refinement of a reduced space with the FOM as the fully refined limit; indicator-driven; shock-tracking motivation. Abstract: "enriches the reduced-basis space online by 'splitting' a given basis vector into several vectors with disjoint support… a completely refined reduced-order model is mathematically equivalent to the original full-order model."
- **Difference:** the tree is over degrees of freedom of a fixed mesh, not spatial cells. The refined space is a linear subspace of one global basis, with no local decoder and no reuse across cells. An adjoint solve drives it. The global implicit ROM solve remains. Coarsening is reset-only; the conclusions list "a more sophisticated adaptive coarsening technique" as future work.
- **Tests:** 1D parameterized inviscid Burgers, n = 250, moving shock outside the span of the training basis. Parameters are boundary and source values; the initial condition is fixed. No mesh adaptivity. No wall-time saving shown.
- **Code:** none found.
```bibtex
@article{carlberg2015hrefinement, author={Carlberg, Kevin}, title={Adaptive h-refinement for reduced-order models}, journal={International Journal for Numerical Methods in Engineering}, volume={102}, number={5}, pages={1192--1210}, year={2015}, doi={10.1002/nme.4800}, eprint={1404.0442}, archivePrefix={arXiv}}
```

### B2. Etter & Carlberg 2020
- **Citation:** P. A. Etter, K. T. Carlberg, "Online adaptive basis refinement and compression for reduced-order models via vector-space sieving," Comput. Methods Appl. Mech. Eng. 364:112931, 2020. DOI 10.1016/j.cma.2020.112931. arXiv:1902.10659.
- **Read:** full text (abstract, §1–2, §3 framework, §4 schema, §7 compression overview, §9 experiments, §10).
- **What it does:**
  - Generalises B1 so that refinement can use any orthogonal leaf basis (for example DCT), not only the Kronecker basis.
  - Formalises refinement as a tree of orthogonal subspace decompositions with "frontiers".
  - Adds online compression by a metric-corrected POD whose cost does not scale with the FOM dimension.
  - Proves monotone convergence to the FOM.
- **Overlap:** split and merge of a reduced space online with a FOM-equivalent limit. Abstract: "the combination of basis enrichment and compression enables the basis to adapt online while controlling its dimension."
- **Difference:** the refinement is algebraic and global. Compression is a POD of recent coordinates, not a spatial merge with conservative transfer. There is no local nonlinear space, no element switching, no mesh. Hyper-reduction is "not explicitly consider[ed]".
- **Tests:** FitzHugh–Nagumo and a nonlinear transmission-line model (§9), both time-dependent, neither advection-dominated. No unseen-initial-condition study. No mesh adaptivity.
- **Code:** none found.
```bibtex
@article{etter2020sieving, author={Etter, Philip A. and Carlberg, Kevin T.}, title={Online adaptive basis refinement and compression for reduced-order models via vector-space sieving}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={364}, pages={112931}, year={2020}, doi={10.1016/j.cma.2020.112931}, eprint={1902.10659}, archivePrefix={arXiv}}
```

## 3. ROMs and adaptively refined meshes

### B3. Gräßle & Hinze 2018
- **Citation:** C. Gräßle, M. Hinze, "POD reduced-order modeling for evolution equations utilizing arbitrary finite element discretizations," Adv. Comput. Math. 44(6):1941–1978, 2018. DOI 10.1007/s10444-018-9620-x. arXiv:1701.05054.
- **Read:** full text (abstract, intro, examples, numerical section headings).
- **What it does:** builds POD from snapshots living in different FE spaces through the snapshot Gramian computed in a common Hilbert space, with no interpolation to a common mesh. Gives an error analysis splitting space, time and POD errors.
- **Overlap:** combines spatial adaptivity with model reduction. **Difference:** adaptivity is offline, in snapshot generation only. The online ROM is a global linear POD-Galerkin with no mesh, no online refinement, no local spaces.
- **Tests:** Cahn–Hilliard with h-adapted hierarchical meshes; linear heat equation on nested and non-nested grids. Not advection-dominated in the hyperbolic sense. No unseen-initial-condition test found. Mesh adaptivity in snapshots only.
- **Code:** none stated; acknowledges in-house C++ libraries.
```bibtex
@article{graessle2018pod, author={Gr{\"a}{\ss}le, Carmen and Hinze, Michael}, title={{POD} reduced-order modeling for evolution equations utilizing arbitrary finite element discretizations}, journal={Advances in Computational Mathematics}, volume={44}, number={6}, pages={1941--1978}, year={2018}, doi={10.1007/s10444-018-9620-x}, eprint={1701.05054}, archivePrefix={arXiv}}
```

### B4. Ullmann, Rotkvic, Lang 2016
- **Citation:** S. Ullmann, M. Rotkvic, J. Lang, "POD-Galerkin reduced-order modeling with adaptive finite element snapshots," J. Comput. Phys. 325:244–258, 2016. DOI 10.1016/j.jcp.2016.08.018. arXiv:1603.00668.
- **Read:** full text (abstract, §2 overview, §5 Burgers example in full, conclusions).
- **What it does:** POD-Galerkin when each snapshot is on its own adapted mesh, using the overlay (common refinement) of nested meshes without interpolation. Analyses the loss of Galerkin orthogonality; the ROM error stagnates at the FE discretisation error level.
- **Overlap:** same PDE family and regime. §5.1 is a 2D scalar viscous Burgers equation, ν = 0.001, with "a parametrized initial condition" u(0,x,μ) = μ·u0(x), using adaptive meshes.
- **Difference:** adaptivity is offline only; the ROM is global linear POD with an R³ tensor. The initial condition varies only through a scalar amplitude. The reported results measure "how well the reduced-order models are able to reproduce the snapshots" (§5.4), so the test is reproductive.
- **Tests:** time-dependent advection-dominated: yes. Unseen initial conditions: no. Mesh adaptivity: snapshots only.
- **Code:** none found.
```bibtex
@article{ullmann2016adaptive, author={Ullmann, Sebastian and Rotkvic, Marko and Lang, Jens}, title={{POD-Galerkin} reduced-order modeling with adaptive finite element snapshots}, journal={Journal of Computational Physics}, volume={325}, pages={244--258}, year={2016}, doi={10.1016/j.jcp.2016.08.018}, eprint={1603.00668}, archivePrefix={arXiv}}
```

### B5. Gräßle, Hinze, Lang, Ullmann 2019
- **Citation:** "POD model order reduction with space-adapted snapshots for incompressible flows," Adv. Comput. Math. 45(5–6):2401–2428, 2019. DOI 10.1007/s10444-019-09716-7. arXiv:1810.03892.
- **Read:** full text (abstract, intro, numerical set-up).
- **What it does:** two stable POD-Galerkin formulations for Navier–Stokes with space-adapted snapshots: a weakly divergence-free projection onto a reference space, or supremizer enrichment.
- **Overlap/difference:** as B3/B4; offline adaptivity only. Their own literature paragraph contrasts "offline adaptive strategies" with the "online adaptive method… based on a splitting of the reduced basis vectors" (Carlberg), which supports the statement that online spatial adaptivity inside a ROM was open in this line of work.
- **Tests:** regularised lid-driven cavity, unsteady. No unseen-initial-condition test.
- **Code:** none found.
```bibtex
@article{graessle2019spaceadapted, author={Gr{\"a}{\ss}le, Carmen and Hinze, Michael and Lang, Jens and Ullmann, Sebastian}, title={{POD} model order reduction with space-adapted snapshots for incompressible flows}, journal={Advances in Computational Mathematics}, volume={45}, number={5-6}, pages={2401--2428}, year={2019}, doi={10.1007/s10444-019-09716-7}, eprint={1810.03892}, archivePrefix={arXiv}}
```

### B6. "Graf et al." — not found; closest is Little & Farhat 2024
- No paper by an author "Graf" on ROMs with AMR snapshots turned up in arXiv API, Crossref or web searches. The name most likely refers to **Gräßle** (B3, B5). The Farhat-group AMR paper is:
- **Citation:** C. Little, C. Farhat, "Projection-Based Dimensional Reduction of Adaptively Refined Nonlinear Models," Commun. Appl. Math. Comput. 6(3):1779–1800, 2024. DOI 10.1007/s42967-023-00308-3.
- **Read:** abstract only (publisher mirror at journal.hep.com.cn; Springer full text not obtained).
- **What it does (abstract):** a PMOR framework for nonlinear problems with AMR. It proposes "an analytical algorithm for computing a pseudo-meshless inner product between adapted solution snapshots for the purpose of clustering and PMOR", uses ECSW hyper-reduction, and "capitalizes on the concept of state-local reduced-order bases to make the most of the notion of a supermesh".
- **Overlap:** AMR plus local (state-space-clustered) reduced bases. **Difference (from the abstract):** bases are local in state space, not in physical space, and live on a supermesh. No per-cell reduced space, no FOM/ROM switching. I could not confirm whether the mesh adapts during the online ROM run.
- **Tests:** "CFD applications grounded in AMR" with wall-clock speedups; details not verified.
- **Caution:** a summariser reading the hep.com.cn page reported a retraction. I checked: the retraction wording is site boilerplate that appears on unrelated article pages, and Crossref lists no update or retraction for this DOI. Treat the paper as not retracted, but confirm on the Springer page before citing.
- **Code:** unknown.
```bibtex
@article{little2024amr, author={Little, Clayton and Farhat, Charbel}, title={Projection-Based Dimensional Reduction of Adaptively Refined Nonlinear Models}, journal={Communications on Applied Mathematics and Computation}, volume={6}, number={3}, pages={1779--1800}, year={2024}, doi={10.1007/s42967-023-00308-3}}
```

### B7. Yano 2019 (DG-RB-EQP)
- **Citation:** M. Yano, "Discontinuous Galerkin reduced basis empirical quadrature procedure for model reduction of parametrized nonlinear conservation laws," Adv. Comput. Math. 45(5–6):2287–2320, 2019. DOI 10.1007/s10444-019-09710-z. Author PDF: https://arrow.utias.utoronto.ca/~myano/papers/yano_2019_dgrbeqp.pdf
- **Read:** full text (author PDF: abstract, intro, §3 headings).
- **What it does:** a global RB built on a DG discretisation, hyper-reduced by an element-wise empirical quadrature that preserves energy stability. Greedy construction of the RB and the quadrature rule, with quantitative control of the hyper-reduction error.
- **Overlap:** a reduced model built inside a DG residual with element-wise treatment. **Difference:** global linear RB on a fixed mesh; "steady hyperbolic and convection-dominated conservation laws"; no local spaces, no switching, no online adaptivity.
- **Tests:** steady compressible Euler and Navier–Stokes aerodynamics. Not time-dependent. No initial-condition generalisation.
- **Code:** none found.
```bibtex
@article{yano2019dgrbeqp, author={Yano, Masayuki}, title={Discontinuous {Galerkin} reduced basis empirical quadrature procedure for model reduction of parametrized nonlinear conservation laws}, journal={Advances in Computational Mathematics}, volume={45}, number={5-6}, pages={2287--2320}, year={2019}, doi={10.1007/s10444-019-09710-z}}
```

### B8. Yano 2020 and Sleeman & Yano 2022 (goal-oriented, adaptive mesh in training)
- **Citations:**
  - M. Yano, "Goal-oriented model reduction of parametrized nonlinear partial differential equations: Application to aerodynamics," IJNME 121(23):5200–5226, 2020, DOI 10.1002/nme.6395. Abstract only.
  - M. K. Sleeman, M. Yano, "Goal-oriented model reduction for parametrized time-dependent nonlinear partial differential equations," CMAME 388:114206, 2022, DOI 10.1016/j.cma.2021.114206. Author PDF `sleeman_yano_2021_unsteady_eqp.pdf` on the same site; abstract and intro read.
- **What they do:** DG + RB + EQP with DWR output error estimates for FE, RB and hyper-reduction errors. Sleeman & Yano: "In the offline stage, the RBs and RQs, as well as the finite element mesh, are simultaneously constructed using a POD-greedy algorithm."
- **Overlap:** simultaneous mesh and model adaptation, DG, error-estimate-driven. **Difference:** all adaptation is offline (training). The online model is a fixed global linear RB with fixed quadrature. No online switching.
- **Tests:** Sleeman & Yano: unsteady lid-driven cavity and NACA0012, scalar parameters, "predictive settings" in parameter. No unseen-initial-condition study.
- **Code:** none found.
- **Related, abstract only:** E. Du, M. Sleeman, M. Yano, AIAA 2021-2716, DOI 10.2514/6.2021-2716 (same ingredients, four aerodynamic cases).
```bibtex
@article{yano2020goal, author={Yano, Masayuki}, title={Goal-oriented model reduction of parametrized nonlinear partial differential equations: Application to aerodynamics}, journal={International Journal for Numerical Methods in Engineering}, volume={121}, number={23}, pages={5200--5226}, year={2020}, doi={10.1002/nme.6395}}
@article{sleeman2022goal, author={Sleeman, Michael K. and Yano, Masayuki}, title={Goal-oriented model reduction for parametrized time-dependent nonlinear partial differential equations}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={388}, pages={114206}, year={2022}, doi={10.1016/j.cma.2021.114206}}
```

### B9. Krah, Engels, Schneider, Reiss 2022 (wavelet-adaptive POD)
- **Citation:** "Wavelet adaptive proper orthogonal decomposition for large-scale flow data," Adv. Comput. Math. 48(2):10, 2022. DOI 10.1007/s10444-021-09922-2. arXiv:2011.05016.
- **Read:** full text (abstract, intro, §2.1–2.2 block-based grid).
- **What it does:** computes POD on data stored on wavelet-adaptive block-structured grids, i.e. tree-organised blocks with at most one level difference between neighbours (the same 2:1 structure we use). Balances wavelet compression error against POD truncation error.
- **Overlap:** a 2:1-balanced tree/block grid combined with POD modes. **Difference:** this is data compression and analysis, not a dynamical ROM. Modes are global, there is no projection of dynamics, no local reduced space, no switching.
- **Tests:** synthetic case, 2D cylinder wake, 3D flapping insect. Not a predictive ROM.
- **Code:** WABBIT, https://github.com/adaptive-cfd/WABBIT, GPL-3.0.
```bibtex
@article{krah2022wpod, author={Krah, Philipp and Engels, Thomas and Schneider, Kai and Reiss, Julius}, title={Wavelet adaptive proper orthogonal decomposition for large-scale flow data}, journal={Advances in Computational Mathematics}, volume={48}, number={2}, pages={10}, year={2022}, doi={10.1007/s10444-021-09922-2}, eprint={2011.05016}, archivePrefix={arXiv}}
```

### B10. Other mesh-adaptivity + ROM works
- **Fang, Pain, Navon, Piggott, Gorman, Allison, Goddard,** "Reduced-order modelling of an adaptive mesh ocean model," IJNMF 59(8):827–851, 2009 (online 2008), DOI 10.1002/fld.1841. Abstract only. Global POD for an unstructured adaptive-mesh ocean model; offline adaptivity in snapshots. No local spaces, no switching.
- **Baiges, Codina, Castañar, Castillo,** "A finite element reduced-order model based on adaptive mesh refinement and artificial neural networks," IJNME 121(4):588–601, 2020 (online 2019), DOI 10.1002/nme.6235. Abstract only. A coarse-mesh FE model plus an ANN correction forcing term trained against an adaptively refined fine solution. Not a projection ROM with local reduced spaces. A search snippet attributes octree-based refinement to this paper; I did not verify that.
- **Gao & Zahr,** "An adaptive model reduction method leveraging locally supported basis functions," arXiv:2310.05379 (2023; journal status not verified). Full text read (abstract, §4.2–4.4, §5 headings).
  - Method: a trial space equal to global data-driven modes plus local FE functions on a sub-region. A DWR estimate localised to elements and patches drives online adaptation by h-refining the local region or enlarging it (§4.4).
  - Overlap: indicator-driven online conversion of ROM-only regions into full-order regions.
  - Difference: continuous Galerkin, steady problems (Poisson, backward-facing step), one-directional growth, adjoint-based, global solve, linear global modes. A search-result excerpt, which I did not locate in my own read, has the authors noting that extension to DG for convection-dominated problems remains open.
- **Barral, Taddei, Tifouti,** "Registration-based model reduction of parameterized PDEs with spatio-parameter adaptivity," JCP 499:112727, 2024, DOI 10.1016/j.jcp.2023.112727, arXiv:2308.01773. Downloaded but not read; indexed by title only. Mesh adaptation appears to be offline.
- **Yano,** "A reduced basis method for coercive equations with an exact solution certificate and spatio-parameter adaptivity," SISC 40(1):A388–A420, 2018, DOI 10.1137/16M1071341. Title only via Crossref; cited in B5 as simultaneous FE/RB refinement. Elliptic.
- **Ali, Steih, Urban,** "Reduced Basis Methods Based Upon Adaptive Snapshot Computations," arXiv:1407.1708. Title only (wavelet-adaptive snapshots, offline).
```bibtex
@article{fang2009adaptive, author={Fang, F. and Pain, C. C. and Navon, I. M. and Piggott, M. D. and Gorman, G. J. and Allison, P. A. and Goddard, A. J. H.}, title={Reduced-order modelling of an adaptive mesh ocean model}, journal={International Journal for Numerical Methods in Fluids}, volume={59}, number={8}, pages={827--851}, year={2009}, doi={10.1002/fld.1841}}
@article{baiges2020fanrom, author={Baiges, Joan and Codina, Ramon and Casta{\~n}ar, Inocencio and Castillo, Ernesto}, title={A finite element reduced-order model based on adaptive mesh refinement and artificial neural networks}, journal={International Journal for Numerical Methods in Engineering}, volume={121}, number={4}, pages={588--601}, year={2020}, doi={10.1002/nme.6235}}
@misc{gao2023cggl, author={Gao, Han and Zahr, Matthew J.}, title={An adaptive model reduction method leveraging locally supported basis functions}, year={2023}, eprint={2310.05379}, archivePrefix={arXiv}}
@article{barral2024registration, author={Barral, Nicolas and Taddei, Tommaso and Tifouti, Ishak}, title={Registration-based model reduction of parameterized {PDEs} with spatio-parameter adaptivity}, journal={Journal of Computational Physics}, volume={499}, pages={112727}, year={2024}, doi={10.1016/j.jcp.2023.112727}, eprint={2308.01773}, archivePrefix={arXiv}}
```

## 4. Local, cluster, dictionary and online-adaptive bases

### B11. Amsallem, Zahr, Farhat 2012
- **Citation:** "Nonlinear model order reduction based on local reduced-order bases," IJNME 92(10):891–916, 2012. DOI 10.1002/nme.4371.
- **Read:** abstract only.
- **What it does:** partitions the solution (state) space into subregions offline, assigns a local POD basis to each, and selects the basis online according to where the current state lies. Compatible with hyper-reduction.
- **Overlap:** switching between several reduced spaces online according to the current state. **Difference:** locality is in state space; each basis is spatially global. No FOM fallback, no spatial decomposition, no mesh.
- **Tests (abstract):** "two nonlinear computational fluid and fluid-structure-electric interaction problems"; moving discontinuities are named as motivation. Unseen-initial-condition test: not stated.
- **Code:** none found.
```bibtex
@article{amsallem2012local, author={Amsallem, David and Zahr, Matthew J. and Farhat, Charbel}, title={Nonlinear model order reduction based on local reduced-order bases}, journal={International Journal for Numerical Methods in Engineering}, volume={92}, number={10}, pages={891--916}, year={2012}, doi={10.1002/nme.4371}}
```

### B12. Peherstorfer & Willcox 2015; Peherstorfer 2020 (AADEIM); Peherstorfer et al. 2014 (LDEIM)
- **Citations:**
  - B. Peherstorfer, K. Willcox, "Online Adaptive Model Reduction for Nonlinear Systems via Low-Rank Updates," SISC 37(4):A2123–A2150, 2015, DOI 10.1137/140989169. Abstract only.
  - B. Peherstorfer, "Model Reduction for Transport-Dominated Problems via Online Adaptive Bases and Adaptive Sampling," SISC 42(5):A2803–A2836, 2020, DOI 10.1137/19M1257275, arXiv:1812.02094. Full text (abstract, §2–3.2, §4 notes, example set-ups).
  - B. Peherstorfer, D. Butnaru, K. Willcox, H.-J. Bungartz, "Localized Discrete Empirical Interpolation Method," SISC 36(1):A168–A192, 2014, DOI 10.1137/130924408. Abstract only.
- **What they do:**
  - ADEIM adapts the DEIM space online by low-rank updates from sparse full-model queries.
  - AADEIM exploits "local low-rank structure" in time windows and "local coherence" in space: bases are updated every step from the full model sampled at adaptively chosen points; there is no offline phase.
  - LDEIM clusters regimes offline and selects a local DEIM space online with a classifier.
- **Overlap:** the full model is evaluated only where the reduced space is inadequate, at spatial points re-chosen online. With no offline phase, AADEIM is not tied to a training initial condition.
- **Difference:** one global linear basis is adapted in time. No per-cell spaces, no shared decoder, no mesh adaptivity; a short initial window of full-model steps is required.
- **Tests (AADEIM):** time-dependent, transport-dominated: advection toy problem, Burgers with time-varying viscosity and transport direction, and further examples; speed-ups of about one order of magnitude are reported in the figure captions.
- **Code:** none found for AADEIM (a guessed repository name returned not-found).
```bibtex
@article{peherstorfer2015online, author={Peherstorfer, Benjamin and Willcox, Karen}, title={Online Adaptive Model Reduction for Nonlinear Systems via Low-Rank Updates}, journal={SIAM Journal on Scientific Computing}, volume={37}, number={4}, pages={A2123--A2150}, year={2015}, doi={10.1137/140989169}}
@article{peherstorfer2020aadeim, author={Peherstorfer, Benjamin}, title={Model Reduction for Transport-Dominated Problems via Online Adaptive Bases and Adaptive Sampling}, journal={SIAM Journal on Scientific Computing}, volume={42}, number={5}, pages={A2803--A2836}, year={2020}, doi={10.1137/19M1257275}, eprint={1812.02094}, archivePrefix={arXiv}}
@article{peherstorfer2014ldeim, author={Peherstorfer, Benjamin and Butnaru, Daniel and Willcox, Karen and Bungartz, Hans-Joachim}, title={Localized Discrete Empirical Interpolation Method}, journal={SIAM Journal on Scientific Computing}, volume={36}, number={1}, pages={A168--A192}, year={2014}, doi={10.1137/130924408}}
```

### B13. Abgrall, Amsallem, Crisovan 2016 (dictionary ROM)
- **Citation:** "Robust model reduction by L1-norm minimization and approximation via dictionaries: application to nonlinear hyperbolic problems," Adv. Model. Simul. Eng. Sci. 3:1, 2016. DOI 10.1186/s40323-015-0055-3. arXiv:1603.02652 (preprint title slightly different; third author spelled "Crisonovan" on arXiv).
- **Read:** full text of the arXiv version (abstract, §3, §5.2).
- **What it does:** uses a dictionary of stored solutions instead of a POD basis, with L1-norm residual minimisation to avoid oscillations at shocks. Optionally a local dictionary restricted to a neighbourhood in time and/or parameter (§5.2).
- **Overlap:** selecting a local subset of basis elements; hyperbolic shocks. **Difference:** global-in-space dictionary members, locality in (t, μ) only, no spatial decomposition, no FOM zones.
- **Tests:** Burgers and 1D Euler; unsteady; scalar parameters. No unseen-initial-condition generalisation in the sense used here.
- **Code:** none found.
```bibtex
@article{abgrall2016dictionary, author={Abgrall, R{\'e}mi and Amsallem, David and Crisovan, Roxana}, title={Robust model reduction by {$L^1$}-norm minimization and approximation via dictionaries: application to nonlinear hyperbolic problems}, journal={Advanced Modeling and Simulation in Engineering Sciences}, volume={3}, number={1}, pages={1}, year={2016}, doi={10.1186/s40323-015-0055-3}}
```

### B14. Geelen & Willcox 2022
- **Citation:** "Localized non-intrusive reduced-order modelling in the operator inference framework," Phil. Trans. R. Soc. A 380(2229):20210206, 2022. DOI 10.1098/rsta.2021.0206.
- **Read:** abstract only (publisher PDF blocked).
- **What it does:** partitions the state space offline, learns local reduced operators by operator inference, and chooses the local basis online from the current state.
- **Overlap/difference:** as B11 but non-intrusive; state-space locality, global-in-space bases.
- **Tests (abstract):** "a Burgers' equation governing shock propagation in a one-dimensional domain and a phase-field problem governed by the Cahn-Hilliard equation." Initial-condition generalisation not stated.
- **Code:** not verified.
```bibtex
@article{geelen2022localized, author={Geelen, Rudy and Willcox, Karen}, title={Localized non-intrusive reduced-order modelling in the operator inference framework}, journal={Philosophical Transactions of the Royal Society A}, volume={380}, number={2229}, pages={20210206}, year={2022}, doi={10.1098/rsta.2021.0206}}
```

### B15. Adaptive sampled-projection ROMs (Huang & Duraisamy; Mohaghegh & Huang)
- **Citations:**
  - C. Huang, K. Duraisamy, "Predictive reduced order modeling of chaotic multi-scale problems using adaptively sampled projections," JCP 491:112356, 2023, DOI 10.1016/j.jcp.2023.112356, arXiv:2301.09006. Abstract and keyword hits only.
  - A. Mohaghegh, C. Huang, "Feature-guided sampling strategy for adaptive model order reduction of convection-dominated problems," JCP 545:114468, 2026, DOI 10.1016/j.jcp.2025.114468, arXiv:2503.19321. Not read beyond the first lines of the abstract and its code link.
  - A. Mohaghegh, C. Huang, "Self-Adaptive Model-Order Reduction for Shock-Dominated Problems," arXiv:2610.15944 (2026). Abstract and literature-review paragraph read.
- **What they do:** adapt a global basis every step from sparsely sampled full-model evaluations, incorporating non-local information. The 2026 preprint switches on the fly between an adaptive-basis ROM and a static-basis ROM "according to the evolving characteristics of the solution".
- **Overlap:** online switching between two reduced formulations as the solution evolves; shock-dominated transients; sparse FOM sampling in space. **Difference:** global linear bases; the switch is between two ROM types for the whole domain, not between per-cell FOM and ROM; no mesh adaptivity; no shared local decoder.
- **Tests:** reacting-flow benchmarks; rotating detonation engines (2610.15944). Future-state and parametric prediction.
- **Code:** 2610.15944 cites https://github.com/alimike97/CompFlowLab (MIT); 2503.19321 cites https://github.com/alimike97/ROMify_Public (no licence listed).
```bibtex
@article{huang2023adaptive, author={Huang, Cheng and Duraisamy, Karthik}, title={Predictive reduced order modeling of chaotic multi-scale problems using adaptively sampled projections}, journal={Journal of Computational Physics}, volume={491}, pages={112356}, year={2023}, doi={10.1016/j.jcp.2023.112356}, eprint={2301.09006}, archivePrefix={arXiv}}
@article{mohaghegh2026feature, author={Mohaghegh, Ali and Huang, Cheng}, title={Feature-guided sampling strategy for adaptive model order reduction of convection-dominated problems}, journal={Journal of Computational Physics}, volume={545}, pages={114468}, year={2026}, doi={10.1016/j.jcp.2025.114468}, eprint={2503.19321}, archivePrefix={arXiv}}
@misc{mohaghegh2026selfadaptive, author={Mohaghegh, Ali and Huang, Cheng}, title={Self-Adaptive Model-Order Reduction for Shock-Dominated Problems}, year={2026}, eprint={2610.15944}, archivePrefix={arXiv}}
```

### B16. Time-windowed and space–time local bases (brief; metadata verified, content not read unless noted)
- **Parish & Carlberg,** "Windowed least-squares model reduction for dynamical systems," JCP 426:109939, 2021, DOI 10.1016/j.jcp.2020.109939.
- **Shimizu & Parish,** "Windowed space–time least-squares Petrov–Galerkin model order reduction for nonlinear dynamical systems," CMAME 386:114050, 2021, DOI 10.1016/j.cma.2021.114050.
- **Cheung, Choi, Copeland, Huynh,** "Local Lagrangian reduced-order modeling for Rayleigh–Taylor instability by solution manifold decomposition," arXiv:2201.07335 (journal not verified). Title and code links only: Laghos ROM branch https://github.com/CEED/Laghos/tree/rom and libROM https://github.com/LLNL/libROM.
- **Dihlmann, Drohmann, Haasdonk,** adaptive time partitioning for RB (2011). Not verified: Crossref returned a different paper; cite only after checking.
- **Eftang, Patera, Rønquist,** "An hp certified reduced basis method for parametrized elliptic partial differential equations," SISC 32(6):3170–3200, 2010, DOI 10.1137/090780122. From prior knowledge, the "hp" refers to the parameter domain, not physical space; not re-verified here.
- **Overlap:** split/merge of the validity region of a reduced space in time or parameter. **Difference:** none of these is spatially local or mesh-adaptive.
```bibtex
@article{parish2021wls, author={Parish, Eric J. and Carlberg, Kevin T.}, title={Windowed least-squares model reduction for dynamical systems}, journal={Journal of Computational Physics}, volume={426}, pages={109939}, year={2021}, doi={10.1016/j.jcp.2020.109939}}
@article{shimizu2021wst, author={Shimizu, Yukiko S. and Parish, Eric J.}, title={Windowed space--time least-squares {Petrov--Galerkin} model order reduction for nonlinear dynamical systems}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={386}, pages={114050}, year={2021}, doi={10.1016/j.cma.2021.114050}}
@article{eftang2010hp, author={Eftang, Jens L. and Patera, Anthony T. and R{\o}nquist, Einar M.}, title={An ``hp'' Certified Reduced Basis Method for Parametrized Elliptic Partial Differential Equations}, journal={SIAM Journal on Scientific Computing}, volume={32}, number={6}, pages={3170--3200}, year={2010}, doi={10.1137/090780122}}
```

## 5a. Component and domain-decomposition ROMs that reuse local spaces

### B17. Maday & Rønquist 2002, 2004 (reduced basis element method)
- **Citations:**
  - Y. Maday, E. M. Rønquist, "A reduced-basis element method," C. R. Math. 335(2):195–200, 2002, DOI 10.1016/S1631-073X(02)02427-5.
  - Y. Maday, E. M. Rønquist, "The Reduced Basis Element Method: Application to a Thermal Fin Problem," SISC 26(1):240–258, 2004, DOI 10.1137/S1064827502419932.
- **Read:** abstracts only.
- **What it does:** decomposes the domain into subdomains similar to a few reference shapes, builds an RB on each reference shape from geometric snapshots, maps it to each instance, and glues with Lagrange multipliers or mortars.
- **Overlap (state plainly):** one local reduced space reused in many, differently shaped and sized subdomains. 2004 abstract: "reference domains are actually 'filled' with reduced basis functional spaces that are mapped to each subdomain together with the geometry."
- **Difference:** linear RB, steady elliptic/Stokes-type problems, fixed decomposition, no refinement hierarchy, no switching, no time dependence.
- **Tests:** pipe/bifurcation flows (2002 note), thermal fin (2004). Steady.
- **Code:** none.
```bibtex
@article{maday2002rbe, author={Maday, Yvon and R{\o}nquist, Einar M.}, title={A reduced-basis element method}, journal={Comptes Rendus Math{\'e}matique}, volume={335}, number={2}, pages={195--200}, year={2002}, doi={10.1016/S1631-073X(02)02427-5}}
@article{maday2004rbe, author={Maday, Yvon and R{\o}nquist, Einar M.}, title={The Reduced Basis Element Method: Application to a Thermal Fin Problem}, journal={SIAM Journal on Scientific Computing}, volume={26}, number={1}, pages={240--258}, year={2004}, doi={10.1137/S1064827502419932}}
```

### B18. Huynh, Knezevic, Patera 2013 (SCRBE)
- **Citation:** "A static condensation reduced basis element method: approximation and a posteriori error estimation," ESAIM: M2AN 47(1):213–251, 2013 (online 2012). DOI 10.1051/m2an/2012022.
- **Read:** abstract only.
- **What it does:** an offline library of "interoperable parametrized reference components"; online, components are instantiated and connected at ports; static condensation with RB approximation of bubble functions; rigorous system-level error bounds.
- **Overlap:** library components reused many times with different parameters, including geometry. **Difference:** linear elliptic coercive problems, conforming ports, global Schur system, steady.
- **Tests:** many-parameter heat transfer and elasticity. Steady.
- **Code:** none found.
```bibtex
@article{huynh2013scrbe, author={Huynh, Dinh Bao Phuong and Knezevic, David J. and Patera, Anthony T.}, title={A static condensation reduced basis element method: approximation and a posteriori error estimation}, journal={ESAIM: Mathematical Modelling and Numerical Analysis}, volume={47}, number={1}, pages={213--251}, year={2013}, doi={10.1051/m2an/2012022}}
```

### B19. Antonietti, Pacciarini, Quarteroni 2016 (DG-RBE)
- **Citation:** "A discontinuous Galerkin reduced basis element method for elliptic problems," ESAIM: M2AN 50(2):337–360, 2016. DOI 10.1051/m2an/2015045.
- **Read:** abstract only.
- **What it does:** "a non-conforming (discontinuous) global reduced space as a direct sum of local basis functions generated independently on each subdomain"; a DG formulation enforces weak continuity; two-level preconditioner.
- **Overlap:** local reduced spaces glued by a DG interior-penalty formulation. This is the direct ancestor of DGDD (B28) and of Chung et al. (B22). **Difference:** elliptic, linear, steady, static decomposition, no FOM cells, no adaptivity.
- **Tests:** numerical verification on elliptic problems.
- **Code:** none found.
```bibtex
@article{antonietti2016dgrbe, author={Antonietti, Paola F. and Pacciarini, Paolo and Quarteroni, Alfio}, title={A discontinuous {Galerkin} reduced basis element method for elliptic problems}, journal={ESAIM: Mathematical Modelling and Numerical Analysis}, volume={50}, number={2}, pages={337--360}, year={2016}, doi={10.1051/m2an/2015045}}
```

### B20. McBane & Choi 2021
- **Citation:** "Component-wise reduced order model lattice-type structure design," CMAME 381:113813, 2021. DOI 10.1016/j.cma.2021.113813. arXiv:2010.10770.
- **Read:** full text, abstract only in practice (the rest skimmed by keyword).
- **What it does:** SCRBE-style component-wise ROM used inside topology optimisation of lattices. Training data are reusable across designs; 1000× speed-up with <1% error.
- **Overlap:** a small library of components reused across a large assembly. **Difference:** linear elasticity, static, no time dependence, no switching, no adaptivity.
- **Tests:** cantilever lattice designs.
- **Code:** none cited in the paper.
```bibtex
@article{mcbane2021cwrom, author={McBane, Sean and Choi, Youngsoo}, title={Component-wise reduced order model lattice-type structure design}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={381}, pages={113813}, year={2021}, doi={10.1016/j.cma.2021.113813}, eprint={2010.10770}, archivePrefix={arXiv}}
```

### B21. Hoang, Choi, Carlberg 2021 (DD-LSPG)
- **Citation:** "Domain-decomposition least-squares Petrov–Galerkin (DD-LSPG) nonlinear model reduction," CMAME 384:113997, 2021. DOI 10.1016/j.cma.2021.113997. arXiv:2007.11835.
- **Read:** full text (abstract, §8.2 Burgers set-up, conclusions).
- **What it does:** algebraic non-overlapping decomposition; a separate POD basis per subdomain for interior and interface/port unknowns; LSPG per subdomain with hyper-reduction; strong or weak compatibility constraints at ports; a priori and a posteriori bounds.
- **Overlap:** per-subdomain reduced spaces coupled without a monolithic basis. **Difference:** bases are subdomain-specific, not shared; linear; steady problems only. The conclusions list "time-dependent problems, and supporting nonlinear trial manifolds for subdomains" as future work. A global constrained solve; no FOM subdomains switching; no adaptivity.
- **Tests:** nonlinear heat transfer and parameterised 2D steady Burgers. Not time-dependent.
- **Code:** none cited.
```bibtex
@article{hoang2021ddlspg, author={Hoang, Chi and Choi, Youngsoo and Carlberg, Kevin}, title={Domain-decomposition least-squares {Petrov--Galerkin} ({DD-LSPG}) nonlinear model reduction}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={384}, pages={113997}, year={2021}, doi={10.1016/j.cma.2021.113997}, eprint={2007.11835}, archivePrefix={arXiv}}
```

### B22. Chung et al. 2024 ("Train small, model big") and steady Navier–Stokes follow-up
- **Citations:**
  - S. W. Chung, Y. Choi, P. Roy, T. Moore, T. Roy, T. Y. Lin, D. T. Nguyen, C. Hahn, E. B. Duoss, S. E. Baker, "Train small, model big: Scalable physics simulators via reduced order modeling and domain decomposition," CMAME 427:117041, 2024 (the Crossref year field was truncated in my output; volume, article number and DOI inferred from the pattern, so confirm DOI 10.1016/j.cma.2024.117041). arXiv:2401.10245.
  - S. W. Chung, Y. Choi, P. Roy, T. Roy, T. Y. Lin, D. T. Nguyen, C. Hahn, E. B. Duoss, S. E. Baker, "Scaled-up prediction of steady Navier-Stokes equation with component reduced order modeling," arXiv:2410.21534 (2024). The preprint header says submitted to JCP; journal publication not verified.
- **Read:** full text, abstracts plus keyword-located passages on reference domains and experiments.
- **What they do:**
  - POD bases are trained on a few small "reference domains" (unit squares with different obstacles).
  - Every subdomain of a large assembly is an instance of one reference domain and uses that reference basis.
  - Subdomains are coupled by a DG interior-penalty formulation at interfaces.
  - The second paper adds supremizers and tensor or EQP treatment of advection for steady Navier–Stokes, up to 256× larger domains.
- **Overlap (state plainly):** a local reduced space trained on small patches, reused in all subdomains of that type, glued by DG fluxes/penalties, deployed on domains never seen in training.
- **Difference:** linear POD; all reference domains are the same size (unit squares), so no size conditioning and no levels; steady problems; a global reduced solve; no FOM cells, no switching, no mesh adaptivity.
- **Tests:** Poisson and Stokes (15–40× faster, about 1% error); steady Navier–Stokes (23× faster, <4% error). Not time-dependent. Unseen configurations rather than unseen initial conditions.
- **Code:** https://github.com/LLNL/scaleupROM, MIT; built on MFEM and libROM.
```bibtex
@article{chung2024trainsmall, author={Chung, Seung Whan and Choi, Youngsoo and Roy, Pratanu and Moore, Thomas and Roy, Thomas and Lin, Tiras Y. and Nguyen, Du T. and Hahn, Christopher and Duoss, Eric B. and Baker, Sarah E.}, title={Train small, model big: Scalable physics simulators via reduced order modeling and domain decomposition}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={427}, pages={117041}, year={2024}, eprint={2401.10245}, archivePrefix={arXiv}}
@misc{chung2024scaledup, author={Chung, Seung Whan and Choi, Youngsoo and Roy, Pratanu and Roy, Thomas and Lin, Tiras Y. and Nguyen, Du T. and Hahn, Christopher and Duoss, Eric B. and Baker, Sarah E.}, title={Scaled-up prediction of steady {Navier--Stokes} equation with component reduced order modeling}, year={2024}, eprint={2410.21534}, archivePrefix={arXiv}}
```

### B23. Diaz, Choi, Heinkenschloss 2024 (DD NM-ROM)
- **Citation:** "A fast and accurate domain decomposition nonlinear manifold reduced order model," CMAME 425:116943, 2024. DOI 10.1016/j.cma.2024.116943. arXiv:2305.15163. Workshop version: "Nonlinear-manifold reduced order models with domain decomposition," arXiv:2312.00713.
- **Read:** full text (abstract, contributions list, §7 set-up by keyword); workshop abstract.
- **What it does:** algebraic decomposition as in DD-LSPG, but each subdomain's interior and interface states are represented by a shallow sparse autoencoder with hyper-reduction; inexact Lagrange–Newton SQP solver; error estimates. A search-result excerpt quotes the paper as stating "Our work is the first to couple autoencoders with DD in the reduced-order modeling context."
- **Overlap:** per-subdomain nonlinear-manifold reduced spaces. **Difference:** one autoencoder per subdomain, not shared, in this paper; steady 2D Burgers only; a global constrained least-squares solve; fixed uniform decomposition; no FOM cells, no switching.
- **Tests:** 2D steady Burgers; an order-of-magnitude accuracy gain over DD LS-ROM.
- **Code:** https://github.com/LLNL/DD-NM-ROM, MIT (URL cited in B24).
```bibtex
@article{diaz2024ddnmrom, author={Diaz, Alejandro N. and Choi, Youngsoo and Heinkenschloss, Matthias}, title={A fast and accurate domain decomposition nonlinear manifold reduced order model}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={425}, pages={116943}, year={2024}, doi={10.1016/j.cma.2024.116943}, eprint={2305.15163}, archivePrefix={arXiv}}
```

### B24. Zanardi, Diaz, Chung, Panesi, Choi 2024 — closest shared-decoder work
- **Citation:** I. Zanardi, A. N. Diaz, S. W. Chung, M. Panesi, Y. Choi, "Scalable nonlinear manifold reduced order model for dynamical systems," arXiv:2412.00507 (30 Nov 2024); footer: Machine Learning and the Physical Sciences Workshop, NeurIPS 2024. https://arxiv.org/abs/2412.00507
- **Read:** full text, entire four-page body.
- **What it does:**
  - DD NM-ROM for the 2D time-dependent Burgers system, ν = 10⁻³, centred finite differences, backward Euler.
  - One interior autoencoder is shared by all subdomains, plus one each for vertical and horizontal ports.
  - Trained on a periodic 2×2 configuration with 2000 sampled initial states, deployed on a 10×10 configuration of 100 subdomains.
  - Reports 1.21×10⁻² error and 662× speed-up against the DD FOM, without hyper-reduction.
- **Overlap (state plainly):** one trained nonlinear decoder shared by all subdomains; trained on small-domain data; applied to a larger domain and to randomly sampled initial conditions unseen in training; the same PDE and viscosity regime as ours; no hyper-reduction.
- **Difference:**
  - All subdomains are the same size and resolution; no size conditioning, no multi-level reuse.
  - No adaptivity and no FOM/ROM switching: every subdomain is always reduced, and "increased error is observed at the shock wave fronts".
  - Implicit time stepping with a global SQP solve and latent port constraints, not local explicit tangent-space projection.
  - Decoders map latents to grid-node values (sparse shallow autoencoders), not coordinate networks.
  - The initial-condition family is |μ_i sin(2πx) sin(2πy)| per subdomain with a random amplitude and an on/off switch.
- **Tests:** time-dependent advection-dominated: yes. Unseen initial conditions: yes, within that family. Mesh adaptivity: no.
- **Code:** https://github.com/LLNL/DD-NM-ROM, MIT.
```bibtex
@misc{zanardi2024scalable, author={Zanardi, Ivan and Diaz, Alejandro N. and Chung, Seung Whan and Panesi, Marco and Choi, Youngsoo}, title={Scalable nonlinear manifold reduced order model for dynamical systems}, year={2024}, eprint={2412.00507}, archivePrefix={arXiv}, note={Machine Learning and the Physical Sciences Workshop, NeurIPS 2024}}
```

### B25. Smetana & Taddei 2023; Iollo, Sambataro, Taddei 2023
- **Citations:**
  - K. Smetana, T. Taddei, "Localized Model Reduction for Nonlinear Elliptic Partial Differential Equations: Localized Training, Partition of Unity, and Adaptive Enrichment," SISC 45(3):A1300–A1331, 2023, DOI 10.1137/22M148402X, arXiv:2202.09872.
  - A. Iollo, G. Sambataro, T. Taddei, "A one-shot overlapping Schwarz method for component-based model reduction: application to nonlinear elasticity," CMAME 404:115786, 2023, DOI 10.1016/j.cma.2022.115786, arXiv:2207.05426.
- **Read:** full text, abstracts, introductions and archetype-component set-up.
- **What they do:**
  - Smetana & Taddei: a library of archetype components (corner, edge, interior); local reduced spaces from randomised oversampling training; a global space by partition of unity; Galerkin; residual-indicator-driven enrichment of local spaces.
  - Iollo et al.: overlapping components with port/bubble splitting; the coupling is recast as an unconstrained nonlinear least-squares problem ("one-shot" Schwarz). Archetypes are mapped to instances by parametric maps Φ_ℓ(·; μ_ℓ).
- **Overlap:** archetype local spaces reused over many instantiated components, with geometric mapping in Iollo et al.; localised training on local solves rather than global snapshots; indicator-driven enrichment.
- **Difference:** nonlinear elliptic, steady. Enrichment is performed "at training stage… rather than during the online stage on the instantiated components" (Smetana & Taddei, intro). No FOM/ROM switching, no time dependence, linear local spaces.
- **Tests:** 2D nonlinear diffusion; 2D neo-Hookean elasticity. Steady.
- **Code:** none cited.
```bibtex
@article{smetana2023localized, author={Smetana, Kathrin and Taddei, Tommaso}, title={Localized Model Reduction for Nonlinear Elliptic Partial Differential Equations: Localized Training, Partition of Unity, and Adaptive Enrichment}, journal={SIAM Journal on Scientific Computing}, volume={45}, number={3}, pages={A1300--A1331}, year={2023}, doi={10.1137/22M148402X}, eprint={2202.09872}, archivePrefix={arXiv}}
@article{iollo2023oneshot, author={Iollo, Angelo and Sambataro, Giulia and Taddei, Tommaso}, title={A one-shot overlapping {Schwarz} method for component-based model reduction: application to nonlinear elasticity}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={404}, pages={115786}, year={2023}, doi={10.1016/j.cma.2022.115786}, eprint={2207.05426}, archivePrefix={arXiv}}
```

### B26. Ebrahimi & Yano 2024, 2026 (hyper-reduced RBE with online fidelity selection)
- **Citations:**
  - M. Ebrahimi, M. Yano, "A hyperreduced reduced basis element method for reduced-order modeling of component-based nonlinear systems," CMAME 431:117254, 2024, DOI 10.1016/j.cma.2024.117254, arXiv:2501.01621.
  - M. Ebrahimi, M. Yano, "An online-adaptive hyperreduced reduced basis element method for parameterized component-based nonlinear systems using hierarchical error estimation," CMAME 449:118590, 2026, DOI 10.1016/j.cma.2025.118590, arXiv:2508.19027.
- **Read:** full text, abstracts and keyword passages on geometric parameters.
- **What they do:** a library of archetype components, each with a component RB and hyper-reduced quadrature rules at several fidelity levels. Online, the fidelity of each instantiated component is selected adaptively to meet a system-level tolerance; the 2026 paper uses hierarchical error estimates and component-wise indicators. Archetypes carry geometric parameters.
- **Overlap (state plainly):** online, component-wise, indicator-driven selection among several reduced fidelities, and the same archetype reused at different geometric sizes (two geometric parameters μ1, μ2 in the thermal-fin archetypes).
- **Difference:** steady nonlinear thermal fin; "components remain reduced order throughout", as Mondal et al. put it; the 2024 conclusions list time-dependent problems as an extension; linear RB; global Newton solve.
- **Tests:** 2D nonlinear thermal fin systems, up to 225 components and 68 parameters. Steady.
- **Code:** none cited.
```bibtex
@article{ebrahimi2024hrbe, author={Ebrahimi, Mehran and Yano, Masayuki}, title={A hyperreduced reduced basis element method for reduced-order modeling of component-based nonlinear systems}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={431}, pages={117254}, year={2024}, doi={10.1016/j.cma.2024.117254}, eprint={2501.01621}, archivePrefix={arXiv}}
@article{ebrahimi2026adaptive, author={Ebrahimi, Mehran and Yano, Masayuki}, title={An online-adaptive hyperreduced reduced basis element method for parameterized component-based nonlinear systems using hierarchical error estimation}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={449}, pages={118590}, year={2026}, doi={10.1016/j.cma.2025.118590}, eprint={2508.19027}, archivePrefix={arXiv}}
```

### B27. Localised RB multiscale with online enrichment (Ohlberger & Schindler 2015; ArbiLoMod)
- **Citations:**
  - M. Ohlberger, F. Schindler, "Error Control for the Localized Reduced Basis Multiscale Method with Adaptive On-Line Enrichment," SISC 37(6):A2865–A2895, 2015, DOI 10.1137/151003660, arXiv:1501.05202. Abstract read.
  - A. Buhr, C. Engwer, M. Ohlberger, S. Rave, "ArbiLoMod, a Simulation Technique Designed for Arbitrary Local Modifications," SISC 39(4):A1435–A1465, 2017, DOI 10.1137/15M1054213, arXiv:1512.07840. Downloaded, not read; title only.
- **What it does (Ohlberger & Schindler):** local RB spaces on a coarse partition coupled by DG; a localised flux-reconstruction error estimator "can thus be used in the on-line phase to adaptively enrich the solution space locally where needed", for "any (possibly insufficient) reduced basis".
- **Overlap:** DG-coupled local reduced spaces with online local enrichment driven by a local estimator. **Difference:** parametric elliptic multiscale problems; enrichment by local fine solves; no time dependence; no coarsening.
- **Code:** the paper cites Zenodo DOIs 10.5281/zenodo.13894 and 10.5281/zenodo.13897 (contents not inspected).
```bibtex
@article{ohlberger2015lrbms, author={Ohlberger, Mario and Schindler, Felix}, title={Error Control for the Localized Reduced Basis Multiscale Method with Adaptive On-Line Enrichment}, journal={SIAM Journal on Scientific Computing}, volume={37}, number={6}, pages={A2865--A2895}, year={2015}, doi={10.1137/151003660}, eprint={1501.05202}, archivePrefix={arXiv}}
@article{buhr2017arbilomod, author={Buhr, Andreas and Engwer, Christian and Ohlberger, Mario and Rave, Stephan}, title={{ArbiLoMod}, a Simulation Technique Designed for Arbitrary Local Modifications}, journal={SIAM Journal on Scientific Computing}, volume={39}, number={4}, pages={A1435--A1465}, year={2017}, doi={10.1137/15M1054213}, eprint={1512.07840}, archivePrefix={arXiv}}
```

## 5b. Hybrid FOM/ROM coupling and switching

### B28. Riffaud, Bergmann, Farhat, Grimberg, Iollo 2021 (DGDD) — closest in formulation
- **Citation:** S. Riffaud, M. Bergmann, C. Farhat, S. Grimberg, A. Iollo, "The DGDD method for reduced-order modeling of conservation laws," J. Comput. Phys. 437:110336, 2021. DOI 10.1016/j.jcp.2021.110336. Author copy: https://www.math.u-bordeaux.fr/~mbergman/PDF/Articles/preprints/JCP_DGDD.pdf
- **Read:** full text (abstract, §1, §2, §3.1–3.4, §4.1–4.2, start of §5, §6 conclusions, reference list).
- **What it does:**
  - The domain is partitioned into "micro-cells", which are ordinary DG polynomial cells (the full model), and "macro-cells", which are agglomerations of cells whose solution is an offset plus POD modes.
  - The ROM is the DG weak form with POD modes replacing polynomial shape functions (§3.1).
  - Coupling between full and reduced cells is only through the numerical flux (§4.2).
  - ECSW hyper-reduction of volume and surface integrals.
  - Explicit TVD Runge–Kutta in time.
- **Overlap (state plainly):** hybrid polynomial/reduced DG with flux-only coupling and explicit RK; reduced cells evolve by Galerkin projection of the DG residual onto the reduced space; the full model is kept where "the solution is not amenable to a low-dimensional representation" (shocks).
- **Difference:**
  - The partition is fixed a priori (§4.1); indicator-driven decomposition and element-wise switching are listed as future work (§6, quoted in A.1).
  - Each macro-cell has its own linear POD basis tied to its location; nothing is shared across cells or sizes.
  - Hyper-reduced.
  - No mesh adaptivity.
  - Inviscid Euler only; extension to higher-order equations is listed as future work.
- **Tests:** isentropic vortex (reproduction), quasi-1D nozzle and NACA0012 transonic flows with shocks (prediction at unseen scalar parameters; <1% error). Time-dependent advection-dominated: yes. Unseen initial conditions: no. Mesh adaptivity: no.
- **Code:** none found.
```bibtex
@article{riffaud2021dgdd, author={Riffaud, S{\'e}bastien and Bergmann, Michel and Farhat, Charbel and Grimberg, Sebastian and Iollo, Angelo}, title={The {DGDD} method for reduced-order modeling of conservation laws}, journal={Journal of Computational Physics}, volume={437}, pages={110336}, year={2021}, doi={10.1016/j.jcp.2021.110336}}
```

### B29. Zucatti & Zahr 2023 (hybrid snapshots) — closest dynamic spatial FOM region
- **Citation:** V. Zucatti, M. J. Zahr, "An adaptive, training-free reduced-order model for convection-dominated problems based on hybrid snapshots," Int. J. Numer. Methods Fluids 96(2):189–208 (Crossref issue year 2023). DOI 10.1002/fld.5240. arXiv:2301.01718.
- **Read:** full text (abstract, §1, §2.3.3 in full, section list, §3 set-up, conclusions by keyword).
- **What it does:**
  - No offline training. Each step is either a full HDM solve or a hybrid step in which the HDM is advanced only on a sampled set of cells and the rest is reconstructed from a windowed POD basis.
  - The sampled set is re-chosen each step as the cells carrying a fraction δ of the pointwise reconstruction error (§2.3.3), plus DEIM points.
  - Spatial low-pass filtering with a residual-based indicator removes oscillations at the interface between the two solutions.
- **Overlap (state plainly):** the full-model region is spatially local, moves with the shock, and is selected online by an error criterion. Intro: "A dynamic relative reconstruction error strategy is developed to identify regions of the domain where the ROM is inaccurate and we locally solve the HDM in these regions… Our approach allows the sampled region to adapt over time."
- **Difference:**
  - The reduced part is one global, on-the-fly linear POD basis, not a trained local decoder.
  - The reconstruction error is measured against the last available snapshot (per §2.3.3, Remark 3), which is what makes periodic full solves necessary; our sensor uses only the current state.
  - Finite-volume cell sampling, not element-wise trial-space switching in a DG form.
  - No mesh adaptivity; needs filtering; reported speed-ups up to about 5 (4.52 for the 2D case).
- **Tests:** Sod shock tube (1D), 2D "model implosion" (Euler). Time-dependent advection-dominated: yes. Training-free, so initial-condition generalisation is moot. Mesh adaptivity: no.
- **Code:** none found.
```bibtex
@article{zucatti2023hybrid, author={Zucatti, Victor and Zahr, Matthew J.}, title={An adaptive, training-free reduced-order model for convection-dominated problems based on hybrid snapshots}, journal={International Journal for Numerical Methods in Fluids}, volume={96}, number={2}, pages={189--208}, year={2023}, doi={10.1002/fld.5240}, eprint={2301.01718}, archivePrefix={arXiv}}
```

### B30. Mondal, Tezaur, Gruber 2026 — two-way dynamic subdomain switching
- **Citation:** T. Mondal, I. Tezaur, A. Gruber, "Adaptive hybrid coupling with operator inference, the overlapping Schwarz alternating method and reinforcement learning," arXiv:2609.17837 (v2, 28 Oct 2026). https://arxiv.org/abs/2609.17837
- **Read:** full text (abstract, §1 in full, §3.3.1–3.3.2, §4.1 set-up, reference list).
- **What it does:**
  - Subdomain-local FOMs and pre-trained OpInf ROMs are coupled by overlapping Schwarz.
  - A deep Q-network, trained offline with a reward trading cost, error and a switching penalty, chooses FOM or ROM for each subdomain once per decision window.
  - It is deployed without a reference solution.
- **Overlap (state plainly):** online, two-way, per-subdomain switching between full-order and reduced models during a transient, with the selector reading the current solution state, tested on initial conditions withheld from training.
  - §1: "The idea of dynamically switching between ROMs and FOMs online… is relatively new, but has been explored in several previous works."
  - §3.3.2: the policy is evaluated "on initial conditions withheld from RL training".
  - Abstract: "the learned policy dynamically allocates high-fidelity resolution as the front propagates."
- **Difference:**
  - The selector is a learned policy that needs all-FOM reference solutions for training, not an indicator or sensor.
  - Two or three fixed subdomains (2³ = 8 actions), not element-wise.
  - Subdomain-specific linear OpInf ROMs; nothing shared.
  - Schwarz iteration with implicit subdomain solves.
  - The decomposition-adaptive variant "provides no further benefit".
  - No mesh refinement.
- **Tests:** 1D advection–diffusion with a moving front (initial front position unseen; both the policy and the ROMs are used predictively); 3D linear elastic wave (unseen pulse location and width). Time-dependent advection-dominated: yes, 1D. Unseen initial conditions: yes. Mesh adaptivity: no.
- **Code:** built on Norma.jl, https://github.com/sandialabs/Norma.jl; the companion paper cites https://github.com/sandialabs/norma-opinf. Licences not resolved.
- **Why it matters for positioning:** its §1 is an independent, recent statement of the state of the art on FOM/ROM switching and names Radermacher & Reese, Corigliano et al., Smetana & Taddei, Huang et al., Ebrahimi & Yano and Hedayat et al. as related but not strict two-way switching.
```bibtex
@misc{mondal2026adaptive, author={Mondal, Trishit and Tezaur, Irina and Gruber, Anthony}, title={Adaptive hybrid coupling with operator inference, the overlapping {Schwarz} alternating method and reinforcement learning}, year={2026}, eprint={2609.17837}, archivePrefix={arXiv}}
```

### B31. Schwarz FOM–ROM coupling with static assignment (Barnett, Tezaur, Mota; Wentland et al.; Tezaur et al.)
- **Citations:**
  - J. Barnett, I. Tezaur, A. Mota, "The Schwarz alternating method for the seamless coupling of nonlinear reduced order models and full order models," arXiv:2210.12551 (2022); also OSTI report DOI 10.2172/1890056; no journal version verified.
  - C. R. Wentland, F. Rizzi, J. L. Barnett, I. K. Tezaur, "The role of interface boundary conditions and sampling strategies for Schwarz-based coupling of projection-based reduced order models," J. Comput. Appl. Math. 465:116584, 2025, DOI 10.1016/j.cam.2025.116584, arXiv:2410.04668.
  - I. Tezaur, E. Parish, A. Gruber, I. Moore, C. Wentland, A. Mota, "Hybrid coupling with operator inference and the overlapping Schwarz alternating method," arXiv:2511.20687 (2025). Downloaded, not read; title and code links only.
- **Read:** full text, abstracts, introductions, test set-ups.
- **What they do:** subdomain-local projection ROMs (POD with ECSW or other hyper-reduction; OpInf) coupled with each other or with FOMs by Schwarz iteration with transmission conditions; overlapping or non-overlapping.
- **Overlap:** FOM subdomain where needed, ROM elsewhere; spatial localisation of ROMs. Barnett et al. test a different initial-condition shape in the predictive regime (§5.2: trained on "Symmetric Gaussian", tested on "Rounded Square").
- **Difference:** assignment is fixed before the run (stated as the limitation motivating B30); subdomain-specific linear bases; Schwarz iterations; no mesh adaptivity.
- **Tests:** Barnett: 1D wave propagation in a nonlinear hyper-elastic bar (time-dependent, hyperbolic; unseen initial-condition shape). Wentland: 2D shallow water, 2D viscous Burgers, 2D Euler (time-dependent, advection-dominated; scalar-parameter prediction; up to two orders of magnitude speed-up over coupled FOM).
- **Code:** Wentland et al.: Pressio (https://github.com/Pressio; `pressio-demoapps`, `pressio-schwarz`; licences not resolved).
```bibtex
@misc{barnett2022schwarz, author={Barnett, Joshua and Tezaur, Irina and Mota, Alejandro}, title={The {Schwarz} alternating method for the seamless coupling of nonlinear reduced order models and full order models}, year={2022}, eprint={2210.12551}, archivePrefix={arXiv}}
@article{wentland2025schwarz, author={Wentland, Christopher R. and Rizzi, Francesco and Barnett, Joshua L. and Tezaur, Irina K.}, title={The role of interface boundary conditions and sampling strategies for {Schwarz}-based coupling of projection-based reduced order models}, journal={Journal of Computational and Applied Mathematics}, volume={465}, pages={116584}, year={2025}, doi={10.1016/j.cam.2025.116584}, eprint={2410.04668}, archivePrefix={arXiv}}
@misc{tezaur2025hybrid, author={Tezaur, Irina and Parish, Eric and Gruber, Anthony and Moore, Ian and Wentland, Christopher and Mota, Alejandro}, title={Hybrid coupling with operator inference and the overlapping {Schwarz} alternating method}, year={2025}, eprint={2511.20687}, archivePrefix={arXiv}}
```

### B32. Huang, Duraisamy, Merkle 2022
- **Citation:** "Component-Based Reduced Order Modeling of Large-Scale Complex Systems," Front. Phys. 10:900064, 2022. DOI 10.3389/fphy.2022.900064 (open access).
- **Read:** full text, keyword passages on FOM/ROM components, adaptive basis and conclusions.
- **What it does:** component-based training of ROMs for rocket-combustor components, coupled in a full system; ROM-only, ROM/FOM hybrid and "all-adaptive-basis-ROM" variants are compared.
- **Overlap:** a heterogeneous ROM/FOM component assembly for a transient reacting flow; adaptive-basis ROMs in components. **Difference:** component types are fixed; Mondal et al.'s reading is "components are not dynamically switched between ROM and FOM representations during the simulation". Linear bases; no mesh adaptivity.
- **Tests:** rocket-engine combustion dynamics; time-dependent, convection-dominated; future-state prediction.
- **Code:** none cited.
```bibtex
@article{huang2022component, author={Huang, Cheng and Duraisamy, Karthik and Merkle, Charles}, title={Component-Based Reduced Order Modeling of Large-Scale Complex Systems}, journal={Frontiers in Physics}, volume={10}, pages={900064}, year={2022}, doi={10.3389/fphy.2022.900064}}
```

### B33. Lucia, King, Beran 2002/2003; LeGresley & Alonso 2003 (early shock-zone decompositions)
- **Citations:**
  - D. J. Lucia, P. I. King, P. S. Beran, "Domain Decomposition for Reduced-Order Modeling of a Flow with Moving Shocks," AIAA J. 40(11):2360–2362, 2002, DOI 10.2514/2.1576.
  - D. J. Lucia, P. I. King, P. S. Beran, "Reduced order modeling of a two-dimensional flow with moving shocks," Comput. Fluids 32(7):917–938, 2003, DOI 10.1016/S0045-7930(02)00035-X.
  - P. LeGresley, J. Alonso, "Dynamic Domain Decomposition and Error Correction for Reduced Order Models," 41st Aerospace Sciences Meeting, AIAA 2003-250, DOI 10.2514/6.2003-250.
- **Read:** could not obtain full texts. Lucia et al.: metadata plus a third-party summary. LeGresley & Alonso: a partial abstract from OpenAlex.
- **What they do:**
  - Lucia et al. (third-party summary): POD with domain decomposition for 2D high-speed blunt-body flow with moving shocks; "one with a full-order shock region and one with a reduced-order shock region".
  - LeGresley & Alonso (partial abstract): by comparing a solution of known accuracy with one of unknown accuracy, "the need for domain decomposition and its spatial extent can be determined… a POD solver coupled with a full order solver… Results for 2-D transonic flow show that this method can generate good approximate solutions for flows with significant shock movement."
- **Overlap (state plainly):** a full-order zone around the shock with POD elsewhere dates from 2002–2003. LeGresley & Alonso determine the zone's extent from an error comparison and call the decomposition "dynamic".
- **Difference (to the extent verifiable):** steady or quasi-steady transonic design problems for LeGresley & Alonso; the zone is determined per solution, not switched element-wise during a transient; global-per-zone linear POD. I could not verify details. Read both before characterising them in print.
- **Code:** none.
```bibtex
@article{lucia2002dd, author={Lucia, David J. and King, Paul I. and Beran, Philip S.}, title={Domain Decomposition for Reduced-Order Modeling of a Flow with Moving Shocks}, journal={AIAA Journal}, volume={40}, number={11}, pages={2360--2362}, year={2002}, doi={10.2514/2.1576}}
@article{lucia2003shocks, author={Lucia, David J. and King, Paul I. and Beran, Philip S.}, title={Reduced order modeling of a two-dimensional flow with moving shocks}, journal={Computers \& Fluids}, volume={32}, number={7}, pages={917--938}, year={2003}, doi={10.1016/S0045-7930(02)00035-X}}
@inproceedings{legresley2003dynamic, author={LeGresley, Patrick and Alonso, Juan}, title={Dynamic Domain Decomposition and Error Correction for Reduced Order Models}, booktitle={41st Aerospace Sciences Meeting and Exhibit}, year={2003}, doi={10.2514/6.2003-250}}
```

### B34. Bergmann, Ferrero, Iollo, Lombardi, Scardigli, Telib 2018 (zonal Galerkin-free POD)
- **Citation:** "A zonal Galerkin-free POD model for incompressible flows," J. Comput. Phys. 352:301–325, 2018. DOI 10.1016/j.jcp.2017.10.001. Author copy: https://www.math.u-bordeaux.fr/~mbergman/PDF/Articles/preprints/JCP2018b.pdf
- **Read:** full text (abstract, intro, §4.1–4.2 error indicator, test headings, conclusions by keyword).
- **What it does:** the high-fidelity solver runs in a small inner region; the exterior is a Galerkin-free POD reconstruction supplying boundary conditions. The extent of the inner region is set by a leave-one-out "prediction error indicator" computed offline from the snapshot database (Algorithm 1).
- **Overlap:** error-indicator-driven choice of where the full model runs. **Difference:** the indicator is offline and the zone is static during the run; global POD outside; incompressible.
- **Tests:** an unsteady flow and a steady RANS car-section shape optimisation; predictive in geometric and flow parameters.
- **Code:** none found.
```bibtex
@article{bergmann2018zonal, author={Bergmann, Michel and Ferrero, Andrea and Iollo, Angelo and Lombardi, Edoardo and Scardigli, Angela and Telib, Haysam}, title={A zonal {Galerkin}-free {POD} model for incompressible flows}, journal={Journal of Computational Physics}, volume={352}, pages={301--325}, year={2018}, doi={10.1016/j.jcp.2017.10.001}}
```

### B35. Temporal FOM↔ROM switching by an error indicator (Feng, Fu, Wang 2021; Riffaud 2025; Bai & Wang 2020)
- **Citations:**
  - L. Feng, G. Fu, Z. Wang, "A FOM/ROM Hybrid Approach for Accelerating Numerical Simulations," J. Sci. Comput. 89(3):61, 2021, DOI 10.1007/s10915-021-01668-9, arXiv:2103.08642. Full text: abstract, algorithm inputs, test list.
  - S. Riffaud, "Accurate and robust predictions for model order reduction via an adaptive, hybrid FOM/ROM approach," JCP 523:113677, 2025, DOI 10.1016/j.jcp.2024.113677. Abstract only (HAL copy hal-04361506 blocked).
  - F. Bai, Y. Wang, "DEIM reduced order model constructed by hybrid snapshot simulation," SN Applied Sciences 2(12):2165, 2020. Reference-list entry in Mohaghegh & Huang only; not verified by Crossref.
- **What they do:** the whole domain alternates in time between FOM and an on-the-fly ROM, controlled by an a posteriori output error estimator (Feng et al.: "the method dynamically switches between the full-order model and the reduced-order model generated on the fly") or by "an error indicator based on a reduced-order approximation of the error" (Riffaud).
- **Overlap:** indicator-driven two-way FOM/ROM switching during a transient with a prescribed accuracy. **Difference:** switching is in time for the whole domain, not per region; global linear bases; no mesh adaptivity.
- **Tests:** Feng et al.: 1D Burgers at ν = 10⁻³, 5×10⁻³, 2×10⁻⁴ and parameterised; a nonlinear circuit. Riffaud: 1D Burgers and 2D compressible Euler, parametrised, time-dependent.
- **Code:** none found.
```bibtex
@article{feng2021hybrid, author={Feng, Lihong and Fu, Guosheng and Wang, Zhu}, title={A {FOM/ROM} Hybrid Approach for Accelerating Numerical Simulations}, journal={Journal of Scientific Computing}, volume={89}, number={3}, pages={61}, year={2021}, doi={10.1007/s10915-021-01668-9}, eprint={2103.08642}, archivePrefix={arXiv}}
@article{riffaud2025hybrid, author={Riffaud, S{\'e}bastien}, title={Accurate and robust predictions for model order reduction via an adaptive, hybrid {FOM/ROM} approach}, journal={Journal of Computational Physics}, volume={523}, pages={113677}, year={2025}, doi={10.1016/j.jcp.2024.113677}}
```

### B36. Solid-mechanics partitioned ROMs with a full-order zone that follows the nonlinearity
- **Citations:**
  - P. Kerfriden, O. Goury, T. Rabczuk, S. P. A. Bordas, "A partitioned model order reduction approach to rationalise computational expenses in nonlinear fracture mechanics," CMAME 256:169–188, 2013, DOI 10.1016/j.cma.2012.12.004, arXiv:1208.3940. Abstract and keyword passages read.
  - A. Radermacher, S. Reese, "Model reduction in elastoplasticity: proper orthogonal decomposition combined with adaptive sub-structuring," Comput. Mech. 54(3):677–687, 2014, DOI 10.1007/s00466-014-1020-6. Metadata only.
  - A. Corigliano, M. Dossi, S. Mariani, "Model Order Reduction and domain decomposition strategies for the solution of the dynamic elastic–plastic structural problem," CMAME 290:127–155, 2015, DOI 10.1016/j.cma.2015.02.021. Metadata only.
  - J. Baiges, R. Codina, S. Idelsohn, "A domain decomposition strategy for reduced order models. Application to the incompressible Navier–Stokes equations," CMAME 267:23–42, 2013, DOI 10.1016/j.cma.2013.08.001. Abstract only.
- **What they do:**
  - Kerfriden et al.: domain decomposition plus POD "to focus the numerical effort… around the zones where damage propagates. No a priori knowledge of the damage pattern is required"; the framework "enables us to switch from reduced local solvers to 'truth'" solvers.
  - Radermacher & Reese and Corigliano et al.: per Mondal et al., a subdomain "switches to a FOM once plasticity is detected… switching is one-way".
  - Baiges et al.: restriction of ROM bases to subdomains with a hybrid full-order/reduced-order extension and interface penalty terms.
- **Overlap:** a physics-triggered ROM→FOM switch of subdomains. **Difference:** one-way or damage-driven; quasi-static or structural dynamics; subdomain-specific linear bases; no advection.
- **Code:** none found.
```bibtex
@article{kerfriden2013partitioned, author={Kerfriden, P. and Goury, O. and Rabczuk, T. and Bordas, S. P. A.}, title={A partitioned model order reduction approach to rationalise computational expenses in nonlinear fracture mechanics}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={256}, pages={169--188}, year={2013}, doi={10.1016/j.cma.2012.12.004}, eprint={1208.3940}, archivePrefix={arXiv}}
@article{radermacher2014substructuring, author={Radermacher, Annika and Reese, Stefanie}, title={Model reduction in elastoplasticity: proper orthogonal decomposition combined with adaptive sub-structuring}, journal={Computational Mechanics}, volume={54}, number={3}, pages={677--687}, year={2014}, doi={10.1007/s00466-014-1020-6}}
@article{corigliano2015mor, author={Corigliano, A. and Dossi, M. and Mariani, S.}, title={Model Order Reduction and domain decomposition strategies for the solution of the dynamic elastic--plastic structural problem}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={290}, pages={127--155}, year={2015}, doi={10.1016/j.cma.2015.02.021}}
@article{baiges2013dd, author={Baiges, Joan and Codina, Ramon and Idelsohn, Sergio}, title={A domain decomposition strategy for reduced order models. Application to the incompressible {Navier--Stokes} equations}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={267}, pages={23--42}, year={2013}, doi={10.1016/j.cma.2013.08.001}}
```

### B37. Items requested but not verified
- **Constantine & Iaccarino,** "Reduced order models for parameterized hyperbolic conservations laws with shock reconstruction" (CTR Annual Research Briefs, 2012). Could not obtain; Crossref has no record and the CTR pages I tried returned nothing or 404. Citation unverified; do not cite without the PDF in hand.
- **Nguyen/Peraire, "model and mesh adaptation" with hybridised DG.** No such paper found. Searches returned HDG reduced-basis work (Vidal-Codina, Nguyen, Giles, Peraire, 2015) without mesh/model co-adaptation. The work matching the description is Yano's (B8).
- **Hedayat, Padovan, Duraisamy,** "Toward Adaptive Non-Intrusive Reduced-Order Models: Design and Challenges," arXiv:2602.11378 (Mondal et al. cite it as Struct. Multidiscip. Optim. 69:151, 2026; not checked against Crossref). Abstract read: online refits of basis and operators (adaptive OpInf/NiTROM) on a perturbed lid-driven cavity; single domain, no decomposition.
- **Sarna & Grundel,** "Hyper-reduction for parametrized transport dominated problems via online-adaptive reduced meshes," arXiv:2003.06362. Abstract read: the reduced (sample) mesh is moved with parameter-dependent shifts; adaptivity of the hyper-reduction mesh, not of the trial space.

## 6. Searches for anything closer

Queries were run on the arXiv API (title and full-text field searches) and web search. Outcomes:

| Target | Result |
|---|---|
| ROM on quadtree/octree with online refinement | No hit. Closest: B9 (POD on 2:1 block trees, data analysis only), B6, B10. |
| "hp-adaptive reduced basis" | Eftang–Patera–Rønquist (parameter-domain hp; B16), Yano spatio-parameter adaptivity (offline; B8, B10). Nothing with online physical-space hp switching between polynomial and reduced cells. |
| "ROM with adaptive mesh refinement online" | Carlberg (B1), Etter & Carlberg (B2), Gao & Zahr (B10). All algebraic or steady. |
| "h-adaptive nonlinear manifold", "multiresolution autoencoder ROM" | Only Liu, Ponce, Brunton, Kutz, "Multiresolution Convolutional Autoencoders," arXiv:2004.04946 (title only; an architecture paper, not a projection ROM). No h-adaptive NM-ROM found. |
| "local reduced basis shared across levels", "size-/scale-conditioned local basis" | No hit beyond RBE geometric parametrisation (B17, B18, B26) and same-size sharing (B22, B24). |
| Neural trial spaces inside DG elements | Search-result level only, not read: "Local randomized neural networks with discontinuous Galerkin methods" (J. Comput. Appl. Math., ScienceDirect S0377042724000797) and "DGNN/DGNet: a neural PDE solver induced by DG methods," arXiv:2503.10021 (a separate network per element). These are solvers trained per problem, not pre-trained reduced spaces evolved by projection; they may belong to another cluster's review. |

**Residual risk.** I did not search the CROM / neural-field ROM, Neural Galerkin, or learned-discretisation literatures in depth. A shared, coordinate-based local decoder evolved by tangent-space projection could have antecedents there that this cluster would not surface.

# C. Summary matrix (✓ present, ✗ absent, ~ partial)

| Work | Local reduced space per cell/subdomain | Same space shared across cells | Shared across sizes/levels | Nonlinear decoder | FOM and ROM regions coexist | Online region switching | Mesh/tree adaptivity online | Time-dependent advection-dominated test | Unseen initial conditions |
|---|---|---|---|---|---|---|---|---|---|
| Carlberg 2015 | ✗ (algebraic) | ✗ | ✗ | ✗ | ~ (refined limit = FOM) | ~ (basis splitting, reset) | ✗ | ✓ (1D inviscid Burgers) | ✗ |
| Etter & Carlberg 2020 | ✗ | ✗ | ✗ | ✗ | ~ | ~ (refine + compress) | ✗ | ✗ | ✗ |
| Ullmann et al. 2016 | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | offline only | ✓ (2D Burgers) | ✗ (scalar amplitude, reproductive) |
| RBE / SCRBE (B17–B18) | ✓ | ✓ | ✓ (geometric map) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Chung et al. 2024 | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | n/a (steady) |
| Zanardi et al. 2024 | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✓ (2D Burgers) | ✓ |
| Ebrahimi & Yano 2026 | ✓ | ✓ | ✓ (geometric params) | ✗ | ✗ | ~ (fidelity levels) | ✗ | ✗ | ✗ |
| DGDD 2021 | ✓ | ✗ | ✗ | ✗ | ✓ (DG flux) | ✗ (future work) | ✗ | ✓ (Euler) | ✗ |
| Zucatti & Zahr 2023 | ✗ (global) | – | – | ✗ | ✓ | ✓ (error-driven, cell set) | ✗ | ✓ (Euler) | n/a (training-free) |
| Mondal et al. 2026 | ✓ | ✗ | ✗ | ✗ | ✓ (Schwarz) | ✓ (RL, two-way) | ✗ | ✓ (1D) | ✓ |
| Gao & Zahr 2023 | ✗ (global + local FE) | – | – | ✗ | ✓ | ✓ (DWR, steady, growth only) | ~ (h-refine local region) | ✗ | ✗ |
| Feng et al. 2021 / Riffaud 2025 | ✗ | – | – | ✗ | in time only | ✓ (temporal) | ✗ | ✓ | n/a (on-the-fly) |

No single work I found combines a shared nonlinear local space across sizes, element-wise two-way switching to a polynomial space, and online tree adaptivity. Each ingredient individually has a precedent listed above, and the prior-work section should say so.
