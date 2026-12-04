<!-- Source material for PRIOR-WORK.md. Cluster: multiresolution / adaptive DG, and tree-structured or locally-latent neural representations. -->

> **Provenance and reading depth (read this first).** This file is the unedited report of a delegated literature
> search run on 2026-12-04 for the positioning task (one searcher per cluster; PDFs were downloaded and converted to
> text, then read as stated in each entry's "Read" field). It is kept as source material. **"Full text" in these
> entries usually means targeted reading of the named sections, not a cover-to-cover read**; anything marked
> "abstract only", "metadata only", "from prior knowledge" or "unverified" must be read before it is characterised in
> print. The PDFs were in a session scratch folder and are not kept. "Our method" in these entries is the searcher's
> paraphrase of the brief; the checked description of the method is in PRIOR-WORK.md section 1. Where this file and
> PRIOR-WORK.md disagree, PRIOR-WORK.md is the reviewed statement.

# Prior-work report, cluster D: classical neighbours of the polynomial tree, and tree-structured / locally-latent neural representations

No prior work was found that combines all of: one decoder shared across cells and tree levels, conditioned on cell size, inside an online-adaptive tree solver with equation-projected latent dynamics. The closest threats are listed in section 0.

Scope notes that apply to every entry:
- PDFs and extracted text are in a session scratch folder (not kept) (arXiv ids as filenames, plus `igpm311`, `igpm375`, `alpert2002`, `persson_peraire`, `dgdd`, `adarnet`).
- "Full text obtained" means the PDF was downloaded and I read the abstract, introduction and the method/experiment passages relevant to the overlap question by targeted passes. I did not read any paper cover to cover; no entry should be cited for a detail not stated here.
- arXiv metadata (authors, title, date, journal-ref/DOI where present) was verified through the arXiv API. Journal metadata for classics was verified through Crossref. Conference venues marked "[venue unverified]" come from memory or the task statement only.
- Licences were not checked except Trixi.jl (MIT, stated in its paper).

---

## 0. Bottom line for the referee-facing section

**Most dangerous prior art, in order of threat:**

1. **Zanardi, Diaz, Chung, Panesi, Choi 2024 (arXiv 2412.00507).** One interior autoencoder shared by all subdomains, 2D time-dependent viscous Burgers (ν = 1e-3), residual-minimising (LSPG-type) latent dynamics, random unseen initial conditions, deployment on a domain 25× larger than training. This is the nearest "shared local decoder + equation-based dynamics + unseen ICs + Burgers" paper. It has no tree, no multiple scales, no size conditioning, no online adaptivity, no polynomial/decoder switching, and uses FD + implicit SQP, not DG.
2. **Riffaud, Bergmann, Farhat, Grimberg, Iollo 2021 (DGDD, JCP 437).** DG in which some regions use polynomial shape functions and others use reduced (POD) shape functions, coupled only through numerical fluxes. This is the precedent for "a DG mesh whose cells carry either polynomials or a learned reduced space". Partition is fixed a priori, basis is linear and region-specific, no tree.
3. **Yuan & Shu 2006 (JCP 218).** The best reference for the objection "a decoder leaf is just a non-polynomial DG space". Their spaces are linear (fixed exponential/trigonometric functions); ours is a nonlinear manifold with tangent-space projection, so the objection holds for the flux coupling but not for the approximation class.
4. **ACORN (Martel et al. 2021).** One network shared by all blocks of an adaptive quadtree/octree "regardless of position or scale", conditioned on a multiscale block coordinate, with online split/merge. Representation of one static signal only; no PDE, no dynamics, no generalisation across signals.
5. **Zhuang, Zambrano, Duraisamy 2026 (WAMRViT, arXiv 2610.04044).** 2:1-balanced quadtree, shared leaf tokenizer and output projection across levels, level-conditioning, online refine/coarsen during rollout with mean-conservative transfer. Dynamics are a learned transformer, not equation-projected.
6. **Local Implicit Grids (Jiang et al. 2020).** Decoder trained as an autoencoder on patches, deployed with per-cell latents on unseen scenes. This is the direct ancestor of "train on patches, tile at test time". Single scale, uniform grid, geometry only.
7. **Carlberg 2015 / Etter & Carlberg 2020.** Tree-structured online h-refinement of a reduced basis with a sensor. Linear subspace, algebraic tree, not spatial quadtree leaves with a shared decoder.
8. **Neural Galerkin / INSR / CROM.** Tangent-space (Dirac–Frenkel) or optimisation-based projected dynamics on neural parameterisations. Global parameterisations, no DG, no tree.

**One correction to the brief:** NGLOD as published does **not** use one MLP across levels of detail. The paper states "small MLP neural networks f_θ1:Lmax … with parameters θ1:Lmax = {θ1, …, θLmax} for each LOD". The one-network-across-scales claim belongs to ACORN, not NGLOD.

**Explicit "nothing found" searches (web search, extended mode unless noted).** No work found matching the full combination. Queries used:
- `quadtree OR octree autoencoder reduced order model adaptive mesh refinement nonlinear manifold latent space PDE solver`
- `discontinuous Galerkin neural network local basis element-wise decoder latent … implicit neural representation per element time-dependent`
- `patch-based autoencoder reduced order model domain decomposition unseen initial conditions local latent time-dependent PDE "patch"`
- `"adaptive mesh refinement" neural implicit representation PDE solver time-dependent local latent grid "feature grid" Neural Galerkin OR "evolutional" multiresolution hash encoding`
- `"scale-conditioned" OR "resolution-conditioned" OR "cell-size conditioned" neural basis function decoder shared across levels adaptive mesh PDE hypernetwork local element`
- `octree autoencoder adaptive mesh refinement flow field compression … AMR data "octree" convolutional autoencoder CFD`
- `finite element neural network enrichment learned local basis functions hypernetwork subgrid … discontinuous Galerkin advection-dominated latent per element`
- `"adaptive mesh refinement" autoencoder OR "latent" "quadtree" neural network PDE surrogate "AMR" learned simulation`
- `implicit neural representation hypernetwork local patches PDE solver "time integration" latent per patch "shared decoder" domain decomposition … unseen initial conditions Burgers`
- `hybrid full-order reduced-order model element-wise switching indicator discontinuous Galerkin "reduced basis" … "troubled cell" ROM FOM coupling autoencoder`
- `learned subgrid basis "discontinuous Galerkin" neural network "basis functions" learned per-element … DG Burgers latent element`
- `"hierarchical" OR "multilevel" latent "discontinuous Galerkin" autoencoder OR "neural" "element-wise latent" OR "per-element latent" "tangent space" projection`
- `time-stepping PDE solver "latent grid" OR "feature grid" evolve local latent codes shared MLP decoder PDE residual projection "Neural Galerkin" …`
- `quadtree OR octree hypernetwork "leaf" latent code shared decoder all levels "level of detail" conditioned on cell size simulation physics PDE`
- `"domain decomposition" autoencoder shared across subdomains latent dynamics PDE generalize larger domain unseen initial conditions … Burgers 2D "nonlinear manifold" 2025 2026`
- `autoencoder local patches "adaptive mesh refinement" reduced-order model latent "refinement level" … hp-adaptive hybrid polynomial neural element solver 2025 2026`
- `octree OR quadtree "implicit neural representation" OR "neural field" adaptive PDE simulation time-stepping … "sparse voxel" fluid simulation`

**Specific "nothing found" results:**
- No octree/quadtree autoencoder trained on AMR-native flow data for compression or ROM. Nearest are NIF (handles AMR data mesh-free), the multiresolution CAE of Liu et al. (uniform grids, progressive refinement of the network), an octree U-Net for hemodynamics (arXiv 2302.06557, abstract-level only), and WAMRViT.
- No "octree nonlinear-manifold ROM" or "latent-space simulation on an octree".
- No DG method with per-element latent codes and a shared trained decoder. Nearest are DGNN (one independent MLP per element, PINN-style training) and LRNN-DG (random-feature local bases).
- No Neural Galerkin or INSR variant with per-cell latents on a grid or tree evolved by residual projection.
- No decoder conditioned on a non-dimensional cell-size feature such as log2(ν/h). Scale conditioning exists only as a level index (ACORN block coordinate, WAMRViT RoPE level axis).

**Coverage limits.** Web search is US-only and snippet-based, so absence is evidence, not proof. Late-2026 arXiv items surfaced by search were checked at abstract level only. Works named in the brief that I did not obtain: Gerhard et al. 2015 (JSC), Archibald–Fann–Shelton 2011, Yuan–Shu 2006 full text, Kopriva 1996, Mavriplis 1994, Cohen–Dahmen–DeVore 2001, the Trefftz survey, and deal.II/Nektar++/Dendro/Basilisk papers. AMRNet was not searched for at all, and a targeted search for the Guo–Cheng 2016 sparse-grid paper returned only Crossref metadata.

---

## PART 1. Classical neighbours of the polynomial tree

### 1.1 Alpert, Beylkin, Gines, Vozovoi 2002
- **Citation:** B. Alpert, G. Beylkin, D. Gines, L. Vozovoi, "Adaptive Solution of Partial Differential Equations in Multiwavelet Bases", J. Comput. Phys. 182(1):149–190, 2002. DOI 10.1006/jcph.2002.7160. https://math.nist.gov/~BAlpert/mwpde.pdf
- **Read:** full text obtained (author copy); abstract and introduction read, body skimmed.
- **What it does:** Builds representations of derivative and exponential operators in bases of Legendre-type multiwavelets (piecewise polynomials on dyadic cells with vanishing moments). Uses them for an adaptive scheme for nonlinear time-dependent PDEs, with "exact linear part" exponential time stepping. Adaptivity is by thresholding multiwavelet coefficients. Examples are the heat equation and Burgers' equation.
- **Overlap:** piecewise-polynomial basis on a dyadic tree, with refinement decided by the size of high-order/detail coefficients. This is the origin of the multiwavelet-DG lineage and of the Legendre scaling-function tree. **Difference:** all degrees of freedom are linear multiwavelet coefficients; no learned basis, no non-polynomial cells; weak-form operator representation rather than DG fluxes.
- **Tests:** time-dependent advection-dominated: yes (Burgers). Unseen ICs: n/a (solver). Online adaptivity: yes.
- **Code:** none stated.
```bibtex
@article{alpert2002adaptive, author={Alpert, B. and Beylkin, G. and Gines, D. and Vozovoi, L.}, title={Adaptive Solution of Partial Differential Equations in Multiwavelet Bases}, journal={Journal of Computational Physics}, volume={182}, number={1}, pages={149--190}, year={2002}, doi={10.1006/jcph.2002.7160}}
```

### 1.2 Hovhannisyan, Müller, Schäfer 2014
- **Citation:** N. Hovhannisyan, S. Müller, R. Schäfer, "Adaptive multiresolution discontinuous Galerkin schemes for conservation laws", Math. Comp. 83(285):113–151, 2014 (online 2013). DOI 10.1090/S0025-5718-2013-02732-9. Preprint IGPM 311 (2010): https://www.igpm.rwth-aachen.de/Download/reports/mueller/igpm-HMS-311.pdf
- **Read:** IGPM preprint 311 obtained (not the final journal text); abstract, introduction and table of contents read.
- **What it does:** Multiresolution analysis of the DG solution on nested grids using multiwavelets. Hard thresholding of the detail-coefficient array drives local refinement and coarsening instead of an error estimator. A prediction strategy enlarges the significant set before each step so that features moving within the step are captured. Analysis shows the adaptive solution keeps the accuracy of the reference scheme on the uniformly refined mesh. Limiters (van Leer, Shu) are included.
- **Overlap:** this is the rigorous version of "split/merge driven by size of high-order local coefficients, with a buffer for moving features". The prediction step is the classical counterpart of a buffer zone. Two-scale relations give exact prolongation and L2-orthogonal restriction. **Difference:** the indicator is the multiwavelet detail between levels, not the highest modal coefficients within a cell; all cells are polynomial; 1D scalar focus.
- **Tests:** time-dependent hyperbolic conservation laws: yes. Online adaptivity: yes.
- **Code:** none stated.
```bibtex
@article{hovhannisyan2014adaptive, author={Hovhannisyan, Nune and M{\"u}ller, Siegfried and Sch{\"a}fer, Roland}, title={Adaptive multiresolution discontinuous {G}alerkin schemes for conservation laws}, journal={Mathematics of Computation}, volume={83}, number={285}, pages={113--151}, year={2014}, doi={10.1090/S0025-5718-2013-02732-9}}
```

### 1.3 Gerhard & Müller 2016
- **Citation:** N. Gerhard, S. Müller, "Adaptive multiresolution discontinuous Galerkin schemes for conservation laws: multi-dimensional case", Comput. Appl. Math. 35(2):321–349, 2016 (online 2014). DOI 10.1007/s40314-014-0134-y. Preprint IGPM 375: https://www.igpm.rwth-aachen.de/Download/reports/pdf/IGPM375.pdf
- **Read:** IGPM preprint 375 obtained; abstract, introduction and section headings read.
- **What it does:** Extends 1.2 to several dimensions on triangular and quadrilateral grid hierarchies. Multiwavelets are constructed on dyadic Cartesian and triangular hierarchies; thresholding gives local adaptation. The threshold value is chosen by parameter studies so the adaptive solution matches the uniform reference accuracy. Tests include linear transport, inviscid Burgers and two further nonlinear cases; a Barth–Jespersen limiter is used.
- **Overlap:** 2D quadrilateral dyadic hierarchy = quadtree; thresholded high-order details as split/merge criterion; Burgers. **Difference:** inviscid, limiter-based; all-polynomial; no learned component.
- **Tests:** advection-dominated time-dependent: yes (2D). Online adaptivity: yes.
- **Code:** none stated.
```bibtex
@article{gerhard2016adaptive, author={Gerhard, Nils and M{\"u}ller, Siegfried}, title={Adaptive multiresolution discontinuous {G}alerkin schemes for conservation laws: multi-dimensional case}, journal={Computational and Applied Mathematics}, volume={35}, number={2}, pages={321--349}, year={2016}, doi={10.1007/s40314-014-0134-y}}
```

### 1.4 Gerhard, Iacono, May, Müller, Schäfer 2015
- **Citation:** N. Gerhard, F. Iacono, G. May, S. Müller, R. Schäfer, "A High-Order Discontinuous Galerkin Discretization with Multiwavelet-Based Grid Adaptation for Compressible Flows", J. Sci. Comput. 62(1):25–52, 2015 (online 2014). DOI 10.1007/s10915-014-9846-9.
- **Read:** could not obtain full text. Metadata from Crossref; content from the title and from how 1.3 positions it (secondary).
- **What it does (secondary):** applies the multiwavelet grid-adaptation concept of 1.2/1.3 to a high-order DG solver for compressible flow.
- **Overlap / difference:** as 1.3, for systems. Cite as the compressible-flow instance; do not attribute details.
- **Tests:** compressible flow (per title). Online adaptivity: yes (per title).
- **Code:** unknown.
```bibtex
@article{gerhard2015highorder, author={Gerhard, Nils and Iacono, Francesca and May, Georg and M{\"u}ller, Siegfried and Sch{\"a}fer, Roland}, title={A High-Order Discontinuous {G}alerkin Discretization with Multiwavelet-Based Grid Adaptation for Compressible Flows}, journal={Journal of Scientific Computing}, volume={62}, number={1}, pages={25--52}, year={2015}, doi={10.1007/s10915-014-9846-9}}
```

### 1.5 Vuik & Ryan 2014
- **Citation:** M. J. Vuik, J. K. Ryan, "Multiwavelet troubled-cell indicator for discontinuity detection of discontinuous Galerkin schemes", J. Comput. Phys. 270:138–160, 2014. DOI 10.1016/j.jcp.2014.03.047. arXiv:1409.3699.
- **Read:** full text obtained (arXiv); abstract and introduction read.
- **What it does:** Decomposes the DG solution into a global average plus multiwavelet differences between levels. The highest-level multiwavelet coefficients are used as a global troubled-cell indicator. A limiter is applied only in flagged cells. Tested in 1D and 2D and compared with the subcell-resolution and KXRCF indicators.
- **Overlap:** a modal high-order-coefficient sensor that switches cell treatment. Our polynomial↔decoder switch is the same kind of device with a different action. **Difference:** triggers a limiter, not a change of approximation space or of mesh.
- **Tests:** time-dependent hyperbolic: yes. Online: the indicator is evaluated each step.
- **Code:** none stated.
```bibtex
@article{vuik2014multiwavelet, author={Vuik, Mathea J. and Ryan, Jennifer K.}, title={Multiwavelet troubled-cell indicator for discontinuity detection of discontinuous {G}alerkin schemes}, journal={Journal of Computational Physics}, volume={270}, pages={138--160}, year={2014}, doi={10.1016/j.jcp.2014.03.047}, eprint={1409.3699}, archivePrefix={arXiv}}
```

### 1.6 Archibald, Fann, Shelton 2011
- **Citation:** R. Archibald, G. Fann, W. Shelton, "Adaptive discontinuous Galerkin methods in multiwavelets bases", Appl. Numer. Math. 61(7):879–890, 2011. DOI 10.1016/j.apnum.2011.02.005.
- **Read:** could not obtain; metadata from Crossref only. Content below is from the title and from memory, **unverified**.
- **What it does (unverified):** adaptive DG formulated directly in a multiwavelet basis, with coefficient thresholding for adaptivity.
- **Overlap / difference:** same family as 1.1–1.3; cite only as a member of the lineage.
- **Tests / Code:** not verified.
```bibtex
@article{archibald2011adaptive, author={Archibald, Rick and Fann, George and Shelton, William}, title={Adaptive discontinuous {G}alerkin methods in multiwavelets bases}, journal={Applied Numerical Mathematics}, volume={61}, number={7}, pages={879--890}, year={2011}, doi={10.1016/j.apnum.2011.02.005}}
```

### 1.7 Guo & Cheng 2016 and 2017
- **Citations:** (a) W. Guo, Y. Cheng, "A Sparse Grid Discontinuous Galerkin Method for High-Dimensional Transport Equations and Its Application to Kinetic Simulations", SIAM J. Sci. Comput. 38(6):A3381–A3409, 2016. DOI 10.1137/16M1060017. (b) W. Guo, Y. Cheng, "An Adaptive Multiresolution Discontinuous Galerkin Method for Time-Dependent Transport Equations in Multidimensions", SIAM J. Sci. Comput. 39(6):A2962–A2992, 2017. DOI 10.1137/16M1083190. arXiv:1607.01822.
- **Read:** (a) Crossref metadata only. (b) full text obtained; abstract and introduction read.
- **What (b) does:** Adaptive multiresolution DG built from multiwavelets on tensorised nested grids. Adaptivity is by thresholding the hierarchical coefficients ("hierarchical surplus") as the refine/coarsen indicator. RKDG time stepping. Linear variable-coefficient transport, aimed at Vlasov–Poisson.
- **Overlap:** hierarchical-coefficient thresholding for refine and coarsen with explicit RK. **Difference:** degrees of freedom live on all levels of a hierarchical basis (sparse-grid style), not on leaves of a 2:1 tree; linear problems; no learned basis.
- **Tests:** advection-dominated time-dependent: yes (linear). Online adaptivity: yes.
- **Code:** see 1.9 (AdaM-DG).
```bibtex
@article{guo2016sparse, author={Guo, Wei and Cheng, Yingda}, title={A Sparse Grid Discontinuous {G}alerkin Method for High-Dimensional Transport Equations and Its Application to Kinetic Simulations}, journal={SIAM Journal on Scientific Computing}, volume={38}, number={6}, pages={A3381--A3409}, year={2016}, doi={10.1137/16M1060017}}
@article{guo2017adaptive, author={Guo, Wei and Cheng, Yingda}, title={An Adaptive Multiresolution Discontinuous {G}alerkin Method for Time-Dependent Transport Equations in Multidimensions}, journal={SIAM Journal on Scientific Computing}, volume={39}, number={6}, pages={A2962--A2992}, year={2017}, doi={10.1137/16M1083190}, eprint={1607.01822}, archivePrefix={arXiv}}
```

### 1.8 Huang & Cheng 2020
- **Citation:** J. Huang, Y. Cheng, "An Adaptive Multiresolution Discontinuous Galerkin Method with Artificial Viscosity for Scalar Hyperbolic Conservation Laws in Multidimensions", SIAM J. Sci. Comput. 42(5):A2943–A2973, 2020. DOI 10.1137/19M126565X. arXiv:1906.00829.
- **Read:** full text obtained; abstract, introduction and the definitions of leaf elements read.
- **What it does:** Extends 1.7(b) to nonlinear scalar conservation laws. Interpolatory multiwavelets are used to evaluate nonlinear volume and edge integrals efficiently. Artificial viscosity is added for shocks and acts only on leaf elements. Adaptivity is by automatic thresholding of hierarchical surplus. Tests are Burgers and KPP problems in multiple dimensions.
- **Overlap:** adaptive tree DG for Burgers with a treatment that is applied leaf-by-leaf according to a local indicator. **Difference:** the leaf-local treatment is artificial viscosity, not a different approximation space; multiwavelet hierarchy rather than leaf-only DOFs.
- **Tests:** advection-dominated time-dependent: yes (Burgers, KPP). Online adaptivity: yes.
- **Code:** AdaM-DG, https://github.com/JuntaoHuang/adaptive-multiresolution-DG (URL from 1.9).
```bibtex
@article{huang2020adaptive, author={Huang, Juntao and Cheng, Yingda}, title={An Adaptive Multiresolution Discontinuous {G}alerkin Method with Artificial Viscosity for Scalar Hyperbolic Conservation Laws in Multidimensions}, journal={SIAM Journal on Scientific Computing}, volume={42}, number={5}, pages={A2943--A2973}, year={2020}, doi={10.1137/19M126565X}, eprint={1906.00829}, archivePrefix={arXiv}}
```

### 1.9 Tao, Huang, Liu, Guo, Cheng 2022; and the review Huang, Guo, Cheng 2022
- **Citations:** (a) Z. Tao, J. Huang, Y. Liu, W. Guo, Y. Cheng, "An Adaptive Multiresolution Ultra-weak Discontinuous Galerkin Method for Nonlinear Schrödinger Equations", Commun. Appl. Math. Comput. 4(1):60–83, 2022 (online 2021). DOI 10.1007/s42967-020-00096-0. arXiv:2007.01471. (b) J. Huang, W. Guo, Y. Cheng, "Adaptive sparse grid discontinuous Galerkin method: review and software implementation", arXiv:2211.01531, 2022 (preprint; journal status not checked).
- **Read:** (a) full text obtained, abstract and introduction read. (b) full text obtained, abstract and introduction read.
- **What they do:** (a) applies the adaptive multiresolution framework with an ultra-weak DG formulation to NLS and coupled NLS; captures solitons and blow-up. (b) reviews the adaptive sparse-grid DG family and documents the C++ package AdaM-DG for linear and nonlinear PDEs.
- **Overlap / difference:** same adaptive mechanism as 1.7–1.8 applied to dispersive problems; not advection-dominated. No learned component.
- **Tests:** time-dependent yes; advection-dominated no for (a). Online adaptivity: yes.
- **Code:** https://github.com/JuntaoHuang/adaptive-multiresolution-DG (stated in (b)).
```bibtex
@article{tao2022adaptive, author={Tao, Zhanjing and Huang, Juntao and Liu, Yuan and Guo, Wei and Cheng, Yingda}, title={An Adaptive Multiresolution Ultra-weak Discontinuous {G}alerkin Method for Nonlinear {S}chr{\"o}dinger Equations}, journal={Communications on Applied Mathematics and Computation}, volume={4}, number={1}, pages={60--83}, year={2022}, doi={10.1007/s42967-020-00096-0}, eprint={2007.01471}, archivePrefix={arXiv}}
@misc{huang2022adamdg, author={Huang, Juntao and Guo, Wei and Cheng, Yingda}, title={Adaptive sparse grid discontinuous {G}alerkin method: review and software implementation}, year={2022}, eprint={2211.01531}, archivePrefix={arXiv}}
```

### 1.10 Persson & Peraire 2006
- **Citation:** P.-O. Persson, J. Peraire, "Sub-Cell Shock Capturing for Discontinuous Galerkin Methods", 44th AIAA Aerospace Sciences Meeting and Exhibit, AIAA paper 2006-112, 2006. DOI 10.2514/6.2006-112. https://persson.berkeley.edu/pub/persson06shock.pdf
- **Read:** full text obtained; abstract and section II.C (discontinuity sensor) read.
- **What it does:** Writes the element solution in an orthogonal modal basis and defines the sensor S_e as the energy fraction in the highest-order modes (solution minus its order-(p−1) truncation, normalised by the solution). Argues from Fourier-coefficient decay that S_e scales like 1/p^4 for continuous solutions. Uses s_e = log10 S_e with a smooth switch to add element-wise artificial viscosity of size ~h/p, giving sub-cell shock profiles.
- **Overlap:** our sensor ("size of the highest-degree modal coefficients") is this sensor. It must be cited as the source. **Difference:** they use it to switch on viscosity; we use it to drive split/merge and the polynomial↔decoder switch.
- **Tests:** compressible flow with shocks. No mesh adaptivity.
- **Code:** none stated.
```bibtex
@inproceedings{persson2006subcell, author={Persson, Per-Olof and Peraire, Jaime}, title={Sub-Cell Shock Capturing for Discontinuous {G}alerkin Methods}, booktitle={44th AIAA Aerospace Sciences Meeting and Exhibit}, year={2006}, doi={10.2514/6.2006-112}}
```

### 1.11 Mavriplis 1994
- **Citation:** C. Mavriplis, "Adaptive mesh strategies for the spectral element method", Comput. Methods Appl. Mech. Engrg. 116(1–4):77–86, 1994. DOI 10.1016/S0045-7825(94)80010-3.
- **Read:** could not obtain; Crossref metadata only. Content is from memory, **unverified**.
- **What it does (unverified):** uses the decay rate of the Legendre spectrum within each spectral element as an a posteriori error and smoothness estimate to choose between h- and p-refinement.
- **Overlap / difference:** the modal-decay indicator family our sensor belongs to; cite alongside 1.10 as the earlier modal-decay reference, with the caveat that I did not read it.
```bibtex
@article{mavriplis1994adaptive, author={Mavriplis, Catherine}, title={Adaptive mesh strategies for the spectral element method}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={116}, number={1--4}, pages={77--86}, year={1994}, doi={10.1016/S0045-7825(94)80010-3}}
```

### 1.12 Kopriva 1996; Kopriva, Woodruff, Hussaini 2002 (mortars for non-conforming faces)
- **Citations:** (a) D. A. Kopriva, "A Conservative Staggered-Grid Chebyshev Multidomain Method for Compressible Flows. II. A Semi-Structured Method", J. Comput. Phys. 128(2):475–488, 1996. DOI 10.1006/jcph.1996.0225. (b) D. A. Kopriva, S. L. Woodruff, M. Y. Hussaini, "Computation of electromagnetic scattering with a non-conforming discontinuous spectral element method", Int. J. Numer. Methods Engrg. 53(1):105–122, 2002 (online 2001). DOI 10.1002/nme.394.
- **Read:** neither obtained. Metadata from Crossref; content is a **secondary description** from later papers surfaced by search (notably arXiv:1712.10234, Friedrich et al.).
- **What they do (secondary):** a non-conforming face is replaced by mortars; solution traces are moved onto the mortar by discrete or exact L2 projection, the numerical flux is computed there, and the flux is projected back. The secondary source also notes the standard mortar approach does not by itself guarantee entropy stability for nonlinear problems.
- **Overlap:** our "flux on the fine faces" at 2:1 interfaces is this construction. **Difference:** none of substance for polynomial–polynomial faces. Polynomial–decoder and decoder–decoder faces are outside what these papers cover.
```bibtex
@article{kopriva1996conservative, author={Kopriva, David A.}, title={A Conservative Staggered-Grid {C}hebyshev Multidomain Method for Compressible Flows. {II}. {A} Semi-Structured Method}, journal={Journal of Computational Physics}, volume={128}, number={2}, pages={475--488}, year={1996}, doi={10.1006/jcph.1996.0225}}
@article{kopriva2002computation, author={Kopriva, David A. and Woodruff, Stephen L. and Hussaini, M. Y.}, title={Computation of electromagnetic scattering with a non-conforming discontinuous spectral element method}, journal={International Journal for Numerical Methods in Engineering}, volume={53}, number={1}, pages={105--122}, year={2002}, doi={10.1002/nme.394}}
```

### 1.13 AMR-DG frameworks and tree infrastructure
- **Citations (metadata verified; content not read unless stated):**
  - C. Burstedde, L. C. Wilcox, O. Ghattas, "p4est: Scalable Algorithms for Parallel Adaptive Mesh Refinement on Forests of Octrees", SIAM J. Sci. Comput. 33(3):1103–1133, 2011. DOI 10.1137/100791634. Crossref only.
  - H. Ranocha, M. Schlottke-Lakemper, A. R. Winters, E. Faulhaber, J. Chan, G. J. Gassner, "Adaptive numerical simulations with Trixi.jl: A case study of Julia for scientific computing", Proc. JuliaCon Conferences, 2022. DOI 10.21105/jcon.00077. arXiv:2108.06476. Full text obtained, skimmed.
  - M. Schlottke-Lakemper, A. R. Winters, H. Ranocha, G. J. Gassner, "A purely hyperbolic discontinuous Galerkin approach for self-gravitating gas dynamics", J. Comput. Phys. 442:110467, 2021. DOI 10.1016/j.jcp.2021.110467. Crossref only.
  - W. Bangerth, R. Hartmann, G. Kanschat, "deal.II—A general-purpose object-oriented finite element library", ACM Trans. Math. Softw. 33(4):24, 2007. DOI 10.1145/1268776.1268779. Crossref only.
  - M. Fernando, D. Neilsen, H. Lim, E. Hirschmann, H. Sundar, "Massively Parallel Simulations of Binary Black Hole Intermediate-Mass-Ratio Inspirals", SIAM J. Sci. Comput. 41(2):C97–C138, 2019. DOI 10.1137/18M1196972 (the Dendro octree framework). Crossref only.
  - S. Popinet, "A quadtree-adaptive multigrid solver for the Serre–Green–Naghdi equations", J. Comput. Phys. 302:336–358, 2015. DOI 10.1016/j.jcp.2015.09.009 (Basilisk). Crossref plus search summary.
  - S. Popinet, "Gerris: a tree-based adaptive solver for the incompressible Euler equations in complex geometries", J. Comput. Phys. 190(2):572–600, 2003. DOI 10.1016/S0021-9991(03)00298-5. Search summary only; not Crossref-checked.
  - Nektar++: I could not verify a citation (Crossref lookup returned unrelated items). Leave out or verify separately.
- **What is verified:** the Trixi.jl paper states support for forests of quadtrees/octrees via p4est, DGSEM with adaptive mesh refinement and sub-cell positivity-preserving limiting, and an MIT licence. A search summary states Basilisk uses quadtree/octree meshes with a wavelet-based error estimate for refinement.
- **What is standard, stated precisely for the paper** (items marked † rest on my knowledge of the field, not on text I verified in this session):
  - 2:1 balance across faces is the default tree constraint (p4est "balance")†.
  - At a 2:1 face the numerical flux is evaluated on the fine sub-faces after L2 projection of the coarse trace (mortar, 1.12; secondary).
  - Refinement uses exact prolongation: the parent polynomial is represented exactly on the children, because the spaces are nested (two-scale relation in 1.2).
  - Coarsening uses L2 projection of the children onto the parent, which preserves cell means and is therefore conservative (1.2; also the "mean-conservative coarsening" language of 2.26).
  - The refinement indicator is a modal-decay or highest-mode sensor (1.10, 1.11) or a multiwavelet detail (1.2, 1.5).
  - Buffer zones: refinement is extended ahead of moving features (prediction strategy, 1.2; Berger–Oliger/Colella-style buffers†).
- **Overlap:** every ingredient of our polynomial tree is standard. The novelty claim must not rest on any of them.
- **Code:** Trixi.jl https://github.com/trixi-framework (MIT, per the paper); P4est.jl https://github.com/trixi-framework/P4est.jl.
```bibtex
@article{burstedde2011p4est, author={Burstedde, Carsten and Wilcox, Lucas C. and Ghattas, Omar}, title={p4est: Scalable Algorithms for Parallel Adaptive Mesh Refinement on Forests of Octrees}, journal={SIAM Journal on Scientific Computing}, volume={33}, number={3}, pages={1103--1133}, year={2011}, doi={10.1137/100791634}}
@article{ranocha2022adaptive, author={Ranocha, Hendrik and Schlottke-Lakemper, Michael and Winters, Andrew R. and Faulhaber, Erik and Chan, Jesse and Gassner, Gregor J.}, title={Adaptive numerical simulations with {T}rixi.jl: A case study of {J}ulia for scientific computing}, journal={Proceedings of the JuliaCon Conferences}, year={2022}, doi={10.21105/jcon.00077}, eprint={2108.06476}, archivePrefix={arXiv}}
@article{schlottke2021purely, author={Schlottke-Lakemper, Michael and Winters, Andrew R. and Ranocha, Hendrik and Gassner, Gregor J.}, title={A purely hyperbolic discontinuous {G}alerkin approach for self-gravitating gas dynamics}, journal={Journal of Computational Physics}, volume={442}, pages={110467}, year={2021}, doi={10.1016/j.jcp.2021.110467}}
@article{bangerth2007dealii, author={Bangerth, W. and Hartmann, R. and Kanschat, G.}, title={deal.{II}---A general-purpose object-oriented finite element library}, journal={ACM Transactions on Mathematical Software}, volume={33}, number={4}, pages={24}, year={2007}, doi={10.1145/1268776.1268779}}
@article{fernando2019massively, author={Fernando, Milinda and Neilsen, David and Lim, Hyun and Hirschmann, Eric and Sundar, Hari}, title={Massively Parallel Simulations of Binary Black Hole Intermediate-Mass-Ratio Inspirals}, journal={SIAM Journal on Scientific Computing}, volume={41}, number={2}, pages={C97--C138}, year={2019}, doi={10.1137/18M1196972}}
@article{popinet2015quadtree, author={Popinet, St{\'e}phane}, title={A quadtree-adaptive multigrid solver for the {S}erre--{G}reen--{N}aghdi equations}, journal={Journal of Computational Physics}, volume={302}, pages={336--358}, year={2015}, doi={10.1016/j.jcp.2015.09.009}}
```

### 1.14 Yuan & Shu 2006 (the "non-polynomial DG space" reference)
- **Citation:** L. Yuan, C.-W. Shu, "Discontinuous Galerkin method based on non-polynomial approximation spaces", J. Comput. Phys. 218(1):295–323, 2006. DOI 10.1016/j.jcp.2006.02.013.
- **Read:** abstract only, via the OSTI record as summarised by search; full text not obtained. Supplemented by the title and abstract-level description of the follow-up note by H. Yang, J. Yoon, J. Comput. Phys. 320:33–39, 2016, DOI 10.1016/j.jcp.2016.05.032.
- **What it does (abstract-level):** develops DG methods whose local approximation spaces consist of non-polynomial elementary functions such as exponentials and trigonometric functions. Reports that choosing the space to fit the PDE and its initial/boundary data often gives more accurate results than polynomial spaces of the same order. The follow-up note shows the approximation criterion they require is satisfied by a wide class of basis functions.
- **Overlap:** this is the best reference for the objection that a decoder leaf is "just" a non-polynomial DG space. The DG weak form and numerical fluxes do not care what spans the local space, and the idea of fitting the local space to the solution class predates us by twenty years. **Difference:** their space is a fixed linear span chosen analytically per problem; the unknowns are linear coefficients and the scheme is a standard Galerkin projection. Ours is a nonlinear manifold {a + s·g(z, ξ; c)}, learned from data, shared across cells and scales, with dynamics by projection onto the tangent space. That part is not covered by Yuan–Shu.
- **Tests:** per abstract, PDEs with exponential/oscillatory structure; details not verified. No adaptivity claimed.
- **Code:** none known.
```bibtex
@article{yuan2006discontinuous, author={Yuan, Ling and Shu, Chi-Wang}, title={Discontinuous {G}alerkin method based on non-polynomial approximation spaces}, journal={Journal of Computational Physics}, volume={218}, number={1}, pages={295--323}, year={2006}, doi={10.1016/j.jcp.2006.02.013}}
```

### 1.15 Other non-polynomial / enriched local bases
- **Citations (metadata verified; content at search-summary level only):**
  - I. Kalashnikova, C. Farhat, R. Tezaur, "A discontinuous enrichment method for the finite element solution of high Péclet advection–diffusion problems", Finite Elem. Anal. Des. 45(4):238–250, 2009. DOI 10.1016/j.finel.2008.10.009.
  - C. Farhat, I. Kalashnikova, R. Tezaur, "A higher-order discontinuous enrichment method for the solution of high Péclet advection–diffusion problems on unstructured meshes", Int. J. Numer. Methods Engrg. 81(5):604–636, 2010 (online 2009). DOI 10.1002/nme.2706.
  - R. Hiptmair, A. Moiola, I. Perugia, "A Survey of Trefftz Methods for the Helmholtz Equation", Lecture Notes in Computational Science and Engineering, pp. 237–279, 2016. DOI 10.1007/978-3-319-41640-3_8. Not read.
- **What they do (secondary):** the discontinuous enrichment method adds element-local free-space solutions of the constant-coefficient advection–diffusion operator (exponentials) to the polynomial space and enforces continuity with Lagrange multipliers. Trefftz-DG uses local solutions of the PDE as the basis.
- **Overlap:** these are the closest classical analogue to conditioning on c = log2(ν/h): the enrichment functions depend on the element Péclet number, i.e. on viscosity relative to cell size. **Difference:** analytic, linear, steady advection–diffusion or Helmholtz; no data, no shared trained decoder, no nonlinear manifold.
```bibtex
@article{kalashnikova2009discontinuous, author={Kalashnikova, Irina and Farhat, Charbel and Tezaur, Radek}, title={A discontinuous enrichment method for the finite element solution of high {P}{\'e}clet advection--diffusion problems}, journal={Finite Elements in Analysis and Design}, volume={45}, number={4}, pages={238--250}, year={2009}, doi={10.1016/j.finel.2008.10.009}}
@incollection{hiptmair2016survey, author={Hiptmair, Ralf and Moiola, Andrea and Perugia, Ilaria}, title={A Survey of {T}refftz Methods for the {H}elmholtz Equation}, booktitle={Lecture Notes in Computational Science and Engineering}, pages={237--279}, year={2016}, doi={10.1007/978-3-319-41640-3_8}}
```

### 1.16 Adaptive wavelet / nonlinear approximation
- **Citations (Crossref metadata only; not read):**
  - A. Cohen, W. Dahmen, R. DeVore, "Adaptive wavelet methods for elliptic operator equations: Convergence rates", Math. Comp. 70(233):27–75, 2001. DOI 10.1090/S0025-5718-00-01252-7.
  - A. Cohen, S. M. Kaber, S. Müller, M. Postel, "Fully adaptive multiresolution finite volume schemes for conservation laws", Math. Comp. 72(241):183–225, 2003. DOI 10.1090/S0025-5718-01-01391-6.
- **Relevance (from general knowledge, unverified here):** the first establishes that adaptive wavelet schemes achieve the rate of best N-term (nonlinear) approximation; the second is the finite-volume predecessor of 1.2. They give the right framing: tree adaptivity is nonlinear approximation with a linear dictionary, while a decoder leaf changes the dictionary itself. Cite for framing only.
```bibtex
@article{cohen2001adaptive, author={Cohen, Albert and Dahmen, Wolfgang and DeVore, Ronald}, title={Adaptive wavelet methods for elliptic operator equations: Convergence rates}, journal={Mathematics of Computation}, volume={70}, number={233}, pages={27--75}, year={2001}, doi={10.1090/S0025-5718-00-01252-7}}
@article{cohen2003fully, author={Cohen, Albert and Kaber, Sidi Mahmoud and M{\"u}ller, Siegfried and Postel, Marie}, title={Fully adaptive multiresolution finite volume schemes for conservation laws}, journal={Mathematics of Computation}, volume={72}, number={241}, pages={183--225}, year={2003}, doi={10.1090/S0025-5718-01-01391-6}}
```

### 1.17 Riffaud, Bergmann, Farhat, Grimberg, Iollo 2021 (DGDD)
- **Citation:** S. Riffaud, M. Bergmann, C. Farhat, S. Grimberg, A. Iollo, "The DGDD method for reduced-order modeling of conservation laws", J. Comput. Phys. 437:110336, 2021. DOI 10.1016/j.jcp.2021.110336. Author copy: https://www.math.u-bordeaux.fr/~mbergman/PDF/Articles/preprints/JCP_DGDD.pdf
- **Read:** full text obtained (author copy of the journal version); abstract, introduction and method overview read.
- **What it does:** Splits the domain a priori into regions expected to contain shocks or compact features, solved with the high-fidelity polynomial DG model, and remaining regions solved with a reduced-order model. In the reduced regions the polynomial shape functions of DG are replaced by empirical POD modes. The two models are coupled only through numerical fluxes at cell boundaries. ECSW hyper-reduction evaluates volume and surface integrals. Tests are parametric quasi-1D and 2D compressible Euler (nozzle, NACA0012 with shocks).
- **Overlap:** a DG discretisation in which some cells carry polynomials and others carry a data-driven reduced space, coupled by standard fluxes. This is exactly the structure of our polynomial/decoder hybrid and must be cited. **Difference:** the partition is fixed before the run, not switched online by a sensor; the reduced space is linear (POD) and specific to each region, not one nonlinear decoder shared across cells and scales; no tree, no split/merge; parametric prediction rather than unseen initial conditions.
- **Tests:** advection-dominated time-dependent: yes (unsteady Euler). Unseen ICs: no (unseen parameters). Online adaptivity: no.
- **Code:** none stated.
```bibtex
@article{riffaud2021dgdd, author={Riffaud, S{\'e}bastien and Bergmann, Michel and Farhat, Charbel and Grimberg, Sebastian and Iollo, Angelo}, title={The {DGDD} method for reduced-order modeling of conservation laws}, journal={Journal of Computational Physics}, volume={437}, pages={110336}, year={2021}, doi={10.1016/j.jcp.2021.110336}}
```

### 1.18 Carlberg 2015; Etter & Carlberg 2020 (tree refinement of a reduced basis)
- **Citations:** (a) K. Carlberg, "Adaptive h-refinement for reduced-order models", Int. J. Numer. Methods Engrg. 102(5):1192–1210, 2015 (online 2014). DOI 10.1002/nme.4800. arXiv:1404.0442. (b) P. A. Etter, K. T. Carlberg, "Online adaptive basis refinement and compression for reduced-order models via vector-space sieving", Comput. Methods Appl. Mech. Engrg. 364:112931, 2020. DOI 10.1016/j.cma.2020.112931. arXiv:1902.10659.
- **Read:** both PDFs obtained; abstracts read (plus search summaries).
- **What they do:** (a) refines a ROM online by splitting a reduced-basis vector into several vectors with disjoint support. The splitting follows a tree built offline by recursive k-means clustering of state variables. Vectors to split are chosen online by a dual-weighted-residual indicator. Tested on parameterised inviscid Burgers with moving shocks. (b) adds coarsening/compression and convergence to the FOM.
- **Overlap:** online, sensor-driven, tree-structured refinement of a learned approximation space, on Burgers. **Difference:** the tree is over algebraic DOFs of a linear basis, not a spatial quadtree; refinement converges to the full-order model rather than switching between a polynomial and a nonlinear decoder; no shared decoder.
- **Tests:** advection-dominated time-dependent: yes. Online adaptivity: yes.
- **Code:** none stated.
```bibtex
@article{carlberg2015adaptive, author={Carlberg, Kevin}, title={Adaptive $h$-refinement for reduced-order models}, journal={International Journal for Numerical Methods in Engineering}, volume={102}, number={5}, pages={1192--1210}, year={2015}, doi={10.1002/nme.4800}, eprint={1404.0442}, archivePrefix={arXiv}}
@article{etter2020online, author={Etter, Philip A. and Carlberg, Kevin T.}, title={Online adaptive basis refinement and compression for reduced-order models via vector-space sieving}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={364}, pages={112931}, year={2020}, doi={10.1016/j.cma.2020.112931}, eprint={1902.10659}, archivePrefix={arXiv}}
```

---

## PART 2. Tree-structured or locally-latent neural representations

The three key questions are answered in each entry as **Q1** (one decoder shared across cells and across resolution levels, conditioned on size/level?), **Q2** (inside a time-stepping solver with equation-based projected dynamics?), **Q3** (tree adapts online?).

### 2A. Graphics and vision

### 2.1 Local Implicit Grids
- **Citation:** C. M. Jiang, A. Sud, A. Makadia, J. Huang, M. Nießner, T. Funkhouser, "Local Implicit Grid Representations for 3D Scenes", arXiv:2003.08981, 2020. [CVPR 2020: venue unverified.]
- **Read:** full text obtained; abstract, introduction, section 3 (method) read.
- **What it does:** Trains a part autoencoder (3D CNN encoder, implicit decoder) on crops of ShapeNet objects at a fixed "part scale". At test time, lays out a regular grid of overlapping part-sized cells, each with a latent code, and optimises the latents so the decoded field matches a new scene; the decoder is frozen. The decoder takes the latent and the normalised local coordinate 2(x − x_i)/s. Overlapping cells are blended by trilinear interpolation. Generalisation to unseen object categories and scenes is the headline result.
- **Q1:** shared across cells: yes. Across levels: no; one fixed part scale s, no scale input. **Q2:** no; static geometry. **Q3:** no; uniform grid.
- **Overlap:** decoder trained as an autoencoder on patches, deployed with per-cell latents and local coordinates on unseen data, with latents re-fitted at test time. This is the direct ancestor of our training recipe. **Difference:** single scale, no size conditioning, no hypernetwork, no dynamics, overlap blending instead of DG fluxes.
- **Tests:** not a PDE. Unseen data: yes. Adaptivity: no.
- **Code:** not checked.
```bibtex
@misc{jiang2020local, author={Jiang, Chiyu Max and Sud, Avneesh and Makadia, Ameesh and Huang, Jingwei and Nie{\ss}ner, Matthias and Funkhouser, Thomas}, title={Local Implicit Grid Representations for {3D} Scenes}, year={2020}, eprint={2003.08981}, archivePrefix={arXiv}}
```

### 2.2 Deep Local Shapes
- **Citation:** R. Chabra, J. E. Lenssen, E. Ilg, T. Schmidt, J. Straub, S. Lovegrove, R. Newcombe, "Deep Local Shapes: Learning Local SDF Priors for Detailed 3D Reconstruction", arXiv:2003.10983, 2020. [ECCV 2020: venue unverified.]
- **Read:** full text obtained; abstract, introduction and method passages on the shared decoder read.
- **What it does:** Replaces DeepSDF's single global code with a voxel grid of independent latent codes, each describing the local SDF, decoded by one shared auto-decoder network with a shared parameterisation. The receptive field of each code extends beyond its voxel for consistency. Motivated by the observation that at small enough scale most surfaces look alike, which eases training-set construction.
- **Q1:** across cells yes; across levels no. **Q2:** no. **Q3:** no.
- **Overlap:** shared decoder with local latents; the "local patches are universal" argument we also rely on. **Difference:** auto-decoder (no encoder), single scale, static geometry.
- **Tests:** not a PDE. **Code:** not checked.
```bibtex
@misc{chabra2020deep, author={Chabra, Rohan and Lenssen, Jan Eric and Ilg, Eddy and Schmidt, Tanner and Straub, Julian and Lovegrove, Steven and Newcombe, Richard}, title={Deep Local Shapes: Learning Local {SDF} Priors for Detailed {3D} Reconstruction}, year={2020}, eprint={2003.10983}, archivePrefix={arXiv}}
```

### 2.3 Convolutional Occupancy Networks
- **Citation:** S. Peng, M. Niemeyer, L. Mescheder, M. Pollefeys, A. Geiger, "Convolutional Occupancy Networks", arXiv:2003.04618, 2020. [ECCV 2020: venue unverified.]
- **Read:** PDF obtained; abstract only. Method description below is from memory, not re-verified.
- **What it does:** a convolutional encoder produces feature planes or a feature volume; occupancy at a query point is decoded by a shared MLP from interpolated features.
- **Q1:** across cells yes; across levels no. **Q2:** no. **Q3:** no.
- **Overlap / difference:** shared decoder on a latent grid produced by an encoder. Uniform grid, no dynamics.
```bibtex
@misc{peng2020convolutional, author={Peng, Songyou and Niemeyer, Michael and Mescheder, Lars and Pollefeys, Marc and Geiger, Andreas}, title={Convolutional Occupancy Networks}, year={2020}, eprint={2003.04618}, archivePrefix={arXiv}}
```

### 2.4 NGLOD
- **Citation:** T. Takikawa, J. Litalien, K. Yin, K. Kreis, C. Loop, D. Nowrouzezahrai, A. Jacobson, M. McGuire, S. Fidler, "Neural Geometric Level of Detail: Real-time Rendering with Implicit 3D Shapes", arXiv:2101.10994, 2021. [CVPR 2021: venue unverified.] Project page: https://nv-tlabs.github.io/nglod
- **Read:** full text obtained; abstract, introduction, section 3 and the generalisation experiment read.
- **What it does:** Stores learned feature vectors at the corners of a sparse voxel octree. For a query point, trilinearly interpolates features at each level up to the target LOD and sums them across levels. A small MLP decodes the summed feature and position to a signed distance. The paper defines a separate small decoder per LOD (parameters θ1…θLmax) and trains all LODs jointly. A "general" variant fixes a decoder trained on one shape and trains only features for other shapes.
- **Q1:** across cells yes. Across levels: **no as written** (per-LOD decoders); no size conditioning. **Q2:** no. **Q3:** no; the octree is built from the surface once.
- **Overlap:** octree of latents with small decoders; decoder transfer across shapes. **Difference:** features are per corner and summed over levels (hierarchical representation, not leaf-only); static geometry; no encoder; no dynamics.
- **Tests:** not a PDE. **Code:** project page above; licence not checked.
```bibtex
@misc{takikawa2021neural, author={Takikawa, Towaki and Litalien, Joey and Yin, Kangxue and Kreis, Karsten and Loop, Charles and Nowrouzezahrai, Derek and Jacobson, Alec and McGuire, Morgan and Fidler, Sanja}, title={Neural Geometric Level of Detail: Real-time Rendering with Implicit {3D} Shapes}, year={2021}, eprint={2101.10994}, archivePrefix={arXiv}}
```

### 2.5 ACORN
- **Citation:** J. N. P. Martel, D. B. Lindell, C. Z. Lin, E. R. Chan, M. Monteiro, G. Wetzstein, "ACORN: Adaptive Coordinate Networks for Neural Scene Representation", arXiv:2105.02788, 2021. [ACM TOG / SIGGRAPH 2021: venue unverified.] Code: https://github.com/computational-imaging/ACORN
- **Read:** full text obtained; abstract, introduction, related work and section 3 read.
- **What it does:** Partitions the domain with a quadtree (2D) or octree (3D) of blocks. A coordinate-encoder network maps a "global block index" (block position plus its discrete tree level, positionally encoded) to a small feature grid for that block; a tiny MLP decodes interpolated features at local coordinates. The paper states that a single network is shared across all blocks regardless of position or scale. During fitting, an integer linear program periodically splits and merges blocks to allocate a fixed budget where error is high and to prune empty space. Demonstrated on gigapixel images and 3D shapes.
- **Q1:** **yes** to shared across cells and levels, with level as an input. **Q2:** no; fits one static signal. **Q3:** yes, but during optimisation of a fixed signal, not during time evolution.
- **Overlap:** this is the closest representation-side precedent: one network over all leaves and levels of an adaptive quadtree, conditioned on scale, with online split/merge. **Difference:** the network is over-fitted to one signal and conditioned on absolute block position, so it is not a reusable prior and cannot be applied to unseen data; no per-leaf latent state; no dynamics, no PDE, no conservation or flux coupling; scale enters as a level index, not a physical non-dimensional group.
- **Tests:** not a PDE. Unseen data: no. Adaptivity: yes (fitting-time).
- **Code:** URL above; licence not checked.
```bibtex
@misc{martel2021acorn, author={Martel, Julien N. P. and Lindell, David B. and Lin, Connor Z. and Chan, Eric R. and Monteiro, Marco and Wetzstein, Gordon}, title={{ACORN}: Adaptive Coordinate Networks for Neural Scene Representation}, year={2021}, eprint={2105.02788}, archivePrefix={arXiv}}
```

### 2.6 Instant-NGP, BACON, MINER (multiscale representations)
- **Citations:**
  - T. Müller, A. Evans, C. Schied, A. Keller, "Instant Neural Graphics Primitives with a Multiresolution Hash Encoding", ACM Trans. Graph. 41(4), Article 102, 2022. DOI 10.1145/3528223.3530127. arXiv:2201.05989.
  - D. B. Lindell, D. Van Veen, J. J. Park, G. Wetzstein, "BACON: Band-limited Coordinate Networks for Multiscale Scene Representation", arXiv:2112.04645, 2021. [CVPR 2022: venue unverified.]
  - V. Saragadam, J. Tan, G. Balakrishnan, R. G. Baraniuk, A. Veeraraghavan, "MINER: Multiscale Implicit Neural Representations", arXiv:2202.03532, 2022. Project: https://vishwa91.github.io/miner
- **Read:** PDFs obtained; abstracts only (MINER abstract read in detail). Instant-NGP and BACON method descriptions are from memory.
- **What they do:** Instant-NGP concatenates features from hash tables at many resolutions and decodes with one small MLP. BACON gives analytically band-limited outputs at several scales from one network. MINER represents disjoint patches of a Laplacian pyramid at each scale with small MLPs, coarse to fine, and only refines patches that need it.
- **Q1:** Instant-NGP: one MLP on concatenated multi-level features, no per-cell latent or size conditioning. MINER: separate small MLPs per patch, i.e. not shared. BACON: one global network. **Q2:** no. **Q3:** MINER prunes during fitting; others no.
- **Overlap / difference:** multiscale neural representations of static signals. None has a reusable decoder with per-leaf latents, and none has dynamics.
```bibtex
@article{mueller2022instant, author={M{\"u}ller, Thomas and Evans, Alex and Schied, Christoph and Keller, Alexander}, title={Instant Neural Graphics Primitives with a Multiresolution Hash Encoding}, journal={ACM Transactions on Graphics}, volume={41}, number={4}, year={2022}, doi={10.1145/3528223.3530127}, eprint={2201.05989}, archivePrefix={arXiv}}
@misc{lindell2021bacon, author={Lindell, David B. and Van Veen, Dave and Park, Jeong Joon and Wetzstein, Gordon}, title={{BACON}: Band-limited Coordinate Networks for Multiscale Scene Representation}, year={2021}, eprint={2112.04645}, archivePrefix={arXiv}}
@misc{saragadam2022miner, author={Saragadam, Vishwanath and Tan, Jasper and Balakrishnan, Guha and Baraniuk, Richard G. and Veeraraghavan, Ashok}, title={{MINER}: Multiscale Implicit Neural Representations}, year={2022}, eprint={2202.03532}, archivePrefix={arXiv}}
```

### 2.7 Octree CNNs and octree autoencoders
- **Citations:**
  - G. Riegler, A. O. Ulusoy, A. Geiger, "OctNet: Learning Deep 3D Representations at High Resolutions", arXiv:1611.05009, 2016. [CVPR 2017: unverified.]
  - M. Tatarchenko, A. Dosovitskiy, T. Brox, "Octree Generating Networks: Efficient Convolutional Architectures for High-resolution 3D Outputs", arXiv:1703.09438, 2017. [ICCV 2017: unverified.]
  - P.-S. Wang, Y. Liu, Y.-X. Guo, C.-Y. Sun, X. Tong, "O-CNN: Octree-based Convolutional Neural Networks for 3D Shape Analysis", arXiv:1712.01537, 2017. DOI 10.1145/3072959.3073608.
  - P.-S. Wang, Y. Liu, X. Tong, "Dual Octree Graph Networks for Learning Adaptive Volumetric Shape Representations", ACM Trans. Graph. 41(4), Article 103, 2022. DOI 10.1145/3528223.3530087. arXiv:2205.02825.
- **Read:** PDFs obtained; titles/abstract headers only. Characterisation is from memory, not re-verified.
- **What they do:** convolutional networks whose activations live on octree cells. OGN decodes an octree coarse-to-fine, predicting which cells to subdivide. Dual octree graph networks run graph convolutions across cells of different sizes.
- **Q1:** convolution weights are shared within a level and usually differ between levels; no per-leaf latent decoded by a size-conditioned function. **Q2:** no. **Q3:** OGN generates tree structure at inference, for static shapes.
- **Overlap / difference:** octree-structured autoencoders exist for geometry. I found no application of them to AMR flow data or to PDE solving (see section 0).
```bibtex
@misc{riegler2016octnet, author={Riegler, Gernot and Ulusoy, Ali Osman and Geiger, Andreas}, title={{OctNet}: Learning Deep {3D} Representations at High Resolutions}, year={2016}, eprint={1611.05009}, archivePrefix={arXiv}}
@misc{tatarchenko2017octree, author={Tatarchenko, Maxim and Dosovitskiy, Alexey and Brox, Thomas}, title={Octree Generating Networks: Efficient Convolutional Architectures for High-resolution {3D} Outputs}, year={2017}, eprint={1703.09438}, archivePrefix={arXiv}}
@misc{wang2017ocnn, author={Wang, Peng-Shuai and Liu, Yang and Guo, Yu-Xiao and Sun, Chun-Yu and Tong, Xin}, title={{O-CNN}: Octree-based Convolutional Neural Networks for {3D} Shape Analysis}, year={2017}, eprint={1712.01537}, archivePrefix={arXiv}, doi={10.1145/3072959.3073608}}
@article{wang2022dual, author={Wang, Peng-Shuai and Liu, Yang and Tong, Xin}, title={Dual Octree Graph Networks for Learning Adaptive Volumetric Shape Representations}, journal={ACM Transactions on Graphics}, volume={41}, number={4}, year={2022}, doi={10.1145/3528223.3530087}, eprint={2205.02825}, archivePrefix={arXiv}}
```

### 2B. Shared local decoders with equation-based dynamics (the most relevant group)

### 2.8 Zanardi, Diaz, Chung, Panesi, Choi 2024 — scalable DD NM-ROM
- **Citation:** I. Zanardi, A. N. Diaz, S. W. Chung, M. Panesi, Y. Choi, "Scalable nonlinear manifold reduced order model for dynamical systems", arXiv:2412.00507, 2024. Presented at the Machine Learning and the Physical Sciences Workshop, NeurIPS 2024 (stated in the PDF).
- **Read:** full text, all sections (short workshop paper).
- **What it does:** Applies the algebraic domain-decomposition NM-ROM of 2.9 to 2D time-dependent Burgers (ν = 1e-3, centred finite differences, backward Euler). Trains three autoencoders on a 2×2-subdomain periodic problem: one for interior states that is used for every subdomain (g_i^Ω = g^Ω for all i), and one each for vertical and horizontal ports. Autoencoders are single-layer, wide and sparse. Latent states are advanced by minimising the sum of squared subdomain residuals subject to latent-level interface compatibility constraints, with an inexact Lagrange–Newton SQP solver. Deploys the same autoencoders on a 10×10-subdomain domain with Neumann boundaries and random initial conditions: 1.21e-2 error and about 660× speedup over the DD full-order model, with larger error at wave fronts.
- **Q1:** shared across cells: yes. Across levels: no; all subdomains have one size, no size conditioning. **Q2:** yes; equation-based residual minimisation each time step. **Q3:** no; fixed uniform decomposition.
- **Overlap:** one trained local decoder reused in every cell; trained on small patches of solutions and deployed on a larger domain; unseen random initial conditions; 2D viscous Burgers; latent dynamics from the discrete PDE residual, not learned. This is the nearest prior work to our decoder leaves. **Difference:** no tree and no multiple resolutions; no conditioning on cell size or viscosity ratio; no online split/merge; no polynomial cells or sensor-driven switching; coupling by equality constraints on separately encoded interface ("port") latents instead of DG numerical fluxes; implicit least-squares (LSPG-type) rather than explicit RK4 with tangent-space Galerkin projection; initial conditions drawn from one sinusoidal family with random amplitudes; latent sizes 24 interior and 10 per port for a 50×50-node subdomain.
- **Tests:** advection-dominated time-dependent: yes. Unseen ICs: yes, within a parametric family. Online adaptivity: no.
- **Code:** https://github.com/LLNL/DD-NM-ROM (stated in the paper); licence not checked.
```bibtex
@misc{zanardi2024scalable, author={Zanardi, Ivan and Diaz, Alejandro N. and Chung, Seung Whan and Panesi, Marco and Choi, Youngsoo}, title={Scalable nonlinear manifold reduced order model for dynamical systems}, year={2024}, eprint={2412.00507}, archivePrefix={arXiv}}
```

### 2.9 Diaz, Choi, Heinkenschloss 2024 — DD NM-ROM
- **Citation:** A. N. Diaz, Y. Choi, M. Heinkenschloss, "A fast and accurate domain decomposition nonlinear manifold reduced order model", Comput. Methods Appl. Mech. Engrg. 425:116943, 2024. DOI 10.1016/j.cma.2024.116943. arXiv:2305.15163. Workshop version: arXiv:2312.00713.
- **Read:** full text obtained; abstract and introduction read.
- **What it does:** Decomposes the full-order model algebraically, trains a shallow sparse autoencoder on each subdomain's interior and interface states, and couples the subdomain NM-ROMs by minimising the discrete residual subject to compatibility constraints. Sparsity allows hyper-reduction. Tested on 2D steady-state Burgers; reports an order-of-magnitude accuracy gain over the linear-subspace DD ROM.
- **Q1:** no; a separate autoencoder per subdomain. **Q2:** equation-based, but steady. **Q3:** no.
- **Overlap / difference:** establishes subdomain-local nonlinear-manifold ROMs with residual-based coupling. Not shared, not time-dependent, no tree.
- **Tests:** steady only. **Code:** https://github.com/LLNL/DD-NM-ROM (per 2.8).
```bibtex
@article{diaz2024fast, author={Diaz, Alejandro N. and Choi, Youngsoo and Heinkenschloss, Matthias}, title={A fast and accurate domain decomposition nonlinear manifold reduced order model}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={425}, pages={116943}, year={2024}, doi={10.1016/j.cma.2024.116943}, eprint={2305.15163}, archivePrefix={arXiv}}
```

### 2.10 Chung et al. 2024 — "Train small, model big" (DG-DD ROM)
- **Citation:** S. W. Chung, Y. Choi, P. Roy, T. Moore, T. Roy, T. Y. Lin, D. Y. Nguyen, C. Hahn, E. B. Duoss, S. E. Baker, "Train Small, Model Big: Scalable Physics Simulators via Reduced Order Modeling and Domain Decomposition", arXiv:2401.10245, 2024. [Journal version: unverified.]
- **Read:** full text obtained; abstract only.
- **What it does:** Builds ROMs for small unit components, projects the governing equations onto their modes, and uses discontinuous Galerkin domain decomposition to couple component ROMs and interfaces into large systems for which no data exist. Demonstrated on Poisson and Stokes: 15–40× faster at about 1% error.
- **Q1:** a reusable component basis is shared across instances of a component; linear modes; single scale. **Q2:** equation-based projection, steady problems. **Q3:** no.
- **Overlap:** reusable local reduced spaces coupled through DG interface terms, trained small and deployed large. **Difference:** linear subspaces, steady elliptic/Stokes problems, no tree or adaptivity.
- **Tests:** not time-dependent or advection-dominated. **Code:** not checked.
```bibtex
@misc{chung2024train, author={Chung, Seung Whan and Choi, Youngsoo and Roy, Pratanu and Moore, Thomas and Roy, Thomas and Lin, Tiras Y. and Nguyen, Du Y. and Hahn, Christopher and Duoss, Eric B. and Baker, Sarah E.}, title={Train Small, Model Big: Scalable Physics Simulators via Reduced Order Modeling and Domain Decomposition}, year={2024}, eprint={2401.10245}, archivePrefix={arXiv}}
```

### 2.11 Chung, Choi, Miller, Springer, Sullivan 2026 — Latent Space Element Method
- **Citation:** S. W. Chung, Y. Choi, C. Miller, H. K. Springer, K. T. Sullivan, "Latent Space Element Method", arXiv:2601.01741, 2026 (preprint).
- **Read:** full text obtained; abstract, introduction and section 2 headings and key passages read.
- **What it does:** Each "element" is a LaSDI model: an autoencoder on a local patch plus a learned latent ODE. Elements are tiled with overlap; neighbours are coupled through learned directional interaction terms in latent space; a smooth window blends overlapping reconstructions. Trained on small domains and assembled into larger ones. Experiments on 1D Burgers and KdV. The paper positions itself as the non-intrusive counterpart of the intrusive DD-FEM line (2.8–2.10).
- **Q1:** reusable element model across cells: yes. Levels: no. **Q2:** no; dynamics and coupling are learned from data, explicitly non-intrusive. **Q3:** no.
- **Overlap:** the "finite-element-like reusable latent element" framing. **Difference:** learned dynamics, 1D, single scale, no adaptivity.
- **Tests:** time-dependent Burgers 1D: yes. Larger domains than training: yes. Adaptivity: no. **Code:** not found in the passages read.
```bibtex
@misc{chung2026latent, author={Chung, Seung Whan and Choi, Youngsoo and Miller, Christopher and Springer, H. Keo and Sullivan, Kyle T.}, title={Latent Space Element Method}, year={2026}, eprint={2601.01741}, archivePrefix={arXiv}}
```

### 2.12 CoAE-MLSim and Transient-CoMLSim
- **Citations:** (a) R. Ranade, C. Hill, H. He, A. Maleki, N. Chang, J. Pathak, "A composable autoencoder-based iterative algorithm for accelerating numerical simulations", arXiv:2110.03780, 2021. (b) S. Nidhan, H. Jiang, L. Ghule, C. Umphrey, R. Ranade, J. Pathak, "A domain decomposition-based autoregressive deep learning model for unsteady and nonlinear partial differential equations", arXiv:2408.14461, 2024.
- **Read:** PDFs obtained; abstracts only.
- **What they do:** (a) an unsupervised, local, lower-dimensional method that encodes solution and condition fields on subdomains with autoencoders and iterates to a consistent global solution. (b) a CNN autoencoder computes a latent basis on subdomains and a fully connected autoregressive model time-steps entirely in latent space; scales to larger domains than seen in training.
- **Q1:** shared subdomain autoencoder: yes (per abstracts). Levels: no. **Q2:** no; learned dynamics/iterations. **Q3:** no.
- **Overlap / difference:** shared local autoencoders with out-of-distribution domain size. Dynamics are learned; uniform subdomains.
```bibtex
@misc{ranade2021composable, author={Ranade, Rishikesh and Hill, Chris and He, Haiyang and Maleki, Amir and Chang, Norman and Pathak, Jay}, title={A composable autoencoder-based iterative algorithm for accelerating numerical simulations}, year={2021}, eprint={2110.03780}, archivePrefix={arXiv}}
@misc{nidhan2024domain, author={Nidhan, Sheel and Jiang, Haoliang and Ghule, Lalit and Umphrey, Clancy and Ranade, Rishikesh and Pathak, Jay}, title={A domain decomposition-based autoregressive deep learning model for unsteady and nonlinear partial differential equations}, year={2024}, eprint={2408.14461}, archivePrefix={arXiv}}
```

### 2.13 Neural Galerkin
- **Citation:** J. Bruna, B. Peherstorfer, E. Vanden-Eijnden, "Neural Galerkin Schemes with Active Learning for High-Dimensional Evolution Equations", J. Comput. Phys. 496:112588, 2024. DOI 10.1016/j.jcp.2023.112588. arXiv:2203.01360.
- **Read:** full text obtained; abstract and introduction read.
- **What it does:** Parameterises the solution with a neural network and evolves the parameters in time by the Dirac–Frenkel variational principle, i.e. by minimising the PDE residual over the tangent space of the parameterisation at each time. Couples this with adaptive sampling of the points where the residual is estimated. Applied to high-dimensional advection and Fokker–Planck-type problems.
- **Q1:** no; one global network, no cells. **Q2:** yes; this is the same projection principle as our latent update. **Q3:** n/a (meshless; adaptive sampling).
- **Overlap:** "leaf latents evolve by projecting the residual onto the decoder tangent space" is Dirac–Frenkel / Neural Galerkin applied per leaf. Must be cited as the source of the projection. **Difference:** all network weights evolve and there is no pre-trained prior; we evolve only 8 latents per leaf through a frozen decoder, with DG flux coupling between leaves.
- **Tests:** advection-dominated time-dependent: yes. **Code:** not found in passages read.
```bibtex
@article{bruna2024neural, author={Bruna, Joan and Peherstorfer, Benjamin and Vanden-Eijnden, Eric}, title={Neural {G}alerkin Schemes with Active Learning for High-Dimensional Evolution Equations}, journal={Journal of Computational Physics}, volume={496}, pages={112588}, year={2024}, doi={10.1016/j.jcp.2023.112588}, eprint={2203.01360}, archivePrefix={arXiv}}
```

### 2.14 INSR
- **Citation:** H. Chen, R. Wu, E. Grinspun, C. Zheng, P. Y. Chen, "Implicit Neural Spatial Representations for Time-dependent PDEs", arXiv:2210.00124, 2022. Published in ICML 2023 (PMLR v202; proceedings URL seen: https://proceedings.mlr.press/v202/chen23af/chen23af.pdf).
- **Read:** full text obtained; abstract and introduction read.
- **What it does:** Stores the spatial field in the weights of a coordinate network and advances the weights with classical time integrators through optimisation-based time integration at each step. Claims lower memory and "adaptivity by construction", and states openly that it is slower in wall-clock than traditional representations. Examples include advection, fluids and elastodynamics.
- **Q1:** no; one global network, no latents. **Q2:** yes (equation-based, optimisation per step). **Q3:** no explicit data structure.
- **Overlap / difference:** equation-based evolution of a neural spatial representation. No pre-training, no locality, no tree; cost is the stated weakness.
- **Tests:** advection: yes. **Code:** not found in passages read.
```bibtex
@misc{chen2022implicit, author={Chen, Honglin and Wu, Rundi and Grinspun, Eitan and Zheng, Changxi and Chen, Peter Yichen}, title={Implicit Neural Spatial Representations for Time-dependent {PDE}s}, year={2022}, eprint={2210.00124}, archivePrefix={arXiv}}
```

### 2.15 CROM
- **Citation:** P. Y. Chen, J. Xiang, D. H. Cho, Y. Chang, G. A. Pershing, H. T. Maia, M. M. Chiaramonte, K. Carlberg, E. Grinspun, "CROM: Continuous Reduced-Order Modeling of PDEs Using Implicit Neural Representations", arXiv:2206.02607, 2022. ICLR 2023 (stated in PDF header). Project: https://crom-pde.github.io
- **Read:** full text obtained; abstract, introduction, section 4 headings and experiment list read.
- **What it does:** Learns a decoder g(x, q) mapping a spatial coordinate and a global latent vector to the field value, so the manifold is over continuous fields rather than a fixed discretisation. At run time the latent is advanced by three steps: network inference at a few spatial samples, a PDE time step at those samples, and network inversion (a least-squares projection back to the latent). Experiments include advection, Burgers, diffusion, elasticity and a Kármán vortex street; compared with POD and with Lee & Carlberg's convolutional-autoencoder ROM.
- **Q1:** no; one global latent, not per cell. **Q2:** yes; equation-based with projection. **Q3:** no tree; "dynamically adaptive resolution" refers to choosing sample points.
- **Overlap:** coordinate decoder conditioned on a latent, with PDE-constrained latent evolution on advection and Burgers. Our decoder leaf is a local, hypernetwork-conditioned version of this. **Difference:** global latent; trained per problem setup; no locality, no multi-scale reuse, no DG coupling.
- **Tests:** advection-dominated time-dependent: yes. Unseen parameters: yes ("previously-unexplored"). Adaptivity: no tree.
- **Code:** project page above; licence not checked.
```bibtex
@misc{chen2022crom, author={Chen, Peter Yichen and Xiang, Jinxu and Cho, Dong Heon and Chang, Yue and Pershing, G. A. and Maia, Henrique Teles and Chiaramonte, Maurizio M. and Carlberg, Kevin and Grinspun, Eitan}, title={{CROM}: Continuous Reduced-Order Modeling of {PDE}s Using Implicit Neural Representations}, year={2022}, eprint={2206.02607}, archivePrefix={arXiv}}
```

### 2.16 Fluid Simulation on Neural Flow Maps; Gaussian Fluids
- **Citations:** (a) Y. Deng, H.-X. Yu, D. Zhang, J. Wu, B. Zhu, "Fluid Simulation on Neural Flow Maps", ACM Trans. Graph. 42(6), Article 248, 2023. DOI 10.1145/3618392. arXiv:2312.14635. (b) J. Xing, B. Wang, M. Chu, B. Chen, "Gaussian Fluids: A Grid-Free Fluid Solver based on Gaussian Spatial Representation", arXiv:2405.18133, 2024; SIGGRAPH 2025 Conference Papers (stated in PDF). Code: https://github.com/xjr01/Gaussian-Fluids-Code
- **Read:** PDFs obtained; abstracts and the SSNF description in (a) read.
- **What they do:** (a) introduces Spatially Sparse Neural Fields: small networks fused with a pyramid of overlapping, multi-resolution, spatially sparse feature grids, used as a buffer of the spatiotemporal velocity field from which long-range flow maps are computed inside an incompressible-flow solver. (b) represents velocity as a weighted sum of Gaussians and advances it by operator splitting with optimisation-based time integration; reports quality still below state-of-the-art Eulerian solvers.
- **Q1:** (a) small decoder on multi-resolution sparse grids, re-fitted during the simulation; not a pre-trained reusable prior, no size conditioning. (b) no decoder. **Q2:** (a) the neural field is a storage buffer; the dynamics are a classical projection solver. (b) equation-based optimisation per step. **Q3:** (a) sparsity pattern adapts; (b) Gaussians adapt.
- **Overlap / difference:** these are the closest "neural multi-resolution sparse representation inside a time-stepping solver" papers in graphics. Neither has a decoder trained offline on patches and reused; neither uses projected latent dynamics on a tree.
```bibtex
@article{deng2023fluid, author={Deng, Yitong and Yu, Hong-Xing and Zhang, Diyang and Wu, Jiajun and Zhu, Bo}, title={Fluid Simulation on Neural Flow Maps}, journal={ACM Transactions on Graphics}, volume={42}, number={6}, year={2023}, doi={10.1145/3618392}, eprint={2312.14635}, archivePrefix={arXiv}}
@misc{xing2024gaussian, author={Xing, Jingrui and Wang, Bin and Chu, Mengyu and Chen, Baoquan}, title={Gaussian Fluids: A Grid-Free Fluid Solver based on {G}aussian Spatial Representation}, year={2024}, eprint={2405.18133}, archivePrefix={arXiv}}
```

### 2C. Neural networks inside DG or FE spaces

### 2.17 DGNN; LRNN-DG; plane-wave DG neural networks; model-constrained DGNet
- **Citations:**
  - G. Chen, S. Xu, D. Ni, T. Zeng, "DGNN: A Neural PDE Solver Induced by Discontinuous Galerkin Methods", arXiv:2503.10021, 2025. Code: https://github.com/cgymmy/DGNN
  - J. Sun, F. Wang, "Local Randomized Neural Networks with Discontinuous Galerkin Methods for KdV-type and Burgers Equations", arXiv:2409.19855, 2024.
  - L. Yuan, M. Wu, X. Yue, "An unconditionally convergent discontinuous Galerkin neural network method activated by plane waves for Helmholtz equation and Maxwell's equations", arXiv:2506.09309, 2025.
  - H. V. Nguyen, J.-U. Chen, T. Bui-Thanh, "A Model-Constrained Discontinuous Galerkin Network (DGNet) for Compressible Euler Equations with Out-of-Distribution Generalization", arXiv:2409.18371, 2024.
- **Read:** DGNN full text obtained, abstract and method passages read. LRNN-DG and DGNet (Nguyen) abstracts read. Plane-wave paper: title and search summary only.
- **What they do:** DGNN uses a piecewise neural-network trial space, with a separate MLP assigned to each element and piecewise-polynomial test functions in an interior-penalty weak form, trained by minimising the weak residual; tests include 1D Burgers. LRNN-DG puts randomised (fixed hidden weights) networks on each subdomain, couples them with DG, solves by least squares in space-time, and adds adaptive domain decomposition; tests are KdV and Burgers. The plane-wave paper builds DG subspaces of element-wise network functions with hp-refinement for Helmholtz/Maxwell (secondary). Model-constrained DGNet learns surrogates for the Riemann solver and volume terms in a GNN laid out like a DG scheme, for Euler, generalising across initial conditions and meshes.
- **Q1:** DGNN: no, independent network per element. LRNN-DG: random features per subdomain, not a trained shared decoder. DGNet (Nguyen): shared learned flux/volume operators, not a representation. **Q2:** DGNN and LRNN-DG are equation-based but solve by training or space-time least squares, not time-stepping of latents; DGNet learns the time derivative. **Q3:** LRNN-DG has adaptive subdomains (space-time); others no.
- **Overlap:** "neural function space per DG element" exists. **Difference:** none has a pre-trained decoder with a small per-element latent; none evolves latents by tangent projection with explicit RK; none has a quadtree with size conditioning.
- **Tests:** Burgers in DGNN (1D) and LRNN-DG. **Code:** DGNN URL above.
```bibtex
@misc{chen2025dgnn, author={Chen, Guanyu and Xu, Shengze and Ni, Dong and Zeng, Tieyong}, title={{DGNN}: A Neural {PDE} Solver Induced by Discontinuous {G}alerkin Methods}, year={2025}, eprint={2503.10021}, archivePrefix={arXiv}}
@misc{sun2024local, author={Sun, Jingbo and Wang, Fei}, title={Local Randomized Neural Networks with Discontinuous {G}alerkin Methods for {KdV}-type and {B}urgers Equations}, year={2024}, eprint={2409.19855}, archivePrefix={arXiv}}
@misc{yuan2025unconditionally, author={Yuan, Long and Wu, Menghui and Yue, Xiaoqiang}, title={An unconditionally convergent discontinuous {G}alerkin neural network method activated by plane waves for {H}elmholtz equation and {M}axwell's equations}, year={2025}, eprint={2506.09309}, archivePrefix={arXiv}}
@misc{nguyen2024model, author={Nguyen, Hai V. and Chen, Jau-Uei and Bui-Thanh, Tan}, title={A Model-Constrained Discontinuous {G}alerkin Network ({DGNet}) for Compressible {E}uler Equations with Out-of-Distribution Generalization}, year={2024}, eprint={2409.18371}, archivePrefix={arXiv}}
```

### 2.18 Neural-operator elements coupled to finite elements
- **Citations:** (a) W. Ouyang, Y. Shin, S.-W. Liu, L. Lu, "Neural-operator element method: Efficient and scalable finite element method enabled by reusable neural operators", arXiv:2506.18427, 2025. (b) M. Yin, E. Zhang, Y. Yu, G. E. Karniadakis, "Interfacing Finite Elements with Deep Neural Operators for Fast Multiscale Modeling of Mechanics Problems", arXiv:2203.00003, 2022. DOI 10.1016/j.cma.2022.115027.
- **Read:** (a) abstract read. (b) metadata and search summary only.
- **What they do:** (a) a neural operator simulates a subdomain that would need many finite elements and is wrapped as a single "neural-operator element", assembled with standard finite elements through the variational framework; tested on nonlinear, multiscale and discontinuous-coefficient problems. (b) concurrent coupling of a DeepONet surrogate for a fine-scale region with a standard FEM for the rest.
- **Q1:** reusable element operator: yes in (a). Levels/size conditioning: not stated. **Q2:** variational assembly in (a); the element response itself is a learned operator. **Q3:** no.
- **Overlap:** mixing learned elements and standard elements in one variational discretisation. **Difference:** elements are input–output operators, not a latent state space with projected dynamics; mostly steady mechanics; no tree.
```bibtex
@misc{ouyang2025neural, author={Ouyang, Weihang and Shin, Yeonjong and Liu, Si-Wei and Lu, Lu}, title={Neural-operator element method: Efficient and scalable finite element method enabled by reusable neural operators}, year={2025}, eprint={2506.18427}, archivePrefix={arXiv}}
@misc{yin2022interfacing, author={Yin, Minglang and Zhang, Enrui and Yu, Yue and Karniadakis, George Em}, title={Interfacing Finite Elements with Deep Neural Operators for Fast Multiscale Modeling of Mechanics Problems}, year={2022}, eprint={2203.00003}, archivePrefix={arXiv}, doi={10.1016/j.cma.2022.115027}}
```

### 2.19 Partition of unity networks
- **Citation:** K. Lee, N. A. Trask, R. G. Patel, M. A. Gulian, E. C. Cyr, "Partition of unity networks: deep hp-approximation", arXiv:2101.11256, 2021. [Venue unverified.]
- **Read:** PDF obtained; title/authors only. Description from memory, not re-verified.
- **What it does:** a network learns a partition of unity and polynomials are fitted on each partition, giving hp-like approximation rates for regression.
- **Relevance:** neural/polynomial hybrid approximation; no PDE time stepping, no tree. Peripheral.
```bibtex
@misc{lee2021partition, author={Lee, Kookjin and Trask, Nathaniel A. and Patel, Ravi G. and Gulian, Mamikon A. and Cyr, Eric C.}, title={Partition of unity networks: deep hp-approximation}, year={2021}, eprint={2101.11256}, archivePrefix={arXiv}}
```

### 2D. Local-latent or mesh-free neural fields for PDE data (learned dynamics or representation only)

### 2.20 MeshfreeFlowNet
- **Citation:** C. M. Jiang, S. Esmaeilzadeh, K. Azizzadenesheli, K. Kashinath, M. Mustafa, H. A. Tchelepi, P. Marcus, Prabhat, A. Anandkumar, "MeshfreeFlowNet: A Physics-Constrained Deep Continuous Space-Time Super-Resolution Framework", arXiv:2005.01463, 2020. [SC 2020: venue unverified.] Code: https://github.com/maxjiang93/space_time_pde
- **Read:** full text obtained; abstract and introduction read.
- **What it does:** A convolutional encoder maps low-resolution space-time data to a localised latent context grid; a shared MLP decodes continuous space-time queries from interpolated latents. Trained with data and PDE-residual losses for super-resolution of Rayleigh–Bénard convection.
- **Q1:** shared across cells yes; levels no. **Q2:** no; super-resolution of existing low-resolution data, PDE used only as a training penalty. **Q3:** no.
- **Overlap:** the LIG idea (same first author) applied to flow data. **Difference:** not a solver.
```bibtex
@misc{jiang2020meshfreeflownet, author={Jiang, Chiyu Max and Esmaeilzadeh, Soheil and Azizzadenesheli, Kamyar and Kashinath, Karthik and Mustafa, Mustafa and Tchelepi, Hamdi A. and Marcus, Philip and Prabhat and Anandkumar, Anima}, title={{MeshfreeFlowNet}: A Physics-Constrained Deep Continuous Space-Time Super-Resolution Framework}, year={2020}, eprint={2005.01463}, archivePrefix={arXiv}}
```

### 2.21 Neural Implicit Flow
- **Citation:** S. Pan, S. L. Brunton, J. N. Kutz, "Neural Implicit Flow: a mesh-agnostic dimensionality reduction paradigm of spatio-temporal data", J. Mach. Learn. Res. 24:1–60, 2023 (stated in PDF header). arXiv:2204.03216.
- **Read:** full text obtained; abstract, introduction and AMR-related passages read.
- **What it does:** A hypernetwork ("ParameterNet") maps time/parameters through a low-dimensional bottleneck to the weights of a coordinate MLP ("ShapeNet") that represents the spatial field. Because it is mesh-free it is applied directly to data from adaptive-mesh simulations, including an AMR solver (CASTRO) dataset, and used for modal analysis and sparse sensing.
- **Q1:** one global hypernetwork-conditioned decoder; not per cell. **Q2:** no; data compression and analysis. **Q3:** no; consumes AMR data but does not adapt anything.
- **Overlap:** hypernetwork conditioning of a coordinate network on a latent, the same conditioning mechanism we use; explicit treatment of AMR data. **Difference:** global latent, no solver.
```bibtex
@article{pan2023neural, author={Pan, Shaowu and Brunton, Steven L. and Kutz, J. Nathan}, title={Neural Implicit Flow: a mesh-agnostic dimensionality reduction paradigm of spatio-temporal data}, journal={Journal of Machine Learning Research}, volume={24}, pages={1--60}, year={2023}, eprint={2204.03216}, archivePrefix={arXiv}}
```

### 2.22 DINo, SMORE, meshless latent dynamics models, PILIR
- **Citations:**
  - Y. Yin, M. Kirchmeyer, J.-Y. Franceschi, A. Rakotomamonjy, P. Gallinari, "Continuous PDE Dynamics Forecasting with Implicit Neural Representations", ICLR 2023. arXiv:2209.14855.
  - Y. Li, W. Li, S. Pan, "SMORE: Stability-Promoting Mesh-Agnostic Model Reduction for Time-Dependent PDEs", arXiv:2609.33205, 2026.
  - L. Tomada, F. Pichi, G. Rozza, "Meshless Latent Dynamics Models for Model Order Reduction of time-dependent Partial Differential Equations", arXiv:2610.41043, 2026. Code: https://github.com/lorenzotomada/meshless_ldms
  - J. Li, F. Wang, K. Tang, "PILIR: Physics-Informed Local Implicit Representation", arXiv:2605.00385, 2026.
- **Read:** DINo abstract and introduction; the other three abstracts only.
- **What they do:** DINo decodes fields with an INR whose amplitudes are modulated by a latent code, and learns a latent ODE; generalises to new initial conditions and grids. SMORE adds Lyapunov-guided stability regularisation to mesh-agnostic latent dynamics. Tomada et al. give a unified analysis of conditioned neural fields as meshless latent dynamics models, with Lipschitz bounds and an expressivity–stability trade-off across conditioning mechanisms; tests on Burgers, cylinder flow and linear advection. PILIR is a PINN with a learnable latent grid and a shared decoder that synthesises local features into continuous fields.
- **Q1:** DINo/SMORE/Tomada: global latent. PILIR: shared decoder over a latent grid, single scale. **Q2:** DINo/SMORE/Tomada learn the dynamics; PILIR minimises a space-time PDE residual by training, not time stepping. **Q3:** no.
- **Overlap:** conditioned neural fields as reduced state spaces; the Tomada et al. stability analysis of conditioning types is relevant to any claim about hypernetwork conditioning. **Difference:** none uses equation-projected dynamics on per-cell latents; none has a tree.
```bibtex
@inproceedings{yin2023continuous, author={Yin, Yuan and Kirchmeyer, Matthieu and Franceschi, Jean-Yves and Rakotomamonjy, Alain and Gallinari, Patrick}, title={Continuous {PDE} Dynamics Forecasting with Implicit Neural Representations}, booktitle={International Conference on Learning Representations}, year={2023}, eprint={2209.14855}, archivePrefix={arXiv}}
@misc{li2026smore, author={Li, Yangyuan and Li, Weichao and Pan, Shaowu}, title={{SMORE}: Stability-Promoting Mesh-Agnostic Model Reduction for Time-Dependent {PDE}s}, year={2026}, eprint={2609.33205}, archivePrefix={arXiv}}
@misc{tomada2026meshless, author={Tomada, Lorenzo and Pichi, Federico and Rozza, Gianluigi}, title={Meshless Latent Dynamics Models for Model Order Reduction of time-dependent Partial Differential Equations}, year={2026}, eprint={2610.41043}, archivePrefix={arXiv}}
@misc{li2026pilir, author={Li, Jianfeng and Wang, Feng and Tang, Ke}, title={{PILIR}: Physics-Informed Local Implicit Representation}, year={2026}, eprint={2605.00385}, archivePrefix={arXiv}}
```

### 2.23 MAgNet
- **Citation:** O. Boussif, D. Assouline, L. Benabbou, Y. Bengio, "MAgNet: Mesh Agnostic Neural PDE Solver", arXiv:2210.05495, 2022. [NeurIPS 2022: venue unverified.] Code: https://github.com/jaggbow/magnet
- **Read:** abstract and introduction.
- **What it does:** combines implicit neural representations with graph neural networks to predict PDE solutions at arbitrary query points, giving zero-shot generalisation to new non-uniform meshes and resolutions.
- **Q1:** shared interpolation network; not level-conditioned. **Q2:** no; learned dynamics. **Q3:** no.
```bibtex
@misc{boussif2022magnet, author={Boussif, Oussama and Assouline, Dan and Benabbou, Loubna and Bengio, Yoshua}, title={{MAgNet}: Mesh Agnostic Neural {PDE} Solver}, year={2022}, eprint={2210.05495}, archivePrefix={arXiv}}
```

### 2E. Learned AMR and adaptive-mesh surrogates

### 2.24 Reinforcement learning for AMR (Yang et al.; Foucart et al.)
- **Citations:** (a) J. Yang, T. Dzanic, B. Petersen, J. Kudo, K. Mittal, V. Tomov, J.-S. Camier, T. Zhao, H. Zha, T. Kolev, R. Anderson, D. Faissol, "Reinforcement Learning for Adaptive Mesh Refinement", arXiv:2103.01342, 2021. AISTATS 2023 (PMLR v206; proceedings URL seen). (b) C. Foucart, A. Charous, P. F. J. Lermusiaux, "Deep Reinforcement Learning for Adaptive Mesh Refinement", arXiv:2209.12351, 2022. [J. Comput. Phys. 2023: venue unverified.]
- **Read:** abstracts, introductions and experiment-setup passages.
- **What they do:** (a) formulates AMR as a Markov decision process and trains refinement policies from simulation, implemented with MFEM on linear advection and Burgers; policies generalise to larger and unseen test problems and can beat a greedy error-estimator strategy. (b) treats AMR as a partially observable MDP with local observations so policies train on small problems and deploy on large ones; uses high-order DG and hybridisable DG on tree-refined meshes, for linear advection and advection–diffusion.
- **Q1:** n/a; what is learned is the marking policy, not the representation. **Q2:** the solver is fully classical. **Q3:** yes.
- **Overlap:** learned component inside an online-adaptive DG tree solver for advection-type problems. **Difference:** they learn where to refine; we keep a classical sensor and learn what a cell contains.
```bibtex
@misc{yang2021reinforcement, author={Yang, Jiachen and Dzanic, Tarik and Petersen, Brenden and Kudo, Jun and Mittal, Ketan and Tomov, Vladimir and Camier, Jean-Sylvain and Zhao, Tuo and Zha, Hongyuan and Kolev, Tzanio and Anderson, Robert and Faissol, Daniel}, title={Reinforcement Learning for Adaptive Mesh Refinement}, year={2021}, eprint={2103.01342}, archivePrefix={arXiv}}
@misc{foucart2022deep, author={Foucart, Corbin and Charous, Aaron and Lermusiaux, Pierre F. J.}, title={Deep Reinforcement Learning for Adaptive Mesh Refinement}, year={2022}, eprint={2209.12351}, archivePrefix={arXiv}}
```

### 2.25 LAMP; MultiScale MeshGraphNets; SURFNet; ADARNet
- **Citations:**
  - T. Wu, T. Maruyama, Q. Zhao, G. Wetzstein, J. Leskovec, "Learning Controllable Adaptive Simulation for Multi-resolution Physics", ICLR 2023 (stated in PDF header). arXiv:2305.01122.
  - M. Fortunato, T. Pfaff, P. Wirnsberger, A. Pritzel, P. Battaglia, "MultiScale MeshGraphNets", 2nd AI4Science Workshop at ICML 2022. arXiv:2210.00612.
  - O. Obiols-Sales, A. Vishnu, N. Malaya, A. Chandramowlishwaran, "SURFNet: Super-resolution of Turbulent Flows with Transfer Learning using Small Datasets", arXiv:2108.07667, 2021. [PACT 2021, DOI 10.1109/PACT52795.2021.00031: from search summary, not checked.]
  - O. Obiols-Sales, A. Vishnu, (N. Malaya,) A. Chandramowlishwaran, "ADARNet: Deep Learning Predicts Adaptive Mesh Refinement", 52nd International Conference on Parallel Processing (ICPP 2023). PDF: https://par.nsf.gov/servlets/purl/10529684. Full author list taken from a search summary; only the first two were seen in the PDF header. No DOI verified.
- **Read:** abstracts (LAMP also method overview caption).
- **What they do:** LAMP jointly learns a GNN evolution model and a GNN actor-critic policy for local refinement and coarsening, with a controllable error/cost trade-off; 1D nonlinear PDEs and a 2D mesh-based simulation. MS-MGN passes messages on a fine and a coarse mesh. SURFNet trains mostly on low-resolution data and transfer-learns to high resolution for steady turbulent flows. ADARNet maps a low-resolution field to a non-uniform high-resolution field, refining only where accuracy requires it, in one shot.
- **Q1:** shared GNN/CNN weights; no per-cell latent decoder with size conditioning. **Q2:** no; learned dynamics or super-resolution. **Q3:** LAMP yes (learned); ADARNet predicts a refinement pattern once; others no.
```bibtex
@inproceedings{wu2023learning, author={Wu, Tailin and Maruyama, Takashi and Zhao, Qingqing and Wetzstein, Gordon and Leskovec, Jure}, title={Learning Controllable Adaptive Simulation for Multi-resolution Physics}, booktitle={International Conference on Learning Representations}, year={2023}, eprint={2305.01122}, archivePrefix={arXiv}}
@misc{fortunato2022multiscale, author={Fortunato, Meire and Pfaff, Tobias and Wirnsberger, Peter and Pritzel, Alexander and Battaglia, Peter}, title={{MultiScale MeshGraphNets}}, year={2022}, eprint={2210.00612}, archivePrefix={arXiv}}
@misc{obiols2021surfnet, author={Obiols-Sales, Octavi and Vishnu, Abhinav and Malaya, Nicholas and Chandramowlishwaran, Aparna}, title={{SURFNet}: Super-resolution of Turbulent Flows with Transfer Learning using Small Datasets}, year={2021}, eprint={2108.07667}, archivePrefix={arXiv}}
@inproceedings{obiols2023adarnet, author={Obiols-Sales, Octavi and Vishnu, Abhinav and Malaya, Nicholas and Chandramowlishwaran, Aparna}, title={{ADARNet}: Deep Learning Predicts Adaptive Mesh Refinement}, booktitle={52nd International Conference on Parallel Processing (ICPP)}, year={2023}}
```

### 2.26 WAMRViT, AMR-Transformer, MATEY
- **Citations:**
  - Y. Zhuang, N. Zambrano, K. Duraisamy, "Dynamic Quadtree Tokenization and Transformer for Adaptive Mesh PDE Forecasting", arXiv:2610.04044, 2026 (preprint). Code: https://github.com/tonyzyl/wamrvit
  - Z. Xu, J. Liu, K. Chen, Y. Chen, Z. Hu, B. Ni, "AMR-Transformer: Enabling Efficient Long-range Interaction for Complex Neural Fluid Simulation", arXiv:2503.10257, 2025.
  - P. Zhang, M. P. Laiu, M. Norman, D. Stefanski, J. Gounley, "MATEY: multiscale adaptive foundation models for spatiotemporal physical systems", arXiv:2412.20601, 2024.
- **Read:** WAMRViT abstract, introduction, contributions, related work and section 2 opening read. AMR-Transformer and MATEY: metadata plus search summaries only.
- **What WAMRViT does:** Tokens are the leaves of a 2:1-balanced quadtree built by a non-learned wavelet-inspired local-range criterion. In the default path every leaf carries a fixed-size raster; one shared tubelet convolution embeds each leaf and one shared output projection decodes each token. Leaf centre and refinement level (x, y, ℓ) enter through 3D rotary positional embeddings. A multi-scale variant instead uses per-level patch embedders, resolution-specific decoders and level-conditioned normalisation. Every R rollout steps a refine–protect–coarsen operator updates the tree and transfers the state with mean-conservative coarsening. Evaluated on uniform-grid benchmarks and a native AMR combustion dataset; the paper claims to be the first surrogate to tokenise multi-level AMR data natively.
- **Q1:** default path: yes, shared leaf codec across cells and levels with level conditioning. Multi-scale variant: per-level codecs. **Q2:** **no**; the time advance is a learned transformer. **Q3:** yes, online during rollout.
- **Overlap:** the same data structure and the same split/merge-with-conservative-transfer loop, with a learned per-leaf encode/decode shared across levels and conditioned on level. This is the closest ML-surrogate neighbour and is concurrent work (October 2026). **Difference:** no governing equations at inference, no DG, no fluxes, no polynomial cells; leaves hold rasters, not a small latent decoded by a coordinate network; conditioning is on a level index, not on ν/h.
- **AMR-Transformer / MATEY (secondary):** AMR-style adaptive tokenisation (tree-based in the former, variance-driven patch-size refinement in the latter) for transformer surrogates. Learned dynamics.
- **Tests:** WAMRViT: shocks/fronts, held-out trajectories, online topology change. **Code:** URL above.
```bibtex
@misc{zhuang2026dynamic, author={Zhuang, Yilin and Zambrano, Noah and Duraisamy, Karthik}, title={Dynamic Quadtree Tokenization and Transformer for Adaptive Mesh {PDE} Forecasting}, year={2026}, eprint={2610.04044}, archivePrefix={arXiv}}
@misc{xu2025amr, author={Xu, Zeyi and Liu, Jinfan and Chen, Kuangxu and Chen, Ye and Hu, Zhangli and Ni, Bingbing}, title={{AMR-Transformer}: Enabling Efficient Long-range Interaction for Complex Neural Fluid Simulation}, year={2025}, eprint={2503.10257}, archivePrefix={arXiv}}
@misc{zhang2024matey, author={Zhang, Pei and Laiu, M. Paul and Norman, Matthew and Stefanski, Doug and Gounley, John}, title={{MATEY}: multiscale adaptive foundation models for spatiotemporal physical systems}, year={2024}, eprint={2412.20601}, archivePrefix={arXiv}}
```

### 2.27 Liu, Kutz, Brunton: hierarchical time-steppers and multiresolution convolutional autoencoders
- **Citations:** (a) Y. Liu, J. N. Kutz, S. L. Brunton, "Hierarchical Deep Learning of Multiscale Differential Equation Time-Steppers", arXiv:2008.09768, 2020. [Journal venue unverified.] (b) Y. Liu, C. Ponce, S. L. Brunton, J. N. Kutz, "Multiresolution Convolutional Autoencoders", arXiv:2004.04946, 2020. [J. Comput. Phys. 2022, as given in the brief: unverified.]
- **Read:** abstracts.
- **What they do:** (a) a hierarchy of neural flow-map time-steppers at different step sizes, combined to cover a range of time scales; multiscale in time, not space. (b) a convolutional autoencoder that is progressively deepened and widened from coarse to fine data, in the spirit of multigrid, with transfer learning between stages; where to add capacity is decided by current reconstruction error.
- **Q1:** no; (b) grows one network across levels rather than sharing a decoder across cells. **Q2:** no. **Q3:** (b) adapts the architecture during training, not a mesh during simulation.
```bibtex
@misc{liu2020hierarchical, author={Liu, Yuying and Kutz, J. Nathan and Brunton, Steven L.}, title={Hierarchical Deep Learning of Multiscale Differential Equation Time-Steppers}, year={2020}, eprint={2008.09768}, archivePrefix={arXiv}}
@misc{liu2020multiresolution, author={Liu, Yuying and Ponce, Colin and Brunton, Steven L. and Kutz, J. Nathan}, title={Multiresolution Convolutional Autoencoders}, year={2020}, eprint={2004.04946}, archivePrefix={arXiv}}
```

### 2.28 Hierarchical neural operators: MWT and MGNO
- **Citations:** (a) G. Gupta, X. Xiao, P. Bogdan, "Multiwavelet-based Operator Learning for Differential Equations", arXiv:2109.13459, 2021. [NeurIPS 2021: venue unverified.] (b) Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart, A. Anandkumar, "Multipole Graph Neural Operator for Parametric Partial Differential Equations", arXiv:2006.09535, 2020. [NeurIPS 2020: venue unverified.]
- **Read:** abstracts and introductions.
- **What they do:** (a) learns the projection of an operator kernel onto fixed multiwavelet polynomial bases (Legendre-type, citing Alpert), with the kernel trained at multiple scales via repeated multiwavelet transforms; resolution-independent; tested on KdV, Burgers, Darcy, Navier–Stokes. (b) a multi-level graph network with a V-cycle inspired by fast multipole methods, capturing all interaction ranges at linear cost.
- **Q1:** MWT shares learned kernels across scales in a fixed multiwavelet hierarchy; this is the nearest thing in operator learning to "one learned map reused across levels". No per-cell latents, no adaptivity. **Q2:** no; learned solution operators. **Q3:** no; uniform dyadic hierarchy.
- **Overlap:** the multiwavelet link: MWT sits on the same Alpert basis as Part 1's adaptive multiresolution DG. **Difference:** learned operator on a full, non-adaptive hierarchy.
```bibtex
@misc{gupta2021multiwavelet, author={Gupta, Gaurav and Xiao, Xiongye and Bogdan, Paul}, title={Multiwavelet-based Operator Learning for Differential Equations}, year={2021}, eprint={2109.13459}, archivePrefix={arXiv}}
@misc{li2020multipole, author={Li, Zongyi and Kovachki, Nikola and Azizzadenesheli, Kamyar and Liu, Burigede and Bhattacharya, Kaushik and Stuart, Andrew and Anandkumar, Anima}, title={Multipole Graph Neural Operator for Parametric Partial Differential Equations}, year={2020}, eprint={2006.09535}, archivePrefix={arXiv}}
```

### 2.29 Mohaghegh & Huang 2026 — self-adaptive MOR
- **Citation:** A. Mohaghegh, C. Huang, "Self-Adaptive Model-Order Reduction for Shock-Dominated Problems", arXiv:2610.15944, 2026 (preprint).
- **Read:** abstract only.
- **What it does:** switches on the fly between an adaptive ROM (basis and sampling points updated online) and a static ROM according to the evolving solution, to balance cost and accuracy; evaluated on rotating detonation engines.
- **Q1:** no. **Q2:** yes, projection-based. **Q3:** switching is in time between ROM formulations, not in space on a tree.
- **Overlap / difference:** online sensor-driven switching between model types in a projection-based ROM for shocks. Global linear bases; no spatial tree; no shared decoder.
```bibtex
@misc{mohaghegh2026self, author={Mohaghegh, Ali and Huang, Cheng}, title={Self-Adaptive Model-Order Reduction for Shock-Dominated Problems}, year={2026}, eprint={2610.15944}, archivePrefix={arXiv}}
```

---

## 3. Summary table of the three key questions

| Work | One decoder shared across cells | …and across levels, size/level-conditioned | Equation-based projected dynamics in a time-stepper | Tree adapts online |
|---|---|---|---|---|
| Local Implicit Grids | yes | no | no | no |
| DeepLS, ConvONet | yes | no | no | no |
| NGLOD | yes | no (per-LOD decoders) | no | no |
| ACORN | yes | yes (level in block coordinate) | no | yes (while fitting one signal) |
| MeshfreeFlowNet | yes | no | no | no |
| Zanardi et al. 2024 | yes (interior AE) | no | yes (residual minimisation, implicit) | no |
| Diaz et al. 2024 | no | no | yes (steady) | no |
| LSEM 2026 | yes | no | no (learned) | no |
| DGDD 2021 | no (POD per region) | no | yes (DG projection) | no (a priori partition) |
| Carlberg 2015 | no | n/a | yes | yes (algebraic tree) |
| Neural Galerkin, INSR, CROM | no (global) | no | yes | no |
| DGNN, LRNN-DG | no | no | residual training / space-time LSQ | LRNN-DG partly |
| WAMRViT 2026 | yes (leaf codec) | yes (level via RoPE) | no (learned transformer) | yes |
| RL-AMR (Yang; Foucart) | n/a | n/a | classical DG/FE | yes (learned policy) |
| Multiresolution DG (1.1–1.9) | n/a (polynomials) | n/a | yes | yes |

No row has "yes" in all four columns.
