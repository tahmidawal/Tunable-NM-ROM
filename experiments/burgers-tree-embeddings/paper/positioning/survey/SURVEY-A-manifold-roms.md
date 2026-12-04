<!-- Source material for PRIOR-WORK.md. Cluster: nonlinear-manifold ROMs, domain-decomposed NM-ROMs, neural-field ROMs, Neural Galerkin / EDNN. -->

> **Provenance and reading depth (read this first).** This file is the unedited report of a delegated literature
> search run on 2026-12-04 for the positioning task (one searcher per cluster; PDFs were downloaded and converted to
> text, then read as stated in each entry's "Read" field). It is kept as source material. **"Full text" in these
> entries usually means targeted reading of the named sections, not a cover-to-cover read**; anything marked
> "abstract only", "metadata only", "from prior knowledge" or "unverified" must be read before it is characterised in
> print. The PDFs were in a session scratch folder and are not kept. "Our method" in these entries is the searcher's
> paraphrase of the brief; the checked description of the method is in PRIOR-WORK.md section 1. Where this file and
> PRIOR-WORK.md disagree, PRIOR-WORK.md is the reviewed statement.

# Prior-work report: nonlinear-manifold ROM and neural-field-evolution cluster

**Headline:** no paper found combines per-leaf latents, one shared size-conditioned coordinate decoder, element-wise tangent-space projection of a DG residual, and adaptivity. Three works each take a substantial piece and must be cited: Zanardi et al. 2024 (B2), Multi-EDNN (D7), and CROM (C1).

**How I read.** Each arXiv PDF was downloaded and converted with `pdftotext`. "Full" means I read the entire text. "Targeted" means abstract, method definitions, experiment set-up and conclusions were read, but proofs, appendices and figures were not. Metadata comes from the arXiv API, Crossref, PDF headers and GitHub. Commit hashes are `git ls-remote HEAD` on 2026-12-04.

**Files.** PDFs are in a session scratch folder (not kept) and extracted text in a session scratch folder (not kept), both named by arXiv id.

---

## 0. Overlap with our claims

| Our ingredient | Closest prior instance | Status |
|---|---|---|
| One decoder shared by all subdomains, trained on patches, deployed on a larger domain with unseen random ICs, 2D time-dependent viscous Burgers | Zanardi et al. 2024 (arXiv 2412.00507) | **Already done**, at workshop scale, in an algebraic-DD LSPG setting. |
| Per-element nonlinear parametrisation, tangent-space projection per element, coupling only through Riemann-solver interface fluxes | Kim & Zaki, Multi-EDNN / D-EDNN (JCP 2025) | **Already done** for untrained per-element networks. No shared or pretrained decoder, no latents, no adaptivity. |
| Coordinate-network decoder g(x, z), latents evolved by the exact PDE, discretisation-independent, adaptive resolution | CROM (ICLR 2023) | **Already done** globally: one latent vector for the whole domain, parametric tests. |
| Tangent-space (Dirac-Frenkel / manifold-Galerkin) projection with explicit RK | Lee & Carlberg 2020; Du & Zaki 2021; Anderson & Farazmand 2022; Bruna et al. 2024 | Standard. Cite, do not claim. |
| Hypernetwork-conditioned pretrained field with few online latents evolved by Neural Galerkin | CoLoRA (Berman & Peherstorfer) | Done globally, with scalar physics parameters. |
| Unseen initial fields (not unseen scalars) with equation-projected dynamics | Zanardi et al. (structured random family); MAD-NG (auto-decoder plus fine-tuning) | Partially done. No one in this cluster tests generic unseen fields with a frozen decoder. |
| Dynamic h-adaptivity (split/merge) of a nonlinear-manifold representation | None found. CROM adapts integration samples only; Carlberg 2015 does h-refinement of linear ROMs. | Appears open in this cluster. |
| Sensor switching between polynomial and decoder elements | None found in this cluster | Appears open here. |
| Decoder conditioned on element size via log2(ν/h) | None found. Patch LegONet rescales operators analytically per patch size. | Appears open. |

Negative results reflect about ten web searches plus arXiv and Crossref lookups, not a systematic review. ML-in-DG literature (limiters, troubled-cell indicators, neural DG) is outside this cluster and was only touched.

---

## A. Global nonlinear-manifold ROMs (discrete decoders)

### A1. Kim, Choi, Widemann, Zohdi — NM-ROM
- **Citation.** Y. Kim, Y. Choi, D. Widemann, T. Zohdi, "A fast and accurate physics-informed neural network reduced order model with shallow masked autoencoder", J. Comput. Phys. 451:110841, 2022. arXiv:2009.11990 (v2, 28 Sep 2020). DOI 10.1016/j.jcp.2021.110841. https://arxiv.org/abs/2009.11990
- **Read.** Targeted: abstract, §3.2–3.4, §4.3, all of §6.
- **What it does.**
  - Global state x ≈ x_ref + g(x̂), with g a shallow (one hidden layer) masked/sparse decoder trained as an autoencoder on FOM snapshots.
  - Latents evolve by NM-Galerkin (time-continuous residual minimisation, §3.3) or NM-LSPG (time-discrete).
  - Its main contribution is hyper-reduction for a nonlinear decoder; the sparsity mask makes a subnet evaluable at sampled nodes.
  - Global, not local; FOM is finite difference with backward Euler.
- **Overlap.** Autoencoder decoder as trial manifold; tangent-space projection of the semi-discrete residual; 2D viscous Burgers at high Re.
- **Difference.** One global decoder tied to a fixed grid, so no reuse on other meshes. Implicit time stepping with a global solve. No elements, fluxes, adaptivity or polynomial fallback.
- **Tests.**
  - 1D inviscid Burgers; 2D viscous Burgers at Re = 10000 on a 60×60 grid, T = 2, 1500 steps (§6.2).
  - The only parameter is the scalar amplitude μ of a fixed sine-bump initial condition: "where μ ∈ D = [0.9, 1.1] is a parameter" (§6.1, §6.2).
  - 2D training uses μ ∈ {0.9, 0.95, 1.05, 1.1}; test is μ = 1, plus a sweep μ = 0.85…1.15 that shows a "trust region" (§6.2).
  - So unseen ICs only in the sense of a one-parameter amplitude family. No mesh adaptivity.
  - Abstract reports speed-ups of 2.6 (1D) and 11.7 (2D).
- **Code.** https://github.com/LLNL/NM-ROM (README cites this paper). MIT. HEAD e53a32ca6a20c6c83be135cba763bfade3a2cd8d, 2024-08-07.
```bibtex
@article{kim2022nmrom,
  author  = {Kim, Youngkyu and Choi, Youngsoo and Widemann, David and Zohdi, Tarek},
  title   = {A fast and accurate physics-informed neural network reduced order model with shallow masked autoencoder},
  journal = {Journal of Computational Physics},
  volume  = {451}, pages = {110841}, year = {2022},
  doi     = {10.1016/j.jcp.2021.110841},
  eprint  = {2009.11990}, archivePrefix = {arXiv}
}
```

### A2. Lee & Carlberg — manifold Galerkin / LSPG
- **Citation.** K. Lee, K. T. Carlberg, "Model reduction of dynamical systems on nonlinear manifolds using deep convolutional autoencoders", J. Comput. Phys. 404:108973, 2020. arXiv:1812.08373. DOI 10.1016/j.jcp.2019.108973.
- **Read.** Targeted: abstract, contributions, §3.1–3.3, §5.3, §6, §7.1–7.2, §8. Not the §4 analysis.
- **What it does.**
  - Global state x̃ = x_ref + g(x̂), with g a deep convolutional decoder.
  - Manifold Galerkin, Eq. (3.8): the latent velocity is J(x̂)⁺ f(x_ref + g(x̂)), with J the decoder Jacobian. This is the same least-squares tangent projection we apply per leaf.
  - Manifold LSPG is the time-discrete analogue.
  - No hyper-reduction, listed as future work in §8.
- **Overlap.** Our 10×10 per-leaf solve is the element-local version of Eq. (3.8), in an L2/DG inner product rather than the discrete ℓ2 norm. Their reference-state trick for exact initial conditions (Remark 3.1, §5.3) resembles our affine a + s·g wrapper.
- **Difference.** Global CNN on a fixed structured grid; implicit time integration in their experiments; parametric setting only.
- **Tests.**
  - 1D inviscid Burgers with source: N = 256, fixed initial condition, parameters are the inlet value and source exponent, 80 training instances, 2 test instances.
  - 2D premixed H2–air reacting flow (convection–diffusion–reaction, N = 8192), parameters are two Arrhenius constants, uniform fixed IC.
  - No unseen ICs. No adaptivity.
- **Code.** None referenced in the paper; I did not search further.
```bibtex
@article{lee2020model,
  author  = {Lee, Kookjin and Carlberg, Kevin T.},
  title   = {Model reduction of dynamical systems on nonlinear manifolds using deep convolutional autoencoders},
  journal = {Journal of Computational Physics},
  volume  = {404}, pages = {108973}, year = {2020},
  doi     = {10.1016/j.jcp.2019.108973},
  eprint  = {1812.08373}, archivePrefix = {arXiv}
}
```

### A3. Magargal et al. — GD-LSPG (peripheral)
- **Citation.** L. K. Magargal, P. Khodabakhshi, S. N. Rodriguez, J. W. Jaworski, J. G. Michopoulos, "Projection-based model-order reduction via graph autoencoders suited for unstructured meshes", arXiv:2407.13669 (v4, Sep 2025). DOI 10.1017/dce.2025.10030 (arXiv-listed; the DOI prefix suggests Data-Centric Engineering, journal name not verified).
- **Read.** Abstract and experiment set-up only.
- **What it does.** Global hierarchical graph autoencoder with manifold LSPG, for unstructured meshes.
- **Overlap / difference.** Nonlinear-manifold projection on non-Cartesian meshes; still one global latent on a fixed mesh.
- **Tests.** 1D Burgers (Lee–Carlberg set-up) and 2D Euler (Riemann problem, bow shock) on unstructured meshes; unseen scalar parameters only. No adaptivity.
- **Code.** Not checked.
```bibtex
@misc{magargal2024gdlspg,
  author = {Magargal, Liam K. and Khodabakhshi, Parisa and Rodriguez, Steven N. and Jaworski, Justin W. and Michopoulos, John G.},
  title  = {Projection-based model-order reduction via graph autoencoders suited for unstructured meshes},
  year   = {2024}, eprint = {2407.13669}, archivePrefix = {arXiv},
  doi    = {10.1017/dce.2025.10030}
}
```

---

## B. Domain-decomposed nonlinear-manifold ROMs (closest ROM-side line)

### B1. What arXiv 2312.00713 is
- **Citation.** A. N. Diaz, Y. Choi, M. Heinkenschloss, "Nonlinear-manifold reduced order models with domain decomposition", Machine Learning and the Physical Sciences Workshop, NeurIPS 2023. arXiv:2312.00713 (v1, 1 Dec 2023).
- **Read.** Full (5 pages plus references).
- **Clarification.** This is not a follow-up. It is the short workshop version of the DD NM-ROM journal paper: A. N. Diaz, Y. Choi, M. Heinkenschloss, "A fast and accurate domain decomposition nonlinear manifold reduced order model", CMAME 425:116943, 2024, arXiv:2305.15163, DOI 10.1016/j.cma.2024.116943. For the journal paper I read only the abstract and a keyword scan confirming the same steady test case. The actual time-dependent follow-up is B2.
- **What it does.**
  - Algebraic DD of the FOM residual; each subdomain has its own interior and interface autoencoders (shallow, sparse, Kim-style, with a mask also on the encoder).
  - The ROM is a constrained least-squares (LSPG) problem with compatibility constraints, solved by an inexact Lagrange–Newton SQP method.
  - Collocation hyper-reduction.
- **Overlap.** Local latents per subdomain, so unknowns grow with the number of subdomains; the motivation (cheaper local training) matches ours.
- **Difference.** Subdomain-specific decoders, not shared. Steady problem only. Global coupled solve. No adaptivity.
- **Tests.**
  - 2D steady Burgers, ν = 0.1, on [−1,1]×[0,0.05], 482×26 grid.
  - Parameters (a, λ) of an exact solution; 6400 training snapshots; one out-of-sample test point.
  - Not time-dependent; no unseen ICs. Table 2 shows error growing with subdomain count (1.08e-3 for 1×1 to 4.58e-2 for 8×2 at fixed latent size).
  - The authors write: "Our work is the first to couple autoencoders with DD in the reduced-order modeling context" (§1), and list time-dependent problems as future work (§5).
- **Code.** The workshop paper gives an anonymised link. The public repository is https://github.com/LLNL/DD-NM-ROM (named in B2). MIT. HEAD 6c3373aca92f4c6f953bb1eeebefba3081e8bff6, 2026-10-01.
```bibtex
@misc{diaz2023ddnmromws,
  author = {Diaz, Alejandro N. and Choi, Youngsoo and Heinkenschloss, Matthias},
  title  = {Nonlinear-manifold reduced order models with domain decomposition},
  note   = {Machine Learning and the Physical Sciences Workshop, NeurIPS 2023},
  year   = {2023}, eprint = {2312.00713}, archivePrefix = {arXiv}
}
@article{diaz2024ddnmrom,
  author  = {Diaz, Alejandro N. and Choi, Youngsoo and Heinkenschloss, Matthias},
  title   = {A fast and accurate domain decomposition nonlinear manifold reduced order model},
  journal = {Computer Methods in Applied Mechanics and Engineering},
  volume  = {425}, pages = {116943}, year = {2024},
  doi     = {10.1016/j.cma.2024.116943},
  eprint  = {2305.15163}, archivePrefix = {arXiv}
}
```

### B2. Zanardi et al. — Scalable NM-ROM (most dangerous overlap)
- **Citation.** I. Zanardi, A. N. Diaz, S. W. Chung, M. Panesi, Y. Choi, "Scalable nonlinear manifold reduced order model for dynamical systems", Machine Learning and the Physical Sciences Workshop, NeurIPS 2024. arXiv:2412.00507 (v1, 30 Nov 2024). No journal version found.
- **Read.** Full (5 pages).
- **What it does.**
  - DD NM-ROM for the time-dependent 2D viscous Burgers system, backward Euler, centred finite differences.
  - One shared interior autoencoder for all subdomains, plus two shared port autoencoders: "we constructed three distinct autoencoders: one for the interior states g_i^Ω = g^Ω ∀i ∈ S^Ω, and two others for the vertical (g_v^p) and horizontal (g_h^p) ports" (§4).
  - "Bottom-up" training on subdomain snapshots from a 2×2 periodic domain (100×100 nodes), then deployment on a 10×10 = 100-subdomain domain (500×500 nodes) with Neumann boundaries.
  - Latents evolve by LSPG with strong latent-port compatibility constraints, solved each step by global SQP. Hyper-reduction is not used (B_i = I).
- **Overlap.**
  - Shared decoder across all subdomains.
  - Trained on patches cut from small-domain solutions, deployed where the global field was never seen.
  - Equation-projected (not learned) dynamics.
  - No hyper-reduction; unknowns scale with the number of subdomains.
  - Same PDE family (2D viscous Burgers, ν = 1e-3).
  - Test ICs are random per-subdomain fields, not a scalar sweep.
- **Difference.**
  - Decoder is a discrete, grid-tied shallow sparse network for a fixed 50×50-node subdomain. It is not a coordinate network, has no size conditioning, and is used at one scale only.
  - Fixed uniform decomposition; no split/merge, no sensor, no polynomial elements.
  - Coupling is by equality constraints on shared port latents in a global implicit least-squares solve, not by numerical fluxes with local explicit solves.
  - The IC family is narrow and structured: u = v = |μ_i sin(2πx) sin(2πy)| on each unit cell, with μ_i = γ_i ξ_i, γ_i ~ U(0.5,1.5), ξ_i ~ Bernoulli(0.5) (Eq. 7). The deployment IC is "randomly sampled from (7)", so it is the same family on a bigger tiling.
  - No conservation or mean-preserving treatment discussed.
- **Tests.** Time-dependent and advection-dominated: ν = 1e-3, T = 2, τ = 0.02. Deployment error 1.21e-2 (discrete L∞–L2, Eq. 6), speed-up 662.62 over the DD FOM; "increased error is observed at the shock wave fronts, attributed to accumulation error" (§4). A single 10×10 deployment case is shown. No mesh adaptivity.
- **Code.** https://github.com/LLNL/DD-NM-ROM, MIT, HEAD as in B1.
```bibtex
@misc{zanardi2024scalable,
  author = {Zanardi, Ivan and Diaz, Alejandro N. and Chung, Seung Whan and Panesi, Marco and Choi, Youngsoo},
  title  = {Scalable nonlinear manifold reduced order model for dynamical systems},
  note   = {Machine Learning and the Physical Sciences Workshop, NeurIPS 2024},
  year   = {2024}, eprint = {2412.00507}, archivePrefix = {arXiv}
}
```
**Referee note.** We cannot claim to be first with "a single decoder shared by all subdomains, trained on patches, applied to unseen initial fields with projected dynamics". We can claim the coordinate/hypernetwork decoder shared across tree levels with size conditioning, DG flux coupling with purely local explicit solves, dynamic split/merge, and the polynomial/decoder hybrid.

### B3. Hoang, Choi, Carlberg — DD-LSPG (linear precursor)
- **Citation.** C. Hoang, Y. Choi, K. Carlberg, "Domain-decomposition least-squares Petrov–Galerkin (DD-LSPG) nonlinear model reduction", CMAME 384:113997, 2021. arXiv:2007.11835. DOI 10.1016/j.cma.2021.113997.
- **Read.** Abstract and conclusion list only.
- **What it does.** Algebraic DD with a linear POD basis per subdomain; strong or weak port compatibility; SQP solve; hyper-reduction.
- **Overlap / difference.** Local reduced spaces coupled at ports, and "bottom-up training is possible and promising" (conclusions); but linear bases, algebraic rather than flux coupling, global solve.
- **Tests.** Experimental set-up not read: time-dependence, unseen ICs and adaptivity not checked.
- **Code.** Not checked.
```bibtex
@article{hoang2021ddlspg,
  author  = {Hoang, Chi and Choi, Youngsoo and Carlberg, Kevin},
  title   = {Domain-decomposition least-squares {Petrov--Galerkin} ({DD-LSPG}) nonlinear model reduction},
  journal = {Computer Methods in Applied Mechanics and Engineering},
  volume  = {384}, pages = {113997}, year = {2021},
  doi     = {10.1016/j.cma.2021.113997},
  eprint  = {2007.11835}, archivePrefix = {arXiv}
}
```

### B4. Chung et al. — "Train small, model big" (DG-coupled component ROM, linear)
- **Citation.** S. W. Chung, Y. Choi, P. Roy, T. Moore, T. Roy, T. Y. Lin, D. T. Nguyen, C. Hahn, E. B. Duoss, S. E. Baker, "Train small, model big: Scalable physics simulators via reduced order modeling and domain decomposition", CMAME 427:117041, 2024. arXiv:2401.10245. DOI 10.1016/j.cma.2024.117041.
- **Read.** Abstract and keyword scan only.
- **What it does.** POD bases per reusable unit component, coupled by discontinuous Galerkin domain decomposition (interface penalty), assembled into large systems.
- **Overlap.** Element-local reduced spaces coupled by DG interface terms, with train-small/deploy-large.
- **Difference.** Linear subspaces, Galerkin with a global solve, fixed components, no adaptivity. Problems named in the search summary are Poisson and Stokes flow (not confirmed from the PDF); no advection-dominated time-dependent test.
- **Code.** Not checked.
```bibtex
@article{chung2024trainsmall,
  author  = {Chung, Seung Whan and Choi, Youngsoo and Roy, Pratanu and Moore, Thomas and Roy, Thomas and Lin, Tiras Y. and Nguyen, Du T. and Hahn, Christopher and Duoss, Eric B. and Baker, Sarah E.},
  title   = {Train small, model big: Scalable physics simulators via reduced order modeling and domain decomposition},
  journal = {Computer Methods in Applied Mechanics and Engineering},
  volume  = {427}, pages = {117041}, year = {2024},
  doi     = {10.1016/j.cma.2024.117041},
  eprint  = {2401.10245}, archivePrefix = {arXiv}
}
```

### B5. Chung et al. — Latent Space Element Method (learned dynamics; contrast only)
- **Citation.** S. W. Chung, Y. Choi, C. Miller, H. K. Springer, K. T. Sullivan, "Latent space element method", arXiv:2601.01741 (v1, 5 Jan 2026).
- **Read.** Abstract and keyword scan.
- **What it does.** Each "element" is a LaSDI latent-ODE surrogate trained on a local patch; neighbours couple through learned directional interaction terms; a window blend reconstructs the global field. The autoencoder architecture is shared across elements ("Each element uses a latent space of dimension Nz = 7, with a shared autoencoder architecture").
- **Overlap / difference.** Tiled element latents with a shared model and train-small/scale-big; but dynamics and coupling are learned, with no PDE projection, and the method is explicitly non-intrusive.
- **Tests.** 1D inviscid Burgers and KdV; initial conditions are Gaussian pulses; deployment on a domain three times larger (12 elements against 4). No adaptivity.
- **Code.** Not checked.
```bibtex
@misc{chung2026lsem,
  author = {Chung, Seung Whan and Choi, Youngsoo and Miller, Christopher and Springer, H. Keo and Sullivan, Kyle T.},
  title  = {Latent space element method},
  year   = {2026}, eprint = {2601.01741}, archivePrefix = {arXiv}
}
```

---

## C. Continuous (neural-field) nonlinear-manifold ROMs

### C1. CROM
- **Citation.** P. Y. Chen, J. Xiang, D. H. Cho, Y. Chang, G. A. Pershing, H. T. Maia, M. M. Chiaramonte, K. Carlberg, E. Grinspun, "CROM: Continuous reduced-order modeling of PDEs using implicit neural representations", ICLR 2023 (PDF header). arXiv:2206.02607 (v3). Project page https://crom-pde.github.io
- **Read.** Targeted: abstract, §3, all of §4, §5, §6, Appendices G.4–G.5 and J. Not Appendices B–F, K–P.
- **What it does.**
  - Global latent q(t) with a coordinate decoder g(x, q) ≈ f(x, t; μ): an MLP taking position and latent, trained with an encoder on snapshots from arbitrary discretisations.
  - Online, three steps per time step: evaluate the network at a few integration samples, take an explicit PDE step with the exact PDE at those samples, then invert the network by Gauss–Newton least squares to get q at the next step (§4.1–4.3).
  - Hyper-reduction by greedy choice of the integration samples (§4.4).
- **Overlap.**
  - Our decoder g(z, ξ) is a CROM-style coordinate decoder.
  - "The neural network strictly serves as a kinematic spatial representation… The time integration itself uses the original PDE, not a neural network approximation thereof" (§4) is our philosophy too.
  - CROM claims "dynamically adaptive resolutions" (abstract; §5 "Adaptive resolution").
- **Difference.**
  - One global latent vector: no elements, no per-leaf codes, no interface fluxes.
  - The update is step-then-reproject at collocation points (strong form), not a weak-form tangent-space projection.
  - Their adaptivity changes the integration samples or mesh while the representation stays the same; ours changes the representation itself (split/merge, decoder versus polynomial).
  - Their stated limitation: "It can only treat PDE solutions in the space spanned by the manifold-parameterization function (determined by the training data) and does not generalize to arbitrary unseen scenarios" (§6).
- **Tests.**
  - 1D advection is reproductive: "we consider a reproductive case where the training and the testing data are the same" (App. I.4).
  - 1D inviscid Burgers with source (Lee–Carlberg set-up): 8 training values of the scalar μ_D, test at μ_D = 0.021 (App. J.4).
  - Karman vortex street with ν ∈ [0, 0.02]: "All training and testing data adopt the same initial condition" (App. K.4).
  - Heat and image-diffusion tests also use a single IC, except one demonstration where ICs included in training are replayed (Fig. 17).
  - So no unseen ICs. The adaptive-resolution demonstration is an elastic falling block (8 to 2065 vertices).
- **Code.** Linked from the project page: https://github.com/dc3042/CROM_offline_training (HEAD 39333f76ccf878dacc9ae425c185b76ed4e72c5c, 2023-03-03) and https://github.com/peterchencyc/CROM_online_deployment (HEAD ccb8a6603318492442e32f9d254d420b63c86419, 2023-03-03). GitHub reports no licence for either.
```bibtex
@inproceedings{chen2023crom,
  author    = {Chen, Peter Yichen and Xiang, Jinxu and Cho, Dong Heon and Chang, Yue and Pershing, G. A. and Maia, Henrique Teles and Chiaramonte, Maurizio M. and Carlberg, Kevin and Grinspun, Eitan},
  title     = {{CROM}: Continuous reduced-order modeling of {PDEs} using implicit neural representations},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  eprint    = {2206.02607}, archivePrefix = {arXiv}
}
```

### C2. LiCROM (peripheral)
- **Citation.** Y. Chang, P. Y. Chen, Z. Wang, M. M. Chiaramonte, K. Carlberg, E. Grinspun, "LiCROM: Linear-subspace continuous reduced order modeling with neural fields", SIGGRAPH Asia 2023 Conference Papers. arXiv:2310.15907. DOI 10.1145/3610548.3618158.
- **Read.** Abstract and keyword scan.
- **What it does.** Displacement u(X) = Σ_j W_j(X) q_j, with the basis functions W_j given by a neural field. The subspace is linear in q, so the dynamics are a standard Galerkin subspace simulation with cubature.
- **Overlap / difference.** Discretisation-agnostic basis reusable on unseen geometries and remeshing; but elastodynamics only, linear in the latents, global.
- **Tests.** No advection-dominated tests found in the scan.
- **Code.** Not located.
```bibtex
@inproceedings{chang2023licrom,
  author    = {Chang, Yue and Chen, Peter Yichen and Wang, Zhecheng and Chiaramonte, Maurizio M. and Carlberg, Kevin and Grinspun, Eitan},
  title     = {{LiCROM}: Linear-subspace continuous reduced order modeling with neural fields},
  booktitle = {SIGGRAPH Asia 2023 Conference Papers},
  year      = {2023}, doi = {10.1145/3610548.3618158},
  eprint    = {2310.15907}, archivePrefix = {arXiv}
}
```

### C3. SNF-ROM
- **Citation.** V. Puri, A. Prakash, L. B. Kara, Y. J. Zhang, "SNF-ROM: Projection-based nonlinear reduced order modeling with smooth neural fields", J. Comput. Phys. 532:113957, 2025. arXiv:2405.14890. DOI 10.1016/j.jcp.2025.113957.
- **Read.** Targeted: abstract, §5 set-up, Table 1, experiment set-up lines.
- **What it does.** Global neural-field decoder g(x, ũ) with smoothness regularisation; the latent is itself a learned smooth function of (t, μ). Online: Galerkin projection of the PDE evaluated by automatic differentiation at collocation points, with classical time integrators.
- **Overlap.** Coordinate decoder with manifold-Galerkin projection; tested on 2D viscous Burgers.
- **Difference.** Global latent; scalar parameter; fixed collocation set; no elements or adaptivity.
- **Tests.** 1D and 2D advection, 1D viscous Burgers (ν = 1e-4, "Reynolds number of 10,000"), 2D viscous Burgers (ν = 1e-3, Re 1000, 512×512), 1D Kuramoto–Sivashinsky. Parameter is a scalar μ; 1D Burgers tests interpolate at μ ∈ {0.525, 0.575} and extrapolate at 0.625. Several cases are reproductive (§6). No unseen ICs. Reported speed-up up to 199×.
- **Code.** https://github.com/CMU-CBML/NeuralROMs.jl, MIT, HEAD 35c55e44cdcc7eb902c6c0b6311fb6c524271f91, 2024-07-10.
```bibtex
@article{puri2025snfrom,
  author  = {Puri, Vedant and Prakash, Aviral and Kara, Levent Burak and Zhang, Yongjie Jessica},
  title   = {{SNF-ROM}: Projection-based nonlinear reduced order modeling with smooth neural fields},
  journal = {Journal of Computational Physics},
  volume  = {532}, pages = {113957}, year = {2025},
  doi     = {10.1016/j.jcp.2025.113957},
  eprint  = {2405.14890}, archivePrefix = {arXiv}
}
```

---

## D. Neural Galerkin / EDNN family (network parameters evolved by tangent-space projection, no pretraining)

### D1. Du & Zaki — EDNN
- **Citation.** Y. Du, T. A. Zaki, "Evolutional deep neural network", Phys. Rev. E 104, 045303 (2021). arXiv:2103.09959. DOI 10.1103/PhysRevE.104.045303. (The id 2103.10158 is an unrelated paper.)
- **Read.** Targeted: abstract, §2.1, §3 set-ups.
- **What it does.** The solution is a network û(x, W(t)), fitted to the initial condition only. The weights then evolve by solving a least-squares problem for dW/dt at collocation points and marching (RK4 given). No training data. Boundary conditions and divergence-free constraints are built into the architecture.
- **Overlap.** Same projection principle, with explicit RK time stepping.
- **Difference.** One global network whose weights are the unknowns, with an optimisation fit needed for each new IC. No decoder or latent split, no elements, no adaptivity. Cost grows with the number of weights.
- **Tests.** Heat; linear advection; 1D inviscid Burgers with u0 = −sin(πx), only "short of the formation of the N-wave" (§3.2); Kuramoto–Sivashinsky; 2D incompressible Navier–Stokes (Taylor–Green, Kolmogorov flow; Re not extracted). The viscous shock regime is avoided.
- **Code.** None referenced; not searched further.
```bibtex
@article{du2021ednn,
  author  = {Du, Yifan and Zaki, Tamer A.},
  title   = {Evolutional deep neural network},
  journal = {Physical Review E},
  volume  = {104}, pages = {045303}, year = {2021},
  doi     = {10.1103/PhysRevE.104.045303},
  eprint  = {2103.09959}, archivePrefix = {arXiv}
}
```

### D2. Anderson & Farazmand — RONS
- **Citation.** W. Anderson, M. Farazmand, "Evolution of nonlinear reduced-order solutions for PDEs with conserved quantities", SIAM J. Sci. Comput. 44(1):A176–A197, 2022. arXiv:2104.13515. DOI 10.1137/21M1415972.
- **Read.** Abstract and keyword scan.
- **What it does.** General ansatz û(x, q(t)) that is nonlinear in q. The evolution minimises the instantaneous residual, giving "explicit ordinary differential equations on the tangent bundle of the manifold" (abstract). Any number of conserved quantities can be enforced as constraints.
- **Overlap.** Same tangent-space projection; the conserved-quantity treatment is relevant to our mean-conserving transfers and to any conservation claim.
- **Difference.** Hand-chosen low-dimensional ansätze (for example Gaussian modes), global, no learned decoder, no elements.
- **Tests.** Advection–diffusion, nonlinear Schrödinger, inviscid Euler vortices. No Burgers. No unseen-IC study. No adaptivity.
- **Code.** Not checked.
```bibtex
@article{anderson2022rons,
  author  = {Anderson, William and Farazmand, Mohammad},
  title   = {Evolution of nonlinear reduced-order solutions for {PDEs} with conserved quantities},
  journal = {SIAM Journal on Scientific Computing},
  volume  = {44}, number = {1}, pages = {A176--A197}, year = {2022},
  doi     = {10.1137/21M1415972},
  eprint  = {2104.13515}, archivePrefix = {arXiv}
}
```

### D3. Bruna, Peherstorfer, Vanden-Eijnden — Neural Galerkin
- **Citation.** J. Bruna, B. Peherstorfer, E. Vanden-Eijnden, "Neural Galerkin schemes with active learning for high-dimensional evolution equations", J. Comput. Phys. 496:112588, 2024. arXiv:2203.01360 (v4). DOI 10.1016/j.jcp.2023.112588.
- **Read.** Targeted: abstract, related work, §3.1–3.4, §5.2–5.3 set-ups, list of §5 examples. Not §4 in detail or appendices.
- **What it does.**
  - u(t, x) = U(θ(t), x), with θ evolved by the Dirac–Frenkel principle: M(θ) θ̇ = F(t, θ), where M and F are integrals of ∇θU ⊗ ∇θU and ∇θU · f (Eqs. 11–12).
  - "can be derived via testing the residual… using ∇θU(θ, x) as test function and Galerkin projection" (§3.3).
  - No training data: "we consider the situation where we do not have access to training data" (§3.2). θ0 is a least-squares fit of the initial condition.
  - Contribution: adaptive Monte Carlo sampling of the measure for high-dimensional problems.
- **Overlap.** Our per-leaf 10×10 system is exactly an M θ̇ = F system with θ = (z, a, s) and a DG weak-form right-hand side.
- **Difference.** Global network, strong-form residual, no pretrained manifold, no elements, fluxes or adaptivity in the mesh sense. Their "adaptive" refers to sampling.
- **Tests.** KdV two-soliton; 1D Allen–Cahn (ε = 5e-2); advection in unbounded high dimension (d = 5 quoted); interacting-particle Fokker–Planck. No Burgers. One fixed IC per problem.
- **Code.** https://github.com/pehersto/ng (README cites this paper). GNU GPL (version not checked). HEAD d6cf79a3ed217fb9dc4e1e7cc757248038a2151d, 2023-10-25.
```bibtex
@article{bruna2024neural,
  author  = {Bruna, Joan and Peherstorfer, Benjamin and Vanden-Eijnden, Eric},
  title   = {Neural {Galerkin} schemes with active learning for high-dimensional evolution equations},
  journal = {Journal of Computational Physics},
  volume  = {496}, pages = {112588}, year = {2024},
  doi     = {10.1016/j.jcp.2023.112588},
  eprint  = {2203.01360}, archivePrefix = {arXiv}
}
```

### D4. Berman & Peherstorfer — Randomized Sparse Neural Galerkin
- **Citation.** J. Berman, B. Peherstorfer, "Randomized sparse Neural Galerkin schemes for solving evolution equations with deep networks", NeurIPS 2023 (a proceedings.neurips.cc 2023 URL appeared in search results). arXiv:2310.04867.
- **Read.** Targeted: abstract, contributions, §3.1, Algorithm 1, §4.1–4.2.
- **What it does.** Neural Galerkin where each time step updates only a random subset of s of the p network parameters (a sketched Jacobian). Motivated by local-in-time redundancy and overfitting. Explicit RK4.
- **Overlap.** Cuts the least-squares solve by restricting the tangent directions; we do so structurally through a small per-leaf latent.
- **Difference.** The sparsity is random and global, not spatial; no pretrained decoder; a single IC per problem.
- **Tests.** 1D Allen–Cahn (ε = 5e-3); 1D viscous Burgers with ε = 1e-3, periodic on [−1,1), u0 = (1 − x²) exp(−30(x + 0.5)²), to T = 4; 2D-phase-space Vlasov. No unseen ICs. No mesh adaptivity. Reports errors one to two orders below dense updates at equal cost.
- **Code.** https://github.com/julesberman/RSNG, MIT, HEAD d2397935777e1240963813e89d96974cd74fb480, 2023-10-06.
```bibtex
@inproceedings{berman2023rsng,
  author    = {Berman, Jules and Peherstorfer, Benjamin},
  title     = {Randomized sparse {Neural Galerkin} schemes for solving evolution equations with deep networks},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2023},
  eprint    = {2310.04867}, archivePrefix = {arXiv}
}
```

### D5. Finzi et al. — Neural IVP
- **Citation.** M. Finzi, A. Potapczynski, M. Choptuik, A. G. Wilson, "A stable and scalable method for solving initial value PDEs with neural networks", ICLR 2023 (PDF header). arXiv:2304.14994.
- **Read.** Abstract and keyword scan.
- **What it does.** Diagnoses conditioning growth and cubic parameter scaling in EDNN/Neural Galerkin-type ODE solvers, and proposes fixes that give cost linear in the number of parameters and periodic restarts or refits. Global network, no training data.
- **Overlap / difference.** Same projection principle. Their finding that the ODE method is ill-conditioned is a referee-relevant caveat: our 10×10 solves need a stated conditioning safeguard. Otherwise a global, single-IC solver.
- **Tests.** Wave maps, Vlasov and Fokker–Planck appear in the scan; no Burgers. No unseen ICs. No adaptivity.
- **Code.** https://github.com/mfinzi/neural-ivp, MIT, HEAD 3ce11c74253c1a3e079d27fb24ba47a973a535a7, 2023-05-12.
```bibtex
@inproceedings{finzi2023neuralivp,
  author    = {Finzi, Marc and Potapczynski, Andres and Choptuik, Matthew and Wilson, Andrew Gordon},
  title     = {A stable and scalable method for solving initial value {PDEs} with neural networks},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  eprint    = {2304.14994}, archivePrefix = {arXiv}
}
```

### D6. Kast & Hesthaven — positional embeddings for EDNN
- **Citation.** M. Kast, J. S. Hesthaven, "Positional embeddings for solving PDEs with evolutional deep neural networks", J. Comput. Phys. 508:112986, 2024. arXiv:2308.03461. DOI 10.1016/j.jcp.2024.112986.
- **Read.** Abstract and keyword scan.
- **What it does.** EDNN with Laplace–Beltrami eigenfunction embeddings for geometry and boundary conditions; a Krylov solver for the update; active sampling; a linearly implicit Rosenbrock integrator; a training-free variant; and a parametric extension where the parameter is a network input.
- **Overlap / difference.** Same projection principle; an implicit or Rosenbrock option for stiff diffusion is relevant if we push ν/h. Global network, no elements, no pretrained decoder.
- **Tests.** KdV, a nonlinear heat equation, and (nonlinear) advection–diffusion on domains with and without holes. Scalar PDE parameters, not ICs. No mesh adaptivity.
- **Code.** None found in the scan.
```bibtex
@article{kast2024positional,
  author  = {Kast, Mariella and Hesthaven, Jan S.},
  title   = {Positional embeddings for solving {PDEs} with evolutional deep neural networks},
  journal = {Journal of Computational Physics},
  volume  = {508}, pages = {112986}, year = {2024},
  doi     = {10.1016/j.jcp.2024.112986},
  eprint  = {2308.03461}, archivePrefix = {arXiv}
}
```

### D7. Kim & Zaki — Multi-EDNN (closest on the evolution-scheme axis)
- **Citation.** H. Kim, T. A. Zaki, "Multi evolutional deep neural networks (Multi-EDNN)", J. Comput. Phys. 531:113910, 2025. arXiv:2407.12293. DOI 10.1016/j.jcp.2025.113910.
- **Read.** Targeted: abstract, introduction, §3.1–3.2, §4 overview and set-up lines. Not §3.3–3.4 details or appendices.
- **What it does.**
  - Distributed EDNN: "spatially partitioning the global domain into several elements and assigning individual EDNNs to each element… The networks then exchange the solution and fluxes at their interfaces, similar to flux-reconstruction methods" (abstract).
  - Each element's weights evolve by their own EDNN least-squares solve, with a right-hand side built from a corrected flux. Common interface values come from a Riemann solver, and correction functions spread the interface jump into the interior. Second-order terms use an auxiliary gradient variable (§3.2).
  - They state that "the element-specific parameters are nearly decoupled, which enables parallel and distributed computing".
  - Coupled EDNN is the same idea with one network per state variable.
- **Overlap.**
  - Element-local nonlinear trial functions.
  - Local tangent-space solve per element, with no global system.
  - Inter-element coupling only through upwind or Riemann numerical fluxes plus a viscous treatment.
  - Input scaling to a reference element ("mimicking mapping to a reference, or standard, element", §4).
- **Difference.**
  - Each element has its own independent, untrained network whose full weight vector is the unknown. There is no shared pretrained decoder and no small latent. Every new IC needs a per-element fit.
  - Flux-reconstruction (strong, differential) form at collocation points, not a DG weak form. The authors give their reason for avoiding Galerkin: "It is unclear which set of test functions would be appropriate for a deep neural network solution approximation" (§1). Our tangent-space test functions answer that directly.
  - Fixed partition with "relatively large subdomains" (§4). No refinement, no sensor, no polynomial/network hybrid.
- **Tests.**
  - Compressible Couette flow (Re = 100 based on sound speed).
  - 1D linear advection of a Gaussian across 21 elements.
  - 2D heat equation.
  - 2D compressible Taylor–Green vortex at Re ∈ {1, 10, 100}.
  - All smooth and low-Re; no shocks, no Burgers. Single IC per case. No adaptivity.
- **Code.** No link found in the paper text.
```bibtex
@article{kim2025multiednn,
  author  = {Kim, Hadden and Zaki, Tamer A.},
  title   = {Multi evolutional deep neural networks ({Multi-EDNN})},
  journal = {Journal of Computational Physics},
  volume  = {531}, pages = {113910}, year = {2025},
  doi     = {10.1016/j.jcp.2025.113910},
  eprint  = {2407.12293}, archivePrefix = {arXiv}
}
```
**Referee note.** "Local projection per element with flux coupling and no global solve" is not new. The new parts are the shared pretrained low-dimensional decoder, the weak DG form, adaptivity, and sharp-gradient regimes.

### D8. Chen et al. — INSR
- **Citation.** H. Chen, R. Wu, E. Grinspun, C. Zheng, P. Y. Chen, "Implicit neural spatial representations for time-dependent PDEs", ICML 2023 (stated in the repository README). arXiv:2210.00124 (v2).
- **Read.** Abstract, method overview (§3 opening), experiment list.
- **What it does.** A SIREN stores the field. A classical time integrator (explicit or implicit Euler, midpoint, variational) is kept, and each time step is realised by optimising the network weights to minimise the time-discrete residual. No training data: "our approach is the solver itself".
- **Overlap / difference.** Network as spatial discretisation with classical time stepping; they argue the representation is "adaptive by construction". But it is a per-step optimisation, not a tangent-space ODE; a global network; and by their own abstract "slower to compute than traditional representations".
- **Tests.** 1D advection, 2D/3D incompressible Euler (inviscid Taylor–Green), elastodynamics with contact. No Burgers. Single ICs. No mesh.
- **Code.** https://github.com/honglin-c/INSR-PDE, no licence reported by GitHub, HEAD 58935b8bb6c935202c1d4b7050a4846e525b8480, 2023-12-06.
```bibtex
@inproceedings{chen2023insr,
  author    = {Chen, Honglin and Wu, Rundi and Grinspun, Eitan and Zheng, Changxi and Chen, Peter Yichen},
  title     = {Implicit neural spatial representations for time-dependent {PDEs}},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2023},
  eprint    = {2210.00124}, archivePrefix = {arXiv}
}
```

### D9. Wen, Vanden-Eijnden, Peherstorfer — Neural Galerkin with coupled particles (the "coupling" variant)
- **Citation.** Y. Wen, E. Vanden-Eijnden, B. Peherstorfer, "Coupling parameter and particle dynamics for adaptive sampling in Neural Galerkin schemes", Physica D 462:134129, 2024. arXiv:2306.15630. DOI 10.1016/j.physd.2024.134129.
- **Read.** Abstract only.
- **What it does.** Neural Galerkin where the residual is estimated with an ensemble of particles whose dynamics are coupled to the parameter dynamics, aimed at "transport-dominated and high-dimensional problems that exhibit local features".
- **Overlap / difference.** Adaptivity of where the residual is measured; no change to the representation; global network.
- **Tests.** Not read: problems, IC generalisation and adaptivity in the mesh sense not checked.
- **Code.** Not checked.
```bibtex
@article{wen2024coupling,
  author  = {Wen, Yuxiao and Vanden-Eijnden, Eric and Peherstorfer, Benjamin},
  title   = {Coupling parameter and particle dynamics for adaptive sampling in {Neural Galerkin} schemes},
  journal = {Physica D: Nonlinear Phenomena},
  volume  = {462}, pages = {134129}, year = {2024},
  doi     = {10.1016/j.physd.2024.134129},
  eprint  = {2306.15630}, archivePrefix = {arXiv}
}
```

### D10. Li et al. — domain-decomposed random-feature EDNN (peripheral)
- **Citation.** P. Li, J. Chen, H. Zhang, S. Hands, "Domain-decomposed evolutional deep neural network with random features for transient pressure diffusion with discontinuous and high-contrast coefficients", arXiv:2609.22349 (v2, Nov 2026).
- **Read.** Abstract only.
- **What it does.** Random features are compressed to an orthonormal basis, a finite-volume operator is projected onto it, and reduced coordinates are advanced. Effectively a linear reduced space.
- **Overlap / difference.** Combines domain decomposition with evolved coordinates; but linear in the unknowns and pure diffusion (Darcy pressure). Not competing.
- **Tests.** Transient diffusion with permeability contrasts; not advection-dominated.
- **Code.** Not checked.
```bibtex
@misc{li2026ddrfednn,
  author = {Li, Peiqi and Chen, Jie and Zhang, Hui and Hands, Simon},
  title  = {Domain-decomposed evolutional deep neural network with random features for transient pressure diffusion with discontinuous and high-contrast coefficients},
  year   = {2026}, eprint = {2609.22349}, archivePrefix = {arXiv}
}
```

---

## E. Pretrained network plus Neural-Galerkin latent evolution (bridge between C and D)

### E1. Berman & Peherstorfer — CoLoRA
- **Citation.** J. Berman, B. Peherstorfer, "CoLoRA: Continuous low-rank adaptation for reduced implicit neural modeling of parameterized partial differential equations", arXiv:2402.14646 (v2, Jul 2024). Venue ICML 2024 is from memory and **unverified**.
- **Read.** Targeted: abstract, §3.2–3.3, §4–5 formulation, §6 set-ups, App. G split.
- **What it does.**
  - A coordinate MLP is pretrained on trajectories. Each layer has a low-rank term A·diag(α)·B, and only the few scalars α are "online" latents φ(t, μ) (dimension q about 2–10).
  - Offline, a hypernetwork maps (t, μ) to φ.
  - Online, φ is either predicted by the hypernetwork (data-driven) or evolved by Neural Galerkin so that the residual is "orthogonal to the tangent space of the manifold … induced by the online parameters" (§5).
- **Overlap.** Pretrained coordinate network, low-dimensional latent, hypernetwork, Dirac–Frenkel evolution of the latent only. This is our decoder recipe at global scale.
- **Difference.** One global latent; the hypernetwork maps (t, μ) to φ rather than a per-element code to decoder weights; no elements, fluxes or adaptivity.
- **Tests.**
  - The abstract claims "new physics parameters and new initial conditions", but the IC variation is through a scalar or low-dimensional μ ("Our physics parameter μ ∈ [0.2, 0.4] enters via the initial condition" for Vlasov; a 4-parameter IC in the DINo wave benchmark).
  - 2D viscous Burgers with μ = ν ∈ [1e-3, 1e-2], test viscosities [0.00253, 0.0055, 0.00847] (App. G); FOM on a 1024×1024 grid.
  - Rotating detonation waves.
  - No mesh adaptivity.
- **Code.** https://github.com/julesberman/CoLoRA, no licence reported by GitHub, HEAD 736700464b5e8de2d0a8d79c75f518da29a8a139, 2024-02-14.
```bibtex
@misc{berman2024colora,
  author = {Berman, Jules and Peherstorfer, Benjamin},
  title  = {{CoLoRA}: Continuous low-rank adaptation for reduced implicit neural modeling of parameterized partial differential equations},
  year   = {2024}, eprint = {2402.14646}, archivePrefix = {arXiv},
  note   = {venue (ICML 2024) not verified from source}
}
```

### E2. Li, Liu, Zhao, Zhu — MAD-NG
- **Citation.** Q. Li, Y. Liu, J. Zhao, W. Zhu, "MAD-NG: Meta-auto-decoder Neural Galerkin method for solving parametric partial differential equations", arXiv:2512.21633 (v1, 25 Dec 2025).
- **Read.** Targeted: abstract, contributions, §2.2–2.3, experiment headings.
- **What it does.** An auto-decoder gives each initial condition a latent code z. The solution is U(θ(t), z, x), with θ(t) evolved by Neural Galerkin (optionally randomised-sparse). For an unseen IC the model is fine-tuned.
- **Overlap.** An explicit attempt at unseen ICs with equation-projected dynamics and a latent code.
- **Difference.** The latent is a fixed global label of the IC, not an evolved state. The evolved unknowns are still network weights. Unseen ICs need fine-tuning ("fine-tuned for 100, 400, and 4000 iterations", §4.1.2). Global.
- **Tests.** KdV; 1D Burgers on [0,1] (viscosity not extracted); random-IC families. No mesh adaptivity.
- **Code.** Not checked.
```bibtex
@misc{li2025madng,
  author = {Li, Qiuqi and Liu, Yiting and Zhao, Jin and Zhu, Wencan},
  title  = {{MAD-NG}: Meta-auto-decoder {Neural Galerkin} method for solving parametric partial differential equations},
  year   = {2025}, eprint = {2512.21633}, archivePrefix = {arXiv}
}
```

### E3. Ning & Peherstorfer — filtered Neural Galerkin (peripheral)
- **Citation.** Z. Ning, B. Peherstorfer, "Filtered Neural Galerkin model reduction schemes for efficient propagation of initial condition uncertainties in digital twins", arXiv:2511.00670 (v1, 1 Nov 2025).
- **Read.** Abstract, introduction, §4.1 set-up.
- **What it does.** Pretrained CoLoRA network; Neural Galerkin moment closure evolves the mean and covariance of the latent under IC uncertainty.
- **Overlap / difference.** IC variability in a pretrained Neural Galerkin ROM; but the ICs are perturbations in latent space around one pulse, and the model is global.
- **Tests.** 1D viscous Burgers with μ ∈ [1e-3, 1e-1] and a fixed Gaussian IC, and a 2D Vlasov problem.
- **Code.** None found in the scan.
```bibtex
@misc{ning2025filtered,
  author = {Ning, Zhiyang and Peherstorfer, Benjamin},
  title  = {Filtered {Neural Galerkin} model reduction schemes for efficient propagation of initial condition uncertainties in digital twins},
  year   = {2025}, eprint = {2511.00670}, archivePrefix = {arXiv}
}
```

---

## F. Other items surfaced, for context only

Not read beyond the abstract unless noted. Do not cite on my word alone.

- **Patch LegONet.** J. Zhang, J. Wu, Y. Wang, G. Lin, "Patch LegONet: Resolving localized high-frequency PDE dynamics with low-frequency operator blocks", arXiv:2611.13205 (9 Nov 2026). Abstract plus keyword scan.
  - Pretrained "mechanism blocks" (learned operators acting on Legendre-coefficient states) are reused on smaller physical patches, with "Differential operators … rescaled analytically to account for each patch's physical size".
  - "Patches can move, merge, or be removed during rollout while the pretrained patch blocks remain frozen."
  - Tested on Allen–Cahn and viscous Burgers (ν = 0.02 in the 1D case).
  - Close in spirit to "one pretrained local model reused across scales with dynamic patches". The difference is that the representation is polynomial and what is learned is the operator, not a nonlinear decoder. Very recent; a referee may raise it.
- **DGNN / DGNet.** G. Chen, S. Xu, D. Ni, T. Zeng, arXiv:2503.10021 (2025). Piecewise neural-network trial space with polynomial test functions in an interior-penalty DG weak form, trained by loss minimisation (PINN-like, space-time). Includes 1D Burgers. Parameters are "separated rather than directly shared". Neither time-evolved nor pretrained. Code https://github.com/cgymmy/DGNN (no LICENSE file found; HEAD 7b2409154bc87305c05f18559b5774e7b296d398, 2025-12-28). Belongs with the DG-and-ML cluster.
- **Wan et al.** Z. Y. Wan, L. Zepeda-Núñez, A. Boral, F. Sha, "Evolve smoothly, fit consistently: Learning smooth latent dynamics for advection-dominated systems", ICLR 2023 (PDF header), arXiv:2301.10391. A hypernetwork-based latent model on the weight space of a compact representation network, with **learned** dynamics. Precedent for hypernetwork-conditioned decoders on advection-dominated PDEs, not for projection.
- **Wang et al.** "Neural physical simulation with multi-resolution hash grid encoding", AAAI 38(6):5410–5418, 2024, DOI 10.1609/aaai.v38i6.28349. Search summary only. Feature-grid neural field updated in time. Local parameters, but no shared pretrained decoder and no Galerkin projection confirmed.
- **Carlberg.** "Adaptive h-refinement for reduced-order models", IJNME 102(5):1192–1210, 2015, arXiv:1404.0442, DOI 10.1002/nme.4800. Metadata verified; content from memory: online splitting of linear basis vectors. The h-adaptivity precedent within projection ROMs.
- **Romor, Stabile, Rozza.** arXiv:2203.00360 and arXiv:2308.03396. Convolutional-autoencoder nonlinear-manifold LSPG with over-collocation hyper-reduction. Metadata only. Global.
- **Chen et al.** "Model reduction for the material point method via an implicit neural representation of the deformation map", arXiv:2109.12390. Metadata only. CROM's predecessor.
- **Jiang et al.** "Local implicit grid representations for 3D scenes", CVPR 2020, arXiv:2003.08981. Metadata only. From memory, the graphics origin of "decoder trained on local patches, shared across grid cells, applied to unseen scenes". No PDE dynamics.
- **Kim et al.** "Efficient nonlinear manifold reduced order model", arXiv:2011.07727. Workshop precursor of A1 (arXiv notes substantial text overlap).

---

## G. Honest positioning

1. **Do not claim** novelty for:
   - tangent-space or manifold-Galerkin projection (A2, D1–D3);
   - a coordinate-network decoder with PDE-driven latent evolution (C1, C3, E1);
   - a decoder shared across subdomains and trained on patches (B2);
   - per-element local solves with Riemann-flux coupling and no global system (D7).
2. **Defensible as new within this cluster**, subject to the other clusters' findings:
   - Element-local latents under one shared pretrained coordinate decoder, evolved by projecting a DG weak residual with numerical fluxes onto the per-element tangent space. B2 has the shared decoder but a global constrained LSPG solve; D7 has local flux-coupled solves but no shared decoder or latents.
   - One decoder across tree levels through a ν/h feature, with dynamic split/merge and mean-conserving transfers.
   - A sensor-driven polynomial/decoder hybrid.
3. **Unseen initial conditions.** Every paper in sections A, C and D tests unseen scalar parameters or a single IC. Exceptions: B2 (structured random tiling, one deployment case), E2 (needs fine-tuning) and B5 (learned dynamics). We can say generic unseen initial fields with a frozen decoder and projected dynamics is largely untested here. Zanardi et al. must be cited as the nearest precedent, with their IC family described accurately.
4. **Likely referee questions drawn from this literature.**
   - Conditioning of the local 10×10 mass matrices (Finzi et al.; Berman & Peherstorfer).
   - Why weak-form projection is well-defined for a nonlinear trial space (Kim & Zaki explicitly avoided it).
   - Conservation: Anderson & Farazmand enforce invariants by constraint. Our transfers conserve the mean, but the projected dynamics need a statement.
   - No hyper-reduction: A1, B1 and C1 treat it as essential for speed-up, and B2 reached 660× without it only against an implicit DD FOM. This matters given that our method remains slower than classical solvers at 1% accuracy.
