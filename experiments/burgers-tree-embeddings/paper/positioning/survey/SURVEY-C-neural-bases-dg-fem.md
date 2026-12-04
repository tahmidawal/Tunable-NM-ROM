<!-- Source material for PRIOR-WORK.md. Cluster: learned or neural bases and closures inside DG / FEM. -->

> **Provenance and reading depth (read this first).** This file is the unedited report of a delegated literature
> search run on 2026-12-04 for the positioning task (one searcher per cluster; PDFs were downloaded and converted to
> text, then read as stated in each entry's "Read" field). It is kept as source material. **"Full text" in these
> entries usually means targeted reading of the named sections, not a cover-to-cover read**; anything marked
> "abstract only", "metadata only", "from prior knowledge" or "unverified" must be read before it is characterised in
> print. The PDFs were in a session scratch folder and are not kept. "Our method" in these entries is the searcher's
> paraphrase of the brief; the checked description of the method is in PRIOR-WORK.md section 1. Where this file and
> PRIOR-WORK.md disagree, PRIOR-WORK.md is the reviewed statement.

# Prior-work report, Cluster C: learned or neural bases and closures inside DG/FEM

**Bottom line:** I found no paper that combines a trained nonlinear decoder as the local DG trial manifold, tangent projection of the weak DG residual with LF/IP fluxes, one decoder shared across elements and levels, a polynomial/decoder switch, and h-adaptivity. Three works each pre-empt one piece and must be cited: Multi-EDNN (A1), Franck et al. (A2) and LRNN-DG for Burgers (A3).

**How to read the "Read" field.** Full-text PDFs and text extractions are in a session scratch folder (not kept). Crossref metadata checks are in a session scratch folder (not kept)crossref.txt`; the last two check batches (MFE, DG-RBE, multiscale DG, Multi-EDNN, RFM time-dependent, Whitney forms and others) were printed, not saved to that file.
- "Targeted" means abstract, introduction and keyword-located method/experiment passages, not a cover-to-cover read. Very few papers were read cover to cover.
- "Metadata only" means the description comes from prior knowledge or a search snippet and was not re-verified here.
- Licences are the GitHub API SPDX field. "None" means GitHub detected no licence file; "NOASSERTION" means a non-standard licence GitHub could not classify.

---

## 0. Claims at risk (read this first)

1. **"First to evolve a per-element nonlinear (neural) representation by tangent-space projection with flux coupling" is not safe.** Kim & Zaki's Multi-EDNN (A1) does exactly this structurally: "spatially partitioning the global domain into several elements and assigning individual EDNNs to each element … The networks then exchange the solution and fluxes at their interfaces, similar to flux-reconstruction methods" (abstract). The differences are real but must be stated: no offline training, no shared decoder, all weights are unknowns, no adaptivity, no shocks.
2. **"First trained network inside a DG basis for time-dependent conservation laws" is not safe.** Franck, Michel-Dansac & Navoret (A2) put an offline-trained parametric network into the modal DG basis of an explicit SSPRK DG scheme, with error estimates following Yuan & Shu. Their space is still linear, and the prior approximates steady states.
3. **"First neural local spaces glued by DG for viscous Burgers with adaptive mesh" is not safe.** Sun & Wang (A3) solve 2D viscous Burgers at ε = 0.01 with LRNN-DG on a residual-adapted mesh. Their space is linear in the unknowns (random features), solved by space-time least squares, with a single manufactured solution.
4. **"One network shared by all elements" has precedent.** The Latent Space Element Method (A4) shares one trained autoencoder across tiled elements and tests on domains larger than training. It is non-intrusive (learned latent ODE and learned interactions), not a residual projection.
5. **"Non-polynomial DG spaces" is classical.** Yuan & Shu 2006 (F1) and Lin–Lu–Ying–E 2012 (F2) must be cited; so should the Trefftz-DG line.
6. **"Nonlinear-in-unknowns local representation evolved by residual minimisation" has a classical ancestor** in Moving Finite Elements (F3). A numerical-analysis referee may raise it.
7. **"A decoder leaf is just a data-driven front enrichment."** The honest rebuttal: XFEM/XDG/shock-tracking enrichments (group G) are linear enrichments plus geometry unknowns. The closest learned analogue is A2 (linear, fixed prior). None parametrises the sub-cell profile by evolving latents.

**What still appears defensible** (none of the works I found has it): a single offline data-trained decoder acting as the DG trial manifold itself, conditioned on per-element latents and an element-size feature; the weak DG residual projected on the decoder tangent space; switching against polynomial elements in an h-adaptive tree.

**Corrections to the brief's citation list**
- "Reduced-order deep learning for flow dynamics" is by Wang, Cheung, Leung, Chung, Efendiev, Wheeler.
- "DGNet" (Euler, out-of-distribution) is Nguyen, Chen, Bui-Thanh. "DGNN" is Chen, Xu, Ni, Zeng; one arXiv HTML version carries the title "DGNet: A Neural Network Framework Induced by Discontinuous Galerkin Methods" (seen in a search result only).
- No "Kiener" DG turbulence paper was found; the FLEXI/Relexi works are Kurz, Offenhäuser, Beck and Beck, Kurz.
- The de Lara & Ferrer 1D Burgers paper has no arXiv version that I could find.
- The original RFM paper (Chen, Chi, E, Yang) has no time-dependent tests; those are in Chen, E, Luo (EAJAM 2023).
- Searches for "neural spectral element", learned Trefftz-DG bases and "DG-PINN" returned no distinct verified paper beyond those listed.

---

## A. Closest works

### A1. Multi-EDNN (distributed evolutional deep neural networks)
- **Citation:** H. Kim, T. A. Zaki, "Multi evolutional deep neural networks (Multi-EDNN)", J. Comput. Phys. 531 (2025) 113910, doi:10.1016/j.jcp.2025.113910; arXiv:2407.12293, https://arxiv.org/abs/2407.12293. Verified (Crossref and arXiv PDF).
- **Read:** targeted — abstract, §1, §3.1–3.3 (C-EDNN, D-EDNN, corrections), list of experiments in §4, conclusions, Appendix B flux choices.
- **What it does:**
  - The local space is nonlinear: each element carries its own network, and all network weights W_e(t) are the unknowns.
  - Evolution is by the EDNN rule (∂q̂/∂W) dW/dt = N, a least-squares projection of the PDE right-hand side onto the tangent space at collocation points, marched with RK4.
  - No offline training on solution data; the network is fitted to the initial condition and then evolved.
  - Nothing is shared across elements ("individual EDNNs to each element").
  - Coupling is flux-reconstruction style: a Riemann-solver common interface solution and common inviscid/viscous normal fluxes (Rusanov, LDG), spread into the element by correction functions.
- **Overlap:** per-element nonlinear neural trial manifold; tangent-space time evolution; explicit RK; element coupling only through numerical fluxes; advection–diffusion systems.
- **Difference:**
  - Strong-form FR correction at collocation points, not a weak DG residual projected on the tangent.
  - Unknowns are full weight vectors (a large least-squares solve per element), not 8 latents plus affine (10×10).
  - No decoder trained offline, hence no learned prior or compression, and no sharing across elements or sizes.
  - No polynomial/decoder switch, no h-adaptivity (conforming hyper-rectangles only, per conclusions), no shocks.
- **Tests:** time-dependent: yes — 1D linear advection (21 unit elements), 2D heat, compressible Couette, 2D Taylor–Green at Re = 1, 10, 100. Advection-dominated: only smooth linear advection and Re ≤ 100; no Burgers. Unseen initial conditions: not applicable (no training). Mesh adaptivity: no.
- **Code:** none found in the paper.
```bibtex
@article{KimZaki2025MultiEDNN,
  author={Kim, Hadden and Zaki, Tamer A.},
  title={Multi evolutional deep neural networks ({Multi-EDNN})},
  journal={Journal of Computational Physics}, volume={531}, pages={113910}, year={2025},
  doi={10.1016/j.jcp.2025.113910}, eprint={2407.12293}, archivePrefix={arXiv}}
```

### A2. DG bases enriched with a PINN prior
- **Citation:** E. Franck, V. Michel-Dansac, L. Navoret, "Approximately well-balanced Discontinuous Galerkin methods using bases enriched with Physics-Informed Neural Networks", J. Comput. Phys. 512 (2024) 113144, doi:10.1016/j.jcp.2024.113144; arXiv:2310.14754. Verified.
- **Read:** full text of §1, §2.1–2.2, §4 (prior construction, Algorithms 1–2), opening of §5; §3 (error estimates) and the result tables by headings only.
- **What it does:**
  - Modal Taylor DG basis on each cell, enriched with a prior u_θ(x; μ). Either additive, V_h⁺ = span{u_θ, (x−x_k), …}, or multiplicative, V_h* = span{u_θ, (x−x_k)u_θ, …} (§2.2).
  - The space is linear in the unknowns; the prior is a fixed function evaluated at Gauss points in preprocessing.
  - The prior is one parametric PINN trained offline on the steady equation over a parameter range. It is physics-informed, not data-trained: "Algorithm 1 does not contain solution data in its inputs" (§4.2).
  - One global network of physical x and μ serves all cells. Standard DG numerical fluxes, block mass matrix, explicit SSPRK.
  - Theory: "the basis with prior does not change the order of convergence, and that the error constant is improved", following Yuan & Shu.
- **Overlap:** an offline-trained network supplies non-polynomial DG trial functions in an explicit RK-DG code for conservation laws; standard fluxes untouched; the prior is conditioned on parameters. Their framing — "a natural way of improving the traditional DG method … is to enrich the basis with a prior. This is for example the case of the Trefftz method, or the non-polynomial bases studied in [Yuan–Shu]" (§1) — is the framing a referee will apply to us.
- **Difference:**
  - Linear span, not a manifold: no per-element latents, no tangent projection.
  - The prior is tied to global position and physical parameters and approximates a steady state. It does not represent a moving front; accuracy on unsteady solutions is only "retained" (abstract).
  - No patch or element-size conditioning, no sensor switching, no adaptivity.
- **Tests:** linear advection with source, 1D shallow water (sub/super/transcritical), Euler–Poisson, 2D shallow water; steady and perturbed-steady cases. Unseen initial conditions: perturbations of steady states, with parameters inside the trained range. Mesh adaptivity: no.
- **Code:** https://github.com/Victor-MichelDansac/DG-PINNs (MIT); covers the §5.1 experiments.
```bibtex
@article{Franck2024DGPINN,
  author={Franck, Emmanuel and Michel-Dansac, Victor and Navoret, Laurent},
  title={Approximately well-balanced Discontinuous Galerkin methods using bases enriched with Physics-Informed Neural Networks},
  journal={Journal of Computational Physics}, volume={512}, pages={113144}, year={2024},
  doi={10.1016/j.jcp.2024.113144}, eprint={2310.14754}, archivePrefix={arXiv}}
```

### A3. LRNN-DG for KdV and Burgers
- **Citation:** J. Sun, F. Wang, "Local randomized neural networks with discontinuous Galerkin methods for KdV-type and Burgers equations", Commun. Nonlinear Sci. Numer. Simul. 150 (2025) 108957, doi:10.1016/j.cnsns.2025.108957; arXiv:2409.19855. Verified.
- **Read:** targeted — abstract, §1, §5 in full, §6 set-up, Example 6.3 and Tables 8–9, summary; §3–4 by keyword.
- **What it does:**
  - Each space-time subdomain has a randomised network; hidden weights are random and fixed, only output-layer coefficients are unknown. The space is linear in the unknowns.
  - No training at all. Coefficients come from a global space-time least-squares solve, with Newton or Picard linearisation for u·u_x.
  - Subdomains are glued by interior-penalty DG (η = 45/h) or by C¹ collocation.
  - §5 adds residual-driven adaptive refinement of the space-time decomposition, and "characteristic" meshes and wavelet activations built from prior knowledge of the travelling wave.
- **Overlap:** neural local approximation spaces with DG coupling; 2D viscous Burgers u_t + u(u_x + u_y) − εΔu = 0 at ε = 0.1 and 0.01 with a sharp front; mesh adaptivity, including for ε = 0.01 (Table 9, 8 to 148 subdomains).
- **Difference:** random features rather than a trained decoder; linear trial space; space-time global least squares with nonlinear iterations (no time marching, no local solves); nothing learned from data; no shared conditional network; refinement only, with no time-dependent split/merge and no conservative transfers.
- **Tests:** one manufactured travelling-front solution u = 1/(1 + e^{(x+y−t)/(2ε)}); generalised KdV; two-soliton KdV. Unseen initial conditions: not applicable. Adaptivity: yes (space-time, static). Accuracy on the adaptive mesh at ε = 0.01 is modest: L² error 5.6e-3 at 148 subdomains.
- **Code:** none found.
```bibtex
@article{SunWang2025LRNNDGBurgers,
  author={Sun, Jingbo and Wang, Fei},
  title={Local randomized neural networks with discontinuous Galerkin methods for {KdV}-type and {Burgers} equations},
  journal={Communications in Nonlinear Science and Numerical Simulation}, volume={150}, pages={108957}, year={2025},
  doi={10.1016/j.cnsns.2025.108957}, eprint={2409.19855}, archivePrefix={arXiv}}
```

### A4. Latent Space Element Method (LSEM)
- **Citation:** S. W. Chung, Y. Choi, C. Miller, H. K. Springer, K. T. Sullivan, "Latent space element method", arXiv:2601.01741 (Jan 2026). arXiv PDF verified; no journal version found.
- **Read:** targeted — abstract, §1, §2.1–2.3 by keyword, §3 Burgers/KdV set-up and reported errors.
- **What it does:**
  - Each "element" is a LaSDI surrogate: an autoencoder plus an identified latent ODE, trained from snapshots on a local patch. The representation is nonlinear and trained offline on data.
  - One model is shared: "trained on reference subdomains and reused across arbitrary global configurations"; all subdomains share the same latent dynamics form.
  - Neighbours are coupled through "learned directional interaction terms in latent space, avoiding Schwarz iterations and interface residual evaluations".
  - A smooth window (partition-of-unity) blend of overlapping element predictions reconstructs the global field.
- **Overlap:** one trained decoder shared by all elements; a handful of latents per element (a search snippet reports latent dimension 5); element-wise latent time evolution; train small, deploy on larger tilings; 1D Burgers.
- **Difference:** non-intrusive — latent dynamics and interface coupling are regressed, with no PDE residual, no numerical flux, no tangent projection, and no conservation or consistency mechanism. Overlapping elements, uniform size, no adaptivity, no polynomial fallback, no element-size conditioning.
- **Tests:** 1D Burgers (viscous or inviscid not checked; Gaussian pulses; trained on 4 elements, tested on 12 with three pulses; relative L² 0.51% and 0.41%) and KdV with random soliton arrangements. Unseen initial conditions: yes, new pulse arrangements and larger domains. Adaptivity: no.
- **Code:** none stated. Related LLNL repositories exist (LLNL/LaSDI, no licence detected) but are not claimed as the LSEM code.
```bibtex
@misc{Chung2026LSEM,
  author={Chung, Seung Whan and Choi, Youngsoo and Miller, Christopher and Springer, H. Keo and Sullivan, Kyle T.},
  title={Latent space element method}, year={2026}, eprint={2601.01741}, archivePrefix={arXiv}}
```

### A5. Domain-decomposition NM-ROM
- **Citation:** A. N. Diaz, Y. Choi, M. Heinkenschloss, "A fast and accurate domain decomposition nonlinear manifold reduced order model", Comput. Methods Appl. Mech. Engrg. 425 (2024) 116943, doi:10.1016/j.cma.2024.116943; arXiv:2305.15163. Verified. A short companion, "Nonlinear-manifold reduced order models with domain decomposition", is arXiv:2312.00713 (title and authors verified only).
- **Read:** targeted — abstract, introduction, keyword hits.
- **What it does:**
  - One shallow sparse autoencoder per subdomain, trained offline on subdomain FOM snapshots. A nonlinear manifold per subdomain, not shared.
  - Subdomain ROMs are coupled algebraically: residual minimisation subject to interface compatibility constraints, with hyper-reduction.
- **Overlap:** local nonlinear manifolds trained offline on data, coupled into a global intrusive (residual-based) solver; Burgers.
- **Difference:** steady problems only ("2D steady-state Burgers' equation"); a separate autoencoder per fixed subdomain acting on FOM degrees of freedom; constraint-based coupling, not DG fluxes; no time-stepping tangent projection; no adaptivity.
- **Tests:** 2D steady Burgers, parametrised. Time-dependent: no. Adaptivity: no.
- **Code:** none stated.
```bibtex
@article{Diaz2024DDNMROM,
  author={Diaz, Alejandro N. and Choi, Youngsoo and Heinkenschloss, Matthias},
  title={A fast and accurate domain decomposition nonlinear manifold reduced order model},
  journal={Computer Methods in Applied Mechanics and Engineering}, volume={425}, pages={116943}, year={2024},
  doi={10.1016/j.cma.2024.116943}, eprint={2305.15163}, archivePrefix={arXiv}}
```

### A6. Component ROM with DG domain decomposition
- **Citation:** S. W. Chung, Y. Choi, P. Roy, T. Moore, T. Roy, T. Y. Lin, D. T. Nguyen, C. Hahn, E. B. Duoss, S. E. Baker, "Train small, model big: Scalable physics simulators via reduced order modeling and domain decomposition", Comput. Methods Appl. Mech. Engrg. 427 (2024) 117041, doi:10.1016/j.cma.2024.117041; arXiv:2401.10245. Verified. Follow-up: "Scaled-up prediction of steady Navier–Stokes equation with component reduced order modeling", arXiv:2410.21534 (title verified only).
- **Read:** abstract and keyword hits only.
- **What it does:** data-driven linear POD bases per reusable unit component, trained on small domains. Components are assembled with interior-penalty DG domain decomposition ("DG-DD") and Galerkin projection.
- **Overlap:** data-trained local bases reused across many elements, glued by DG interface terms, "train small, model big".
- **Difference:** linear subspaces; steady Poisson and Stokes (steady Navier–Stokes in the follow-up); no time dependence, no nonlinear manifold, no adaptivity.
- **Tests:** steady only; reported 15–40× speed-ups.
- **Code:** built on MFEM and libROM (LLNL/libROM, licence NOASSERTION). LLNL/scaleupROM (MIT) exists; I did not confirm in the paper that it is the paper's code.
```bibtex
@article{Chung2024TrainSmall,
  author={Chung, Seung Whan and Choi, Youngsoo and Roy, Pratanu and Moore, Thomas and Roy, Thomas and Lin, Tiras Y. and Nguyen, Du T. and Hahn, Christopher and Duoss, Eric B. and Baker, Sarah E.},
  title={Train small, model big: Scalable physics simulators via reduced order modeling and domain decomposition},
  journal={Computer Methods in Applied Mechanics and Engineering}, volume={427}, pages={117041}, year={2024},
  doi={10.1016/j.cma.2024.117041}, eprint={2401.10245}, archivePrefix={arXiv}}
```

### A7. Global nonlinear-manifold and tangent-projection methods (context; probably another cluster's remit)
All five are single global networks or manifolds: no elements, no fluxes, no h-adaptivity. Read: abstract and keyword hits for each.

- **Lee & Carlberg**, "Model reduction of dynamical systems on nonlinear manifolds using deep convolutional autoencoders", J. Comput. Phys. 404 (2020) 108973, doi:10.1016/j.jcp.2019.108973; arXiv:1812.08373. Verified. Manifold Galerkin is stated as "orthogonal projection of the velocity onto the tangent space of the trial manifold" (Remark 3.3). Global convolutional decoder trained offline; tests include 1D Burgers.
- **Kim, Choi, Widemann, Zohdi**, "A fast and accurate physics-informed neural network reduced order model with shallow masked autoencoder", J. Comput. Phys. 451 (2022) 110841, doi:10.1016/j.jcp.2021.110841; arXiv:2009.11990. Verified. Global shallow masked decoder with hyper-reduction; 1D and 2D time-dependent Burgers; speed-ups 2.6 and 11.7.
- **Chen, Xiang, Cho, Chang, Pershing, Maia, Chiaramonte, Carlberg, Grinspun**, "CROM: Continuous reduced-order modeling of PDEs using implicit neural representations", ICLR 2023; arXiv:2206.02607. Title and venue verified from the PDF header; the author list is from memory, not verified here. A neural field with a global latent, trained offline on data; latents advanced by least-squares/Gauss–Newton projection at a few integration samples. Project page: https://crom-pde.github.io.
- **Du & Zaki**, "Evolutional deep neural network", Phys. Rev. E 104 (2021) 045303, doi:10.1103/PhysRevE.104.045303; arXiv:2103.09959. Verified. All weights evolved by least-squares tangent projection; no training data; tests include Burgers, Kuramoto–Sivashinsky and Navier–Stokes.
- **Bruna, Peherstorfer, Vanden-Eijnden**, "Neural Galerkin schemes with active learning for high-dimensional evolution equations", J. Comput. Phys. 496 (2024) 112588, doi:10.1016/j.jcp.2023.112588; arXiv:2203.01360. Verified. Dirac–Frenkel variational principle with adaptive sampling. Code candidate: https://github.com/pehersto/ng (GPL-3.0), not confirmed in the paper.

```bibtex
@article{LeeCarlberg2020, author={Lee, Kookjin and Carlberg, Kevin T.}, title={Model reduction of dynamical systems on nonlinear manifolds using deep convolutional autoencoders}, journal={Journal of Computational Physics}, volume={404}, pages={108973}, year={2020}, doi={10.1016/j.jcp.2019.108973}, eprint={1812.08373}, archivePrefix={arXiv}}
@article{Kim2022NMROM, author={Kim, Youngkyu and Choi, Youngsoo and Widemann, David and Zohdi, Tarek}, title={A fast and accurate physics-informed neural network reduced order model with shallow masked autoencoder}, journal={Journal of Computational Physics}, volume={451}, pages={110841}, year={2022}, doi={10.1016/j.jcp.2021.110841}, eprint={2009.11990}, archivePrefix={arXiv}}
@misc{CROM2023, title={{CROM}: Continuous reduced-order modeling of {PDE}s using implicit neural representations}, note={ICLR 2023; author list to be verified}, year={2023}, eprint={2206.02607}, archivePrefix={arXiv}}
@article{DuZaki2021EDNN, author={Du, Yifan and Zaki, Tamer A.}, title={Evolutional deep neural network}, journal={Physical Review E}, volume={104}, number={4}, pages={045303}, year={2021}, doi={10.1103/PhysRevE.104.045303}, eprint={2103.09959}, archivePrefix={arXiv}}
@article{Bruna2024NeuralGalerkin, author={Bruna, Joan and Peherstorfer, Benjamin and Vanden-Eijnden, Eric}, title={Neural {Galerkin} schemes with active learning for high-dimensional evolution equations}, journal={Journal of Computational Physics}, volume={496}, pages={112588}, year={2024}, doi={10.1016/j.jcp.2023.112588}, eprint={2203.01360}, archivePrefix={arXiv}}
```

---

## B. Randomised and local networks glued by DG or partition of unity (item 1)

### B1. LRNN-DG (original)
- **Citation:** J. Sun, S. Dong, F. Wang, "Local randomized neural networks with discontinuous Galerkin methods for partial differential equations", J. Comput. Appl. Math. 445 (2024) 115830, doi:10.1016/j.cam.2024.115830; arXiv:2206.05577. Verified.
- **Read:** targeted — abstract, §1, keyword passages in §2 (IPDG, LRNN-C⁰DG, LRNN-C¹DG) and §4 (space-time heat).
- **What it does:** "RNNs are used to approximate the solution on the subdomains, and the DG formulation is used to glue them together." Hidden parameters are random and fixed; only output weights are unknown, so the space is linear. One global least-squares solve. Variants: interior-penalty DG, and C⁰/C¹ collocation continuity that removes penalty parameters. Time dependence is handled in space-time ("solve this time-dependent problem by one least-squares computation").
- **Overlap:** neural-network functions as the local DG trial space; interior-penalty coupling.
- **Difference:** linear space, untrained, per-subdomain independent features, global least squares, space-time rather than time marching; Poisson and heat only.
- **Tests:** Poisson and the heat equation; no advection-dominated cases; no adaptivity.
- **Code:** none found.
```bibtex
@article{SunDongWang2024LRNNDG, author={Sun, Jingbo and Dong, Suchuan and Wang, Fei}, title={Local randomized neural networks with discontinuous Galerkin methods for partial differential equations}, journal={Journal of Computational and Applied Mathematics}, volume={445}, pages={115830}, year={2024}, doi={10.1016/j.cam.2024.115830}, eprint={2206.05577}, archivePrefix={arXiv}}
```

### B2. LRNN-DG follow-ups
- **Sun & Wang**, "Local randomized neural networks with discontinuous Galerkin methods for diffusive-viscous wave equation", Comput. Math. Appl. 154 (2024) 128–137, doi:10.1016/j.camwa.2023.11.023; arXiv:2305.16060. Verified. Read: abstract and keyword lines. Space-time LRNN-DG for a linear wave equation.
- **Dang & Wang**, "Local randomized neural networks with hybridized discontinuous Petrov–Galerkin methods for Stokes–Darcy flows", Phys. Fluids 36 (2024) 087138, doi:10.1063/5.0218131; arXiv:2312.05920. Verified. Read: title and abstract. Steady.
- **Dang, Wang, Jiang**, "Adaptive-Growth Randomized Neural Networks for PDEs: Algorithms and Numerical Analysis", arXiv:2408.17225 (v3, Nov 2025). arXiv verified; an SSRN record lists an earlier title ("Adaptive Growing Randomized Neural Networks For Solving Partial Differential Equations") with authors Dang and Wang only. Read: abstract. Grows width and depth using the residual as indicator; "to handle discontinuities, we further introduce a domain splitting strategy". This is adaptivity of the network, not of a DG mesh.
- **Overlap/difference for all three:** as B1 — linear in unknowns, untrained, least squares.
- **Code:** none found.
```bibtex
@article{SunWang2024DVW, author={Sun, Jingbo and Wang, Fei}, title={Local randomized neural networks with discontinuous Galerkin methods for diffusive-viscous wave equation}, journal={Computers \& Mathematics with Applications}, volume={154}, pages={128--137}, year={2024}, doi={10.1016/j.camwa.2023.11.023}, eprint={2305.16060}, archivePrefix={arXiv}}
@article{DangWang2024HDPG, author={Dang, Haoning and Wang, Fei}, title={Local randomized neural networks with hybridized discontinuous {Petrov--Galerkin} methods for {Stokes--Darcy} flows}, journal={Physics of Fluids}, volume={36}, number={8}, pages={087138}, year={2024}, doi={10.1063/5.0218131}, eprint={2312.05920}, archivePrefix={arXiv}}
@misc{DangWangJiang2024AGRaNN, author={Dang, Haoning and Wang, Fei and Jiang, Song}, title={Adaptive-Growth Randomized Neural Networks for {PDE}s: Algorithms and Numerical Analysis}, year={2024}, eprint={2408.17225}, archivePrefix={arXiv}}
```

### B3. Local extreme learning machines (locELM)
- **Citation:** S. Dong, Z. Li, "Local extreme learning machines and domain decomposition for solving linear and nonlinear partial differential equations", Comput. Methods Appl. Mech. Engrg. 387 (2021) 114129, doi:10.1016/j.cma.2021.114129; arXiv:2012.02895. Verified.
- **Read:** abstract and keyword lines.
- **What it does:** one random-feature network per subdomain (linear in output weights); C^k continuity imposed at collocation points on subdomain boundaries; linear or nonlinear least squares; "block time marching" for long-time simulations.
- **Overlap:** local neural spaces per subdomain; time-dependent nonlinear PDEs including Burgers (keyword hit).
- **Difference:** collocation with strong continuity, not DG fluxes; random untrained features; space-time blocks; no adaptivity.
- **Code:** none found in the paper.
```bibtex
@article{DongLi2021locELM, author={Dong, Suchuan and Li, Zongwei}, title={Local extreme learning machines and domain decomposition for solving linear and nonlinear partial differential equations}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={387}, pages={114129}, year={2021}, doi={10.1016/j.cma.2021.114129}, eprint={2012.02895}, archivePrefix={arXiv}}
```

### B4. Random feature method (RFM)
- **Citation:** J. Chen, X. Chi, W. E, Z. Yang, "Bridging traditional and machine learning-based algorithms for solving PDEs: the random feature method", J. Mach. Learn. 1 (2022) 268–298, doi:10.4208/jml.220726; arXiv:2207.13380. Verified.
- **Time-dependent follow-up:** J.-R. Chen, W. E, Y.-X. Luo, "The Random Feature Method for Time-Dependent Problems", East Asian J. Appl. Math. 13(3) (2023) 435–463, doi:10.4208/eajam.2023-065.050423. Metadata only; not read.
- **Read (original):** abstract and keyword lines (§2.2.1 "Partition of unity and local random feature models").
- **What it does:** local random feature models blended by a partition of unity; collocation plus penalty for boundary conditions; linear least squares. Linear in unknowns, untrained.
- **Overlap:** local non-polynomial feature spaces with partition-of-unity gluing.
- **Difference:** no DG, no trained shared decoder, no tangent projection. The original tests are static (Helmholtz, elasticity, Stokes).
- **Code:** none found in the paper.
```bibtex
@article{Chen2022RFM, author={Chen, Jingrun and Chi, Xurong and E, Weinan and Yang, Zhouwang}, title={Bridging traditional and machine learning-based algorithms for solving {PDE}s: the random feature method}, journal={Journal of Machine Learning}, volume={1}, pages={268--298}, year={2022}, doi={10.4208/jml.220726}, eprint={2207.13380}, archivePrefix={arXiv}}
@article{ChenELuo2023RFMtime, author={Chen, Jing-Run and E, Weinan and Luo, Yi-Xin}, title={The Random Feature Method for Time-Dependent Problems}, journal={East Asian Journal on Applied Mathematics}, volume={13}, number={3}, pages={435--463}, year={2023}, doi={10.4208/eajam.2023-065.050423}}
```

---

## C. DG-flavoured PINNs and domain-decomposed PINNs (item 2)

### C1. DGNN
- **Citation:** G. Chen, S. Xu, D. Ni, T. Zeng, "DGNN: A Neural PDE Solver Induced by Discontinuous Galerkin Methods", arXiv:2503.10021 (v2, Mar 2025). arXiv verified; no journal version found.
- **Read:** targeted — abstract, §1 contributions, keyword passages in §2–3, algorithm boxes.
- **What it does:** "the trial space consists of piecewise neural network space … while the test function space is composed of piecewise polynomials"; "each element is assigned a separate" network. Trained at solve time by minimising IPDG weak-form residuals with Adam/L-BFGS, i.e. PINN-style. Elements talk through "numerical flux-based information exchange" instead of weight sharing. Time is treated by space-time discretisation.
- **Overlap:** per-element nonlinear neural trial functions, polynomial test functions, numerical-flux coupling.
- **Difference:** optimisation of all weights at solve time for each problem; no offline training, no latents, no time marching by tangent projection, no shared network.
- **Tests:** stationary and time-dependent problems, with discontinuous solutions and complex geometries claimed (specific PDEs not checked). Unseen initial conditions: not applicable. Adaptivity: "local refinement training algorithm" mentioned, not verified.
- **Code:** https://github.com/cgymmy/DGNN (no licence detected).
```bibtex
@misc{Chen2025DGNN, author={Chen, Guanyu and Xu, Shengze and Ni, Dong and Zeng, Tieyong}, title={{DGNN}: A Neural {PDE} Solver Induced by Discontinuous {Galerkin} Methods}, year={2025}, eprint={2503.10021}, archivePrefix={arXiv}}
```

### C2. D2GM
- **Citation:** J. Chen, S. Jin, L. Lyu, "A Deep Learning Based Discontinuous Galerkin Method for Hyperbolic Equations with Discontinuous Solutions and Random Uncertainties", J. Comput. Math. 41(6) (2023) 1281–1304, doi:10.4208/jcm.2205-m2021-0277; arXiv:2107.01127. Verified.
- **Read:** abstract and keyword lines.
- **What it does:** one global network outputs the coefficients of discontinuous (piecewise polynomial) element bases as a function of cell, time and random variables. The loss is the discrete DG scheme residual with numerical flux. Trained at solve time; mesh-based in space, network across the stochastic dimension.
- **Overlap:** network shared across elements producing DG coefficients; (stochastic) Burgers.
- **Difference:** polynomial local space; the network is a surrogate for the coefficient map, trained by a PINN-like DG loss; no time marching.
- **Tests:** stochastic linear conservation law and inviscid Burgers. Adaptivity: no.
- **Code:** none found.
```bibtex
@article{ChenJinLyu2023D2GM, author={Chen, Jingrun and Jin, Shi and Lyu, Liyao}, title={A Deep Learning Based Discontinuous {Galerkin} Method for Hyperbolic Equations with Discontinuous Solutions and Random Uncertainties}, journal={Journal of Computational Mathematics}, volume={41}, number={6}, pages={1281--1304}, year={2023}, doi={10.4208/jcm.2205-m2021-0277}, eprint={2107.01127}, archivePrefix={arXiv}}
```

### C3. Hybrid DG–NN with temporal progressive learning
- **Citation:** Y. Shen, J. Chen, K. Wu, "A Hybrid Discontinuous Galerkin - Neural Network Method for Solving Hyperbolic Conservation Laws with Temporal Progressive Learning", arXiv:2508.16032 (Aug 2025). arXiv verified; an SSRN preprint exists.
- **Read:** abstract and keyword lines.
- **What it does:** networks trained sequentially over time subintervals with a weak-form loss built from DG residuals (orthonormal Legendre test space) and Rankine–Hugoniot terms. Solve-time PINN-type training; includes an "NN-to-DG error bound".
- **Overlap:** DG residuals driving a neural representation for Burgers and Euler.
- **Difference:** a global network per time slab, optimised at solve time; no element-local manifold, no tangent projection.
- **Tests:** 1D Burgers and Euler. Adaptivity: no.
- **Code:** none found.
```bibtex
@misc{ShenChenWu2025HybridDGNN, author={Shen, Yan and Chen, Jingrun and Wu, Keke}, title={A Hybrid Discontinuous {Galerkin} - Neural Network Method for Solving Hyperbolic Conservation Laws with Temporal Progressive Learning}, year={2025}, eprint={2508.16032}, archivePrefix={arXiv}}
```

### C4. DGNet (model-constrained, Euler)
- **Citation:** H. V. Nguyen, J.-U. Chen, T. Bui-Thanh, "A model-constrained discontinuous Galerkin Network (DGNet) for compressible Euler equations with out-of-distribution generalization", Comput. Methods Appl. Mech. Engrg. 440 (2025) 117912, doi:10.1016/j.cma.2025.117912; arXiv:2409.18371. Verified.
- **Read:** abstract and introduction keyword lines.
- **What it does:** a graph-network-shaped surrogate of the DG update: "edges represent Riemann solver surrogate models and nodes represent" volume-integral corrections. Trained offline on data with model-constrained losses and data randomisation; the local solution stays polynomial.
- **Overlap:** offline data-trained network components shared across all elements inside an explicit DG time-stepper; generalisation to unseen "initial conditions, geometries, meshes, boundary conditions, and solution orders" is claimed.
- **Difference:** the network replaces the flux/right-hand-side operator, not the trial space; no nonlinear local representation.
- **Tests:** 1D/2D compressible Euler with shocks, with out-of-distribution claims; adaptivity not found.
- **Code:** none found in the PDF.
```bibtex
@article{Nguyen2025DGNet, author={Nguyen, Hai Van and Chen, Jau-Uei and Bui-Thanh, Tan}, title={A model-constrained discontinuous {Galerkin} Network ({DGNet}) for compressible {Euler} equations with out-of-distribution generalization}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={440}, pages={117912}, year={2025}, doi={10.1016/j.cma.2025.117912}, eprint={2409.18371}, archivePrefix={arXiv}}
```

### C5. Other DG-plus-network PDE solvers (peripheral)
All were read at abstract level only. None uses a trained nonlinear local trial space with time marching.

- **Arora**, "A Deep Learning Framework for Solving Hyperbolic Partial Differential Equations: Part I", arXiv:2307.04121 (2023). DG-motivated PINN with nodal unknowns for shocks.
- **Gie, Jung, Kwon, Kwon**, "A staggered discontinuous Galerkin neural network method with a computable error decomposition", arXiv:2611.20556 (2026). Patch networks satisfying staggered-DG continuity; loss is the dual norm of the weak residual; scalar elliptic only.
- **Yuan, Wu, Yue**, "An unconditionally convergent discontinuous Galerkin neural network method activated by plane waves for Helmholtz equation and Maxwell's equations", arXiv:2506.09309. Galerkin-neural-network idea in a DG setting: DG subspaces recursively augmented by element-wise network basis functions; linear Galerkin solve; time-harmonic.
- **Chawla, Hong, Lee, Lee**, "Discontinuous Galerkin Finite Element Operator Network for Solving Non-Smooth PDEs", SIAM J. Sci. Comput. 48(5) (2026) C1327–C1350, doi:10.1137/26M1839136; arXiv:2601.03668. Network predicts DG (SIPG) coefficients; data-free residual training; fixed polynomial basis.
- **Celaya, Wang, Fuentes, Riviere**, "Learning Discontinuous Galerkin Solutions to Elliptic Problems via Small Linear Convolutional Neural Networks", arXiv:2502.08783 (2025).
- **Lee, Ko, Hong**, "Finite Element Operator Network for Solving Elliptic-Type Parametric PDEs", SIAM J. Sci. Comput. 47(2) (2025) C501–C528, doi:10.1137/23M1623707; arXiv:2308.04690. Network predicts FE coefficients; fixed basis.
- **Code:** none found for any of these.
```bibtex
@misc{Arora2023, author={Arora, Rajat}, title={A Deep Learning Framework for Solving Hyperbolic Partial Differential Equations: Part {I}}, year={2023}, eprint={2307.04121}, archivePrefix={arXiv}}
@misc{Gie2026SDGNN, author={Gie, Gung-Min and Jung, Chang-Yeol and Kwon, Bongsuk and Kwon, Kiwoong}, title={A staggered discontinuous {Galerkin} neural network method with a computable error decomposition}, year={2026}, eprint={2611.20556}, archivePrefix={arXiv}}
@misc{YuanWuYue2025DGPWNN, author={Yuan, Long and Wu, Menghui and Yue, Xiaoqiang}, title={An unconditionally convergent discontinuous {Galerkin} neural network method activated by plane waves for {Helmholtz} equation and {Maxwell}'s equations}, year={2025}, eprint={2506.09309}, archivePrefix={arXiv}}
@article{Chawla2026DGFEONet, author={Chawla, Kapil and Hong, Youngjoon and Lee, Jae Yong and Lee, Sanghyun}, title={Discontinuous {Galerkin} Finite Element Operator Network for Solving Non-Smooth {PDE}s}, journal={SIAM Journal on Scientific Computing}, volume={48}, number={5}, pages={C1327--C1350}, year={2026}, doi={10.1137/26M1839136}, eprint={2601.03668}, archivePrefix={arXiv}}
@misc{Celaya2025, author={Celaya, Adrian and Wang, Yimo and Fuentes, David and Riviere, Beatrice}, title={Learning Discontinuous {Galerkin} Solutions to Elliptic Problems via Small Linear Convolutional Neural Networks}, year={2025}, eprint={2502.08783}, archivePrefix={arXiv}}
@article{LeeKoHong2025FEONet, author={Lee, Jae Yong and Ko, Seungchan and Hong, Youngjoon}, title={Finite Element Operator Network for Solving Elliptic-Type Parametric {PDE}s}, journal={SIAM Journal on Scientific Computing}, volume={47}, number={2}, pages={C501--C528}, year={2025}, doi={10.1137/23M1623707}, eprint={2308.04690}, archivePrefix={arXiv}}
```

### C6. hp-VPINNs
- **Citation:** E. Kharazmi, Z. Zhang, G. E. Karniadakis, "hp-VPINNs: Variational physics-informed neural networks with domain decomposition", Comput. Methods Appl. Mech. Engrg. 374 (2021) 113547, doi:10.1016/j.cma.2020.113547; arXiv:2003.05385. Verified.
- **Read:** abstract and keyword lines (Table 1 taxonomy).
- **What it does:** a global network is the trial function; local polynomial test functions on non-overlapping subdomains (sub-domain Petrov–Galerkin) give hp-refinement of the test space. Trained at solve time.
- **Overlap:** weak-form residuals tested element by element against a neural trial function.
- **Difference:** the trial network is global and optimised per problem; no element unknowns, no fluxes, no time marching.
- **Tests:** per the keyword read, function approximation, Poisson and advection–diffusion examples (details not re-checked). Adaptivity: manual h/p of the test space.
- **Code:** https://github.com/ehsankharazmi/hp-VPINNs (MIT) exists; not confirmed inside the paper.
```bibtex
@article{Kharazmi2021hpVPINN, author={Kharazmi, Ehsan and Zhang, Zhongqiang and Karniadakis, George Em}, title={hp-{VPINN}s: Variational physics-informed neural networks with domain decomposition}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={374}, pages={113547}, year={2021}, doi={10.1016/j.cma.2020.113547}, eprint={2003.05385}, archivePrefix={arXiv}}
```

### C7. cPINN and XPINN
- **Citations:**
  - A. D. Jagtap, E. Kharazmi, G. E. Karniadakis, "Conservative physics-informed neural networks on discrete domains for conservation laws: Applications to forward and inverse problems", Comput. Methods Appl. Mech. Engrg. 365 (2020) 113028, doi:10.1016/j.cma.2020.113028.
  - A. D. Jagtap, G. E. Karniadakis, "Extended Physics-Informed Neural Networks (XPINNs): A Generalized Space-Time Domain Decomposition Based Deep Learning Framework for Nonlinear Partial Differential Equations", Commun. Comput. Phys. 28 (2020) 2002–2041, doi:10.4208/cicp.OA-2020-0164.
  - Metadata verified via Crossref for both.
- **Read:** could not obtain (no arXiv versions); descriptions from prior knowledge, not re-verified.
- **What they do:** a separate network per subdomain, trained at solve time by PINN losses. cPINN adds interface penalties on flux continuity and an averaged solution; XPINN generalises to arbitrary space-time subdomains with residual-continuity terms.
- **Overlap:** per-subdomain nonlinear neural representations with flux continuity at interfaces for conservation laws.
- **Difference:** soft-penalty optimisation in space-time; no tangent-projection time marching, no shared trained decoder, no weak DG residual.
- **Tests (from memory):** Burgers and Euler in cPINN.
- **Code:** https://github.com/AmeyaJagtap/Conservative_PINNs (MIT) and https://github.com/AmeyaJagtap/XPINNs (MIT) exist.
```bibtex
@article{Jagtap2020cPINN, author={Jagtap, Ameya D. and Kharazmi, Ehsan and Karniadakis, George Em}, title={Conservative physics-informed neural networks on discrete domains for conservation laws: Applications to forward and inverse problems}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={365}, pages={113028}, year={2020}, doi={10.1016/j.cma.2020.113028}}
@article{Jagtap2020XPINN, author={Jagtap, Ameya D. and Karniadakis, George Em}, title={Extended Physics-Informed Neural Networks ({XPINN}s): A Generalized Space-Time Domain Decomposition Based Deep Learning Framework for Nonlinear Partial Differential Equations}, journal={Communications in Computational Physics}, volume={28}, number={5}, pages={2002--2041}, year={2020}, doi={10.4208/cicp.OA-2020-0164}}
```

### C8. FBPINNs and multilevel FBPINNs
- **Citations:**
  - B. Moseley, A. Markham, T. Nissen-Meyer, "Finite basis physics-informed neural networks (FBPINNs): a scalable domain decomposition approach for solving differential equations", Adv. Comput. Math. 49 (2023) 62, doi:10.1007/s10444-023-10065-9; arXiv:2107.07871.
  - V. Dolean, A. Heinlein, S. Mishra, B. Moseley, "Multilevel domain decomposition-based architectures for physics-informed neural networks", Comput. Methods Appl. Mech. Engrg. 429 (2024) 117116, doi:10.1016/j.cma.2024.117116; arXiv:2306.05486.
  - Both verified.
- **Read:** abstracts and keyword lines.
- **What they do:** overlapping subdomains, each with its own small network "locally confined to its subdomain by multiplying it with a differentiable window function"; the solution is the sum over overlapping networks; inputs are normalised per subdomain. PINN training at solve time. The multilevel version adds coarser levels of overlapping decompositions (a coarse-space analogue).
- **Overlap:** local networks with per-subdomain coordinate normalisation; a multilevel hierarchy.
- **Difference:** a separate network per subdomain and level (no shared conditional decoder); overlapping partition of unity, not DG; a global optimisation per problem; no time marching, latents or flux coupling.
- **Tests:** FBPINN — includes Burgers and wave equations. Multilevel — not checked beyond abstract. Unseen initial conditions: not applicable.
- **Code:** https://github.com/benmoseley/FBPINNs (MIT).
```bibtex
@article{Moseley2023FBPINN, author={Moseley, Ben and Markham, Andrew and Nissen-Meyer, Tarje}, title={Finite basis physics-informed neural networks ({FBPINN}s): a scalable domain decomposition approach for solving differential equations}, journal={Advances in Computational Mathematics}, volume={49}, number={4}, pages={62}, year={2023}, doi={10.1007/s10444-023-10065-9}, eprint={2107.07871}, archivePrefix={arXiv}}
@article{Dolean2024MultilevelFBPINN, author={Dolean, Victorita and Heinlein, Alexander and Mishra, Siddhartha and Moseley, Ben}, title={Multilevel domain decomposition-based architectures for physics-informed neural networks}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={429}, pages={117116}, year={2024}, doi={10.1016/j.cma.2024.117116}, eprint={2306.05486}, archivePrefix={arXiv}}
```

---

## D. Network-enriched or network-defined FE bases (item 3)

### D1. Enriching continuous Lagrange FE spaces with networks
- **Citation:** H. Barucq, M. Duprez, F. Faucher, E. Franck, F. Lecourtier, V. Lleras, V. Michel-Dansac, N. Victorion, "Enriching continuous Lagrange finite element approximation spaces using neural networks", ESAIM: M2AN 60(2) (2026) 541–603, doi:10.1051/m2an/2026007; arXiv:2502.04947. Verified.
- **Read:** abstract and table of contents.
- **What it does:** the continuous-FEM analogue of A2. A parametric-PINN prior modifies the FE space additively or multiplicatively; proven error estimates improve "by a factor that depends only on the quality of the prior". Linear in unknowns.
- **Overlap:** an offline-trained parametric network shapes the FE trial space, with error analysis.
- **Difference:** elliptic/steady parametric problems in 1D–3D; a global prior; linear space; no time dependence.
- **Code:** https://github.com/flecourtier/EnrichedFEMUsingPINNs (no licence detected); uses https://gitlab.inria.fr/scimba/scimba.
```bibtex
@article{Barucq2026EnrichedFEM, author={Barucq, H{\'e}l{\`e}ne and Duprez, Michel and Faucher, Florian and Franck, Emmanuel and Lecourtier, Fr{\'e}d{\'e}rique and Lleras, Vanessa and Michel-Dansac, Victor and Victorion, Nicolas}, title={Enriching continuous {Lagrange} finite element approximation spaces using neural networks}, journal={ESAIM: Mathematical Modelling and Numerical Analysis}, volume={60}, number={2}, pages={541--603}, year={2026}, doi={10.1051/m2an/2026007}, eprint={2502.04947}, archivePrefix={arXiv}}
```

### D2. Galerkin neural networks
- **Citation:** M. Ainsworth, J. Dong, "Galerkin Neural Networks: A Framework for Approximating Variational Equations with Error Control", SIAM J. Sci. Comput. 43 (2021) A2474–A2501, doi:10.1137/20M1366587; arXiv:2105.14094. Verified.
- **Read:** abstract and keyword lines.
- **What it does:** "adaptive construction of a sequence of finite-dimensional subspaces whose basis functions are realizations of a sequence of neural networks". Each new basis function is trained at solve time to approximate the residual's Riesz representative, followed by a standard linear Galerkin solve; includes an error indicator.
- **Overlap:** networks as Galerkin basis functions with a posteriori control.
- **Difference:** global, steady variational problems; basis learned at solve time for a single problem; linear combination.
- **Code:** none found.
```bibtex
@article{AinsworthDong2021GNN, author={Ainsworth, Mark and Dong, Justin}, title={{Galerkin} Neural Networks: A Framework for Approximating Variational Equations with Error Control}, journal={SIAM Journal on Scientific Computing}, volume={43}, number={4}, pages={A2474--A2501}, year={2021}, doi={10.1137/20M1366587}, eprint={2105.14094}, archivePrefix={arXiv}}
```

### D3. Neural enrichment in GFEM / partition of unity
- **Citations:**
  - S. Guo, T. Richter, "Neural enrichment finite element method: a hybrid method for problems with strong oscillations and interface problems", arXiv:2605.09700 (May 2026). arXiv verified.
  - J. Baek, Y. Wang, J.-S. Chen, "N-adaptive Ritz method: A neural network enriched partition of unity for boundary value problems", Comput. Methods Appl. Mech. Engrg. 428 (2024) 117070, doi:10.1016/j.cma.2024.117070; arXiv:2401.08544. Verified.
- **Read:** abstracts.
- **What they do:**
  - NEFEM: small networks act as stable-GFEM enrichment functions, trained by the Ritz functional at solve time; residual estimator.
  - N-adaptive Ritz: "pre-trained feature-encoded NN blocks" learned offline, combined with an untrained block, added as partition-of-unity enrichment and optimised by energy minimisation online.
- **Overlap:** Baek et al. is the nearest to "offline-trained network blocks reused as local enrichment".
- **Difference:** elliptic/Ritz boundary-value problems only; enrichment is optimised online; no time-dependent conservation laws, no DG, no tangent projection.
- **Code:** none found.
```bibtex
@misc{GuoRichter2026NEFEM, author={Guo, Shihan and Richter, Thomas}, title={Neural enrichment finite element method: a hybrid method for problems with strong oscillations and interface problems}, year={2026}, eprint={2605.09700}, archivePrefix={arXiv}}
@article{Baek2024NAdaptiveRitz, author={Baek, Jonghyuk and Wang, Yanran and Chen, Jiun-Shyan}, title={N-adaptive {Ritz} method: A neural network enriched partition of unity for boundary value problems}, journal={Computer Methods in Applied Mechanics and Engineering}, volume={428}, pages={117070}, year={2024}, doi={10.1016/j.cma.2024.117070}, eprint={2401.08544}, archivePrefix={arXiv}}
```

### D4. HiDeNN-FEM and interpolating neural networks
- **Citations:**
  - L. Zhang, L. Cheng, H. Li, J. Gao, C. Yu, R. Domel, Y. Yang, S. Tang, W. K. Liu, "Hierarchical deep-learning neural networks: finite elements and beyond", Comput. Mech. 67 (2021) 207–230, doi:10.1007/s00466-020-01928-9. Metadata verified; not read (description from a search snippet).
  - C. Park, S. Saha, J. Guo, H. Zhang, X. Xie, M. A. Bessa, D. Qian, W. Chen, G. J. Wagner, J. Cao, T. J. R. Hughes, W. K. Liu, "Unifying machine learning and interpolation theory via interpolating neural networks", Nat. Commun. 16 (2025) 8753, doi:10.1038/s41467-025-63790-8; arXiv:2404.10296 under the title "Interpolating neural network: A novel unification of machine learning and interpolation theory". Crossref verified; abstract read.
- **What they do:** FE shape functions are written as structured networks whose weights and biases are functions of nodal positions, so node positions can be optimised (r-adaptivity). INN builds interpolation functions (with tensor decomposition) as the network, for training, solving and calibration.
- **Overlap:** "the network is the shape function"; nonlinear dependence on nodal positions.
- **Difference:** shape functions remain classical interpolants; no latent-conditioned decoder; mostly static or solid-mechanics/heat problems; no DG tangent projection.
- **Code:** https://github.com/hachanook/pyinn (licence NOASSERTION).
```bibtex
@article{Zhang2021HiDeNN, author={Zhang, Lei and Cheng, Lin and Li, Hengyang and Gao, Jiaying and Yu, Cheng and Domel, Reno and Yang, Yang and Tang, Shaoqiang and Liu, Wing Kam}, title={Hierarchical deep-learning neural networks: finite elements and beyond}, journal={Computational Mechanics}, volume={67}, number={1}, pages={207--230}, year={2021}, doi={10.1007/s00466-020-01928-9}}
@article{Park2025INN, author={Park, Chanwook and Saha, Sourav and Guo, Jiachen and Zhang, Hantao and Xie, Xiaoyu and Bessa, Miguel A. and Qian, Dong and Chen, Wei and Wagner, Gregory J. and Cao, Jian and Hughes, Thomas J. R. and Liu, Wing Kam}, title={Unifying machine learning and interpolation theory via interpolating neural networks}, journal={Nature Communications}, volume={16}, pages={8753}, year={2025}, doi={10.1038/s41467-025-63790-8}, eprint={2404.10296}, archivePrefix={arXiv}}
```

### D5. Learned reduced FE spaces (neural Whitney forms)
- **Citations:**
  - J. A. Actor, X. Hu, A. Huang, S. A. Roberts, N. Trask, "Data-driven Whitney forms for structure-preserving control volume analysis", J. Comput. Phys. 496 (2024) 112520, doi:10.1016/j.jcp.2023.112520. Metadata verified; not read.
  - B. Kinch, B. Shaffer, E. Armstrong, M. Meehan, J. Hewson, N. Trask, "Structure-Preserving Digital Twins via Conditional Neural Whitney Forms", arXiv:2508.06981. arXiv verified; abstract, §5.3 and conclusion lines read.
  - B. D. Shaffer, S. Koohy, B. Kinch, M. A. Hsieh, N. Trask, "Structure-Preserving Learning Improves Geometry Generalization in Neural PDEs", arXiv:2602.02788 (v2 June 2026; PDF footer indicates ICML 2026, venue not independently verified). Abstract and keyword lines read.
- **What they do:** learn, from data, a reduced FE space — coarse partition-of-unity shape functions built as learned combinations of fine-mesh Whitney forms — together with a learned nonlinear flux/conservation law inside finite element exterior calculus, conditioned on a latent variable or geometry. Conservation is exact by construction. Kinch et al.: "learn both a reduced finite element basis and a nonlinear conservation law"; Shaffer et al. note that the learned "shape functions track the location of the geometry-dependent shock".
- **Overlap:** data-trained, latent-conditioned shape functions inside a conservative FE solve; shock problems.
- **Difference:**
  - The operator is learned too (not the true PDE residual).
  - The basis is a global partition of unity on a fixed fine mesh, linear in unknowns given the conditioning.
  - Unsteady problems are treated in space-time: "we pose our problem in spacetime"; "To treat unsteady problems … requires theoretical extensions which we postpone" (Kinch et al., §5.3 and conclusion).
  - No DG, no tangent projection, no h-adaptivity.
- **Tests:** advection–diffusion, Euler Riemann problems in space-time, battery/LES surrogates; unseen parameters and geometries: yes.
- **Code:** Kinch et al. state "an open-source implementation is available on GitHub" and Shaffer et al. "Code is provided here"; the URLs were not recoverable from the text extraction.
```bibtex
@article{Actor2024Whitney, author={Actor, Jonas A. and Hu, Xiaozhe and Huang, Andy and Roberts, Scott A. and Trask, Nathaniel}, title={Data-driven {Whitney} forms for structure-preserving control volume analysis}, journal={Journal of Computational Physics}, volume={496}, pages={112520}, year={2024}, doi={10.1016/j.jcp.2023.112520}}
@misc{Kinch2025CNWF, author={Kinch, Brooks and Shaffer, Benjamin and Armstrong, Elizabeth and Meehan, Michael and Hewson, John and Trask, Nathaniel}, title={Structure-Preserving Digital Twins via Conditional Neural {Whitney} Forms}, year={2025}, eprint={2508.06981}, archivePrefix={arXiv}}
@misc{Shaffer2026GeoNeW, author={Shaffer, Benjamin D. and Koohy, Shawn and Kinch, Brooks and Hsieh, M. Ani and Trask, Nathaniel}, title={Structure-Preserving Learning Improves Geometry Generalization in Neural {PDE}s}, year={2026}, eprint={2602.02788}, archivePrefix={arXiv}}
```

### D6. Adaptive-basis viewpoint and POU-Nets
- **Citations:**
  - E. C. Cyr, M. A. Gulian, R. G. Patel, M. Perego, N. A. Trask, "Robust Training and Initialization of Deep Neural Networks: An Adaptive Basis Viewpoint", arXiv:1912.04862. The author list beyond Cyr is from memory. Venue (MSML 2020, PMLR 107) not verified.
  - K. Lee, N. A. Trask, R. G. Patel, M. A. Gulian, E. C. Cyr, "Partition of unity networks: deep hp-approximation", arXiv:2101.11256. Authors verified from the PDF; venue (AAAI-MLPS 2021 workshop) not verified.
- **Read:** abstracts and keyword lines.
- **What they do:**
  - Cyr et al.: hidden layers define an adaptive basis and the linear output layer is the coefficient vector, so alternate least squares and gradient descent ("hybrid least squares/gradient descent"), with a "Box" initialisation.
  - POU-Nets: a classification-type network learns a mesh-free partition of unity; polynomial spaces with least-squares coefficients on each partition give hp-convergence in regression.
- **Overlap:** conceptual vocabulary for "network as basis, linear coefficients solved exactly"; POU-Nets is a learned hp-space.
- **Difference:** function regression (plus PINN examples in Cyr et al., from memory); no solver, no DG, no time marching. Local spaces in POU-Nets are polynomial.
- **Code:** none found in the PDFs.
```bibtex
@misc{Cyr2019AdaptiveBasis, author={Cyr, Eric C. and Gulian, Mamikon A. and Patel, Ravi G. and Perego, Mauro and Trask, Nathaniel A.}, title={Robust Training and Initialization of Deep Neural Networks: An Adaptive Basis Viewpoint}, year={2019}, eprint={1912.04862}, archivePrefix={arXiv}, note={author list beyond first author and published venue to be verified}}
@misc{Lee2021POUnets, author={Lee, Kookjin and Trask, Nathaniel A. and Patel, Ravi G. and Gulian, Mamikon A. and Cyr, Eric C.}, title={Partition of unity networks: deep hp-approximation}, year={2021}, eprint={2101.11256}, archivePrefix={arXiv}}
```

### D7. Hybrid FEM-NN
- **Citation:** S. K. Mitusch, S. W. Funke, M. Kuchta, "Hybrid FEM-NN models: Combining artificial neural networks with the finite element method", J. Comput. Phys. 446 (2021) 110651, doi:10.1016/j.jcp.2021.110651; arXiv:2101.00962. Verified.
- **Read:** abstract and keyword lines.
- **What it does:** networks represent unknown coefficients or terms inside a PDE that is discretised with standard FEM (FEniCS with adjoints); trained through the FE solver "to recover coefficients and missing" terms. The trial space is standard FE.
- **Overlap:** a network inside an FE code. **Difference:** closure/coefficient learning, not a basis.
- **Code:** https://github.com/sebastkm/hybrid-fem-nn and https://github.com/sebastkm/hybrid-fem-nn-examples (no licence detected on the first; second not checked).
```bibtex
@article{Mitusch2021HybridFEMNN, author={Mitusch, Sebastian K. and Funke, Simon W. and Kuchta, Miroslav}, title={Hybrid {FEM-NN} models: Combining artificial neural networks with the finite element method}, journal={Journal of Computational Physics}, volume={446}, pages={110651}, year={2021}, doi={10.1016/j.jcp.2021.110651}, eprint={2101.00962}, archivePrefix={arXiv}}
```

---

## E. Multiscale FEM with learned ingredients (item 4)

- **Wang, Cheung, Chung, Efendiev, Leung, Wang**, "Prediction of Discretization of GMsFEM Using Deep Learning", Mathematics 7(5) (2019) 412, doi:10.3390/math7050412; arXiv:1810.12245. Verified. Read: abstract. Networks map the local permeability field to GMsFEM multiscale basis functions and coarse-scale matrices, replacing local offline solves. **This is the closest multiscale analogue of "network produces local basis conditioned on a patch input".** The resulting space is linear; elliptic flow in channelised media.
- **Wang, Cheung, Chung, Efendiev, Wang**, "Deep multiscale model learning", J. Comput. Phys. 406 (2020) 109071, doi:10.1016/j.jcp.2019.109071; arXiv:1806.04830. Verified. Read: abstract. Time-stepping layers defined on reduced (multiscale) degrees of freedom and corrected by data; learns the forward map, not the basis.
- **Wang, Cheung, Leung, Chung, Efendiev, Wheeler**, "Reduced-order deep learning for flow dynamics. The interplay between deep learning and model reduction", J. Comput. Phys. 401 (2020) 108939, doi:10.1016/j.jcp.2019.108939; arXiv:1901.10343. Verified (note the authors). Read: abstract. Learns input–output maps on non-local multicontinuum coarse degrees of freedom.
- **Haines & Shi**, "A neural-network-based multiscale hybridizable discontinuous Galerkin method for solving PDEs in porous media", arXiv:2608.25850 (2026). arXiv verified. Read: abstract and introduction lines. A network trained "on coefficient fields defined on a reference block" predicts the local Dirichlet-to-Neumann operators of multiscale HDG; elliptic; 5–16× online savings. One shared network across all coarse blocks, conditioned on the local coefficient patch.
- **Zhang & Jiang**, "Convolutional neural network based reduced order modeling for multiscale problems", arXiv:2406.16328 (2024). Title and authors verified only.
- **Common overlap:** offline-trained networks, shared across coarse elements, conditioned on local data, produce local approximation ingredients.
- **Common difference:** conditioning is on the coefficient field, not on evolving solution latents; the output is a linear basis or operator; elliptic or flow-in-porous-media; no advection-dominated time marching, no tangent projection, no adaptivity.
- **Code:** none found for any.
```bibtex
@article{Wang2019GMsFEMDL, author={Wang, Min and Cheung, Siu Wun and Chung, Eric T. and Efendiev, Yalchin and Leung, Wing Tat and Wang, Yating}, title={Prediction of Discretization of {GMsFEM} Using Deep Learning}, journal={Mathematics}, volume={7}, number={5}, pages={412}, year={2019}, doi={10.3390/math7050412}, eprint={1810.12245}, archivePrefix={arXiv}}
@article{Wang2020DMML, author={Wang, Yating and Cheung, Siu Wun and Chung, Eric T. and Efendiev, Yalchin and Wang, Min}, title={Deep multiscale model learning}, journal={Journal of Computational Physics}, volume={406}, pages={109071}, year={2020}, doi={10.1016/j.jcp.2019.109071}, eprint={1806.04830}, archivePrefix={arXiv}}
@article{Wang2020ReducedOrderDL, author={Wang, Min and Cheung, Siu Wun and Leung, Wing Tat and Chung, Eric T. and Efendiev, Yalchin and Wheeler, Mary}, title={Reduced-order deep learning for flow dynamics. The interplay between deep learning and model reduction}, journal={Journal of Computational Physics}, volume={401}, pages={108939}, year={2020}, doi={10.1016/j.jcp.2019.108939}, eprint={1901.10343}, archivePrefix={arXiv}}
@misc{HainesShi2026NNMsHDG, author={Haines, Tony and Shi, Ke}, title={A neural-network-based multiscale hybridizable discontinuous {Galerkin} method for solving {PDE}s in porous media}, year={2026}, eprint={2608.25850}, archivePrefix={arXiv}}
```

---

## F. Classical non-polynomial, problem-adapted or nonlinear local spaces

### F1. Yuan & Shu, non-polynomial DG
- **Citation:** L. Yuan, C.-W. Shu, "Discontinuous Galerkin method based on non-polynomial approximation spaces", J. Comput. Phys. 218(1) (2006) 295–323, doi:10.1016/j.jcp.2006.02.013. Verified.
- **Read:** abstract only (via OSTI/search); full text not obtained.
- **What it does:** DG with local spaces of exponentials, trigonometric functions and similar, for time-dependent hyperbolic/parabolic and steady problems; L² stability and error estimates "when the approximation space is suitably selected"; a fitted space "often provides more accurate results than the DG methods based on the polynomial approximation spaces of the same order". Linear spaces chosen a priori.
- **Overlap:** the canonical reference for "DG does not need polynomials; a solution-fitted local space gives a better constant" — directly underpins any decoder-leaf argument (and A2's analysis).
- **Difference:** hand-chosen, linear, not learned, not state-dependent.
- **Related:** H. Yang, J. Yoon, "A short note on the error estimates of Yuan–Shu discontinuous Galerkin method based on non-polynomial approximation spaces", J. Comput. Phys. 320 (2016) 33–39, doi:10.1016/j.jcp.2016.05.032 (metadata only).
```bibtex
@article{YuanShu2006, author={Yuan, Ling and Shu, Chi-Wang}, title={Discontinuous {Galerkin} method based on non-polynomial approximation spaces}, journal={Journal of Computational Physics}, volume={218}, number={1}, pages={295--323}, year={2006}, doi={10.1016/j.jcp.2006.02.013}}
```

### F2. Adaptive local basis in DG (Kohn–Sham)
- **Citation:** L. Lin, J. Lu, L. Ying, W. E, "Adaptive local basis set for Kohn–Sham density functional theory in a discontinuous Galerkin framework I: Total energy calculation", J. Comput. Phys. 231(4) (2012) 2140–2154, doi:10.1016/j.jcp.2011.11.032; arXiv:1102.2520. Verified.
- **Read:** abstract and keyword lines (§3 construction).
- **What it does:** each element's basis is built from the lowest eigenfunctions of the local Hamiltonian on an extended element (element plus buffer), restricted to the element; interior-penalty DG glues them; 4–40 basis functions per atom. Problem-adapted linear spaces per element — recomputed during the self-consistent iteration, as I recall; not confirmed in the passages read.
- **Overlap:** solution-adapted, non-polynomial, per-element DG bases with interior-penalty coupling — the prototype of "data/problem-dependent basis as DG enrichment".
- **Difference:** linear; basis from local eigenproblems of the same operator, not a trained network; eigenvalue problem, not advection.
- **Related:** Part II (Zhang, Lin, Hu, Yang, Pask), J. Comput. Phys. 335 (2017) 426–443, doi:10.1016/j.jcp.2016.12.052 (metadata only).
- **Code:** not stated in the passages read.
```bibtex
@article{Lin2012ALB, author={Lin, Lin and Lu, Jianfeng and Ying, Lexing and E, Weinan}, title={Adaptive local basis set for {Kohn--Sham} density functional theory in a discontinuous {Galerkin} framework {I}: Total energy calculation}, journal={Journal of Computational Physics}, volume={231}, number={4}, pages={2140--2154}, year={2012}, doi={10.1016/j.jcp.2011.11.032}, eprint={1102.2520}, archivePrefix={arXiv}}
```

### F3. Other classical precedents (metadata verified via Crossref; not read)
- **Miller & Miller**, "Moving Finite Elements. I", SIAM J. Numer. Anal. 18(6) (1981) 1019–1032, doi:10.1137/0718070; **Miller**, "Moving Finite Elements. II", ibid. 1033–1057, doi:10.1137/0718071. From prior knowledge: piecewise-linear elements whose nodal positions are unknowns, so the representation is nonlinear in its unknowns; nodal amplitudes and positions evolve by minimising the L² norm of the PDE residual over their time derivatives, which is a tangent-space projection; designed for steep fronts such as Burgers; needs regularisation when the tangent basis degenerates. **A referee can argue our tangent projection on a nonlinear local parametrisation is a learned-manifold descendant of MFE; we should cite it and note the shared degeneracy issue.** Difference: geometric, continuous, global coupled system; not learned.
- **Antonietti, Pacciarini, Quarteroni**, "A discontinuous Galerkin reduced basis element method for elliptic problems", ESAIM: M2AN 50(2) (2016) 337–360, doi:10.1051/m2an/2015045. From prior knowledge: snapshot-trained local reduced bases per subdomain glued by DG interface terms; linear, elliptic.
- **Wang, Guzmán, Shu**, "The Multiscale Discontinuous Galerkin Method for Solving a Class of Second Order Elliptic Problems with Rough Coefficients", Int. J. Numer. Anal. Model. 8(1) (2011) 28–47, doi:10.4208/ijnam.v8.n1.p28. Operator-adapted non-polynomial multiscale DG basis; linear, elliptic.
- **Romor, Torlo, Rozza**, "Friedrichs' systems discretized with the DGM: domain decomposable model order reduction and Graph Neural Networks approximating vanishing viscosity solutions", J. Comput. Phys. 531 (2025) 113915, doi:10.1016/j.jcp.2025.113915; arXiv:2308.03378. Abstract read: "the DGM offers a natural formulation of DD-ROMs, in particular regarding interface penalties"; linear local ROMs; stationary.
```bibtex
@article{MillerMiller1981MFE1, author={Miller, Keith and Miller, Robert N.}, title={Moving Finite Elements. {I}}, journal={SIAM Journal on Numerical Analysis}, volume={18}, number={6}, pages={1019--1032}, year={1981}, doi={10.1137/0718070}}
@article{Miller1981MFE2, author={Miller, Keith}, title={Moving Finite Elements. {II}}, journal={SIAM Journal on Numerical Analysis}, volume={18}, number={6}, pages={1033--1057}, year={1981}, doi={10.1137/0718071}}
@article{Antonietti2016DGRBE, author={Antonietti, Paola F. and Pacciarini, Paolo and Quarteroni, Alfio}, title={A discontinuous {Galerkin} reduced basis element method for elliptic problems}, journal={ESAIM: Mathematical Modelling and Numerical Analysis}, volume={50}, number={2}, pages={337--360}, year={2016}, doi={10.1051/m2an/2015045}}
@article{WangGuzmanShu2011MsDG, author={Wang, W. and Guzm{\'a}n, J. and Shu, C.-W.}, title={The Multiscale Discontinuous {Galerkin} Method for Solving a Class of Second Order Elliptic Problems with Rough Coefficients}, journal={International Journal of Numerical Analysis and Modeling}, volume={8}, number={1}, pages={28--47}, year={2011}, doi={10.4208/ijnam.v8.n1.p28}}
@article{Romor2025Friedrichs, author={Romor, Francesco and Torlo, Davide and Rozza, Gianluigi}, title={Friedrichs' systems discretized with the {DGM}: domain decomposable model order reduction and Graph Neural Networks approximating vanishing viscosity solutions}, journal={Journal of Computational Physics}, volume={531}, pages={113915}, year={2025}, doi={10.1016/j.jcp.2025.113915}, eprint={2308.03378}, archivePrefix={arXiv}}
```

---

## G. Front enrichment, shock fitting and tracking (item 6, classical)

All of these align or enrich for a discontinuity geometrically. None learns a sub-cell profile, none is conditioned on viscosity or cell size, and all solve coupled optimisation problems. Read: abstracts only, unless noted.

- **Zahr & Persson**, "An optimization-based approach for high-order accurate discretization of conservation laws with discontinuous solutions", J. Comput. Phys. 365 (2018) 105–134, doi:10.1016/j.jcp.2018.03.029; arXiv:1712.03445. Verified; title page only read here. From prior knowledge: implicit shock tracking — mesh nodes and DG solution solved together so faces align with shocks.
- **Shi, Persson, Zahr**, "Implicit shock tracking for unsteady flows by the method of lines", J. Comput. Phys. 454 (2022) 110906, doi:10.1016/j.jcp.2021.110906; arXiv:2101.08913. Verified. Abstract: "produces a feature-aligned mesh and solution at each Runge-Kutta stage of each timestep", with a "Rankine-Hugoniot based prediction of the shock location".
- **Corrigan, Kercher, Kessler**, "A moving discontinuous Galerkin finite element method for flows with interfaces", Int. J. Numer. Methods Fluids 89(9) (2019) 362–406, doi:10.1002/fld.4697 (Crossref lists online publication Dec 2018). Metadata only.
- **Kercher, Corrigan, Kessler**, "The moving discontinuous Galerkin finite element method with interface condition enforcement for compressible viscous flows", Int. J. Numer. Methods Fluids 93(5) (2021) 1490–1519, doi:10.1002/fld.4939; arXiv:2002.12740. Metadata and title page only. From prior knowledge: MDG-ICE treats grid geometry as a variable and enforces interface conditions weakly; the viscous extension resolves viscous layers by anisotropic grid motion — the nearest classical competitor for viscous Burgers-type fronts.
- **Vandergrift & Kummer**, "An extended discontinuous Galerkin shock tracking method", Int. J. Numer. Methods Fluids 96(8) (2024) 1384–1414, doi:10.1002/fld.5293; arXiv:2311.16699. Verified. Abstract: fits "the zero iso-contour of a level set function to the discontinuities" in an XDG (cut-cell enriched) space by constrained optimisation; 2D steady examples. Code: BoSSS, https://github.com/FDYdarmstadt/BoSSS (licence NOASSERTION).
- **Beck, Zeifang, Schwarz, Flad**, "A neural network based shock detection and localization approach for discontinuous Galerkin methods", J. Comput. Phys. 423 (2020) 109824, doi:10.1016/j.jcp.2020.109824; arXiv:2001.08201. Verified; abstract and keyword lines read. A network trained on analytical data locates the shock inside an element; a search snippet reports the authors state localisation could "guide h/p/r-refinement methods, artificial viscosity based approaches, enriched basis functions or other methods". That is, a learned sub-cell front enrichment was flagged as future work in 2020, but not done there.
```bibtex
@article{ZahrPersson2018, author={Zahr, M. J. and Persson, P.-O.}, title={An optimization-based approach for high-order accurate discretization of conservation laws with discontinuous solutions}, journal={Journal of Computational Physics}, volume={365}, pages={105--134}, year={2018}, doi={10.1016/j.jcp.2018.03.029}, eprint={1712.03445}, archivePrefix={arXiv}}
@article{ShiPerssonZahr2022, author={Shi, A. and Persson, P.-O. and Zahr, M. J.}, title={Implicit shock tracking for unsteady flows by the method of lines}, journal={Journal of Computational Physics}, volume={454}, pages={110906}, year={2022}, doi={10.1016/j.jcp.2021.110906}, eprint={2101.08913}, archivePrefix={arXiv}}
@article{Corrigan2019MDG, author={Corrigan, Andrew and Kercher, Andrew D. and Kessler, David A.}, title={A moving discontinuous {Galerkin} finite element method for flows with interfaces}, journal={International Journal for Numerical Methods in Fluids}, volume={89}, number={9}, pages={362--406}, year={2019}, doi={10.1002/fld.4697}}
@article{Kercher2021MDGICEviscous, author={Kercher, Andrew D. and Corrigan, Andrew and Kessler, David A.}, title={The moving discontinuous {Galerkin} finite element method with interface condition enforcement for compressible viscous flows}, journal={International Journal for Numerical Methods in Fluids}, volume={93}, number={5}, pages={1490--1519}, year={2021}, doi={10.1002/fld.4939}, eprint={2002.12740}, archivePrefix={arXiv}}
@article{VandergriftKummer2024XDG, author={Vandergrift, Jakob and Kummer, Florian}, title={An extended discontinuous {Galerkin} shock tracking method}, journal={International Journal for Numerical Methods in Fluids}, volume={96}, number={8}, pages={1384--1414}, year={2024}, doi={10.1002/fld.5293}, eprint={2311.16699}, archivePrefix={arXiv}}
@article{Beck2020ShockLoc, author={Beck, Andrea D. and Zeifang, Jonas and Schwarz, Anna and Flad, David G.}, title={A neural network based shock detection and localization approach for discontinuous {Galerkin} methods}, journal={Journal of Computational Physics}, volume={423}, pages={109824}, year={2020}, doi={10.1016/j.jcp.2020.109824}, eprint={2001.08201}, archivePrefix={arXiv}}
```

---

## H. Learned discretisations and learned closures, indicators and viscosity in DG (item 5)

### H1. Learned discretisations (finite-volume/finite-difference)
- **Bar-Sinai, Hoyer, Hickey, Brenner**, "Learning data-driven discretizations for partial differential equations", PNAS 116(31) (2019) 15344–15349, doi:10.1073/pnas.1814058116; arXiv:1808.04930. Verified. Read: abstract and keyword lines. A network, trained offline on high-resolution data, outputs local state-dependent stencil coefficients for derivative and flux reconstruction in a conservative finite-volume method of lines; "resolutions 4-8x coarser"; 1D Burgers (forced), KdV, Kuramoto–Sivashinsky. Code: https://github.com/google/data-driven-discretization-1d (Apache-2.0).
- **Zhuang, Kochkov, Bar-Sinai, Brenner, Hoyer**, "Learned discretizations for passive scalar advection in a two-dimensional turbulent flow", Phys. Rev. Fluids 6 (2021) 064605, doi:10.1103/PhysRevFluids.6.064605; arXiv:2004.05477. Verified. Read: abstract lines. Code: https://github.com/google-research/data-driven-pdes (stated in the paper; the GitHub API reports the repository has moved).
- **Kochkov, Smith, Alieva, Wang, Brenner, Hoyer**, "Machine learning–accelerated computational fluid dynamics", PNAS 118(21) (2021) e2101784118, doi:10.1073/pnas.2101784118; arXiv:2102.01010. Verified. Read: abstract lines. Learned interpolation and correction inside a finite-volume Navier–Stokes solver; "generalizes to forcing functions and Reynolds numbers outside of the flows where it is trained". Code: https://github.com/google/jax-cfd (Apache-2.0), from memory; the repository exists.
- **Overlap:** the same philosophy — a small shared network, trained offline on patches of resolved solutions, provides the sub-grid reconstruction inside a conservative solver and generalises to unseen initial conditions. Bar-Sinai is the conceptual ancestor of a patch-trained decoder.
- **Difference:** the network outputs stencil weights or interpolants on a fixed uniform grid; cell unknowns are still cell averages (linear); no per-cell latent, no trial manifold, no tangent projection, no adaptivity, no DG.
```bibtex
@article{BarSinai2019, author={Bar-Sinai, Yohai and Hoyer, Stephan and Hickey, Jason and Brenner, Michael P.}, title={Learning data-driven discretizations for partial differential equations}, journal={Proceedings of the National Academy of Sciences}, volume={116}, number={31}, pages={15344--15349}, year={2019}, doi={10.1073/pnas.1814058116}, eprint={1808.04930}, archivePrefix={arXiv}}
@article{Zhuang2021, author={Zhuang, Jiawei and Kochkov, Dmitrii and Bar-Sinai, Yohai and Brenner, Michael P. and Hoyer, Stephan}, title={Learned discretizations for passive scalar advection in a two-dimensional turbulent flow}, journal={Physical Review Fluids}, volume={6}, number={6}, pages={064605}, year={2021}, doi={10.1103/PhysRevFluids.6.064605}, eprint={2004.05477}, archivePrefix={arXiv}}
@article{Kochkov2021, author={Kochkov, Dmitrii and Smith, Jamie A. and Alieva, Ayya and Wang, Qing and Brenner, Michael P. and Hoyer, Stephan}, title={Machine learning--accelerated computational fluid dynamics}, journal={Proceedings of the National Academy of Sciences}, volume={118}, number={21}, pages={e2101784118}, year={2021}, doi={10.1073/pnas.2101784118}, eprint={2102.01010}, archivePrefix={arXiv}}
```

### H2. Low-order DG with a learned corrective forcing
- **de Lara & Ferrer**, "Accelerating high order discontinuous Galerkin solvers using neural networks: 1D Burgers' equation", Comput. Fluids 235 (2022) 105274, doi:10.1016/j.compfluid.2021.105274. Metadata verified; not read.
- **Manrique de Lara & Ferrer**, "Accelerating high order discontinuous Galerkin solvers using neural networks: 3D compressible Navier-Stokes equations", J. Comput. Phys. 489 (2023) 112253, doi:10.1016/j.jcp.2023.112253; arXiv:2207.11571. Verified; abstract read. "We include a corrective forcing to a low polynomial order simulation … obtained by training a deep fully connected neural network, using a high polynomial order simulation but only for a short time frame." Taylor–Green vortex at Re 30, 200, 1600. Stated limitation: "it is not useful to train a corrective forcing using a different flow condition".
- **Wang, Mariño, Ferrer**, "Accelerating high-order energy-stable discontinuous Galerkin solver using auto-differentiation and neural networks", Chinese J. Aeronaut. 39(11) (2026) 104285, doi:10.1016/j.cja.2026.104285; arXiv:2512.09128. Verified; abstract read. Differentiable DG solver with solver-in-the-loop training; 1D viscous Burgers and 2D decaying turbulence; a search snippet reports "a P2 simulation corrected using a NN-correction achieves the accuracy of a P4 solution with eight times reduction in computational cost".
- **Kang & Constantinescu**, "Learning subgrid-scale models with neural ordinary differential equations", Comput. Fluids 261 (2023) 105919, doi:10.1016/j.compfluid.2023.105919; arXiv:2212.09967. Verified; abstract and keyword lines read. A neural-ODE source term learned at the continuous level so that a low-order DG solution tracks the filtered high-order one; convection–diffusion and viscous Burgers; random initial conditions used to generate training trajectories.
- **Overlap:** these are the "learned high-order DG on a coarse or low-order mesh" baselines for Burgers; same goal (high-order accuracy at low-order cost), offline data from resolved DG.
- **Difference:** the trial space stays low-order polynomial; the network is an additive right-hand-side closure with no consistency structure; generalisation across flow conditions is weak by the authors' own statement; no adaptivity.
- **Code:** none found in the PDFs.
```bibtex
@article{deLaraFerrer2022Burgers, author={de Lara, Fernando Manrique and Ferrer, Esteban}, title={Accelerating high order discontinuous {Galerkin} solvers using neural networks: {1D} {Burgers}' equation}, journal={Computers \& Fluids}, volume={235}, pages={105274}, year={2022}, doi={10.1016/j.compfluid.2021.105274}}
@article{deLaraFerrer2023NS, author={Manrique de Lara, Fernando and Ferrer, Esteban}, title={Accelerating high order discontinuous {Galerkin} solvers using neural networks: {3D} compressible {Navier--Stokes} equations}, journal={Journal of Computational Physics}, volume={489}, pages={112253}, year={2023}, doi={10.1016/j.jcp.2023.112253}, eprint={2207.11571}, archivePrefix={arXiv}}
@article{WangMarinoFerrer2026, author={Wang, Xukun and Marino, Oscar A. and Ferrer, Esteban}, title={Accelerating high-order energy-stable discontinuous {Galerkin} solver using auto-differentiation and neural networks}, journal={Chinese Journal of Aeronautics}, volume={39}, number={11}, pages={104285}, year={2026}, doi={10.1016/j.cja.2026.104285}, eprint={2512.09128}, archivePrefix={arXiv}}
@article{KangConstantinescu2023, author={Kang, Shinhoo and Constantinescu, Emil M.}, title={Learning subgrid-scale models with neural ordinary differential equations}, journal={Computers \& Fluids}, volume={261}, pages={105919}, year={2023}, doi={10.1016/j.compfluid.2023.105919}, eprint={2212.09967}, archivePrefix={arXiv}}
```

### H3. Learned turbulence closures in DG (FLEXI/Relexi)
- **Kurz, Offenhäuser, Beck**, "Deep reinforcement learning for turbulence modeling in large eddy simulations", Int. J. Heat Fluid Flow 99 (2023) 109094, doi:10.1016/j.ijheatfluidflow.2022.109094; arXiv:2206.11038. Verified; abstract-level read.
- **Beck & Kurz**, "Toward discretization-consistent closure schemes for large eddy simulation using reinforcement learning", Phys. Fluids 35(12) (2023) 125122, doi:10.1063/5.0176223; arXiv:2309.06260. Verified; abstract-level read.
- **What they do (from prior knowledge plus titles/repositories):** reinforcement learning tunes element-local closure parameters (eddy-viscosity coefficient; DG/FV blending) inside the FLEXI DG spectral-element solver.
- **Overlap:** an element-wise learned decision inside DG, using a network shared by all elements — analogous to our sensor/switch, not to the trial space.
- **Difference:** closure coefficient only.
- **Code:** https://github.com/flexi-framework/relexi (GPL-3.0), https://github.com/flexi-framework/flexi (GPL-3.0), https://github.com/flexi-framework/DRL_LES (MIT).
```bibtex
@article{Kurz2023RLLES, author={Kurz, Marius and Offenh{\"a}user, Philipp and Beck, Andrea}, title={Deep reinforcement learning for turbulence modeling in large eddy simulations}, journal={International Journal of Heat and Fluid Flow}, volume={99}, pages={109094}, year={2023}, doi={10.1016/j.ijheatfluidflow.2022.109094}, eprint={2206.11038}, archivePrefix={arXiv}}
@article{BeckKurz2023, author={Beck, Andrea and Kurz, Marius}, title={Toward discretization-consistent closure schemes for large eddy simulation using reinforcement learning}, journal={Physics of Fluids}, volume={35}, number={12}, pages={125122}, year={2023}, doi={10.1063/5.0176223}, eprint={2309.06260}, archivePrefix={arXiv}}
```

### H4. Learned troubled-cell indicators, limiters and artificial viscosity
- **Ray & Hesthaven**, "An artificial neural network as a troubled-cell indicator", J. Comput. Phys. 367 (2018) 166–191, doi:10.1016/j.jcp.2018.04.029. Metadata verified; abstract via the EPFL record: MLP "trained offline using a supervised learning strategy, and thereafter used as a black-box to identify troubled-cells" in RKDG. Also **Ray & Hesthaven**, "Detecting troubled-cells on two-dimensional unstructured grids using a neural network", J. Comput. Phys. 397 (2019) 108845, doi:10.1016/j.jcp.2019.07.043 (metadata only).
- **Discacciati, Hesthaven, Ray**, "Controlling oscillations in high-order Discontinuous Galerkin schemes using artificial viscosity tuned by neural networks", J. Comput. Phys. 409 (2020) 109304, doi:10.1016/j.jcp.2020.109304. Metadata verified; abstract via the EPFL record.
- **Abgrall & Han Veiga**, "Neural Network-Based Limiter with Transfer Learning", Commun. Appl. Math. Comput. 5 (2023) 532–572 (online 2020), doi:10.1007/s42967-020-00087-1; arXiv:1912.09274. Verified; not read beyond the title page. Code: https://github.com/hanveiga/1d-dg-nn (no licence detected).
- **Bois, Franck, Navoret, Vigon**, "An Optimal Control Deep Learning Method to Design Artificial Viscosities for Discontinuous Galerkin Schemes", J. Sci. Comput. 101 (2024) 70, doi:10.1007/s10915-024-02698-9; arXiv:2309.11795. Verified; abstract read: the viscosity network is trained by back-propagating through "several compositions of the scheme".
- **Overlap:** offline-trained, element-local networks shared by all cells inside RKDG. This is the established precedent for our sensor, and a referee will expect our switch to be compared with these.
- **Difference:** they modify stabilisation only; the trial space stays polynomial.
```bibtex
@article{RayHesthaven2018, author={Ray, Deep and Hesthaven, Jan S.}, title={An artificial neural network as a troubled-cell indicator}, journal={Journal of Computational Physics}, volume={367}, pages={166--191}, year={2018}, doi={10.1016/j.jcp.2018.04.029}}
@article{RayHesthaven2019, author={Ray, Deep and Hesthaven, Jan S.}, title={Detecting troubled-cells on two-dimensional unstructured grids using a neural network}, journal={Journal of Computational Physics}, volume={397}, pages={108845}, year={2019}, doi={10.1016/j.jcp.2019.07.043}}
@article{Discacciati2020, author={Discacciati, Niccol{\`o} and Hesthaven, Jan S. and Ray, Deep}, title={Controlling oscillations in high-order Discontinuous {Galerkin} schemes using artificial viscosity tuned by neural networks}, journal={Journal of Computational Physics}, volume={409}, pages={109304}, year={2020}, doi={10.1016/j.jcp.2020.109304}}
@article{AbgrallHanVeiga2023, author={Abgrall, R{\'e}mi and Han Veiga, Maria}, title={Neural Network-Based Limiter with Transfer Learning}, journal={Communications on Applied Mathematics and Computation}, volume={5}, number={2}, pages={532--572}, year={2023}, doi={10.1007/s42967-020-00087-1}, eprint={1912.09274}, archivePrefix={arXiv}}
@article{Bois2024, author={Bois, L{\'e}o and Franck, Emmanuel and Navoret, Laurent and Vigon, Vincent}, title={An Optimal Control Deep Learning Method to Design Artificial Viscosities for Discontinuous {Galerkin} Schemes}, journal={Journal of Scientific Computing}, volume={101}, number={3}, pages={70}, year={2024}, doi={10.1007/s10915-024-02698-9}, eprint={2309.11795}, archivePrefix={arXiv}}
```

### H5. Peripheral
- **Feng, Lv, Yuan, Xu, Liu**, "A machine learning enhanced discontinuous Galerkin method for simulating transonic airfoil flow-fields", arXiv:2411.09351 (2024). Abstract read: a zonal-POD/RBF data-driven model supplies an initial flow field that DG then refines. An initial guess, not a basis.

---

## I. Feature matrix (closest works against our method)

| Work | Local space nonlinear in unknowns | Trained offline on data | One network shared by all elements | DG/flux coupling with true PDE residual | Tangent-projection time marching | Advection-dominated, time-dependent tests | Unseen ICs | h-adaptivity |
|---|---|---|---|---|---|---|---|---|
| Ours | yes | yes | yes (plus size feature) | yes | yes | yes | yes | yes |
| Multi-EDNN (A1) | yes | no | no | yes (FR) | yes | smooth only | n/a | no |
| Franck et al. (A2) | no | offline, PINN | yes (global prior) | yes | no | near-steady | perturbations | no |
| LRNN-DG Burgers (A3) | no | no | no | yes (space-time least squares) | no | yes (ε = 0.01) | n/a | yes (static) |
| LSEM (A4) | yes | yes | yes | no (learned) | no (learned ODE) | 1D Burgers | yes | no |
| DD-NM-ROM (A5) | yes | yes | no | residual plus constraints | no (steady) | no | parameters | no |
| DGNN (C1) | yes | no | no | yes (loss) | no | not checked | n/a | not verified |
| Bar-Sinai (H1) | no | yes | yes | finite volume | no | yes | yes | no |
| MFE (F3) | yes | no | n/a | continuous FE | yes | yes | n/a | r-adaptive |

"Unseen ICs" for our method is as stated in the brief (trained on patches of training solutions); I did not evaluate it.

## J. Gaps in this survey
- **Not obtained in full text:** Yuan & Shu 2006; cPINN; XPINN; HiDeNN; de Lara & Ferrer 1D Burgers; Ray & Hesthaven; Discacciati et al.; Miller's MFE papers; Antonietti et al.; Wang–Guzmán–Shu; Corrigan et al. 2019; Actor et al. Statements about them are from abstracts, snippets or prior knowledge, as flagged.
- **Not verified:** venues for Cyr et al., POU-Nets and Geo-NeW; the CROM author list; code URLs for Kinch et al. and Shaffer et al.
- **Search coverage:** about 25 web queries. An unindexed 2026 preprint doing per-element decoder DG could exist. The closest hits repeatedly returned were Multi-EDNN, LRNN-DG, DGNN, Franck et al. and LSEM.
