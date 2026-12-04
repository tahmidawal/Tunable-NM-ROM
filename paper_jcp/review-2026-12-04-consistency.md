The main problems are **scope and qualification**: several summaries still describe all variants as mesh-independent or fully checked, while the new studies explicitly contain exceptions. The central new numerical macros agree.

Findings below are ranked by seriousness. I rechecked the sources after edits occurred during the review; corrected passages are excluded. Quotations from generated files preserve their source wording.

1. **The numerical-check claims now cover runs that explicitly did not pass—or did not undergo—those checks.**  
   Locations: `sections/02-method-additions.tex:25–26`, `sections/03-analysis.tex:162–170`, `sections/appendices.tex:150–167`.  
   Quotes: “every reduced step is iterated to a stationary point”; “Runs that failed a check are listed with the reason in \ref{app:checks} and are not used for comparisons.”  
   The harder-family study uses three or six fixed sweeps (`04-navier-stokes.tex:191`); Burgers 3D records stationarity without the other checks (`05-burgers.tex:138–139`); the Burgers head ratios include failed runs (`05-burgers.tex:147–150`). The appendix also retains the older Burgers stationarity formula despite the new per-column criterion.  
   **Replacement:** “The matched original-family Navier–Stokes study and the Burgers width study use the checks listed here; the later test-rule studies state their different stopping criteria, omitted checks and failed runs separately.”

2. **Mesh independence remains an unqualified contribution and summary-table answer.**  
   Locations: `sections/01-introduction.tex:69–73`, `tables/summary.tex:10`, `sections/imp-method.tex:100–113`.  
   Quotes: “The reduced solve involves no loop over the mesh.”; “Only input and output grow.”; “PDE in a few unknowns, at a cost that barely depends on $N$ apart / from forming the output field.”  
   The principal Burgers width and test-rule studies evaluate advection at every node. The imported method also omits mesh-dependent input projection and describes three-dimensional advection as universally tensor-based. The revised conclusion already supplies the missing tensor/quadrature qualification.  
   **Replacement:** “At fixed reduced settings, tensor and fixed-point quadrature variants avoid mesh-sized work during the solve; the all-node Burgers variants do not, and input projection and field output also grow with the mesh.”

3. **The summary table obscures both the statistic and the comparator.**  
   Locations: `tables/summary.tex:12–13`; related omission in `main.tex:59–61`.  
   Quotes: “the span error is 7.06$\times$ (development) and 6.36$\times$ (held-out) the head error”; “On the smoother Navier--Stokes family and on Burgers. The median ratio of its error to that of the head is 1.05 and 1.03”.  
   The first pair comprises **medians of paired ratios**, not universal ratios or ratios of cohort medians. The second sentence grammatically applies the head comparator to Burgers too, although Burgers is compared with its earlier span. The abstract likewise calls 1.05 and 1.03 simply “an error”.  
   **Replacements:** “With 584 tests on the original Navier–Stokes family, the median paired span/head error ratio is 7.06 on development cases and 6.36 on held-out cases.”  
   “With bank-selected tests, that ratio is 1.05 and 1.03 on two new Navier–Stokes cohorts; the Burgers comparisons instead use the earlier span as their baseline.”

4. **The harder-family headline omits its development-only and fallback-rule scope.**  
   Locations: `main.tex:63–64`, `sections/01-introduction.tex:106–108`, `tables/summary.tex:13`, `sections/08-conclusions.tex:56–58`.  
   Quote: “the head remains \numUniHardARatio{} to \numUniHardBRatio{} times more accurate.”  
   Those macros are 2.0 and 2.8, specifically **median paired ratios** on 64 development cases at \(64^3\), using widths 96 and 128 and a fallback because the original rule is unattainable. No held-out harder-family comparison was run (`04-navier-stokes.tex:184–199`).  
   **Replacement:** “On the harder family, where the rule cannot be met, the fallback span has median paired errors 2.0 and 2.8 times the head’s at widths 96 and 128 on development cases.”

5. **The abstract attributes both head/span differences to insufficient tests.**  
   Location: `main.tex:55–58`.  
   Quote: “the head was several times more accurate on Navier--Stokes and the span was better on Burgers … We find the cause in the test functions”.  
   The test-count explanation concerns the original Navier–Stokes span. The Burgers head discussion instead identifies its poorer initial fit (`05-burgers.tex:150–154`).  
   **Replacement:** “Too few tests explain most of the span’s deficit on the original Navier–Stokes family; on Burgers, the head instead starts from a much poorer fit of the initial field.”

6. **The abstract and summary overstate the negative speed result on smooth problems.**  
   Locations: `main.tex:54–55`, `tables/summary.tex:11`.  
   Quotes: “It is not faster on smoother problems”; “On smooth problems a coarse-mesh or transform solver is as fast or faster.”  
   The benchmark text reports a 1.1–1.4× advantage over the modal solver on heat 2D and a 0.63–1.65× range against coarsening solvers on original-family Navier–Stokes (`imp-benchmarks.tex:276–279`). The introduction and conclusion correctly say the advantage is “remove[d] or reduce[d]”.  
   **Replacement:** “On smoother problems, coarse-mesh and transform solvers remove or reduce the advantage; they are faster in our complete-query Navier–Stokes comparison.”

7. **A supplement caption contradicts itself about test-set selection.**  
   Location: `sections/imp-supplement.tex:436–441`.  
   Quotes: “Test cases were never used for selection and share the / development settings”; later, “the fast width was chosen on test errors”.  
   The latter agrees with the explicit disclosure in the benchmark table. The former does not. The “held-out case 7” wording at `imp-supplement.tex:732` also needs to distinguish the test-selected fast setting.  
   **Replacement:** “The table reports the tested width ladder; the fast benchmark width was selected using test errors, so its reported error is not a held-out estimate.”  
   For the figure: “Test case 7 is the worst case of the test-selected fast setting.”

8. **Supplementary-section links point into the article appendices.**  
   Location: `main.tex:106–110`.  
   Quote: `\setcounter{section}{0}` followed by `\renewcommand{\thesection}{S\arabic{section}}`.  
   Display numbering changes, but hyperlink destinations do not. The existing auxiliary file assigns S1–S7 the same destinations `appendix.A`–`appendix.G` as Appendices A–G; the build log confirms duplicate destinations. Thus references such as `app:spread` and `app:boxes` have the correct printed number but the wrong link target.  
   **Replacement instruction:** “Give supplementary sections their own hyperlink identifiers as well as their S-prefixed printed numbers.” This requires correcting the counter/link configuration; prose alone cannot repair it.

9. **The general implementation formula gives the Poisson Jacobian for every problem.**  
   Location: `sections/imp-method.tex:351–352`.  
   Quote: `Online, $J=PKG\,J_h(z)$ with the head Jacobian from forward-mode`  
   This conflicts with the general Jacobian in equation `eq:lm`, which includes the derivative of the current residual. Nonlinear advection, time-discretisation terms, row scaling and frame variables are missing.  
   **Replacement:** “For a head solve, we multiply the Jacobian of the tested residual with respect to the bank coefficients by the head Jacobian, and include the frame-shift derivatives where needed.”

10. **The heat appendix incorrectly extends the span recurrence to every heat result.**  
    Location: `sections/imp-appendix.tex:80–83`.  
    Quote: “every heat result in the paper is computed this / way.”  
    The stated recurrence is for a linear span. The tunability table includes a nonlinear heat head (`imp-supplement.tex:492`), and the method explicitly says head solves require iteration.  
    **Replacement:** “Every heat span result uses this recurrence; the heat head comparison solves the nonlinear reduced problem.”

11. **The heat appendix presents a least-squares target as an exact equality.**  
    Location: `sections/imp-appendix.tex:67–74`.  
    Quote: “which turns each step into / $P\tilde u_{n+1}=D\,P\tilde u_{n}$”.  
    The subsequent pseudoinverse recurrence generally gives a least-squares fit to that target, not equality: the target need not belong to the tested trial space.  
    **Replacement:** “Scaling makes each step a least-squares fit of the new tested field to the previous tested field multiplied by the Crank–Nicolson factors.”

12. **“Any drift” is stronger than the proposition it cites.**  
    Location: `sections/03-analysis.tex:92–93`.  
    Quote: “any drift lowers / the tested residual relative to $p$ while raising the physical error relative to $p$.”  
    Proposition `prop:onestep` concerns the **minimising** drift. An arbitrary displacement within the span can increase both errors.  
    **Replacement:** “The minimising drift cannot increase the tested residual and, when nonzero, increases the physical error relative to the projection.”

13. **The appendix says backward Euler never evaluates advection at the initial state, despite initial-state evaluations elsewhere.**  
    Location: `sections/imp-appendix.tex:188–191`.  
    Quote: “Backward Euler never evaluates advection at the / initial state.”  
    The solver starts from previous coefficients, and the reused-factorisation method explicitly assembles its residual Jacobian at the initial state (`imp-appendix.tex:108–110, 118–120`). The quadrature-check exclusion is therefore not an absence of initial-state evaluations.  
    **Replacement:** “The quadrature check covers evolved states only; we removed the initial state after observing failures there, although solver setup and initial guesses can still evaluate it.”

14. **The benchmark solver-policy summary misses the two-sweep fast Navier–Stokes settings.**  
    Locations: `sections/02-method-additions.tex:24–25`, `sections/imp-appendix.tex:157–159, 211–212`.  
    Quotes: “three Gauss--Newton sweeps per step for Navier--Stokes”; “Navier--Stokes takes a fixed three Gauss--Newton sweeps per / step”.  
    The benchmark settings table gives two sweeps and \(\Delta t=0.04\) for the fast span at \(32^3\) and \(64^3\), versus three sweeps at \(96^3\) (`imp-supplement.tex:75–77`).  
    **Replacement:** “The benchmark head uses three sweeps per step; the original-family fast span uses two at \(32^3\) and \(64^3\), and three at \(96^3\).”

15. **Universal row-scaling descriptions conflict with the new unscaled span variant.**  
    Locations: `sections/imp-method.tex:202–204`, `sections/imp-appendix.tex:8–10`; also the unqualified Navier–Stokes variant description at `02-method-additions.tex:86–88`.  
    Quotes: “each / row of $PR$ is also scaled by a fixed factor”; “every PDE scales the / tested residual $PR$”.  
    The compressed test-rule variant expressly omits scaling (`02-method-additions.tex:161–162`).  
    **Replacement:** “The benchmark and original matched variants use the stated row scaling; the compressed Navier–Stokes test-rule variant uses an unscaled residual.”

16. **The conclusion’s description of what each study changes predates the new studies.**  
    Location: `sections/08-conclusions.tex:3–6`.  
    Quote: “The Navier--Stokes study changes only the trial set”; “The held-out Burgers comparison changes both / together”.  
    The Navier–Stokes test-rule study changes tests, scaling and compression. The new held-out Burgers rule comparison changes tests at fixed width.  
    **Replacement:** “The original matched Navier–Stokes comparison changes the trial set, the Burgers width comparison changes width and tests, and the later studies test bank-selected test counts at fixed full width.”

17. **The manuscript says the controlled studies use only coordinate-network banks.**  
    Locations: `sections/01-introduction.tex:37–38`, `sections/02-method-additions.tex:73–75`, `sections/appendices.tex:3–5`.  
    Quote: “The controlled studies / of this paper use coordinate-network banks.”  
    The harder-family follow-up uses POD banks. The setup table also omits that follow-up and the added Burgers 3D rule study, despite claiming to list the controlled studies.  
    **Replacement:** “The original-family matched studies use coordinate-network banks; the harder Navier–Stokes follow-up uses POD banks, and the test-rule study also includes the benchmark Burgers 3D bank.”

18. **The Burgers scope paragraph still describes the entire section as two-dimensional.**  
    Locations: `sections/05-burgers.tex:158–160` and `:134`.  
    Quote: “These runs evaluate advection at all $255^2$ interior nodes”.  
    The section now includes a three-dimensional run. Moreover, that run is labelled \(65^3\) points while its benchmark is labelled \(64^3\), without explaining the counting convention.  
    **Replacement:** “The two-dimensional runs evaluate advection at all \(255^2\) interior nodes; the three-dimensional rule study also uses all-node evaluation and reports its mesh size separately.”  
    The \(65^3\)/\(64^3\) descriptions should explicitly state whether they count nodes, interior nodes or intervals.

19. **The benchmark limitations incorrectly say Navier–Stokes covers only one harder family.**  
    Location: `sections/imp-benchmarks.tex:437–439`.  
    Quote: “The / Navier--Stokes results cover one harder family and one horizon”.  
    The same benchmark section includes the original family, and the new result depends on distinguishing the two.  
    **Replacement:** “The Navier–Stokes results cover the original family and one harder family, both over a horizon of 0.2.”

20. **The harder-family figure caption attributes the difference to the head more strongly than its surrounding text permits.**  
    Location: `sections/imp-benchmarks.tex:165–171`.  
    Quote: “The nonlinear head changes the dynamics within the same bank.”  
    The preceding paragraph says the comparison does not isolate trial-set effects because numerical settings differ. The caption also omits “harder”.  
    **Replacement:** “Head and span results on the harder Navier–Stokes family at separately selected benchmark settings; these comparisons do not isolate the effect of the trial set.”

21. **The original-family span error differs between two tables without a configuration distinction.**  
    Locations: `sections/imp-supplement.tex:529–531, 550–552`; compare `sections/imp-benchmarks.tex:254–257`.  
    Quote: `Navier--Stokes 3D} & $32^3$ & 0.21 & 3.24`  
    The historical operator table gives 3.24% at both \(32^3\) and \(64^3\); the benchmark gives 3.06% at those meshes. Both identify the span as width 16. Different historical step/sweep settings could explain this, but are not stated there.  
    **Replacement:** “For the fast width-16 benchmark span, the worst errors are 3.06%, 3.06% and 3.24% at \(32^3\), \(64^3\) and \(96^3\), respectively.”  
    If the historical values are retained, name their different configuration instead.

22. **The minimum error for the same seven FNO/U-Net runs changes.**  
    Location: `sections/imp-appendix.tex:771`; compare `:628–630` and `sections/imp-benchmarks.tex:344–346`.  
    Quote: `FNO, U-Net (seven runs) & 4,608 & --- & 0.43--0.51`  
    The seven individually listed runs have a minimum of 0.44%, not 0.43%.  
    **Replacement:** “The seven FNO and U-Net runs listed in the matched-data table have worst-case test errors ranging from 0.44% to 0.51%.”

23. **The cylinder out-of-band error is compressed into a number that does not cover both Reynolds numbers.**  
    Location: `sections/imp-benchmarks.tex:212–214`; compare `sections/imp-appendix.tex:565`.  
    Quote: `($1.2{\times}10^{-2}$ against / $10^{-2}$)`  
    The table gives \(1.2\times10^{-2}\) at Re 80 and \(1.3\times10^{-2}\) at Re 120.  
    **Replacement:** “At Reynolds numbers 80 and 120, width 32 meets five and four targets, with velocity errors of \(1.2\times10^{-2}\) and \(1.3\times10^{-2}\), respectively.”

24. **The Poisson 3D configuration table gives the wrong tolerance for the largest mesh.**  
    Location: `sections/imp-appendix.tex:293`; compare `sections/imp-supplement.tex:64–67`.  
    Quote: `CG, rtol $10^{-2}$, no preconditioner`  
    The detailed settings table reports \(3\times10^{-2}\) at \(256^3\).  
    **Replacement:** “The named Poisson 3D comparator uses unpreconditioned CG with relative tolerance \(10^{-2}\) through \(128^3\), and \(3\times10^{-2}\) at \(256^3\).”

25. **Repeated timing values need explicit run or timing-boundary labels.**  
    Locations:
    - `imp-benchmarks.tex:337` versus `imp-appendix.tex:762`: the original Burgers width-384 LM query is **45.2 versus 45.4 ms** on the stated 64 test cases.
    - `imp-supplement.tex:77` versus `:467–469`: the \(96^3\) width-16 Navier–Stokes span is **8.83 versus 9.2 ms**, and its 70-step comparator is **126.78 versus 123 ms**.
    - `imp-supplement.tex:399–400` versus `:411`: “0.73\,ms with the / unmodified driver on the H200” versus **1.335 ms** in the “Original” column.
    
    These may be legitimate repeated measurements, but the manuscript does not identify the distinction sufficiently to reconcile them.  
    **Replacement:** “This table reports a separate timing run; its run identifier, query boundaries and hardware are stated here, and its times should not be substituted for those of the benchmark table.”  
    Where these are intended to be the same measurement, use one value consistently instead.

26. **“Training trajectories” sometimes counts validation trajectories too.**  
    Locations: `sections/imp-benchmarks.tex:327, 335–346`, `sections/imp-appendix.tex:606–607, 726–728, 760–769`.  
    Quotes: “the 4,608 trajectories our head uses”; “4,352 training trajectories”; “4,608 with the 256 / validation trajectories”.  
    The shared pool and the fitting subset are labelled interchangeably, including in columns titled “Training trajectories”.  
    **Replacement:** “The shared pool contains 4,352 training trajectories and 256 validation trajectories, for 4,608 trajectories in total.”  
    Use “training/validation pool” for columns containing 4,608.

27. **A cohort called “validation” is explicitly said never to have been used for validation choices.**  
    Locations: `sections/imp-benchmarks.tex:36`, `sections/imp-supplement.tex:189, 563–564`.  
    Quote: “32 validation cases (never used for any choice)”.  
    Elsewhere validation means data used to select configurations. This makes the cohort’s role ambiguous.  
    **Replacement:** “At \(256^2\) and \(512^2\), this comparison uses 32 separate evaluation cases that were not used to choose settings.”

28. **The diagram feeds unchanged head coefficients into a bank labelled as ordered.**  
    Location: `sections/imp-method.tex:47–60`; compare `:155–168`.  
    Quote: `ordered spatial bank\\$\bank_{x,:}=\bcmask(x)\,g_\phi(x)\T$`  
    The equations distinguish \(G h(z)\) from \(\widehat G_{R'}c\), with \(\widehat G=GT\). If the diagram uses the ordered bank for the head, the coefficients require the corresponding inverse transformation.  
    **Replacement:** “The head uses the original bank with its learned coefficients; the span uses the ordered bank with free coefficients.”  
    Alternatively, label the head’s ordered-bank coefficients as transformed coefficients.

29. **Head rows use \(R'\) for full bank width despite the stated notation convention.**  
    Locations: `sections/imp-supplement.tex:453, 472, 492`; compare `sections/02-method-additions.tex:65–66`.  
    Quotes include `Head, $k{=}32$, $R'{=}512$` and `Head, $k{=}8$, $R'{=}128$`.  
    The convention defines \(R\) as full bank width and \(R'\) as the retained span-prefix width.  
    **Replacement:** “Head rows report latent dimension \(k\) and full bank width \(R\); span rows report retained width \(R'\).”

30. **Several cross-references and coverage promises still reflect the old document organisation.**  
    Locations and quotations:
    - `sections/imp-appendix.tex:205–206`: “The Poisson, L-shape and heat / settings of Table~\ref{tab:headline}”. Box Poisson and heat are now in `tab:boxes`.
    - `sections/imp-supplement.tex:4–7, 20–21, 33–39, 547–549`: references to `tab:headline` include box-problem rows or heat cohorts that are no longer in that table.
    - `sections/imp-supplement.tex:570–571`: “Every latent size and the memory use are in / Tables~\ref{tab:nmrom-baselines-appx} and~\ref{tab:ops1024}.” The latter table has no memory column.
    
    **Replacements:** “The original benchmark settings are split between the main benchmark table and the box-problem table.”  
    “The supporting tables report reduced dimensions; memory use is reported only for the \(256^2\) and \(512^2\) comparisons.”

31. **Appendix claims of complete coverage are no longer true.**  
    Locations: `sections/imp-appendix.tex:225–226, 378–379, 711`.  
    Quotes: “every frozen model”; “Navier--Stokes banks are POD bases (no loss)”; “every Burgers 2D setting evaluated with these changes”.  
    The training table does not cover all later coordinate-network/POD variants; the Navier–Stokes bank statement excludes the coordinate-network studies; the reused-factorisation table omits several original-bank widths mentioned in its prose.  
    **Replacements:** “These tables describe the original benchmark checkpoints; later model configurations are described with their studies.”  
    “The Navier–Stokes entries in this table use POD banks.”  
    “The Burgers table lists selected settings from the reused-factorisation and refitting studies.”

32. **The introduction’s two-part roadmap assigns new method material to both parts.**  
    Location: `sections/01-introduction.tex:49–60`.  
    Quotes: “The first (\S\S\ref{sec:method}--\ref{sec:results})”; “The second part is new. It makes the solver and residual-evaluation variants explicit”.  
    The first range includes all of the methodology section, including the new subsections subsequently assigned to the second part.  
    **Replacement:** “The earlier account comprises the original method and benchmark comparisons; the additions are the clarified solver variants, bank-based test rule, mesh study, analysis and controlled comparisons.”

33. **The title and keywords underrepresent the now-central linear-span result.**  
    Locations: `main.tex:27–28, 68–69, 113–114`; related framing at `sections/01-introduction.tex:28`.  
    Quotes: “Tunable nonlinear-manifold reduced-order models”; “nonlinear manifold”.  
    This is a framing mismatch, not a numerical contradiction: the paper now concludes that the linear span suffices on several principal problems, with the head retained for the harder family.  
    **Replacement title:** “Tunable reduced-order models with learned spatial banks: approximation, weak-residual dynamics and computational cost.”  
    **Replacement opening:** “We study reduced-order models built from a spatial bank, using either free coefficients or a nonlinear head.”  
    Add “reduced basis” and “test-space selection” to the keywords; “nonlinear manifold” can remain for the head variant.

34. **One explicit correction notice remains from the imported account.**  
    Location: `sections/imp-appendix.tex:198`.  
    Quote: `Correction: the Burgers rows of Table~\ref{tab:headline} do \emph{not} use a fitted rule.`  
    This reads as a correction to an earlier manuscript rather than a description of the present method, and “Burgers rows” wrongly includes the tensor-based 3D rows.  
    **Replacement:** “The Burgers 2D rows of the benchmark table use a fixed uniform interior lattice with equal weights, without fitting.”

I read `main.tex`, all 14 section files, all seven table files, `numbers.tex`, the preamble and bibliography, and checked the existing auxiliary file and build log. All **287 number-macro uses** and **451 cross-reference uses** resolve. The new 1.05/1.03 and 2.0/2.8 values agree across their repeated uses; the differing 7.06, 6.36, 6.3 and 5.8 ratios describe different cohorts. Apart from the correction notice above, I found no inappropriate rendered conference/rebuttal wording; the conference-overlap statement is intentional.

No files were changed or created, and no compilation, git writes, GPU jobs or cluster jobs were run.