"""Import the benchmark material of the conference paper into the JCP manuscript.

Reads iclr-source/main.tex (verbatim copy of the ICLR rebuttal source, see iclr-source/PROVENANCE.txt)
and writes sections/imp-*.tex.  The text and every number in the imported files come from that source;
this script only removes revision markup, adapts a fixed list of conference-specific phrases, and fails
if any of them is not found.  Do not edit sections/imp-*.tex by hand: change this script instead.

Run:  python3 paper_jcp/import_iclr.py
"""
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SRC = (HERE / "iclr-source/main.tex").read_text().split("\n")


def lines(a, b):
    """1-based inclusive line range."""
    return "\n".join(SRC[a - 1:b])


def find(prefix, start=1):
    for i in range(start - 1, len(SRC)):
        if SRC[i].startswith(prefix):
            return i + 1
    raise KeyError(prefix)


def unwrap(text, macro):
    """Replace \\macro{...} by its argument, with brace matching."""
    out, i, key = [], 0, "\\" + macro + "{"
    while True:
        j = text.find(key, i)
        if j < 0:
            out.append(text[i:])
            return "".join(out)
        out.append(text[i:j])
        k, depth = j + len(key), 1
        while depth:
            c = text[k]
            if c == "\\":
                k += 2
                continue
            depth += (c == "{") - (c == "}")
            k += 1
        out.append(unwrap(text[j + len(key):k - 1], macro))
        i = k


def clean(text):
    text = unwrap(text, "rev")
    for junk in ("\\begin{revblock}\n", "\\end{revblock}\n", "\\begin{revblock}", "\\end{revblock}",
                 "\\color{blue}\n", "\\color{blue}", "\\restoredisplays\n"):
        text = text.replace(junk, "")
    return text


SUBS = [  # (old, new, expected count)
    # two figures are redrawn by make_figures.py from the same records, in the style of the other figures
    ("\\includegraphics[width=\\linewidth]{figs/F8_ns_head_span.pdf}", "\\includegraphics[width=\\linewidth]{fig-bench-ns-hard}", 1),
    ("\\includegraphics[width=0.8\\linewidth]{figs/F1_tunability.pdf}", "\\includegraphics[width=\\linewidth]{fig-bench-tunability}", 1),
    ("Blue: span along its width ladder $R'$; orange: head; grey diamonds: the\nnamed full-order solver along its own ladder; violet: transform or\npseudo-spectral solvers.",
     "Orange: span along its width ladder $R'$; blue: head; grey diamonds: the\nnamed full-order solver along its own ladder; violet: transform or\npseudo-spectral solvers (dotted line: time of an exact transform solve).", 1),
    ("Left: worst-case cohort error, median and range across three independently\ntrained models. Right: speedup",
     "(a) Worst-case cohort error, median and range across three independently\ntrained models. (b) Speedup", 1),
    ("timing gate at every mesh; dashed line: equal cost.", "timing gate at every mesh; horizontal line: equal cost.", 1),
    # conference-specific wording, and two displays too wide for this text block
    ("  \\tilde u(z) = \\mathcal D(z) = G\\,h(z),\n  \\qquad\n  G_{x,:} = \\mu(x)\\,g_\\phi(x)\\T,\n  \\qquad\n  \\mu(x) = 16\\,x_1(1-x_1)\\,x_2(1-x_2).",
     "  \\begin{gathered}\n  \\tilde u(z) = \\mathcal D(z) = G\\,h(z),\n  \\qquad\n  G_{x,:} = \\mu(x)\\,g_\\phi(x)\\T,\\\\\n  \\mu(x) = 16\\,x_1(1-x_1)\\,x_2(1-x_2).\n  \\end{gathered}", 1),
    ("  \\bank_{x,r}=\\bcmask(x)\\,g_{\\phi,r}(x),\n  \\qquad\n  g_\\phi(x)=\\mathrm{MLP}_\\phi\\big(\\gamma(x)\\big),\n  \\quad\n  \\gamma(x)=",
     "  \\begin{gathered}\n  \\bank_{x,r}=\\bcmask(x)\\,g_{\\phi,r}(x),\n  \\qquad\n  g_\\phi(x)=\\mathrm{MLP}_\\phi\\big(\\gamma(x)\\big),\\\\\n  \\gamma(x)=", 1),
    ("\\big[\\cos(2\\pi\\Omega x),\\;\\sin(2\\pi\\Omega x)\\big],\n", "\\big[\\cos(2\\pi\\Omega x),\\;\\sin(2\\pi\\Omega x)\\big],\n  \\end{gathered}\n", 1),
    ("% Redrawn for the revision: (a) offline training, (b) online inference.\n", "", 1),
    ("\\caption{NM-ROM, redrawn with the two stages separated.", "\\caption{The model.", 1),
    ("the submission's problems:", "the original problems:", 1),
    ("\\caption{The submission's benchmarks,", "\\caption{The original benchmarks,", 1),
    ("faster in 27 of the 30 cells of the submission's Table~1 (which include",
     "faster in 27 of the 30 cells of the original benchmark table (which include", 1),
    ("The 128-trajectory rows rerun the submission's data budget.",
     "The 128-trajectory rows use the smaller data budget of our first comparison.", 1),
    ("This replaces the submission's operator claim, which\nrested on 128 training trajectories (old comparison in\nTable~\\ref{tab:operators}, whose heat rows, trained for only 6--7 epochs,\nsupport no claim).",
     "An earlier comparison used 128 training trajectories\n(Table~\\ref{tab:operators}; its heat rows, trained for only 6--7 epochs,\nsupport no claim).", 1),
    ("gives the submission's rows with the fast setting", "gives the original rows with the fast setting", 1),
    ("submission's named iterative solver", "originally named iterative solver", 1),
    (" (the submission labelled it ``EQ'')", "", 1),
    ("the submission's FNO architecture", "the original FNO architecture", 1),
    ("grey solid: the submission's named solver;", "grey solid: the originally named solver;", 1),
    ("the submission's frozen bank", "the original frozen bank", 1),
    ("For the 30 cells of the submission's Table~1:", "For the 30 cells of the original benchmark table:", 1),
    ("speedup of the fast setting over the submission's named solver", "speedup of the fast setting over the originally named solver", 1),
    ("grey solid: the submission's solver;", "grey solid: the originally named solver;", 1),
]


GENERIC = [  # conference wording that recurs: "the submission" is the first version of the model and its solve
    ("faster in 27 of the 30 cells of the submission's Table~1;", "faster in 27 of the 30 cells of the original benchmark table;"),
    ("solve 5.6--10$\\times$ faster than the submission's at equal median", "solve 5.6--10$\\times$ faster than the standard solve at equal median"),
    ("This replaces the submission's operator claim, which\nrested on 128 training trajectories (old comparison in\nTable~\\ref{tab:operators}, whose heat rows, trained for only 6--7 epochs,\nsupport no claim).",
     "An earlier comparison used 128 training trajectories\n(Table~\\ref{tab:operators}; its heat FNO rows, trained for only 6--7 epochs,\nsupport no claim)."),
    ("gives every Burgers 2D setting evaluated after the\nsubmission, at", "gives every Burgers 2D setting evaluated with these changes, at"),
    ("Sub.: the submission's solve;", "LM: the Levenberg--Marquardt solve of \\eqref{eq:lm};"),
    ("& sub., ", "& LM, "), ("& sub. &", "& LM &"),
    ("\\emph{Submission}: the submission's query path", "\\emph{Original}: the original query path"),
    ("Problem & Mesh & Submission & Compressed & Submission & Compressed & cuDSS solve", "Problem & Mesh & Original & Compressed & Original & Compressed & cuDSS solve"),
    ("Submission, ", "Original, "),
    ("the submission's solve", "the Levenberg--Marquardt solve"),
    ("(the submission's solve:", "(the Levenberg--Marquardt solve:"),
    ("the\nsubmission's query path", "the\noriginal query path"),
    ("the submission path's", "the original path's"),
    ("the submission's own driver", "the original driver"),
    ("the submission's", "the original"), ("The submission's", "The original"), ("submission's", "original"),
]


WSUBS = [  # matched up to whitespace; each must occur exactly once (consistency with the new sections)
    # ranges in place of slash-separated lists of per-mesh values (coauthor comment, 2026-12-04)
    ("The Navier--Stokes results cover one harder family and one horizon ($T=0.2$)", "The Navier--Stokes results cover the original family and one harder family over one horizon ($T=0.2$)"),
    ("\\caption{The nonlinear head changes the dynamics within the same bank.", "\\caption{Head and span of the same bank on the harder Navier--Stokes family, at separately selected benchmark settings."),
    ("with no further time-discretisation error, and every heat result in the paper is computed this way.", "with no further time-discretisation error, and every heat result for a span is computed this\nway."),
    ("Correction: the Burgers rows of Table~\\ref{tab:headline} do \\emph{not} use a fitted rule. They use a rule that needs no fit:", "The two-dimensional Burgers rows of Table~\\ref{tab:headline} do \\emph{not} use a fitted rule. They use a rule that needs no fit:"),
    ("192: 8.3/10.1/5.9$\\times$).", "192: 5.9--10.1$\\times$ over the three meshes)."),
    ("passed the gate: 8.3/10.1/5.9$\\times$ for the fast width-192 setting at $64^3$/$96^3$/$128^3$,", "passed the gate: 5.9--10.1$\\times$ for the fast\nwidth-192 setting on the three meshes,"),
    ("fitted once replaces them on all three meshes at 0.90/1.23/1.39\\,\\% and 14.2/6.7/3.8$\\times$,",
     "fitted once replaces them on all three meshes at 0.90--1.39\\,\\% error and\n3.8--14.2$\\times$ speedup (the error rises and the speedup falls as the mesh is refined),"),
    ("head 0.63/1.65/0.94$\\times$ at $32^3$/$64^3$/$96^3$.", "head between 0.63 and 1.65$\\times$ on meshes from $32^3$ to $96^3$."),
    ("gives 2.41/2.51/2.52\\,\\% worst-case error", "gives 2.41--2.52\\,\\% worst-case error"),
    ("0.90/1.23/1.39\\,\\% on the same cohort.", "0.90--1.39\\,\\% on the same cohort."),
    ("The head is preferable when the linear span is inaccurate at affordable width, as on both Navier--Stokes families;",
     "Under these benchmark settings the head is\npreferable when the linear span is inaccurate at affordable width, as on\nboth Navier--Stokes families (with enough tests the span comes close to the head on the original\nfamily, \\S\\ref{sec:ns:rule});"),
    ("The nonlinear head is what makes this work: the linear span of the same bank is unstable, more so as the bank widens, and slower than the solver.",
     "Under these separately selected benchmark settings the head has a far lower error at the evolved\noutput times than the span of the same bank, whose error grows as the bank widens, and the span is slower than its\nmatched solver. These runs do not isolate the effect of the trial set from that of the numerical\nsettings; \\S\\ref{sec:ns} does so on the original family."),
    ("In every new experiment (\\S\\ref{sec:results:ns}--\\ref{sec:results:baselines}) the settings were frozen on development cases before the held-out cases were evaluated; tables on six development cases are labelled as such.",
     "In the experiments of \\S\\ref{sec:results:ns}, \\S\\ref{sec:results:cyl} and\n\\S\\ref{sec:results:baselines} the settings of the reduced models were fixed on development or\nvalidation data before the test cases were evaluated; exceptions are identified in the\ncaptions, and tables on six development cases are labelled as such."),
    ("originally named solver (filled)", "originally named solver (open)"),
    ("matched to its own error (open)", "matched to its own error (filled)"),
    ("For Poisson and heat this is the whole residual, so their reduced solves make no approximation beyond the trial space.",
     "For Poisson and heat this is the whole residual, so their reduced solves have no\nhyper-reduction error; the trial space, the finite set of tests and, for heat, the time\ndiscretisation remain approximations."),
    ("This is least-squares Petrov--Galerkin projection \\citep{Carlberg2011LSPG,LeeCarlberg2020} with fixed rather than state-dependent tests;",
     "This is a least-squares Petrov--Galerkin projection \\citep{Carlberg2011LSPG,LeeCarlberg2020} applied\nto $M$ fixed moments of the residual (the test vectors of the equivalent Petrov--Galerkin\ncondition still depend on the state, \\S\\ref{sec:method:conv});"),
    ("We choose $M$ with the width: $M\\ge k$ for the head and $M\\ge R'$ for the span ($M=4R'$ for Burgers).",
     "We choose $M$ with the width: $M\\ge k$ for the head and $M\\ge R'$ for the span (about $4R'$ in the\nBurgers benchmarks; the controlled studies of \\S\\ref{sec:burgers} vary this ratio)."),
    ("training band no operator meets all six (Appendix~\\ref{app:operators}).", "training band no operator meets all six (Table~\\ref{tab:cyl-ops})."),
    ("FNO, paper architecture (three seeds) & 4,608 & 0.43--0.49", "FNO, paper architecture (three seeds) & 4,608 & 0.44--0.49"),
    ("(0.43--0.51\\,\\% against 0.875\\,\\%)", "(0.44--0.51\\,\\% against 0.875\\,\\%)"),
    ("On these problems the transform and pseudo-spectral solvers are faster at equal error, which the figure shows.",
     "Transform and pseudo-spectral solvers are shown for Poisson, heat and Burgers; the\nNavier--Stokes panel shows the named same-mesh solver only, and the comparison with a solver\non any mesh is in \\S\\ref{sec:results:fom}."),
    ("which is why we moved to the harder family: the advantage appears where a coarse mesh no longer suffices.",
     "The harder family tests a regime in which the matched solver needs a finer mesh."),
    ("heat runs completed only 6--7 epochs", "the heat FNO runs completed only 6--7 epochs"),
    ("The accurate NM-ROM setting is the span with $R'=384$;", "For Burgers, the accurate NM-ROM setting is the span with $R'=384$;"),
    # span by default (author decision, 2026-12-04)
    ("and its weights are either produced by the nonlinear head from a few latent unknowns or solved for directly on the first $R'$ bank functions.",
     "and its weights are solved for directly on the first $R'$ bank functions, which is our\ndefault, or produced by a nonlinear head from a few latent unknowns."),
    ("The head is a nonlinear manifold with $k$ unknowns; the span is a linear space with $R'$ unknowns. The width $R'$ is the accuracy knob. The columns are nested, so narrowing the span needs no retraining, and cheaper to solve and to convert back to a field.",
     "The span is a linear space with $R'$ unknowns and is our default; the head is a nonlinear\nmanifold with $k$ unknowns, which we use where the span is not accurate enough\n(\\S\\ref{sec:ns:rule}). On the periodic Navier--Stokes problems the bank is evaluated in a moving\nframe whose shift is an unknown (\\ref{app:method:ns}), so there the trial set of the span is itself a\nnonlinear manifold, the union of the shifted spans; and the reduced equations are nonlinear\nwherever the PDE is. The width $R'$ is the accuracy knob. The columns are nested, so a\nnarrower span needs no retraining and is cheaper to solve and to convert back to a field."),
    ("the head maps a latent code $z$ to bank coefficients, $\\tilde u=G\\,h(z)$, or the span of the first $R'$ ordered columns gives $\\tilde u=\\widehat G_{R'}c$;",
     "the span of the first $R'$ ordered columns gives $\\tilde u=\\widehat G_{R'}c$ (the default), or the\nhead maps a latent code $z$ to bank coefficients, $\\tilde u=G\\,h(z)$;"),
    ("fit head $h$ to exact\\\\least-squares coeff.", "fit optional head $h$\\\\to least-squares coeff."),
    ("knobs: width $R'$; head or span", "knob: width $R'$ (span); head optional"),
    ("the nonlinear head lets their combination follow features, such as moving fronts, that a small fixed combination misses. We do not use an encoder. The decoder writes the state as a fixed set of spatial functions times coefficients produced by a small network,",
     "a small network, the head, can\nrestrict their combination to a few latent coordinates, which helps where a small fixed\ncombination misses features such as moving fronts. We do not use an encoder. The state is a\nfixed set of spatial functions times coefficients; in the span, our default (\\eqref{eq:modes}),\nthe coefficients are the unknowns, and with the head they are produced by the network,"),
    ("a span query solves the same problem in $c$.",
     "a query in the span, the default, solves the same problem in $c$, with\n$\\tilde u=\\widehat G_{R'}c$."),
    ("Two requirements shape the model in Figure~\\ref{fig:decoder}: the head solve needs a usable Jacobian at its stored starting code,",
     "Two requirements shape the model in Figure~\\ref{fig:decoder}: where a head is used, its\nsolve needs a usable Jacobian at its stored starting code,"),
    ("Online, $J=PKG\\,J_h(z)$ with the head Jacobian from forward-mode",
     "Online, $J=PK\\widehat G_{R'}$ for the span and $J=PKG\\,J_h(z)$ for the head, with the head\nJacobian from forward-mode"),
    ("is built from centred training snapshots and evaluated in the moving frame of",
     "is built from the centred snapshots of 128 training trajectories at the six output times\nand evaluated in the moving frame of"),
    ("Across all settings the head is 3.3--11.7$\\times$ faster than its matched solver.",
     "Across all settings the head is 3.3--11.7$\\times$ faster than its matched solver. These errors are\nmaxima over the evolved output times; in a separate development comparison at $64^3$ the same heads\nare \\numAllSpeedHeadOut{}$\\times$ faster at the output times and \\numAllSpeedHeadAll{}$\\times$ with\nerrors at every 0.01 (\\S\\ref{sec:ns:rule})."),
    ("is trained per mesh as an auto-decoder on 512 training trajectories (448 training, 64 validation).",
     "is trained per mesh as an auto-decoder on the bank coefficients of 512 training trajectories at\nevery 0.01 (448 training, 64 validation)."),
]


def main():
    # method: figure of the model (from the related-work section) + Section 3
    f0 = find("\\begin{figure}[t]", 153)
    f1 = find("\\end{figure}", f0)
    m0, m1 = find("\\section{Methodology}"), find("\\section{Experimental Setup and Benchmark Problems}") - 1
    method = lines(m0, m1)
    # drop the display-skip hacks that follow the section heading
    method = re.sub(r"\\edef\\restoredisplays\{%.*?\\setlength\{\\belowdisplayshortskip\}\{[^\n]*\n", "", method, flags=re.S)
    assert "\\restoredisplays" not in method.replace("\\restoredisplays\n", "")
    head, rest = method.split("\n", 1)
    method = head + "\n\n" + lines(f0, f1) + "\n" + rest
    # benchmarks: setup + results, up to the conclusion
    b0, b1 = m1 + 1, find("\\section{Conclusion and Future Work}") - 1
    bench = lines(b0, b1)
    # appendix: from the first appendix section to the end of the document
    a0, a1 = find("\\section{Method details}"), find("\\end{document}") - 1
    app = lines(a0, a1)

    # the conference paper kept most figures in an appendix for space; move the main ones into the text
    def take(label):
        nonlocal app
        j = app.index("\\label{" + label + "}")
        a = app.rindex("\\begin{figure}", 0, j)
        b = app.index("\\end{figure}", j) + len("\\end{figure}")
        fig = app[a:b].replace("\\begin{figure}[htbp]", "\\begin{figure}[tbp]")
        app = app[:a] + app[b:]
        return fig + "\n\n"

    def before(anchor, labels):
        nonlocal bench
        assert bench.count(anchor) == 1, anchor
        bench = bench.replace(anchor, "".join(take(l) for l in labels) + anchor)

    # the original-family field plot goes with the original benchmarks; the cylinder plot shows an
    # earlier bank than the one of the cylinder table and stays in the appendix
    before("\\subsection{Neural-Field ROMs and Neural Operators}", ["fig:fields-ns", "fig:matched", "fig:costmesh"])
    before("\\paragraph{Limitations.}", ["fig:tunability", "fig:failure"])
    titles = [("\\section{Experimental Setup and Benchmark Problems}", "\\section{Benchmark problems and protocol}"),
              ("\\section{Numerical Experiments and Results}", "\\section{Benchmarks against matched solvers}"),
              ("\\subsection{Interacting Vortices in Three-Dimensional Navier--Stokes}", "\\subsection{Interacting vortices in three-dimensional Navier--Stokes}"),
              ("\\subsection{Unsteady Flow past a Cylinder}", "\\subsection{Unsteady flow past a cylinder}"),
              ("\\subsection{Original Benchmarks against Matched Solvers}", "\\subsection{Original benchmarks against matched solvers}"),
              ("\\subsection{Neural-Field ROMs and Neural Operators}", "\\subsection{Neural-field ROMs and neural operators}"),
              ("\\subsection{What Each Component Contributes, and Which Knob to Turn}", "\\subsection{Contribution of each component and choice of setting}"),
              ("\\section{Figures}", "\\section{Further figures}")]
    for old_t, new_t in titles[:-1]:
        assert bench.count(old_t) == 1, old_t
        bench = bench.replace(old_t, new_t)
    assert app.count(titles[-1][0]) == 1
    app = app.replace(*titles[-1])
    method = method.replace("\\subsection{Trial Manifold with Exact Dirichlet Enforcement}", "\\subsection{Trial manifold with exact Dirichlet enforcement}")
    method = method.replace("\\subsection{Projecting the PDE onto the Manifold}", "\\subsection{Projecting the PDE onto the manifold}")
    method = method.replace("\\subsection{Model Architecture}", "\\subsection{Model architecture}")
    method = method.replace("\\subsection{Implementation and Training}", "\\subsection{Implementation and training}")

    # ---- split the conference appendix: what defines the models and experiments stays in the paper's
    # appendices; supporting tables (timing spread, per-setting ladders, earlier comparisons) go to the
    # supplementary material
    def take_env(text, label, env="table"):
        j = text.index("\\label{" + label + "}")
        a = text.rindex("\\begin{" + env + "}", 0, j)
        b = text.index("\\end{" + env + "}", j) + len("\\end{" + env + "}")
        return text[:a] + text[b:], text[a:b] + "\n\n"

    # the mesh-scaling figure is redrawn as Fig. "fig:mesh" in the section on cost against the mesh
    app, _dropped = take_env(app, "fig:meshflat", "figure")
    app, tab_problems = take_env(app, "tab:problems")
    app, tab_spec = take_env(app, "tab:spec")
    app, tab_config3d = take_env(app, "tab:config3d")
    anchor = "\\paragraph{Accuracy.}"
    assert bench.count(anchor) == 1
    bench = bench.replace(anchor, (tab_problems + tab_spec).replace("[htbp]", "[tbp]") + anchor)

    heads = [m_.start() for m_ in re.finditer(r"^\\(sub)?section\{", app, flags=re.M)] + [len(app)]
    blocks = {}
    for a, b in zip(heads, heads[1:]):
        title = re.match(r"\\(?:sub)?section\{(.*?)\}\s*$", app[a:app.index("\n", a)]).group(1)
        blocks[title] = app[a:b]

    def sec(title, new_title=None, level="section"):
        text = blocks.pop(title)
        first, rest = text.split("\n", 1)
        return "\\" + level + "{" + (new_title or title) + "}\n" + rest

    main_app = (
        sec("Method details", "Details of the reduced models")
        + sec("Ordering the bank", level="subsection") + sec("Poisson", level="subsection")
        + sec("Heat", level="subsection") + sec("Burgers", level="subsection")
        + sec("Navier--Stokes", level="subsection") + sec("Empirical quadrature", level="subsection")
        + sec("Solver constants", level="subsection")
        + sec("Experimental configuration and reproducibility", "Training and configurations")
        + tab_config3d
        + sec("Bank and head training losses", level="subsection")
        + sec("Harder Navier--Stokes family and cylinder flow")
        + sec("Harder Navier--Stokes family", level="subsection")
        + sec("Unsteady flow past a cylinder", level="subsection")
        + sec("Baselines added in the revision", "Baselines and controls")
        + sec("Neural-field ROMs", level="subsection")
        + sec("Neural operators with matched data", level="subsection")
        + sec("Ablations and POD controls", level="subsection")
        + sec("Burgers 2D: reused factorisation and refitted banks", "Burgers in two dimensions: reused factorisation and refitted banks", level="subsection")
        + sec("GPU sparse solvers", level="subsection"))
    supp = (
        sec("Headline settings, times and timing protocol", "Settings, times and timing protocol of the original benchmarks")
        + sec("Timing spread")
        + sec("Total cost and break-even")
        + sec("Box problems as correctness checks")
        + sec("Tunability ladders")
        + sec("Neural operators", "Earlier comparison with neural operators and reduced-order baselines")
        + sec("Further figures"))
    assert not blocks, list(blocks)

    parts = {"imp-method": method, "imp-benchmarks": bench, "imp-appendix": main_app, "imp-supplement": supp}
    joined = clean("\n\x00\n".join(parts.values()))
    skipped = []
    for old, new, n in SUBS:
        if joined.count(old) != n:
            skipped.append(old[:70])
            continue
        joined = joined.replace(old, new)
    for old, new in GENERIC:
        joined = joined.replace(old, new)
    print("substitutions not applicable to this source:", len(skipped))
    for x in skipped:
        print("   ", x.replace("\n", " | "))
    for old_w, new_w in WSUBS:
        pat = r"\s+".join(re.escape(w) for w in old_w.split())
        hits = re.findall(pat, joined)
        if len(hits) != 1:
            print("    (not applicable)", old_w[:70])
            continue
        joined = re.sub(pat, lambda m_: new_w, joined)
    for word in ("submission", "revision", "rebuttal", "reviewer", "Anonymous"):
        i = joined.find(word)
        assert i < 0, (word, joined[max(0, i - 120):i + 80])
    # elsarticle prints "Appendix A" for a reference to an appendix section
    joined = re.sub(r"Appendi(x|ces)~\\ref", r"\\ref", joined)
    joined = re.sub(r"Appendi(x|ces)[~\s]+\\ref", r"\\ref", joined)
    # the conference tables were sized for a wider text block: let them shrink to the line width
    n_tab = joined.count("\\begin{tabular}")
    joined = re.sub(r"\\begin\{tabular\}", r"\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}", joined)
    joined = joined.replace("\\end{tabular}", "\\end{tabular}\\end{adjustbox}")
    assert joined.count("\\begin{adjustbox}") == n_tab
    banner = "%% GENERATED by import_iclr.py from iclr-source/main.tex -- do not edit by hand.\n"
    for name, text in zip(parts, joined.split("\n\x00\n")):
        (HERE / "sections" / f"{name}.tex").write_text(banner + text.rstrip() + "\n")
        print(name, text.count("\n"), "lines")


if __name__ == "__main__":
    main()
