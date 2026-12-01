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
    ("\\section{Baselines added in the revision}", "\\section{Neural-field ROMs, neural operators and ablations}", 1),
    ("the submission's FNO architecture", "the original FNO architecture", 1),
    ("grey solid: the submission's named solver;", "grey solid: the originally named solver;", 1),
    ("the submission's frozen bank", "the original frozen bank", 1),
    ("For the 30 cells of the submission's Table~1:", "For the 30 cells of the original benchmark table:", 1),
    ("speedup of the fast setting over the submission's named solver", "speedup of the fast setting over the originally named solver", 1),
    ("grey solid: the submission's solver;", "grey solid: the originally named solver;", 1),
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
        fig = app[a:b].replace("\\begin{figure}[htbp]", "\\begin{figure}[t]")
        app = app[:a] + app[b:]
        return fig + "\n\n"

    def before(anchor, labels):
        nonlocal bench
        assert bench.count(anchor) == 1, anchor
        bench = bench.replace(anchor, "".join(take(l) for l in labels) + anchor)

    before("\\subsection{Unsteady Flow past a Cylinder}", ["fig:fields-ns"])
    before("\\subsection{Original Benchmarks against Matched Solvers}", ["fig:fields-cyl"])
    before("\\subsection{Neural-Field ROMs and Neural Operators}", ["fig:matched", "fig:costmesh"])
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

    parts = {"imp-method": method, "imp-benchmarks": bench, "imp-appendix": app}
    joined = clean("\n\x00\n".join(parts.values()))
    for old, new, n in SUBS:
        assert joined.count(old) == n, (old, joined.count(old))
        joined = joined.replace(old, new)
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
