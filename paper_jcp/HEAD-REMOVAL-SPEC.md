# Removing the head from the JCP paper (author decision, 2026-12-11)

The author has decided that the *head* is no longer part of the method or of the paper. The model
is one thing only: the **span of the ordered bank**. A query is solved for the weights
$c\in\mathbb{R}^{R'}$ of the first $R'$ bank functions; the number of tests comes from the bank by
the 98 % rule; the settings chosen at use are the width $R'$, the number of integration points for
the nonlinear term, and the number of time steps. The bank is trained once on solutions of the
problem family (coordinate network or POD); nothing is retrained for a new problem.

Paper directory: `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp`
(branch `exp/2026-11-30-jcp-paper`). The state before this change is tagged
`pre-head-removal-2026-12-11`; use `git show pre-head-removal-2026-12-11:paper_jcp/<file>` if you
need the old text. The new abstract in `main.tex` is already span-only: read it first, the body
must agree with it.

## What "remove the head" means

1. **No head anywhere.** Not as a method, not as a comparator or baseline, not as history. Do not
   write "an earlier version used a head", "we removed", "previously", "the head variant". A reader
   of the finished paper must not be able to tell a head ever existed. This covers the word and the
   things that only exist because of it: the latent code $z$ / latent dimension $k$ of the head,
   $h(z)$, $J_h$, the auto-decoder, "initial fit of the head" / initial code fit, "manifold inside
   the span", "linear skip for the latent solve", "POD with a head", head-and-span combinations,
   "restricting the span".
2. **Results measured with the head are deleted**, with their tables, table rows/columns, figures,
   figure panels, captions and the sentences that cite them. Examples: the harder Navier–Stokes
   head tables and the 3.3–11.7×, 5.1–10.2×, 1.1–6.6×, 0.3–2.2× speedups; the 7.10–7.22 ms
   Navier–Stokes stage timings; the matched head-against-span comparison and its 7.06 / 6.36
   ratios; single-step comparisons of head and span; the head on the 21-frame bank; head rows of
   the complete-cost study; the stable-arithmetic initial fit; the appendix on combining head and
   span.
3. **Span results that were stated relative to the head are restated without it**: as absolute
   errors, or relative to the same span with the original tests, or relative to the projection error
   of the bank, whichever the data in `data/*.json` supports. If the data holds no such number,
   delete the claim and list it in your report under "claims dropped for lack of a span-only
   number". Never keep a ratio to the head under another name.
4. **Keep everything that is true of the span**: the ordered bank and its width, the test rule and
   what the tests see of the bank, mesh independence of the reduced solve (Burgers span result),
   Burgers width and tests, quadrature, the cylinder, the original benchmarks' span settings, the
   21-frame bank on the harder family, complete-query cost of the span, POD and classical
   comparators, neural-operator comparisons, limits and negative results.
5. The title and the name "NM-ROM" stay as they are (author decision). Do not discuss whether the
   model is nonlinear.

## Rules of this paper (unchanged)

- In `sections/0*.tex`, `sections/appendices.tex`, `main.tex` and `tables/*.tex`, **no number is
  typed by hand**: every quantity is a `\num...` macro from `numbers.tex` or a generated table, both
  written by `build_numbers.py` (run `python3 build_numbers.py`), which holds an assertion for each
  prose claim. A new number needs a new macro there, read from `data/*.json`, with an assertion for
  the claim made about it. Figures come only from `make_figures.py`
  (`/home/tahmid/Dev/.venv/bin/python make_figures.py`).
- `sections/imp-*.tex` were generated from the conference source by `import_iclr.py`. From this
  change on they are **edited by hand** (the import is retired); numbers there are literal and stay
  literal. Do not invent numbers there: only delete, or reword around numbers already present.
- Plain, direct prose for a numerical-analysis reader. No stock phrases, no inflated wording, no
  sentence patterns that sound machine-written, no new symbols or coined terms. Define a term where
  it first appears. Keep "development cases" and "held-out cases" as defined in the introduction.
- Keep LaTeX valid: balanced environments, no dangling `\ref` to something you deleted inside your
  own files. When you delete a labelled section, table, figure or equation, list the label in your
  report; references to it from files you do not own will be fixed by the coordinator.

## Working rules for agents

- Edit only the files assigned to you. Other agents are editing the other files at the same time.
- `build_numbers.py` and `make_figures.py` may be edited by more than one agent: re-read the file
  immediately before every edit, keep each edit small and local to your own section's block, and do
  not reformat or reorder code you do not own. If `python3 build_numbers.py` fails in a block that
  is not yours, wait a minute and retry; do not fix someone else's block. Leave unused macros
  defined (harmless) unless their assertion breaks; remove an assertion only when the claim it
  guards has been removed from the paper.
- Do **not** run `latexmk`/`pdflatex` inside the paper directory, do not `git commit`, `git add`,
  push, or touch Overleaf. To test-compile, copy the directory to your own scratch folder and build
  there.
- Do not run experiments or GPU jobs. Work only from the text and `data/*.json`.
- Finish with a report: files changed; labels deleted; macros added (name, value, data source);
  claims dropped for lack of a span-only number; anything you were unsure about; and the output of
  `grep -n -i -w -E "head|heads" <your files>` (it must be empty, except for unrelated uses such as
  "table header", which you should reword anyway).
