# JCP manuscript

*Tunable nonlinear-manifold reduced-order models: approximation, weak-residual dynamics and
computational cost.* Started 2026-11-30 from the ICLR rebuttal manuscript; structure follows
`reports/2026-11-18-jcp-manuscript-outline.md` on main.

## Build

`import_iclr.py` regenerates `sections/imp-*.tex` (method, benchmarks and their appendices) from the
conference source in `iclr-source/`; `build_references.py` regenerates `references.tex`.


```bash
python3 copy_data.py        # refresh data/ from the audited sources (records SHA256 in data/SOURCES.json)
python3 build_probe_table.py
python3 build_numbers.py    # numbers.tex + tables/*.tex, with assertions on every prose claim
/home/tahmid/Dev/.venv/bin/python make_figures.py   # figs/fig-*.pdf|png
latexmk -pdf main.tex
```

## Rules

- **No number is typed into the text.** Every quantity is a `\num...` macro or a generated table.
  To quote a new number, add it to `build_numbers.py` with an assertion for the claim made about it.
- Figures are drawn only from `data/*.json` by `make_figures.py`; `figs/F1-method.tex` is the TikZ
  method diagram. Colours: head blue, span orange, POD green, classical violet.
- `sections/` holds one file per section. `iclr-source/` is the verbatim ICLR source, for reference
  only (not compiled). `elsarticle.cls` is bundled for local builds.
- After every commit: `bash paper_jcp/sync_github.sh` (mirror `origin/codeonly/exp/2026-11-30-jcp-paper`).

## Open items for the authors (marked `AUTHOR QUERY` in the sources)

- Author list, order, affiliations, corresponding author.
- The reference to the earlier (ICLR) paper: full author list and status; overlap statement for the
  cover letter. Do not submit before the ICLR decision (2026-12-16) without withdrawing.
- Data/code archive location; AI-use declaration wording.

## Experiments that would strengthen the paper (none are run here)

1. Complete-query cost with the modified initial fit on held-out cases (Section 7 is on development
   cases with the original fit).
2. A quadrature rule for the wide Burgers model that passes the Section 6.4 conditions.
3. A span solve with its weakly observed directions suppressed, to test the explanation in Section 4.2.
