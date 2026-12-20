# Convergence and cost study: working notes (source of the Overleaf project)

Source of the Overleaf project "Convergence and cost study - working notes"
(id `6b273bc77b9ea764e147258d`, root folder `6b273bc87b9ea764e1472e2c`). Numbers are those of the lane reports of
2026-12-11 to 2026-12-19; state: working notes, updated as results land.

- Build: `latexmk -pdf main.tex`.
- `scripts/make_*.py` draw the figures in `figs/` from the lane JSON/report data; `scripts/gallery_import.py`
  imports figures and the error table from the problem-gallery lane.
- Overleaf is not git-linked. To update: `scripts/overleaf_cdp.py pull <id> out.zip` (check for edits),
  then `put <id> <root folder> manifest.json` (JSON map remote path -> local path), then `compile <id>`.
  Needs the logged-in Chrome on port 9333.
