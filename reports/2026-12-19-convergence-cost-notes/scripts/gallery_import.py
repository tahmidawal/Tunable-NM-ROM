"""Import from the problem-gallery lane into the notes: resized figures and the summary table as LaTeX.
Reads experiments/problem-gallery/REPORT.md (branch exp/2026-12-19-problem-gallery) so no number is retyped."""
import re, sys
from pathlib import Path
from PIL import Image

G = Path("/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-19-problem-gallery/experiments/problem-gallery")
D = Path(__file__).resolve().parents[1]
FIGS = ["b2-3", "b3-0", "easy-0", "hard-0", "landau-1-ripple", "landau-energy", "stream-energy", "stream-1-ripple",
        "beam-0-density"]
(D / "figs/gallery").mkdir(parents=True, exist_ok=True)
for f in FIGS:
    im = Image.open(G / "figures" / f"{f}.png").convert("RGB")
    w = 1800
    im.resize((w, round(im.height * w / im.width)), Image.LANCZOS).save(D / "figs/gallery" / f"{f}.png", optimize=True)


def table(heading_regex):
    lines = (G / "REPORT.md").read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if re.match(heading_regex, l))
    j = next(k for k in range(i, len(lines)) if lines[k].startswith("| "))
    rows = []
    while j < len(lines) and lines[j].startswith("|"):
        rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
        j += 1
    return rows[0], rows[2:]


def tex(s):
    s = s.replace("**", "").replace("%", r"\%").replace("·", r"$\cdot$").replace("–", "--").replace("&", r"\&")
    return s


head, rows = table(r"^### How the error changes with the comparison")
out = [r"\begin{tabularx}{\textwidth}{@{}lXll@{}}", r"\toprule", " & ".join(tex(h) for h in head) + r" \\", r"\midrule"]
out += [" & ".join(tex(c) for c in r) + r" \\" for r in rows]
out += [r"\bottomrule", r"\end{tabularx}"]
(D / "gallery-table.tex").write_text("\n".join(out) + "\n")
print("ok", len(rows), "rows")
