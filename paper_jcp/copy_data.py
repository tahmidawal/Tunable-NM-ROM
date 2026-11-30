"""Copy the result JSONs that the figures and numbers read into data/, byte for byte.

Sources live on main (reports/) or in experiment lanes; data/SOURCES.json records the origin
path and SHA256 of each copy so a changed source is detected.  Run: python3 paper_jcp/copy_data.py
"""
from pathlib import Path
import hashlib, json, shutil

ROOT = Path("/home/tahmid/Dev/Tunable-NM-ROM-Claude")
A18 = ROOT / "reports/2026-11-18-jcp-controlled-experiments-assets"
A19 = ROOT / "reports/2026-11-19-jcp-physical-diagnostics-assets"
A23 = ROOT / "reports/2026-11-23-jcp-ns-initializer-assets"
WV = ROOT / "worktrees/2026-11-18-jcp-weak-visibility/experiments/jcp-weak-visibility"
MAP = {
    "measured-2026-11-18.json": A18 / "measured-values.json",
    "measured-2026-11-19.json": A19 / "measured-values.json",
    "measured-2026-11-23.json": A23 / "measured-values.json",
    "burgers-tests-full6.json": WV / "checks/full6/analysis.json",
    "burgers-width-final.json": A18 / "evidence/weak-width-final.json",
    "burgers-width-w00-raw.json": A18 / "evidence/weak-width-w00-raw.json",
    "burgers-width-counterexamples.json": A18 / "evidence/weak-width-final-counterexamples.json",
    "burgers-tests-counterexamples.json": A18 / "evidence/weak-pointwise-counterexamples.json",
    "burgers-width-plotted.json": A19 / "evidence/width-plotted-data.json",
    "burgers-fresh-width.json": A19 / "evidence/fresh-width.json",
    "burgers-derivative-summary.json": A19 / "evidence/derivative-summary.json",
    "burgers-sparse-bridge.json": A19 / "evidence/sparse-bridge.json",
    "ns-dev-head-p03b.json": A18 / "evidence/head-p03b.json",
    "ns-dev-head-p04.json": A18 / "evidence/head-p04.json",
    "ns-fresh-phase-plotted.json": A23 / "figures/f01/phase/plotted-data.json",
    "ns-cost-p04.json": A18 / "evidence/cost-p04.json",
}
EXTRA = Path(__file__).with_name("copy_data_extra.json")
if EXTRA.exists():
    MAP.update({k: Path(v) for k, v in json.loads(EXTRA.read_text()).items()})

def main():
    out = Path(__file__).resolve().parent / "data"
    out.mkdir(exist_ok=True)
    rec = {}
    for name, src in sorted(MAP.items()):
        shutil.copyfile(src, out / name)
        rec[name] = {"source": str(src), "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                     "bytes": src.stat().st_size}
    (out / "SOURCES.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(sum(r["bytes"] for r in rec.values()) // 1024, "KiB in", len(rec), "files")

if __name__ == "__main__":
    main()
