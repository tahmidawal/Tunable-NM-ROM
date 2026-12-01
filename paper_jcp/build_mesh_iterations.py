"""Collect per-query iteration counts of the mesh-scaling study into data/mesh-iterations.json.

Reads the saved per-run archives of the Burgers 2D mesh-scaling study (job 5352971, lane
exp/2026-10-17-jcp-p1-scaling) and stores, for each mesh, width and time integrator, the number of
Levenberg-Marquardt iterations per query for each of the six cases (sum over the 50 time steps).
No value is altered; the SHA256 of every source archive is stored with the table.
Run with the venv python (needs numpy).
"""
from pathlib import Path
import hashlib, json
import numpy as np

SRC = Path("/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-10-17-jcp-p1-scaling/experiments/"
           "jcp-p1-scaling/runs/time/archive/output/p1time_time")
OUT = Path(__file__).resolve().parent / "data/mesh-iterations.json"

def main():
    rows, hashes = [], {}
    for f in sorted(SRC.glob("S_*_frozen_*.npz")):
        _, mesh, R, rule, mode, scheme = f.stem.split("_")
        d = np.load(f, allow_pickle=True)
        it = d["it"]
        assert it.shape == (6, 50) and bool(d["valid"].all())
        hashes[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
        rows.append({"mesh": int(mesh), "R": int(R[1:]), "rule": rule, "scheme": scheme,
                     "cases": [str(c) for c in d["case_ids"]],
                     "iterations_per_query": [int(x) for x in it.sum(1)],
                     "max_iterations_in_a_step": int(it.max())})
    OUT.write_text(json.dumps({"source_dir": str(SRC), "source_sha256": hashes, "runs": rows}, indent=1) + "\n")
    for r in rows:
        print(r["mesh"], r["R"], r["scheme"], r["iterations_per_query"], r["max_iterations_in_a_step"])

if __name__ == "__main__":
    main()
