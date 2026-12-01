"""Collect per-mesh stage timings of the reduced query into data/stage-timing.json.

Two sources, both saved job records (nothing is re-timed here):
- harder Navier-Stokes family, one H200 GPU (lane exp/2026-11-13-ns3d-flat-timing): the query cut into
  separately compiled stages ENC (project the input field), FIT (initial head code), SOLVE (all time steps
  in reduced coordinates), DEC (form six output fields), and FULL (the uncut query); medians of 72 timings.
  Only arms whose settings are identical on every mesh are kept.
- Poisson 2D test jobs (lane exp/2026-09-25-poisson2d-test): the span query timed in two stages, input
  projection together with the reduced solve, and output reconstruction; medians over 96 records per arm.
The SHA256 of every source file is stored with the table.
"""
from pathlib import Path
import hashlib, json, statistics as st

ROOT = Path("/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees")
NS = ROOT / "2026-11-13-ns3d-flat-timing/experiments/ns3d-hard/results/flat"
P2 = ROOT / "2026-09-25-poisson2d-test/experiments/poisson2d-test/runs"
OUT = Path(__file__).resolve().parent / "data/stage-timing.json"


def main():
    hashes, ns = {}, {}
    order = [("split_h200", ["64", "96", "128"]), ("split_h200b", ["192"]), ("split_h200e", ["256"]), ("split_h200f", ["256"])]
    for job, meshes in order:
        f = NS / job / "split.json"
        d = json.loads(f.read_text())
        assert "H200" in d["gpu"]
        hashes[f"ns/{job}/split.json"] = hashlib.sha256(f.read_bytes()).hexdigest()
        for n in meshes:
            for arm, a in d["meshes"][n]["arms"].items():
                if "ms" not in a or n in ns.get(arm, {}):
                    continue
                c = a["config"]
                ns.setdefault(arm, {})[n] = {"job": d["job_id"], "M": c["M"], "steps": c["steps"], "rank": c["rank"],
                                             "native_bank": d["meshes"][n]["native_bank"],
                                             **{k: a["ms"][k] for k in ("ENC", "FIT", "SOLVE", "DEC", "FULL")},
                                             "solver_any_mesh": a["ms"].get("FOM_any_solve"),
                                             "solver_same_mesh": a["ms"].get("FOM_same_solve")}
    same = {arm: v for arm, v in ns.items()
            if len(v) == 5 and len({(r["M"], r["steps"]) for r in v.values()}) == 1}
    po = {}
    for n in (256, 1024, 2048, 4096):
        f = P2 / f"p2t{n}/archive/output/result.json"
        d = json.loads(f.read_text())
        hashes[f"poisson2d/p2t{n}/result.json"] = hashlib.sha256(f.read_bytes()).hexdigest()
        for arm in ("R512_linear", "R128_linear"):
            rec = [r for r in d["profile"] if r["name"] == arm]
            assert len(rec) >= 32 and all(r["lm_solve"] == 0.0 for r in rec)
            po.setdefault(arm, {})[str(n)] = {"records": len(rec),
                                             "input_and_solve": 1e3 * st.median(r["project_and_start"] for r in rec),
                                             "output": 1e3 * st.median(r["reconstruction"] for r in rec)}
    OUT.write_text(json.dumps({"units": "ms", "source_sha256": hashes, "navier_stokes_hard": same, "poisson2d": po}, indent=1) + "\n")
    for arm, v in same.items():
        print(arm, {n: (round(r["SOLVE"], 2), round(r["ENC"] + r["DEC"], 2), round(r["FULL"], 2)) for n, r in v.items()})
    for arm, v in po.items():
        print(arm, {n: (round(r["input_and_solve"], 3), round(r["output"], 3)) for n, r in v.items()})


if __name__ == "__main__":
    main()
