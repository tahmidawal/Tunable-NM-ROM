"""Condense the Navier-Stokes same-previous-state probe records into data/ns-dev-probes.json.

Reads the 48 per-case probe files of development run head-p03b (reports/ on main) and keeps,
for every probe, the residual norms, physical errors and the sampled singular values.  No value
is altered; the SHA256 of every source file is stored with the table.
"""
from pathlib import Path
import hashlib, json, re

SRC = Path("/home/tahmid/Dev/Tunable-NM-ROM-Claude/reports/2026-11-18-jcp-controlled-experiments-assets/evidence")
OUT = Path(__file__).resolve().parent / "data/ns-dev-probes.json"

def main():
    rows, hashes = [], {}
    for f in sorted(SRC.glob("head-p03b-case*-reset_m*_dt*.json")):
        m = re.match(r"head-p03b-case(\d+)-reset_m(\d+)_dt([\d.]+)\.json", f.name)
        hashes[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
        for p in json.loads(f.read_text()):
            g = p["shared_state_geometry"]
            rows.append({
                "case": int(m[1]), "rows": int(m[2]), "dt": float(m[3]), "step": p["step"],
                "span_reason": p["span_result"]["reason"],
                "head_residual": p["head_seed_residual_norm"],
                "span_residual": p["span_result"]["residual_norm"],
                "head_error": p["head_physical_error"], "span_error": p["span_physical_error"],
                "span_sigma_min": min(g["span_physical_singular_values"]),
                "span_sigma_max": max(g["span_physical_singular_values"]),
                "head_sigma_min": min(g["head_physical_singular_values"]),
                "head_sigma_max": max(g["head_physical_singular_values"]),
                "least_visible_outside_head": g["least_visible_span_outside_head_fraction"][0],
                "step_outside_head": g["actual_step_linearized_outside_head_fraction"],
                "head_rank": g["head_rank"], "span_rank": g["span_rank"],
            })
    OUT.write_text(json.dumps({"source_dir": str(SRC), "source_sha256": hashes, "probes": rows}) + "\n")
    print(len(rows), "probes from", len(hashes), "files")

if __name__ == "__main__":
    main()
