"""Extract only the cited shear results from the coordinator's pinned revision."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


REV = "f8cccd3db6987a59b5772b4bb7ff0f823e3f640f"
LANE = "experiments/ns2d-width"
OUT = Path("checks/ns2d-width.json")


def source(name):
    return subprocess.check_output(["git", "show", f"{REV}:{LANE}/{name}"])


def extract():
    raw = source("checks/fits.json")
    f = json.loads(raw)
    report = source("REPORT.md").decode()
    pod = f["floors"]["LSPG"][-1]
    assert f["choice"]["winner"]["bank"]=="refit" and pod["converged"] and pod["repaired"]
    old = f["old"]["projection"]["median"][-1]
    new = pod["projection"]["median"][-1]
    assert new==f["floors"]["GAL"][-1]["projection"]["median"][-1]
    prior = f["old"]["LSPG"]["median"][-1]
    matches = [s for w in ("dense","outputs") for row in f["match"][w].values()
               for s in row["choices"].values()]
    assert matches and all(s["winner"].startswith("strip/") and s["ci"][1]<1 for s in matches)
    # Check the exact precision and method in the cited report before rounding here.
    assert f"{old/new:.2f}×" in report and f"{prior/pod['median'][-1]:.2f} times" in report
    assert ", ".join(f"{100*x:.5g}%" for x in pod["median"]) in report
    assert f"strip solver was faster in all {len(matches)} new matches" in report
    return dict(branch="exp/2026-12-18-ns2d-width",commit=REV,report=LANE+"/REPORT.md",
                source=LANE+"/checks/fits.json",sha256=hashlib.sha256(raw).hexdigest(),
                cases=f["config"]["cases"],widths=f["config"]["widths"],
                original_projection=old,pod_projection=new,original_lspg=prior,
                pod_lspg=pod["median"],strip_wins=len(matches))


if __name__=="__main__":
    payload = (json.dumps(extract(),indent=2)+"\n").encode()
    if "--check" in sys.argv:
        assert OUT.read_bytes()==payload
    else:
        OUT.write_bytes(payload)
    print("Pinned shear results verified",REV[:10])
