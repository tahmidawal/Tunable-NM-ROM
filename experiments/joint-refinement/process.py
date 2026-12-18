"""Verify every terminal attempt and derive the registered fits from raw JSON."""
import json
import sys
from pathlib import Path
from accept import verify, PLAN, corrected_result
from fits import summarize

def derive():
    fits = dict(plan=PLAN, jobs=[], panels={})
    for path in sorted(Path("runs").glob("*_*")):
        print("Checking",path,flush=True)
        receipt, raw = verify(path)
        fits["jobs"].append(receipt)
        if raw is None:
            continue
        key = raw["panel"]
        panel = summarize(raw, PLAN)
        panel.update(job=receipt,checkpoint=raw["checkpoint"],
                     runtime={k:raw[k] for k in ("backend","precision","x64","jax")})
        if path.name=="b3_2":
            fits["dual"] = dict(original=panel,corrected=summarize(corrected_result(raw),PLAN))
        else:
            assert key not in fits["panels"],key
            fits["panels"][key] = panel
    elapsed = sum(job["elapsed"] for job in fits["jobs"])
    assert elapsed <= 3600*PLAN["cap_hours"]
    assert set(fits["panels"])==set(PLAN["panels"])
    assert len({j["job"] for j in fits["jobs"]})==len(fits["jobs"])
    assert [j["attempt"] for j in fits["jobs"] if j["state"]!="COMPLETED"]==["n3_1"]
    assert "retry" in fits["panels"]["n3"]["job"]
    assert "dual" in fits
    fits["elapsed"] = elapsed
    return fits

if __name__=="__main__":
    path = Path("checks/fits.json")
    payload = json.dumps(derive(),indent=1,sort_keys=True,allow_nan=False)+"\n"
    if "--check" in sys.argv:
        assert payload.encode()==path.read_bytes()
    else:
        path.write_text(payload)
    print("Verified",path)
