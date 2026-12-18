"""Cross-job consistency, reference checks and presentation data."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from accept import HERE,load,P,sha

def build():
    folder=HERE/"checks"
    kinds=["replay","dev","pair64","pair96","pair128","fine","verify"]
    reports={k:load(folder/(k+".json")) for k in kinds}
    audit={k:v["audit"] for k,v in reports.items()}
    raw={k:load(HERE/"runs"/v["attempt"]/"archive/output/result.json") for k,v in audit.items()}
    data={k:v["result"] for k,v in reports.items()}
    assert len(set(a["job"] for a in audit.values()))==len(kinds)
    seconds=sum(v["seconds"] for v in audit.values())
    assert seconds<=40*3600
    assert {p.name for p in (HERE/"runs").iterdir() if p.is_dir()}=={v["attempt"] for v in audit.values()}
    checks={}
    for key,base in [("fine","dev"),("verify","pair64")]:
        assert raw[key]["parameters"]==raw[base]["parameters"]
        items=data[key]["verification"]
        old=([x["mesh"]["64"]["e"] for x in raw[base]["dev"]] if key=="fine" else
             [x["e"] for x in raw[base]["panels"]["64_20"]["rows"]["r128_head"]["scores"]])
        gap=max(abs(a-v["old"]) for a,v in zip(old,items))
        assert gap<1e-7
        checks[key]=dict(gap=gap,head=max(abs(v["new"]-v["old"]) for v in items),
                         project={m:max(x["project"][m] for x in items) for m in items[0]["project"]},
                         **{k:max(v[k] for v in items) for k in ["half","tail","space"]})
        for v in items:
            assert max(v["half"],v["tail"])<1e-5
    def passed(k,case,n,error):
        q=data[k]["verification"][case]
        return max(q["tail"],q["half"],q["project"][str(n)])<min(.01*error,1e-5)
    d=raw["dev"]["dev"]
    q2fails=sum(any(not passed("fine",i,n,x["e"]) for n,x in v["mesh"].items()) for i,v in enumerate(d))
    for key,line in data["dev"]["q5"].items():
        axis,method,part=key.split("_")
        pairs=list(zip(P["outputs"],[40 if method=="head" else 160]*4)) if axis=="n" else [(64,k) for k in P["steps"][:-1]]
        cases=[[v["cost"][str(n)][f"{method}_{t}"][0] for n,t in pairs] for v in d]
        line["postfail"]=sum(any(x.get("failed") or x["e"]>1 or not passed("fine",i,n,x["e"])
                                 for (n,t),x in zip(pairs,case)) for i,case in enumerate(cases))
        line["errors"]=[float(np.median(z)) if (z:=[v[j]["e"] for v in cases if not v[j].get("failed")]) else None for j in range(len(pairs))]
        line["invalid"]=sum(bool(x.get("failed") or x["e"]>1) for row in cases for x in row)
        if method=="cn":
            subset=pairs if axis=="n" else pairs[1:]
            times=[]
            for i,v in enumerate(d):
                trials=[v["cost"][str(n)][f"cn_{t}"] for n,t in subset]
                if all(not trial.get("failed") and trial["e"]<=1 and passed("fine",i,n,trial["e"]) for (n,t),group in zip(subset,trials) for trial in group):
                    times.append([float(np.median([z["query"]*1e3 for z in group])) for group in trials])
            from analyze import fit,clean
            line["sensitivity"]=clean(fit([n**3 if axis=="n" else t for n,t in subset],times))
    devfail=Counter(x.get("failed") or "above one" for row in d for x in row["full"].values()
                    if x.get("failed") or x.get("e",0)>1)
    panels={}
    for n in P["N"]:
        kind=f"pair{n}"
        assert raw[kind]["parameters"]==raw["verify"]["parameters"]
        for label,panel in data[kind].items():
            op=raw[kind]["panels"][label]
            panel["settings"]=op["settings"]
            fault=Counter()
            for k,x in op["rows"].items():
                if k in op["settings"]:continue
                for z in x["scores"]:
                    if z.get("failed"):fault[z["failed"]]+=1
                    elif z["e"]>1:fault["above one"]+=1
            panel["faults"]=dict(fault)
            for row in panel["rows"]:
                s=op["rows"][row["arm"]]["scores"]
                row["postfail"]=sum(not passed("verify",i,n,x["e"]) for i,x in enumerate(s))
                assert row["e1"]==row["aug"],"Present both separate rows if results differ"
                assert row["aug"]["error"]<=row["target"]
                assert row["aug"]["ms"]/row["ms"]==row["aug"]["ratio"]
                assert not row["postfail"] and all(g["ok"] for g in panel["stability"].values())
            panels[label]=panel
    for name in ["pair64","pair96","pair128"]:del data[name]
    return dict(config=P,seconds=seconds,jobs=audit,checks=checks,devfail=dict(devfail),
                q2fails=q2fails,panels=panels,data=data,design_sha256=sha(HERE.parent/"DESIGN-v2.md"))
if __name__=="__main__":
    b=build()
    dest=HERE/"checks/combined.json"
    body=json.dumps(b,indent=1,allow_nan=False)+"\n"
    if "--check" in sys.argv:assert dest.read_text()==body
    else:dest.write_text(body)
    print(b["seconds"],b["checks"],b["devfail"])
