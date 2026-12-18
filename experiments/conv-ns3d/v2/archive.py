"""Independent arithmetic control on the public HOAT archive, seed zero only."""
from pathlib import Path
import json, hashlib
import numpy as np
here=Path(__file__).resolve().parent
src=here.parents[1]/"unified-head-span"
audit={}
def read(p):
    b=p.read_bytes()
    audit[str(p.relative_to(src))]=hashlib.sha256(b).hexdigest()
    return json.loads(b)
def run(name):
    return read(src/"runs"/name/"output/summary.json")

def main():
    published=read(src/"report/HOAT-aggregates.json")
    ti={t["job_id"]:t for p in sorted((src/"runs").glob("hoat-timing-n*-b*-*")) for t in [run(p.name)]}
    arms={}
    for p in sorted((src/"runs").glob("hoat-rom-s0-*")):
        n=int(p.name.split('-')[3][1:])
        arms.setdefault(n,{}).update({k:v["errors"] for k,v in run(p.name)["arms"].items()})
    ladder={}
    for p in sorted((src/"runs").glob("hoat-ladder-m*")):
        ladder.update(run(p.name)["ladder"])
    assert len(ladder)==450
    rows=[]
    for x in published["records"]:
        if x["seed"]!=0:continue
        n,b,a,s=[x[k] for k in ("mesh","intervals","arm","stat")]
        def score(errors):
            e=np.array(errors)
            assert len(e)==128 and (e.shape[1]-1)%b==0
            return e[:,::(e.shape[1]-1)//b][:,1:].max(1)
        st=np.max if s=="worst" else np.median
        target=st(score(arms[n][a]))
        t=ti[x["timing_job"]]
        assert t["agreement_passed"] and t["gate_passed"]
        def cost(key):
            values=np.array([v[key] for v in t["attempts"][-1]["cases"].values()])
            assert values.shape==(8,9)
            return np.median(values)
        def cs(key):return cost("SOLVE|"+key)
        keys=t["config"]["targets"][f"0|{a}|{s}"]["shortlist"]
        for key in keys:
            errors=score(ladder[key]["errors"][str(n)])
            assert np.max(errors)<=1 and st(errors)<=target+1e-14
        winner=min(keys,key=cs)
        ratio=cs(winner)/cost(a)
        assert winner==x["matched"] and abs(ratio-x["speedup"])<1e-12 and abs(target-x["error"])<1e-12
        rows.append(dict(n=n,b=b,arm=a,stat=s,table=x["table_row"],solver=winner,target=target,
                         ratio=ratio,ratio_gap=abs(ratio-x["speedup"]),target_gap=abs(target-x["error"]),old_job=x["timing_job"]))
    assert len(rows)==96
    out=dict(rows=rows,inputs=audit,arms=arms)
    dest=here/"archive.json"
    string=json.dumps(out,allow_nan=False)+"\n"
    if dest.exists():assert dest.read_text()==string
    else:dest.write_text(string)
    print(len(rows),max(x["ratio_gap"] for x in rows),max(x["target_gap"] for x in rows))
if __name__=="__main__":main()
