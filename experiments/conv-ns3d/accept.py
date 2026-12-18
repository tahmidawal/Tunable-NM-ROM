"""Verify attempt integrity and every planned observation before fitting (Burgers A2.6)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()

import re
import subprocess
import numpy as np

P = json.loads((HERE/"plan.json").read_text())
NS = "/cluster/tufts/paralab/tawal01/conv-ns3d"
PROD = ["core2","mesh1","mesh2"]


def load(path):
    return json.loads(path.read_text())


def manifest(d, name):
    lines = (d/name).read_text().splitlines()
    files = {p:h for h,p in (line.split(None,1) for line in lines)}
    assert len(files)==len(lines)
    return files


def archived():
    root = HERE.parent/"unified-head-span/runs"
    old = {}
    for i in range(4):
        run = load(root/f"r2c-ns-dev-{i}/output/summary.json")
        for row in run["cases"]:
            if row["seed"]==P["seed"]:
                old[row["index"]] = row["runs"]["span_trunc1e-06"]["evolved_max_error"]
    assert sorted(old)==list(range(16))
    return old


def verify(a):
    assert a in PROD
    kind = a.rstrip("0123456789")
    run = HERE/"runs"/a
    d = run/"archive"
    out = d/"output"
    job = (run/"job.id").read_text().strip()
    assert job.isdigit()
    id_,name,state,t,code,tres,folder = (run/"accounting.txt").read_text().strip().split("|")
    assert (id_,name,state,code,folder)==(job,"n3_"+a,"COMPLETED","0:0",f"{NS}/{a}")
    assert "gres/gpu=1" in tres and 0 < int(t) <= P[kind]["hours"]*3600
    assert (run/"removed.txt").read_text().split()==[folder,job,sha(d/"ARCHIVE.sha256")]
    assert (run/"submit.log").read_text().split("queue after")[-1].count(folder)==1
    man = manifest(d,"OUTPUTS.sha256")
    arch = manifest(d,"ARCHIVE.sha256")
    logs = {f"logs/{job}.{s}" for s in ("out","err")}
    assert set(arch)==set(man)|logs
    assert set(man)=={str(f.relative_to(d)) for f in out.rglob("*") if f.is_file()}
    for path,digest in arch.items():
        assert sha(d/path)==digest==man.get(path,digest),path
    log = (d/f"logs/{job}.out").read_text()
    err = (d/f"logs/{job}.err").read_text()
    assert {"jax_backend=gpu","x64=True precision=highest","ALL-DONE"} <= set(log.splitlines())
    assert not re.search("out of memory|RESOURCE_EXHAUSTED|captur.*constant|No space left|Traceback|OOMError|oom.kill|cuInit",log+err,re.I)
    res = load(out/"result.json")
    prov = load(d/"PROVENANCE.json")
    src = manifest(d,"MANIFEST.sha256")
    commit = prov["commit"]
    assert commit==res["commit"] and f"source_commit={commit} job={job}" in log
    assert set(src)=={x["path"] for x in prov["files"]}|{"PROVENANCE.json","run.sbatch"}
    for entry in prov["files"]:
        p = entry["path"]
        b = subprocess.check_output(["git","-C",str(HERE),"show",f"{commit}:{p}"])
        assert src[p]==entry["sha256"]==hashlib.sha256(b).hexdigest()
    assert src["PROVENANCE.json"]==sha(d/"PROVENANCE.json") and src["run.sbatch"]==sha(d/"run.sbatch")
    assert prov["attempt"]==res["attempt"]==(out/"COMPLETE").read_text().strip()==a
    expected_plan = load(HERE/"plan.json")
    if a=="mesh2":
        expected_plan["mesh"]["ref"] *= 2
    assert res["kind"]==kind and res["complete"] and res["config"]==expected_plan and res["job_id"]==job
    assert P[kind]["gpu"].upper() in res["gpu"] and res["gpu"].split(",")[0] in log
    assert res["x64"] and res["precision"]=="highest" and res["jax_backend"]=="gpu"
    setup = res["setup"]
    assert setup["tensor_gap"]<1e-9
    assert max(setup["dense"][k+"_relative"] for k in ("tensor","A","derivative","diffusion"))<=1e-9
    assert setup["widths"]["64"]["M"]==35432 and setup["widths"]["64"]["rows"]==279
    assert all(x["seen"]>=P["eta"] and x["M"]%4==0 for x in setup["widths"].values())
    assert [x["case"] for x in res["cases"]]==list(range(P[kind]["cases"]))
    rng = np.random.default_rng(P["seed"])
    inventory = {"output/COMPLETE","output/result.json"}
    gaps, negatives, invalid, reproduction, jac, reference_fail, tolerance_fail = [],[],[],[],[],[],[]
    failed_comparators = []
    if kind=="core":
        old = archived()

    def score(x,n):
        e = np.asarray(x["errors"])
        assert len(e)==n+1 and np.isfinite(e).all() and np.min(e)>=0 and x["e"]==max(e[1:])
        assert 0 <= x["replay"] <= 1e-9
        gaps.append(x["replay"])

    def witness(x,key,k,r,level,frames,refgap):
        score(x,frames)
        name = f"W_{ci}_{key}.npz"
        file = "output/"+name
        assert x["file"]==name and man[file]==x["sha256"] and file not in inventory
        inventory.add(file)
        assert bool(x["reference_ok"])==(refgap<=min(1e-5,.01*x["e"]))
        if not x["reference_ok"]:
            reference_fail.append(name)
        assert max(abs(np.subtract(x["errors"],x["recheck"])))==x["replay"]
        assert x["field_gap"]<=1e-9 and x["jacobian"]<=1e-6
        jac.append(x["jacobian"])
        with np.load(d/file) as z:
            w,c,info = z["w"],z["centers"],z["info"]
            assert w.shape==(k+1,r+3) and c.shape==(k+1,3) and info.shape==(k,6)
            assert all(v.dtype==np.float64 and np.isfinite(v).all() for v in (w,c,info))
            assert np.max(np.abs(np.exp(2j*np.pi*(c-c[0]-np.cumsum(w[:,-3:],axis=0)))-1))<1e-10
            valid = np.all((info[:,0]==1)&(info[:,1]<=P["tolerances"][level]))
            assert valid==x["valid"] and info[:,3].max()<=P["lm_budget"]
            if not valid:
                invalid.append(name)
        if "negative" in x:
            assert len(x["negative"])==2 and min(x["negative"])>1e-9
            negatives.append(x["negative"])

    for ci,c in enumerate(res["cases"]):
        expected = [*rng.uniform(0,1,3),rng.uniform(.12,.24),rng.uniform(.6,1.4),np.exp(rng.uniform(np.log(.002),np.log(.01)))]
        assert np.allclose(c["params"],expected,rtol=1e-14,atol=1e-15)
        if kind=="core":
            score(c["reference"],max(P["steps"]))
            refgap = c["reference"]["e"]
            runs = c["runs"]
            expected_keys = set()
            pairs = set()
            for r in P["widths"]:
                for k in P["steps"]:
                    for lev in P["tolerances"]:
                        key = f"{r}_{k}_{lev}"
                        expected_keys.add(key)
                        witness(runs[key],key,k,r,lev,k,refgap)
                        if k>20:
                            pairs.add(key)
                        if lev!="control":
                            x = runs[key]
                            assert x["contamination"]>=0 and x["tolerance_ok"]==(x["contamination"]<=min(1e-6,.01*x["e"]))
                            if not x["tolerance_ok"]:
                                tolerance_fail.append(x["file"])
            assert set(c["differences"])==pairs and all(np.isfinite(x) and x>=0 for x in c["differences"].values())
            for p in P["quad"][:-1]:
                key = f"q{p}"
                witness(runs[key],key,20,64,"tight",20,refgap)
                expected_keys.add(key)
                assert all(np.isfinite(v) and v>=0 for v in c["quad"][str(p)].values())
            assert set(runs)==expected_keys
            reproduction.append(abs(runs["64_20_tight"]["e"]-old[ci]))
            for k in P["steps"]:
                item = c["time"][str(k)]
                score(item,20)
                assert item["reference_ok"]==(refgap<=min(1e-5,.01*item["e"]))
            assert set(c["classical"])=={f"{s}_{n}_{k}" for n in P["comparators"] for s in ("cnab2","rk4") for k in P[s]}
            for key,x in c["classical"].items():
                if x.get("failed"):
                    assert not x["reference_ok"] and x["failed"] in ("score","nonfinite")
                    if x["failed"]=="score":
                        assert x["replay"]==max(abs(np.subtract(x["errors"],x["recheck"])))>1e-9
                    else:
                        assert x["e"] is None
                    failed_comparators.append(dict(case=ci,key=key,reason=x["failed"],e=x["e"],gap=x.get("replay")))
                else:
                    score(x,5)
                    assert x["reference_ok"]==(refgap<=min(1e-5,.01*x["e"]))
        else:
            for n in P["space"]:
                score(c["space"][str(n)],20)
            for n in P["meshes"]:
                v = c["mesh"][str(n)]
                assert len(v["tail"])==21 and np.isfinite(v["tail"]).all()
                ref = v["reference"]
                score(ref,20)
                witness(v["model"],f"m{n}",20,64,"tight",20,ref["e"])
                with np.load(out/v["model"]["file"]) as z:
                    if n==P["meshes"][0]:
                        base = (z["w"],z["centers"])
                    assert np.array_equal(base[0],z["w"]) and np.array_equal(base[1],z["centers"])
                assert len(v["timing"])==P["reps"]
                for rep,row in enumerate(v["timing"]):
                    assert set(row)==({f"{m}_{k}" for m in ("fom","model") for k in P["cost_steps"]}
                                      if n==64 else {"fom_160","model_20"})
                    for label,x in row.items():
                        assert x["query"]>0
                        assert np.max(np.abs(np.subtract(x["errors"],v["timing"][0][label]["errors"])))<=1e-9
                        if label.startswith("model_"):
                            k = int(label.split("_")[1])
                            witness(x,f"t{n}_{k}_{rep}",k,64,"prod",5,max(ref["errors"][::4]))
                            times = [x[s] for s in ("input","evolve","decode")]
                            assert min(times)>0 and abs(sum(times)-x["query"])<1e-9
                        else:
                            score(x,5)
                            assert x["reference_ok"]==(max(ref["errors"][::4])<=min(1e-5,.01*x["e"]))
    assert inventory==set(man) and negatives
    assert max(reproduction,default=0)<=1e-8, reproduction
    rec = dict(attempt=a,job=job,commit=commit,gpu=res["gpu"],seconds=int(t),result_sha256=man["output/result.json"],
               archive_sha256=sha(d/"ARCHIVE.sha256"),rollouts=len(jac),scores=len(gaps),worst=max(gaps),
               jacobian=max(jac),negative_min=np.min(negatives,axis=0).tolist(),invalid=invalid,
               reference_failed=reference_fail,tolerance_failed=tolerance_fail,reproduction=reproduction,
               failed_comparators=failed_comparators)
    return rec,res


def record(a):
    return HERE/"checks"/f"accept-{a}.json"


if __name__=="__main__":
    a = sys.argv[1]
    path = record(a)
    path.parent.mkdir(exist_ok=True)
    path.unlink(missing_ok=True)
    rec,_ = verify(a)
    path.write_text(json.dumps(rec,indent=1,sort_keys=True,allow_nan=False)+"\n")
    print("ACCEPTED",a,rec["job"],rec["rollouts"],"replay",rec["worst"],"controls",rec["negative_min"])
