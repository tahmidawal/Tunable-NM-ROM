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
import io, zipfile


def load(path):
    return json.loads(path.read_text())


def manifest(d, name):
    lines = (d/name).read_text().splitlines()
    files = {p:h for h,p in (line.split(None,1) for line in lines)}
    assert len(files)==len(lines)
    return files


def verify(a):
    kind = a.split("_")[0]
    run = HERE/"runs"/a
    d = run/"archive"
    out = d/"output"
    job = (run/"job.id").read_text().strip()
    assert job.isdigit()
    id_,name,state,t,code,tres,folder = (run/"accounting.txt").read_text().strip().split("|")
    assert (id_,name,state,code,folder)==(job,"n3_"+a,"COMPLETED","0:0",f"{NS}/{a}")
    assert "gres/gpu=1" in tres and 0 < int(t) <= P["hours"].get(kind,6)*3600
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
    assert prov["attempt"]==res["name"]==a and res["job"]==job
    assert sha(out/"result.json")==(out/"COMPLETE").read_text().strip()
    assert res["kind"]==kind and res["config"]==P and res["x64"] and res["backend"]=="gpu"
    assert res["precision"]=="highest" and "H200" in res["gpu"] and res["gpu"].split(",")[0] in log
    isold=kind=="replay"; dev=kind in ("dev","fine")
    n=64 if dev or kind=="verify" else 128 if isold else int(kind[4:])
    N=P["oldcount" if isold else "devcount" if dev else "heldcount"]
    assert res["seed"]==P["published" if isold else "development" if dev else "fresh"]
    assert len(res["parameters"])==N and len(set(map(tuple,res["parameters"])))==N
    rng=np.random.default_rng(res["seed"])
    params=[[ *rng.uniform(0,1,3),rng.uniform(.06,.12),rng.uniform(.6,1.4),
              np.exp(rng.uniform(np.log(.0005),np.log(.0025)))] for _ in range(N)]
    np.testing.assert_allclose(params,res["parameters"],rtol=1e-14,atol=0)
    hashes=manifest(HERE,"MODELS.sha256")
    assert res["hashes"]=={k:h for k,h in hashes.items() if isold or re.search(f"_{n}([.]|/)",k)}
    models={}; gaps=[]; neg=[]; checks=[]; rejected=0
    def scan(row):
        nonlocal rejected
        if isinstance(row,list):
            for x in row:
                if isinstance(x,dict):scan(x)
        elif isinstance(row,dict):
            if row.get("failed"):rejected+=1
            elif "errors" in row:
                e=np.array(row["errors"])
                assert np.isfinite(e).all() and e.min()>=0 and max(e[1:])==row["e"]
                assert 0<=row["replay"]<=1e-9
                if "recheck" in row:assert np.max(np.abs(e-row["recheck"]))<=1e-9
                if "file" in row:
                    assert row["file"] not in models and row["field_gap"]<=1e-9
                    models[row["file"]]=row["sha256"]
                    gaps.extend([row["field_gap"],row["replay"]])
                    if "negative" in row:
                        assert len(row["negative"])==2 and min(row["negative"])>1e-9
                        neg.append(row["negative"])
            for v in row.values():
                if isinstance(v,(dict,list)):scan(v)
    scan(res)
    assert neg and models
    seen=set()
    for f in out.glob("W_*.npz"):
        with zipfile.ZipFile(f) as z:
            for name in z.namelist():
                b=z.read(name)
                assert name not in seen and hashlib.sha256(b).hexdigest()==models[name]
                seen.add(name)
                with np.load(io.BytesIO(b)) as w:
                    coeff,c=w["w"],w["centers"]
                    assert coeff.dtype==np.float64 and np.isfinite(coeff).all()
                    err=np.exp(2j*np.pi*(c-c[0]-np.cumsum(coeff[:,-3:],0)))-1
                    assert np.abs(err).max()<1e-9
    assert seen==set(models)
    if kind in ("fine","verify"):
        assert len(res["refined"])==N and res["refconfig"]==dict(N=384,high=6400,low=3200,base=256,repair=dev)
        for row in res["refined"]:
            chk=row["check"]
            for what in ["half","tail","space"]:
                assert len(chk["frames"][what])==21 and max(chk["frames"][what])==chk[what]
            for m,errs in chk["frames"]["project"].items():
                assert len(errs)==21 and max(errs)==chk["project"][m]
    if dev:
        assert len(res["dev"])==N and res["tensor"]<=1e-9
        for row in res["dev"]:
            assert len(row["rows"])==68 and len(row["quad"])==7
            assert len(row["mesh"])==4 and len(row["cost"])==(4 if kind=="dev" else 0)
            for panel in row["cost"].values():
                for cols in panel.values():
                    assert len(cols)==5 and min(c["query"] for c in cols)>0
    elif kind!="verify":
        assert len(res["refs"])==N
        assert set(res["panels"])==({f"{x}_{b}" for x in P["N"] for b in (5,10,20)} if isold else {f"{n}_{b}" for b in (5,20)})
        for label,panel in res["panels"].items():
            b=int(label.split("_")[1]); rows=panel["rows"]
            if not isold:
                sol={f"{s}|{m}|{t}" for m in P["solverN"] for s in ["cnab2","rk4"] for t in P[s] if t%b==0}
                sol.update(f"fd|{m}|{t}" for m in (32,48,64) for t in (20,40))
                assert set(rows)-set(panel["settings"])==sol and len(panel["settings"])==8
            for key,row in rows.items():
                head=key.startswith(("r64_","r96_","r128_","r192_"))
                assert len(row["scores"])==(8 if isold and not head else N)
                assert set(map(int,row["timed"]))==set(range(0,N,16 if isold else 2))
                for i,x in row["timed"].items():
                    assert len(x["ms"])==9 and np.isfinite(x["ms"]).all() and min(x["ms"])>0
                    base=row["scores"][int(i)//(16 if isold and not head else 1)]
                    y=x["score"]
                    assert base.get("failed")==y.get("failed")
                    if not y.get("failed"):
                        tol=1e-9 if head else 1e-7
                        d=float(np.max(np.abs(np.subtract(base["errors"],y["errors"]))))
                        assert d<=tol and x["gap"]<=tol
                        checks.append(d)
            panel["stability"]=stability(rows)
        if isold:
            old=load(HERE/"archive.json")
            assert len(res["control"])==len(old["rows"])==96
            for row in res["control"]:
                original={k:v for k,v in row.items() if k not in ["repeat","gap"]}
                assert original in old["rows"] and row["gap"]<=1e-7
                p=res["panels"][f'{row["n"]}_{row["b"]}']["rows"]
                def ms(k):return np.median([t["ms"] for t in p[k]["timed"].values()])
                assert abs(row["repeat"]-ms(row["solver"])/ms(row["arm"]))<1e-10
                expected=old["arms"][str(row["n"])][row["arm"]]
                fresh=np.array([a["errors"] for a in p[row["arm"]]["scores"]])
                assert np.max(np.abs(fresh-np.array(expected)[:,::(len(expected[0])-1)//row["b"]]))<=1e-7
    audit=dict(attempt=a,job=job,seconds=int(t),commit=commit,gpu=res["gpu"],seed=res["seed"],
               states=len(seen),replay=max(gaps),checks=max(checks,default=0),rejected=rejected,
               swap=min(x[0] for x in neg),shift=min(x[1] for x in neg),controls=len(neg))
    return res,audit

def stability(rows):
    out={}
    for key,row in rows.items():
        v=list(row["timed"].values())
        if "before" not in v[0]:continue
        a,b,c=[np.median([x[k] for x in v]) for k in ["before","ms","after"]]
        out[key]=dict(block=b/a,end=c/a,ok=bool(1/1.10<=b/a<=1.25 and 1/1.10<=c/a<=1.10))
    assert len(out)==2
    return out

if __name__=="__main__":
    for name in sys.argv[1:]:
        res,report=verify(name)
        if res["control"]:
            report["published_gap"]=max(x["gap"] for x in res["control"])
        print(json.dumps(report))
