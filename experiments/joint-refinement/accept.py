"""Check complete pulled attempts against their original source revisions."""
import json
from pathlib import Path
import subprocess
import hashlib
import re
import numpy as np
from study import PLAN, choose, specs, sha, GATE

ROOT = Path(__file__).resolve().parents[2]
NS = "/cluster/tufts/paralab/tawal01/joint-refinement"


def read_json(p):
    return json.loads(p.read_text())


def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args])


def check_files(directory,manifest,folders):
    wanted = {str(f.relative_to(directory)) for folder in folders for f in (directory/folder).rglob("*") if f.is_file()}
    paths = set()
    for line in (directory/manifest).read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        assert filename in wanted and sha(directory/filename)==digest,filename
        paths.add(filename)
    assert wanted==paths


def check_inputs(run,commit):
    archive = run/"archive"
    assert (archive/"MANIFEST.sha256").read_bytes()==(run/"MANIFEST.sha256").read_bytes()
    seen = set()
    for line in (run/"MANIFEST.sha256").read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        filename = filename.removeprefix("./")
        seen.add(filename)
        if filename=="COMMIT":
            assert sha(run/filename)==digest and (archive/filename).read_text().strip()==commit
            continue
        if filename=="run.sbatch":
            assert sha(run/filename)==digest
            filename = "cluster/job.sh"
        path = filename if filename.startswith("experiments/") else "experiments/joint-refinement/"+filename
        assert hashlib.sha256(git("show",f"{commit}:{path}")).hexdigest()==digest,path
    assert {"COMMIT","study.py","plan.json","DESIGN.md","run.sbatch"}<=seen


def verify_row(row,kind,frames,reps,out):
    model = kind!="full"
    assert len(row["times"]) in (0,reps)
    assert all(t>0 for t in row["times"])
    assert len(row["witnesses"])==(reps if model else 0)
    for name,digest in row["witnesses"]:
        assert sha(out/name)==digest
    assert len(row["iterations"])==len(row["failures"])==len(row["errors"])==len(row["checks"])==reps
    ok = all(f==0 for f in row["failures"])
    for bad in row.get("rejected",[]):
        a,b = bad["primary"],bad["second"]
        assert not model and len(a)==len(b)==frames
        assert row["errors"][bad["rep"]] is None and min(max(a),max(b))>1
        assert np.isfinite([a,b]).all() and np.max(abs(np.subtract(a,b)))<=GATE*max(a)
    for a,b in zip(row["errors"],row["checks"]):
        if a is None:
            assert b is None
            ok = False
            continue
        assert len(a)==len(b["errors"])==frames and min(a)>=0
        assert np.max(np.abs(np.subtract(a,b["errors"])))<=GATE and b["field"]<=GATE
        ok &= max(a)<=1
    if None not in row["errors"]:
        assert row["e"]==np.median(np.max(row["errors"],axis=1))
    else:
        assert row["e"] is None
    assert ok==row["valid"]


def verify(run):
    assert re.fullmatch("(b[23]|n[23]|sh|v[lt])_[0-9]+",run.name)
    panel = run.name.split("_")[0]
    cfg = PLAN["panels"][panel]
    job = (run/"job.id").read_text().strip()
    commit = (run/"COMMIT").read_text().strip()
    assert job.isdigit() and len(commit)==40
    fields = (run/"accounting.txt").read_text().strip().split("|")
    assert fields[:2]==[job,"jr_"+run.name] and fields[6]==NS+"/"+run.name
    assert "gres/gpu=1" in fields[5] and int(fields[3])<=3600*int((run/"limit").read_text())+60
    assert (run/"removed.txt").read_text().strip()=="removed "+fields[6]
    before,after = (run/"submit.txt").read_text().split("AFTER\n")
    assert fields[6] not in before and after.count(fields[6])==1
    assert "Submitted batch job "+job in before and before.count(" jr_")<8
    archive = run/"archive"
    check_inputs(run,commit)
    check_files(archive,"TRANSFER.sha256",["logs","output"])
    receipt = dict(attempt=run.name,job=job,state=fields[2],commit=commit,elapsed=int(fields[3]))
    if fields[2]!="COMPLETED":
        return receipt,None
    assert fields[4]=="0:0"
    check_files(archive,"OUTPUTS.sha256",["output"])
    log = (archive/f"logs/{job}.out").read_text()
    err = (archive/f"logs/{job}.err").read_text()
    for text in ["source_commit="+commit+" job="+job,"jax_backend=gpu","x64=True precision=highest","ALL-DONE"]:
        assert text in log
    assert not re.search(r"out of memory|RESOURCE_EXHAUSTED|captured constants|captured.*bytes|no space left|OOM|Traceback",log+err,re.I)
    out = archive/"output"
    r = read_json(out/"result.json")
    assert r["panel"]==panel and r["job"]==job and r["commit"]==commit and r["complete"] and not r["smoke"]
    assert r["backend"]=="gpu" and r["precision"]=="highest" and r["x64"] and r["gpu"] in log
    assert r["config"]==cfg and len(r["dev"])==PLAN["dev"] and len(r["held"])==PLAN["cases"]
    assert r["decision_sha256"]==sha(out/"decision.json")
    assert read_json(out/"decision.json")==dict(decision=r["decision"],dev=r["dev"])
    assert choose(r["dev"])==r["decision"] and r["menu"]==specs(panel,cfg,r["decision"]["multiplier"])
    controls = r["audit"]["controls"]
    for model in (True, False):
        subset = [v for k,v in controls.items() if k.startswith("held1_rows_") and k.startswith("held1_rows_R")==model]
        assert subset and max(min(v) for v in subset)>GATE
    assert r["audit"]["max"]<=GATE
    cases = set()
    for part in ["dev","held"]:
        for i,c in enumerate(r[part]):
            assert c["case"]==i and np.isfinite(c["truth"]["eps"])
            params = json.dumps(c["params"],sort_keys=True)
            assert params not in cases
            cases.add(params)
            groups = [("rows",r["menu"])] if part=="held" else [
                ("base",specs(panel,cfg,1,False)),("twice",specs(panel,cfg,2,False))]
            for name,menu in groups:
                assert set(c[name])==set(menu)
                for key,s in menu.items():
                    timed = part=="held" and s["kind"]!="sensitivity"
                    row = c[name][key]
                    assert len(row["times"])==(PLAN["reps"] if timed else 0)
                    verify_row(row,s["kind"],cfg["frames"],PLAN["reps"] if timed else 1,out)
    receipt.update(gpu=r["gpu"],panel=panel,result=sha(out/"result.json"))
    return receipt,r
