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
    assert all(np.isfinite(t) and t>0 for t in row["times"])
    assert len(row["witnesses"])==(reps if model else 0)
    for name,digest in row["witnesses"]:
        assert sha(out/name)==digest
    assert len(row["iterations"])==len(row["failures"])==len(row["errors"])==len(row["checks"])==reps
    ok = all(f==0 for f in row["failures"])
    rejected = row.get("rejected",[])
    assert len({b["rep"] for b in rejected})==len(rejected)
    for bad in rejected:
        a,b = bad["primary"],bad["second"]
        assert not model and len(a)==len(b)==frames
        assert 0<=bad["rep"]<reps
        assert row["errors"][bad["rep"]] is None and min(max(a),max(b))>1
        assert np.isfinite([a,b]).all() and np.max(abs(np.subtract(a,b)))<=GATE*max(a)
    gaps = []
    for a,b in zip(row["errors"],row["checks"]):
        if a is None:
            assert b is None
            ok = False
            continue
        assert len(a)==len(b["errors"])==frames and min(a)>=0
        drift = np.max(np.abs(np.subtract(a,b["errors"])))
        assert drift<=GATE and 0<=b["field"]<=GATE
        gaps.append(max(drift,b["field"]))
        ok &= max(a)<=1
    if None not in row["errors"]:
        assert row["e"]==np.median(np.max(row["errors"],axis=1))
    else:
        assert row["e"] is None
    assert ok==row["valid"]
    return gaps


def retry_evidence(run,r):
    """A3 required a full repeat with identical inputs and development rule."""
    old = run.with_name("n3_1")/"archive"/"output"
    previous = read_json(old/"result.json")
    assert not previous["complete"] and not previous["held"]
    for k in ("config","menu","checkpoint","hashes"):
        assert r[k]==previous[k]
    assert read_json(old/"decision.json")==dict(decision=previous["decision"],dev=previous["dev"])
    assert [c["params"] for c in r["dev"]]==[c["params"] for c in previous["dev"]]
    prior = choose(previous["dev"])
    assert prior==previous["decision"]
    for k in ("multiplier","failures","pairs"):
        assert r["decision"][k]==prior[k]
    delta = abs(prior["ratio"]-r["decision"]["ratio"])
    assert delta<=GATE
    expected = git("show",r["commit"]+":experiments/conv-ns3d/v2/MODELS.sha256").decode()
    hashes = {path:digest for digest,path in (line.split() for line in expected.splitlines())}
    assert r["hashes"] and all(hashes[path]==digest for path,digest in r["hashes"].items())
    return dict(ratio_delta=delta,hashes=len(r["hashes"]))


def corrected_result(r):
    """View the same query records against the A5 extrapolated reference."""
    held = []
    for case in r["held"]:
        rows = {}
        for key,row in case["rows"].items():
            rows[key] = row["corrected"].copy()
            if "gap" in row:
                # Shared returned fields and normalization imply the same probe movement.
                rows[key]["gap"] = row["gap"]
        held.append(dict(case,rows=rows,truth=dict(case["truth"],eps=case["truth"]["corrected_eps"])))
    return dict(r,held=held,audit=r["corrected_audit"])


def check_corrected(r,out):
    alt = corrected_result(r)
    audit = alt["audit"]
    gaps,replays = [],0
    for original,c in zip(r["held"],alt["held"],strict=True):
        truth = original["truth"]
        assert np.isfinite(c["truth"]["eps"]) and c["truth"]["eps"]>=0
        assert abs(truth["eps"]-truth["correction"])<=GATE
        for key,s in r["menu"].items():
            row,dual = original["rows"][key],c["rows"][key]
            assert all(row[k]==dual[k] for k in ("witnesses","times","iterations","failures"))
            reps = len(row["times"]) or 1
            calls = verify_row(dual,s["kind"],r["config"]["frames"],reps,out)
            gaps.extend(calls)
            if s["kind"]!="full":
                replays += len(calls)
            for a,b in zip(row["errors"],dual["errors"],strict=True):
                assert np.max(np.abs(np.subtract(a,b)))<=truth["correction"]+GATE
    assert len(gaps)==audit["checks"] and replays==audit["replays"]
    assert max(gaps)==audit["max"] and audit["max"]<=GATE
    for model in (True,False):
        subset = [v for k,v in audit["controls"].items()
                  if k.startswith("held1_rows_") and k.startswith("held1_rows_R")==model]
        assert subset and min(min(v) for v in subset)>GATE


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
    log = (archive/f"logs/{job}.out").read_text()
    err = (archive/f"logs/{job}.err").read_text()
    receipt = dict(attempt=run.name,job=job,state=fields[2],commit=commit,elapsed=int(fields[3]))
    if fields[2]!="COMPLETED":
        assert run.name=="n3_1" and fields[2]=="FAILED"
        failure = re.search(r"AssertionError: \(np.str_\('([^']+)'\), 0.0, ([^)]*)\)",err)
        assert failure and "held 0 reference" in log and "held 0 verified" not in log
        old = read_json(archive/"output/result.json")
        assert old["job"]==job and old["commit"]==commit and old["gpu"] in log
        receipt.update(gpu=old["gpu"],key=failure[1],drift=float(failure[2]))
        return receipt,None
    assert fields[4]=="0:0"
    check_files(archive,"OUTPUTS.sha256",["output"])
    for text in ["source_commit="+commit+" job="+job,"jax_backend=gpu","x64=True precision=highest","ALL-DONE"]:
        assert text in log
    assert not re.search(r"out of memory|RESOURCE_EXHAUSTED|captured constants|captured.*bytes|no space left|OOM|Traceback",log+err,re.I)
    assert all("hwloc_set_cpubind() failed" in line for line in err.splitlines() if line.strip()),err[:512]
    receipt["affinity_errors"] = err.count("hwloc_set_cpubind() failed")
    out = archive/"output"
    r = read_json(out/"result.json")
    assert r["panel"]==panel and r["job"]==job and r["commit"]==commit and r["complete"] and not r["smoke"]
    assert r["backend"]=="gpu" and r["precision"]=="highest" and r["x64"] and r["gpu"] in log
    assert r["config"]==cfg and len(r["dev"])==PLAN["dev"] and len(r["held"])==PLAN["cases"]
    assert r["decision_sha256"]==sha(out/"decision.json")
    assert read_json(out/"decision.json")==dict(decision=r["decision"],dev=r["dev"])
    assert choose(r["dev"])==r["decision"] and r["menu"]==specs(panel,cfg,r["decision"]["multiplier"])
    assert log.index("development decision")<log.index("held 0 reference")
    if panel=="n3":
        receipt["retry"] = retry_evidence(run,r)
    assert ("corrected_audit" in r)==(run.name=="b3_2")
    if run.name=="b3_2":
        first = read_json(run.with_name("b3_1")/"archive/output/result.json")
        assert all(r[k]==first[k] for k in ("menu","checkpoint","config"))
        assert all(r["decision"][k]==first["decision"][k] for k in ("multiplier","pairs","failures"))
        assert abs(r["decision"]["ratio"]-first["decision"]["ratio"])<=GATE
        for part in ("dev","held"):
            assert [c["params"] for c in r[part]]==[c["params"] for c in first[part]]
        check_corrected(r,out)
        alt = r["corrected_audit"]
        assert f'corrected verified {alt["checks"]} {alt["max"]}' in log
    controls = r["audit"]["controls"]
    for model in (True, False):
        subset = [v for k,v in controls.items() if k.startswith("held1_rows_") and k.startswith("held1_rows_R")==model]
        assert subset and max(min(v) for v in subset)>GATE
    assert r["audit"]["max"]<=GATE
    cases = set()
    gaps, replays, witnesses = [],0,set()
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
                    if row.get("rejected"):
                        assert panel=="n3" and s["kind"]=="full"
                    calls = verify_row(row,s["kind"],cfg["frames"],PLAN["reps"] if timed else 1,out)
                    gaps.extend(calls)
                    if s["kind"]!="full":
                        replays += len(calls)
                        for rep,(filename,_) in enumerate(row["witnesses"]):
                            assert filename==f"{part}{i}_{name}_{key}_{rep}.npz"
                            witnesses.add(filename)
    assert witnesses=={p.name for p in out.glob("*.npz")}
    assert len(gaps)==r["audit"]["checks"] and replays==r["audit"]["replays"]
    assert max(gaps)==r["audit"]["max"]
    assert f'verified {len(gaps)} {max(gaps)}\nALL-DONE' in log
    receipt.update(gpu=r["gpu"],panel=panel,result=sha(out/"result.json"))
    return receipt,r
