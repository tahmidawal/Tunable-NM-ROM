"""Extract displayed percentages, compare with unrounded JSON and pin sources for REPORT.md."""
from pathlib import Path
import json,re,hashlib,subprocess
from decimal import Decimal
from statistics import median
D=Path(__file__).resolve().parent
E=D.parent
W=E.parents[1]
V=W/'2026-12-18-vlasov4d-large/experiments/vlasov4d-large'
H=W/'2026-12-18-ns2d-width/experiments/ns2d-width'
J=W/'2026-12-18-joint-refinement/experiments/joint-refinement'
P=W/'2026-11-30-jcp-paper/paper_jcp/sections'
plan=json.loads((D/'plan.json').read_text())
panels=json.loads((D/'checks/audit.json').read_text())['panels']
hashes={}
def read(path):
    key=str(path.relative_to(W)) if path.is_relative_to(W) else str(path.relative_to(W.parent))
    hashes[key]=hashlib.sha256(path.read_bytes()).hexdigest()
    return path.read_text()
def data(path):return json.loads(read(path))
def verify(s,v):
    assert s.endswith('%')
    a=Decimal(s[:-1])
    assert abs(float(a)-100*v) <= .501*10**a.as_tuple().exponent,(s,v)
    return s
def pct(line):return re.findall(r'[0-9.]+%',line)
def row(line):return [w.strip() for w in line.strip('|').split('|')]
def first(s,prefix):
    return next(x for x in s.splitlines() if x.startswith(prefix))
def extract():
    documents={}
    cost=read(E/'cost-split/REPORT.md')
    for folder in [E/'cost-split',E/'conv-complexity',E/'conv-ns2d',E/'conv-ns3d',E/'vlasov4d',E/'jcp-references',V,J,H]:
        for f in sorted(folder.glob('DESIGN*.md')):read(f)
        for f in sorted(folder.glob('REPORT*.md')):read(f)
    for f in sorted(P.glob('*.tex')):read(f)
    read(W.parent/'reports/2026-12-19-convergence-cost-notes/main.tex')
    for tag,c in plan.items():
        x=panels[tag]
        score,count=x['accuracy']
        if tag!='beam':
            lines=cost.split('### '+c['name']+'\n')[1]
            printed=row(first(lines,f'| {c["side"]} | ROM |'))[6]
            verify(printed,median(map(max,c['target'])))
        if tag in ('b2','b3'):
            y=read(E/'conv-complexity/REPORT.md')
            acc=row(first(y,f'| {c["d"]}D | {c["width"]} | {c["setup"]["tests"]} | {count} |'))[4]
        elif tag=='easy':
            y=read(E/'conv-ns2d/REPORT-v2.md')
            acc=pct(y.split('LSPG medians are ')[1].splitlines()[0])[1]
        elif tag=='shear':
            y=read(E/'conv-ns2d/REPORT.md')
            acc=pct(first(y,'- Post-data S1 used'))[1]
        elif tag=='hard':
            lines=read(E/'conv-ns3d/v2/MATCHES.md').split('## $128^3$ · every 0.04')[1]
            plain=row(first(lines,f'| {c["width"]} | accurate | {c["steps"]} | {c["rule"]} | median'))[5]
            acc=f'{Decimal(plain)*100:g}%'
            acc=acc.rstrip('%').rstrip('0')+'%'
        elif tag=='beam':
            acc=printed=pct(first(read(V/'REPORT.md'),'**Registered V2.'))[0]
        else:
            acc=pct(first(read(E/'vlasov4d/REPORT.md'),'At $T='))[1 if tag=='landau' else 2]
        documents[tag]=dict(printed=printed,accuracy=verify(acc,score))
        print(tag,documents[tag])
    h=data(E/'conv-ns3d/v2/checks/pair128.json')['result']
    cfg=dict(cube=data(E/'conv-ns3d/v2/plan.json'),
      dense=next(x['target'] for x in h['128_20']['rows'] if x['arm']=='r96_head' and x['stat']=='median'),
      pair=data(E/'conv-ns2d/v2/study.json'),shear=data(E/'conv-ns2d/v3/study.json'),
      pad=data(D/'checks/bankB.json')['meshes']['128']['operator_checks']['pad_mesh'],
      pod=pct(first(read(H/'REPORT.md'),'GAL with the training POD bank').split('LSPG with')[1])[1],
      paper=subprocess.check_output(['git','-C',str(P),'rev-parse','HEAD'],text=True).strip())
    for tag in ['landau','stream']:
        v=data(W/plan[tag]['accuracy_source']['file'])
        cfg[tag]={k:v[k] for k in ('lo','hi','train','seeds','tolerances')}
    beam=data(W/plan['beam']['history']['file'])
    cfg['beam']={k:beam[k] for k in ('modes','sigma','box','seeds','tolerance')}
    check=data(H/"checks/fits.json")["floors"]["LSPG"][0]
    verify(cfg["pod"],check["median"][1])
    cfg["pod_steps"]=check["steps"]
    def ladder(raw,outputs,sizes,cases):
        rows={}
        for a in raw["rows"]:
            scores=[max(z["errors"][-outputs:]) for z in a["runs"] if z["part"]=="total" and z["rep"]==0 and z["ok"]]
            if a["accepted"]:assert len(scores)==cases
            rows.setdefault(a["side"],{})[a["method"]]=median(scores) if a["accepted"] else None
        return {s:rows[s] for s in sizes}
    for tag,c in plan.items():
        if tag=="beam":continue
        raw=data(W/c["history"]["file"])
        rows=ladder(raw,c['outputs'],c['sizes'],len(c['target']))
        documents[tag]["ladder"]=rows
        assert rows[c["side"]]["Model"]==median(map(max,c["target"]))
    # Separate job under cost-split amendment A2, never fill the original rejected cells.
    raw=data(E/'cost-split/runs/fine_1/archive/output/result.json')
    meta={k:raw[k] for k in ('job','gpu','jax_backend','dtype','precision','commit','config')}
    c=meta['config']
    for key in ['seed','ref','steps','score','outputs','width','sizes','rule','full']:
        assert c[key]==plan['hard'][key]
    assert meta['jax_backend']=='gpu' and meta['dtype']=='float64' and meta['precision']=='highest'
    meta['ladder']=ladder(raw,c['outputs'],c['sizes'],len(plan['hard']['target']))
    documents['hard']['sensitivity']=meta
    return dict(config=cfg,citations=documents,source_hashes=hashes)
if __name__=='__main__':
    import sys
    dst=D/'checks/context.json'
    val=json.dumps(extract(),indent=2,ensure_ascii=False)+'\n'
    if '--check' in sys.argv:assert dst.read_text()==val
    else:dst.write_text(val)
