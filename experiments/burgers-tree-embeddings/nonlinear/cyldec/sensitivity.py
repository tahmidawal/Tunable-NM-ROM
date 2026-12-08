"""Derive numerical-sensitivity evidence from exact, audited invocations."""
import common as C
import argparse,json
from pathlib import Path

KEYS=('CD_max','CL_max','St','dp')
DEFAULTS=dict(re=100.,eta=5e-5,smooth=.15,inset=2.,startup_factor=.8,
              startup_until=0.,pressure_backend='cg',pressure_degree=None,
              sample=.002,window=2.,no_body=False)

def read(entry):
    path=Path(entry['file']);data=json.loads(path.read_text())
    assert data.get('evidence_audit',{}).get('accepted'),'Use checksum-retained, source-audited evidence'
    rows=[r for r in data['rows'] if r['key']==entry['key'] and r.get('panel')==entry.get('panel')]
    assert len(rows)==1,(entry,len(rows))
    row=rows[0];config={**DEFAULTS,**row.get('invocation_config',data['config'])}
    return row,config,dict(file=str(path),sha256=C.sha(path),key=row['key'],panel=row.get('panel'))

def compare(base,check,kind,reference):
    b,bc,bp=read(base);r,rc,rp=read(check)
    # Verify the intended one-factor experiment. Output directories, repeated
    # execution and cache clearing affect cost, not the force discretization.
    changing={'half_step':{'dt_factor','startup_factor'},'poisson':{'poisson_tol'},
              'space':{'plan'},'mask':{'smooth','inset'},'backend':{'pressure_backend','poisson_tol'}}[kind]
    ignored={'out','repeat','clear_cache','plan'}|changing
    differences={k:[bc.get(k),rc.get(k)] for k in set(bc)|set(rc) if k not in ignored and bc.get(k)!=rc.get(k)}
    assert not differences,('uncontrolled configuration changes',differences)
    if kind!='space':assert b['setting']==r['setting']
    if kind=='half_step':
        assert rc['dt_factor']==bc['dt_factor']/2
        if bc['startup_until']>0:assert rc['startup_factor']==bc['startup_factor']/2
    if kind=='poisson':
        assert bc['pressure_backend']==rc['pressure_backend']=='cg','Direct solves do not have tolerance sweeps'
        assert abs(rc['poisson_tol']/bc['poisson_tol']-.1)<1e-12
    if kind=='backend':
        assert bc['pressure_backend']=='direct' and rc['pressure_backend']=='cg' and rc['poisson_tol']<=1e-8
    gaps={k:abs(r['statistics'][k]-b['statistics'][k])/reference[k] for k in KEYS}
    force_gate=bool(b.get('force_admitted') and r.get('force_admitted'))
    return dict(kind=kind,base=bp,check=rp,relative_statistic_changes=gaps,
                threshold=.003,changes_pass=all(v<.003 for v in gaps.values()),
                both_force_admitted=force_gate,qualified=force_gate and all(v<.003 for v in gaps.values()),
                note='Accuracy-only comparison; no wall-time ratios across allocations.')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plan',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    path=Path(a.plan);plan=json.loads(path.read_text());rows=[]
    for entry in plan['checks']:
        rows.append(compare(entry['base'],entry['check'],entry['kind'],plan['reference']))
    C.save(a.out,dict(plan_sha256=C.sha(path),reference=plan['reference'],checks=rows,
                      all_requested_checks_qualified=all(r['qualified'] for r in rows)))
if __name__=='__main__':main()
