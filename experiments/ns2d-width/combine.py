"""Final paired fits with old and new matched queries kept in separate jobs."""
import numpy as np
from pathlib import Path
from analyze import decision,accept_attempt,check,matches,floor,dump,clean
from accept import load,sha
from plan import C
from describe import describe
from validate import verify_order,verify_frozen,check_width
from compare_v3 import compare

def combine(held):
    selected=load(Path('checks/decision.json'))
    assert selected==decision([p['attempt'] for p in selected['proofs'].values()])
    assert selected['sha256']==sha(Path('frozen.npz'))
    assert C['which']==selected['winner']['bank'] and C['full']==(selected['winner']['test']=='full')
    old=Path('../conv-ns2d/v3')
    prior=load(old/'checks/fits.json')
    assert all(C[k]==v for k,v in prior['config'].items())
    original=dict(GAL=prior['q4']['GAL'],LSPG=prior['extension']['refined'],
                  projection=prior['extension']['projection'],match=prior['match'])
    past=old/'runs/wmatch2/archive/output/result.json'
    assert sha(past)==prior['inventory']['match2']['gate']['hashes']['result.json']
    oldrun=load(past)
    check(oldrun,original['match'])
    old_gap=verify_order(oldrun)
    assert clean(matches(oldrun['rows']))==original['match']
    proofs=dict(selected['proofs'])
    paths={}
    records={}
    for a in held:
        p,res=accept_attempt(a)
        verify_frozen(res)
        assert res['parameters']==oldrun['parameters']
        assert res['task'] not in proofs
        proofs[res['task']]=p
        if res['task']=='match':
            m=clean(matches(res['rows']))
            check(res,m)
            new_gap=verify_order(res)
            newrun=res
        else:
            paths[a]=floor(res)
            for method,row in paths[a].items(): check_width(res,method,row)
    assert 'floor' in proofs and 'match' in proofs
    baseline=compare(old,prior,proofs,newrun,oldrun)
    for method in C['methods']:
        levels=sorted([v[method] for v in paths.values() if method in v],key=lambda a:a['steps'])
        for x,y in zip(levels,levels[1:]):
            assert not x['converged'] and x['steps']*2==y['steps']
        v=levels[-1]
        assert v['converged'] or v['steps']==10240,('Needs further refinement',method,v['steps'])
        v['repaired']=v['converged'] and v['ci'][1]<.1 and v['median'][-1]<original[method]['median'][-1] and all(
            b<=1.1*a for a,b in zip(v['median'],v['median'][1:]))
        records[method]=levels
    budget={k:int(s) for k,s in (line.split() for line in Path('checks/allocated-width').read_text().splitlines())}
    jobs={p['attempt']:p for p in proofs.values()}
    jobs.update(selected["a1"]["first_attempts"])
    assert set(jobs)==set(budget) and sum(budget.values())<=3600*C['gpu_hours']
    assert all(v['seconds']<=budget[k] for k,v in jobs.items())
    assert all(Path("runs",a,"deleted").is_file() for a in jobs)
    development=load(Path("runs")/proofs["refit"]["attempt"]/"archive/output/result.json")["meta"]
    original_meta=load(Path("runs")/proofs["original"]["attempt"]/"archive/output/result.json")["meta"]
    return dict(config=C,training=development["training"],banks=dict(original=original_meta["bank"],refit=development["bank"]),criteria=dict(rise=.1,upper=.1,confidence=.95),choice=selected,post=describe(selected["proofs"]),old=original,history=prior['inventory'],floors=records,match=m,
                baseline=baseline,rep_gaps=[old_gap,new_gap],jobs=jobs,hours=sum(v['seconds'] for v in jobs.values())/3600,reserved=sum(budget.values())/3600)

if __name__=='__main__':
    import sys
    dump('checks/fits.json',combine(sys.argv[1:]))
