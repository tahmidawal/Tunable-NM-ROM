"""A1 reproducibility check. Earlier wrong-time restart rows are never candidates."""
from pathlib import Path
import numpy as np
from accept import load

def confirm(old,new):
    assert new['task']==old['task'] and old['parameters']==new['parameters']
    assert old['config']==new['config'] and old['rows'].keys()==new['rows'].keys()
    gaps=new['meta']['first_block']
    assert len(gaps)==2*len(new['config']['widths']) and max(gaps.values())<1.e-12
    bad=0
    diffs=[]
    for k,row in old['rows'].items():
        if '/restart/' in k:
            bad+=1
            continue
        newrow=new['rows'][k]
        assert row['valid']==newrow['valid']
        diffs.append(float(np.max(abs(np.subtract(row['scores'],newrow['scores'])))))
    assert bad==len(gaps)*len(new['parameters'])
    return dict(retracted=bad,kept=len(diffs),gap=max(diffs),first=max(gaps.values()))

def repeat(proofs,accept_attempt,diagnostic,select):
    previous={}
    notes={}
    earlier={}
    for task,p in proofs.items():
        oldp,old=accept_attempt(task)
        new=load(Path('runs')/p['attempt']/'archive/output/result.json')
        notes[task]=confirm(old,new)
        previous[task]=oldp
        earlier[task]=diagnostic(old)
    return dict(first_attempts=previous,rechecks=notes,prior_choice=select(earlier)['winner'])
