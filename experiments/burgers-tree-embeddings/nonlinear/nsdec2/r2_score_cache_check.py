"""CPU-only identity and mutation checks for the untimed score cache."""
import copy
import pickle
import numpy as np
import common as C
from scorecache import ExactFieldCache,POLICY


def main():
    states=[
        [dict(level=3,kind='dec',ids=np.array([1,2]),theta=np.arange(8.).reshape(2,4))],
        dict(lev=np.array([2]),idx=np.array([[0,1]]),kind=np.array([1]),theta=np.arange(8.)[None],psi=np.arange(16.).reshape(1,4,4)),
        (np.array([2]),np.array([[0,1]]),np.arange(48.).reshape(1,3,4,4)),
        np.arange(12.).reshape(3,4).astype(np.complex128)*(1+2j),
    ]
    rows=[]
    for state in states:
        calls=[]
        def fields(st):
            calls.append(st)
            # The fixture's renderer depends on every permitted state byte.
            value=sum(pickle.dumps(st,protocol=5))
            return np.full((2,2),value,dtype=float),np.full((2,2),-value,dtype=float)
        cache=ExactFieldCache(fields)
        first,a=cache.evaluate([state]);again,b=cache.evaluate([copy.deepcopy(state)])
        assert not a[0]['reused'] and b[0]['reused'] and len(calls)==1
        assert all(np.array_equal(x,y) and not y.flags.writeable for x,y in zip(first[0],again[0]))
        changed=copy.deepcopy(state)
        if isinstance(changed,list):changed[0]['theta'][0,0]+=1
        elif isinstance(changed,dict):changed['psi'][0,0,0]+=1
        elif isinstance(changed,tuple):changed[2][0,0,0,0]+=1
        else:changed[0,0]+=1j
        _,c=cache.evaluate([changed]);assert not c[0]['reused'] and len(calls)==2
        assert a[0]['state_sha256']!=c[0]['state_sha256']
        rows.append(dict(format=type(state).__name__,identical_copy_reused=True,mutation_recomputed=True))
    for bad in (object(),np.array([object()],dtype=object)):
        try:ExactFieldCache(lambda st:()).evaluate([bad])
        except AssertionError:pass
        else:raise AssertionError('unsupported state was accepted')
    C.save(C.HERE/'out/r2_score_cache_check.json',dict(policy=POLICY,rows=rows,unsupported_objects_rejected=True))
    print('Exact score-cache identity/mutation fixtures passed; no GPU work')


if __name__=='__main__':main()
