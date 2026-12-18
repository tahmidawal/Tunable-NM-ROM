"""Adapted from conv-complexity/selfconv.py. Parseval distances include physical translation.

Wave vectors use half a Fourier plane. The real cos/sin pair carries unit energy,
so its complex amplitude (cos coefficient minus i times sin coefficient) has no
factor of two in the squared norm. Denominator comes from the job's reference.
"""
from pathlib import Path
import numpy as np
from plan import C,levels,QUAD

def halving_pairs(dts):
    """Consecutive (dt, dt/2) pairs present in a ladder, coarse to fine."""
    s = sorted(dts, reverse=True)
    return [(a, b) for a, b in zip(s, s[1:]) if abs(a / b - 2.) < 1e-9]


def calculate(res):
    root = Path('runs')/res['attempt']/'archive'/'output'
    bank = np.load(root/'bank.npz')
    G,k = bank['G'],bank['k']
    rows = res['rows']
    norms = []
    with np.load(root/'fields.npz') as refs:
        for i in range(C['cases']):
            F = refs[rows[f"gap/{C['ref_grid']}/{i}"]['ref']][0]
            norms.append(np.linalg.norm(np.fft.irfft2(F,norm='forward'))/C['ref_grid'])
    W = np.load(root/'W.npz')
    table = {}
    def record(group,keys):
        def amplitudes(key):
            y = np.stack([W[f'{key}/{i}'] for i in range(C['cases'])])[:,1:]
            a = y[:,:,:-2]@G[:,:y.shape[2]-2].T
            return (a[:,:,::2]-1j*a[:,:,1::2])*np.exp(-2j*np.pi*(y[:,:,-2:]@k.T))
        A = {name:amplitudes(key) for name,key in keys.items()}
        def dist(a,b):
            return (np.linalg.norm(A[a]-A[b],axis=2).max(1)/norms).tolist()
        if group.startswith('quad'):
            q = QUAD
            table[group] = dict(consecutive=[dist(x,y) for x,y in zip(q,q[1:])],
                                finest=[dist(x,q[-1]) for x in q[:-1]],
                                original=[dist(x,q[-2]) for x in q[:-2]])
        else:
            s = C['steps']
            assert len(halving_pairs([C['T']/n for n in s]))==len(s)-1
            for l,t in zip(levels,levels[1:]):
                table[f'{group}/{l}'] = dict(distance=[dist((l,x),(l,y)) for x,y in zip(s,s[1:])],
                                            contaminant=[dist((l,x),(t,x)) for x in s])
    for r in C['widths']:
        for m in C['methods']:
            record(f'{r}/{m}',{(l,s):f'run/{r}/{m}/{s}/{l}' for l in levels for s in C['steps']})
        record(f'quad/{r}',{q:f'quad/{r}/{q}' for q in QUAD})
    W.close()
    return table


def cross_check(res,table):
    """A2 small physical checks independent of the modal distance formula."""
    from audit import decode
    root = Path('runs')/res['attempt']/'archive'/'output'
    differences = []
    with np.load(root/'bank.npz') as bank, np.load(root/'W.npz') as W, np.load(root/'fields.npz') as refs:
        k,G = bank['k'],bank['G']
        n = C['ref_grid']
        ref = res['rows'][f'gap/{n}/0']['ref']
        norm = np.linalg.norm(np.fft.irfft2(refs[ref][0],norm='forward'))
        def verify(x,y,value):
            a,b = [decode(W[z+'/0'],G,k,n) for z in (x,y)]
            actual = max(np.linalg.norm(v.ravel()) for v in (a-b)[1:])/norm
            diff = abs(actual-value)
            assert diff<=C['gate_atol']+C['gate_rtol']*value,(x,y,actual,value)
            differences.append(float(diff))
        for r in C['widths']:
            for m in C['methods']:
                a,b = [f'run/{r}/{m}/{s}' for s in C['steps'][:2]]
                data = table[f'{r}/{m}/tight']
                verify(a+'/tight',b+'/tight',data['distance'][0][0])
                verify(a+'/tight',a+'/tighter',data['contaminant'][0][0])
            verify(f'quad/{r}/{QUAD[0]}',f'quad/{r}/{QUAD[-1]}',table[f'quad/{r}']['finest'][0][0])
    return dict(count=len(differences),worst=max(differences))

def extension(jobs):
    """A1 paired distances in the actual decoded fields, one vector per case."""
    from plan import anchor_levels
    from audit import decode
    table,rows = {},{}
    G = np.load('frozen.npz')
    n = C['ref_grid']
    for task in ['flora','florb','florc','flord']:
        job = jobs[task]
        r = job['meta']['width']
        assert job['meta']['M']==jobs['span']['meta']['bank'][str(r)]['M']
        root = Path('runs')/job['attempt']/'archive'/'output'
        rows.update(job['rows'])
        with np.load(root/'W.npz') as W,np.load(root/'fields.npz') as refs:
            for m in C['methods']:
                def one(i):
                    keys = [f'run/{r}/{m}/{s}/{lev}/{i}' for s,lev in anchor_levels]
                    norm = np.linalg.norm(np.fft.irfft2(refs[rows[keys[0]]['ref']][0],norm='forward'))
                    states = [W[key][1:] for key in keys]
                    assert len({rows[z]['ref'] for z in keys})==1
                    def modal(st):
                        a = st[:,:r]@G['G'][:,:r].T
                        return (a[:,::2]-1j*a[:,1::2])*np.exp(-2j*np.pi*(st[:,r:]@G['k'].T))
                    x,y,z = map(modal,states)
                    d = np.array([np.linalg.norm(x-y,axis=1).max(),np.linalg.norm(z-y,axis=1).max()])*n/norm
                    if i==0:
                        a,b,c = [decode(st,G['G'],G['k'],n) for st in states]
                        verify = np.array([np.linalg.norm(t.reshape(len(t),-1),axis=1).max() for t in [a-b,c-b]])/norm
                        assert np.max(abs(d-verify))<C['gate_atol']
                    return d
                table[f'{r}/{m}'] = np.array([one(i) for i in range(C['cases'])])
    return rows,table
