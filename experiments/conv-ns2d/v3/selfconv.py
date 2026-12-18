"""Use isometry of the ordered bank, checking the assumptions from saved states."""
from pathlib import Path
import numpy as np
from plan import C,levels
from audit import reference_parts
def calculate(res):
    root=Path('runs')/res['attempt']/'archive/output'
    with np.load('frozen.npz') as net:
        G,k=net['G'],net['k']
    assert np.max(abs(G.T@G-np.eye(G.shape[1])))<1e-10
    assert np.max(abs(k))<C['output']//2
    table={}
    check=[]
    S=C['steps']
    Q=C['quadrature']
    with np.load(root/'W.npz') as W,np.load(root/'fields.npz') as fields:
        norms=np.array([reference_parts(fields[f'ref/{i}'][:1],k,C['output'])[2] for i in range(C['cases'])])
        def batch(tag):
            return np.stack([W[f'{tag}/{i}'] for i in range(C['cases'])])
        def distance(x,y):
            assert np.array_equal(x[:,:,-2:],y[:,:,-2:])
            d=np.linalg.norm((x-y)[:,1:,:-2],axis=2).max(axis=1)/norms
            if len(check)%30==0:
                def modal(z):
                    st=z[0,1:]
                    return (st[:,:-2]@G[:,:st.shape[1]-2].T)*np.exp(-2j*np.pi*(st[:,-2:]@k.T))
                gap=abs(np.linalg.norm(modal(x)-modal(y),axis=1).max()/norms[0]-d[0])
                assert gap<C['gate_atol']
                check.append(gap)
            else: check.append(0.)
            return d.tolist()
        for r in C['widths']:
            for m in C['methods']:
                data={(s,l):batch(f'run/{r}/{m}/{s}/{l}') for s in S for l in levels}
                for lev,other in zip(levels,levels[1:]):
                    table[f'{r}/{m}/{lev}']=dict(distance=[distance(data[s,lev],data[2*s,lev]) for s in S[:-1]],
                                        contaminant=[distance(data[s,lev],data[s,other]) for s in S])
            a=[batch(f'quad/{r}/{q}') for q in Q]
            table[f'quad/{r}']=dict(finest=[distance(v,a[-1]) for v in a[:-1]],
                                   consecutive=[distance(x,y) for x,y in zip(a,a[1:])])
    return table,max(check)

def extension(res):
    """S1. Independent orthogonal projections and exact fine-step distances at fixed phase."""
    from plan import fine
    root=Path('runs')/res['attempt']/'archive/output'
    with np.load('frozen.npz') as net:
        G,k=net['G'],net['k']
    assert np.max(abs(G.T@G-np.eye(G.shape[1])))<1e-10
    assert np.max(abs(k))<C['output']//2
    distances=[]
    projections=[]
    with np.load(root/'W.npz') as W,np.load(root/'fields.npz') as z:
        for i in range(C['cases']):
            b,rem,den=reference_parts(z[f'ref/{i}'],k,C['output'])
            def read(r):
                return np.stack([W[f'run/{r}/LSPG/{s}/{level}/{i}'] for s,level in fine])
            shift=read(C['widths'][0])[0,:,-2:]
            centered=b*np.exp(2j*np.pi*(shift@k.T))
            coeff=centered.real@G
            distances.append([])
            projections.append([])
            for r in C['widths']:
                states=read(r)
                assert (states[:,:,-2:]==shift).all()
                diff=np.diff(states[:,1:,:r],axis=0)
                distances[-1].append(np.linalg.norm(diff,axis=2).max(1)/den)
                residual=np.linalg.norm(centered-coeff[:,:r]@G[:,:r].T,axis=1)
                orth=np.hypot(residual,rem)[1:].max()/den
                projections[-1].append(orth)
                for s,level in fine:
                    e=res['rows'][f'run/{r}/LSPG/{s}/{level}/{i}']['scores']
                    assert orth<=max(e[1:])+C['gate_atol']
            assert max(np.diff(projections[-1]))<C['gate_atol']
    return np.asarray(distances),np.asarray(projections)
