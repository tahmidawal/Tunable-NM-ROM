"""Independent CPU reductions and decoding of the nonlinear study."""
import numpy as np
from verify_model import block_score


def energies(y,row,d,gate):
    A,B=y['total'],y['harm']
    outside=(A-2*B[:,:2*d].sum(1))/A
    mean=B[:,2*d]/A
    for key,values in zip(['outside','mean','harmonic','mixed'],[outside,mean,2*B[:,-2]/A,2*B[:,-1]/A]):
        gate.compare(values,row[key])
    return [outside[-1],mean[-1],outside[-1]-mean[-1],row['mixed'][-1]]


def pilot(out,r,gate):
    summary={}
    for d in (1,2,3):
        ds=[dict(np.load(out/f'd{d}c{i}.npz')) for i in range(2)]
        entries=[]
        for i,y in enumerate(ds):
            row=r['rows'][2*d-2+i]
            assert row['d']==d and row['i']==i
            energy=energies(y,row,d,gate)
            gaps={}
            for tag in ['coarse','velocity','fine','half']:
                e=block_score(y[tag+'blocks'])
                gate.compare(e,row[tag])
                gaps[tag]=max(e[:,0])
                v=y[tag+'wave']
                gate.compare(ds[1-i][tag+'wave'],v,'swap')
                gate.compare(np.roll(v,1),v,'shift')
            entries.append(dict(energy=energy,gaps=gaps))
        summary[2*d]=entries
    return summary


def learn(out,r,gate):
    from audit import axis
    d=r['d']
    x,v,_=r['reference']
    a,b,c,z=[dict(np.load(out/(name+'.npz'))) for name in ('train','bank','dev','codes')]
    X,V,U=b['X'],b['V'],b['core'].reshape(24,-1)
    for M in [X,V,U.T]:
        gate.compare(M.T@M,np.eye(M.shape[1]))
    Q=axis(b,v,'v')/np.sqrt(v)
    gate.compare(Q,b['Q'])
    W=b['V0'].T.reshape(V.shape[1],*([Q.shape[1]]*d))
    for i in range(d): W=np.tensordot(W,Q.T,axes=(-d,0))
    gate.compare(W.reshape(V.shape[1],-1).T,V)
    gate.compare(np.linalg.svd(a['codes'],compute_uv=False),a['spec'])
    R=a['codes']@U.T
    gate.compare(R.T@R,np.diag(a['spec'][:24]**2))
    h=c['h'].reshape(len(r['params']),4,-1)
    gate.compare((h*h).sum(-1)+c['rem'],c['amp'])
    dot=h@U.T
    def score(C):
        return np.sqrt(np.maximum(0,1+(C*(C-2*dot[:,:,:C.shape[-1]])).sum(-1)/c['amp']))
    floors={w:np.max(score(dot[:,:,:w])) for w in r['width']}
    err={}
    for key,val in r['trials'].items():
        if val is None:
            assert key not in z
            continue
        e=score(z[key])
        gate.compare(e,val)
        err[key]=float(np.max(e))
    table={}
    for method,q in r['choice'].items():
        valid=[k for k in err if k.startswith(method)]
        good=[k for k in valid if err[k]<=.01]
        k=min(good,key=lambda k:tuple(map(int,k.split('_')[1:]))) if good else min(valid,key=err.get)
        assert q['passed']==bool(good) and k==f"{method}_{q['width']}_{q['rule']}"
        gate.compare(err[k],q['peak'])
        for i,neg in enumerate(['swap','shift']):
            gate.compare(score(np.roll(z[k],1,i)),r['trials'][k],neg)
        assert np.linalg.norm(b[method+'H'])>0
        table[method]=[dict(b=b,best=min([err[t] for t in valid if t.endswith('_'+str(b))],default=None))
                       for b in r[method.lower()]]
    return dict(spatial_loss=1-a['spatial'].sum()/len(R),velocity_loss=(a['spatial'].sum()-np.sum(a['spec']**2))/len(R),floors=floors,table=table,choice=r['choice'],training=r['training'])


def limit(out,r,gate):
    proof=[dict(np.load(out/f'proof{i}.npz')) for i in range(2)]
    for i,z in enumerate(proof):
        gate.compare(z['solver'],z['ref'])
        gate.compare(z['solver'],proof[1-i]['ref'],'swap')
        gate.compare(np.roll(z['solver'],1,axis=0),z['ref'],'shift')
    costs={}
    for n in r['mesh']:
        rows=[z for z in r['rows'] if z['side']==n]
        assert len(rows)==4
        for z in rows:
            assert z['peak']==max(sum(m[:3])-m[3] for m in (z['init'],z['march']))
        costs[n]=max(80*n**6,max(z['peak'] for z in rows))
    assert r['actual']==max(n for n in costs if costs[n]<=r['memory']*.85)
    for method in ('FFT','Delta','Rank','Real'):
        z=[dict(np.load(out/f'{method}{i}.npz')) for i in range(2)]
        for i,a in enumerate(z):
            gate.compare(np.linalg.norm(a['sample'].reshape(4,-1),axis=1),a['norm'])
            gate.compare(z[1-i]['sample'],a['sample'],'swap')
            gate.compare(np.roll(a['sample'],1,axis=0),a['sample'],'shift')
    return dict(peaks=costs,limit=r['memory']*.85,side=max(n for n in costs if costs[n]<=r['memory']*.85))

def factors(w,d,n):
    # Exact evaluation of the real trigonometric interpolant, including the
    # split Nyquist mode even when the target samples are coarser.
    def expand(B):
        m=round(len(B)**(1/d))
        from scipy.signal import resample
        from math import lcm
        L=lcm(m,n)
        matrix=resample(np.eye(m),L,axis=0)[::L//n]
        y=B.T.reshape(B.shape[1],*([m]*d))
        for i in range(d):
            y=np.tensordot(y,matrix.T,axes=(-d,0))
        return y.reshape(B.shape[1],-1).T
    return expand(w['X']),expand(w['V'])


def sampled(d,n):
    ids=np.arange(n)[::n//3]
    grid=ids[np.indices((len(ids),)*d)].reshape(d,-1)
    v=grid*(12/n)-6
    h=(np.exp(-.5*((v-1)/.8)**2)+np.exp(-.5*((v+1)/.8)**2))/(1.6*np.sqrt(2*np.pi))
    I=np.eye(d)
    q=np.concatenate((I,I[:1]*2,I[1:]+I[:-1]))
    P=np.exp(2j*np.pi*(q@grid)/n)
    return np.ravel_multi_index(grid,(n,)*d),h.prod(0),P


def replay_bank(w,proof,raw,Y,A,idx,F,gate,tag,other):
    X,V=Y
    R,S=proof['R'],proof['S']
    h=proof['h']
    C=proof[tag+'_code']
    U=w['core'][:C.shape[1]]
    def score(c):
        m=np.tensordot(c,U,axes=1)
        err=(R@m@S.T-h)
        return np.sqrt((np.sum(err*err,axis=(1,2))+proof['rem'])/proof['amp'])
    gate.compare(score(C),A[:,0])
    gate.compare(score(np.roll(C,1,axis=0)),A[:,0],'shift')
    gate.compare(score(other[tag+'_code']),A[:,0],'swap')
    y=X[idx]@np.tensordot(C,U,axes=1)@V[idx].T+F
    gate.compare(y.reshape(raw.shape),raw)
    # Recompute coefficients with plain NumPy and the frozen dense tensors.
    a,k=proof['param']
    method=tag.split('_')[0]
    c=w[method+'init']*a
    L=k*w[method+'L']+w[method+'J']/k
    H=w[method+'H']/k
    def rhs(x): return (L@x+np.einsum('ijk,j,k->i',H,x,x))*(1.2/32)
    for step in range(32):
        z=rhs(c)
        b=rhs(c+z/2)
        g=rhs(c+b/2)
        c=c+(z+2*b+2*g+rhs(c+g))/6
        if step%8==7: gate.compare(c,C[step//8])


def validate_menu(menu,d,n):
    methods=['FFT','Delta','Real','Rank']+(['RankHi'] if d==3 else [])
    def sources(method):
        return {tuple(z[1:]) for z in menu if z[0]==method}
    expected=sources('FFT')
    assert all(sources(m)==expected for m in methods)
    assert {(x,v,t) for x,v,_ in expected for t in [4,8,16]}==expected
    assert (n,n,4) in expected
    assert sources('Lin')=={(0,v,t) for x,v,t in expected}
    assert len(menu)==len(methods)*len(expected)+len(sources('Lin'))+2


def race(out,r,gate):
    from pathlib import Path
    from audit import sha
    import json
    n,=r['mesh']
    summary={}
    for d in range(1,4):
        rows=[x for x in r['rows'] if x['d']==d]
        assert [q['i'] for q in rows]==list(range(4))
        seed=2026122320+d
        assert seed==r['seeds'][str(d)]['test']
        params=np.random.default_rng(seed).uniform([.862,.353],[.899,.370],(4,2))
        gate.compare(params,r['params'][str(d)])
        name=['sFit1','sFit2','sWide3'][d-1]
        assert name==r['fits'][str(d)]
        source=Path('runs')/name/'output'/'bank.npz'
        assert sha(source)==sha(out.parent/f'warm{d}.npz')
        w=dict(np.load(source))
        selection=json.loads(Path(f'checks/{name}.json').read_text())['summary']['choice']
        for method,c in selection.items():
            assert c['passed'] and len(w[method+'init'])==c['width']==r['width'][str(d)][method]
        X,V=factors(w,d,n)
        idx,F,P=sampled(d,n)
        menu=r['menu'][str(d)]
        validate_menu(menu,d,n)
        cases=[dict(np.load(out/f'd{d}c{i}.npz')) for i in range(4)]
        items={}
        gaps=[]
        modes=[]
        samples={}
        for i,(row,z) in enumerate(zip(rows,cases)):
            z['param']=params[i]
            other=cases[(i+1)%4]
            modes.append(energies(z,row,d,gate))
            for k in ['half','fine']:
                gate.compare(block_score(z[k+'blocks']),row[k])
            gaps.append([np.max(np.asarray(row[k])[:,0])/factor for k,factor in [('fine',1),('half',3)]])
            gate.compare(z['R'].T@z['R'],X.T@X)
            gate.compare(z['S'].T@z['S'],V.T@V)
            gate.compare((z['h']**2).sum((1,2))+z['rem'],z['amp'])
            assert len(row['cells'])==len(menu)
            for spec in menu:
                key='_'.join(map(str,spec))
                cell=row['cells'][key]
                assert cell['spec']==spec
                b=z[key+'_blocks']
                score=block_score(b)
                final=block_score(z[key+'_final'])
                gate.compare(score,cell['error'])
                gate.compare(final,cell['final_error'])
                gate.compare(final,score[-1:])
                gate.compare(b[:,1].sum(-1),z['amp'])
                raw=z[key+'_sample']
                gate.compare(raw[-1:],z[key+'_sub'])
                gate.compare(raw,other[key+'_sample'],'swap')
                gate.compare(raw,np.roll(raw,1,axis=0),'shift')
                if spec[0] in selection:
                    replay_bank(w,z,raw,(X,V),score,idx,F,gate,key,other)
                elif spec[0]=='Lin':
                    y=(P.T@z[key+'_modes']).real+F
                    gate.compare(y.reshape(raw.shape),raw)
                else:
                    gate.compare(z[key+'_source'],raw)
                def relative(f):
                    return np.linalg.norm(f.reshape(4,-1),axis=-1)
                sy=z['ref'].reshape(4,len(idx),-1)
                e=relative(raw-z['ref'])/relative(sy-F)
                samples.setdefault(key,[]).append(e)
                info=dict(error=max(score[:,0].max(),final[0,0]),full=max(score[:,1]),field=None)
                for mode in ('solve','dense'):
                    t=np.array(cell[mode])
                    assert t.shape==(3,4) and np.min(t[:,:3])>0 and np.min(t)>=0
                    if mode=='solve': assert np.max(t[:,3])==0
                    gate.compare(t[:,0],t[:,1:].sum(1))
                    center=np.median(t,axis=0)
                    info[mode]=dict(ms=center,slow=int(sum(t[:,0]>3*center[0])))
                items.setdefault(key,[]).append(info)
        quality=dict(fine=max(x[0] for x in gaps),time=max(x[1] for x in gaps),
                     coupling=min(x[2] for x in modes),mixed=min(x[3] for x in modes),
                     lin=min(max(x['error'] for x in vals) for k,vals in items.items() if k.startswith('Lin_')))
        quality['pass']=bool(quality['fine']<.0025 and quality['time']<.001 and quality['coupling']>=.05 and quality['lin']>=.1)
        summary[d*2]=dict(quality=quality,modes=modes,gaps=gaps,items=items,samples=samples)
    return summary
