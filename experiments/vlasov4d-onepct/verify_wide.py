"""Recompute wide-family scores without JAX."""
import numpy as np


def norm(b):
    a=b.sum(-1)
    return np.sqrt(a[:,0]/a[:,1])


def diagnostic(z,row,d,gate):
    B=z['B']
    E=(z['A']-2*B[:,:2*d].sum(1)-B[:,2*d])/z['A']
    gate.compare(E,row['outside'])
    return E


def pilot(out,r,gate):
    summary={}
    for d in (1,2,3):
        data=[dict(np.load(out/f'd{d}c{i}.npz')) for i in range(2)]
        entries=[]
        for i,z in enumerate(data):
            row=r['rows'][2*d+i-2]
            info=dict(outside=diagnostic(z,row,d,gate))
            for name in ('space','half','lin'):
                e=norm(z[name+'b'])
                gate.compare(e,row[name])
                info[name]=max(e)
            gate.compare(z['raw'],data[1-i]['raw'],'swap')
            gate.compare(np.roll(z['raw'],1,axis=0),z['raw'],'shift')
            entries.append(info)
        summary[d]=entries
    return summary


def physical(z):
    z=np.asarray(z)
    p=(len(z)-4)//4
    q=np.eye(p)
    q=np.vstack((q,2*q[0],q[:-1]+q[1:]))
    b=(.6+.8*z[4:4+2*p])*np.where(np.sum(q*q,1)==1,1.,.5)
    k=.085+.05*z[1]
    A=k*(.33+.16*z[0])
    c=b*A*np.exp(2j*np.pi*z[4+2*p:])/np.linalg.norm(b/np.linalg.norm(q,axis=1))
    assert abs(c).sum()<1
    return q,k,c


def feat(z):
    c=physical(z)[2]
    return np.r_[2*z[:4]-1,c.real/.04,c.imag/.04]


def memory(train,params):
    X=np.stack(list(map(feat,train)))
    Y=np.stack(list(map(feat,params)))
    def distance(a,b):return ((a[:,None]-b)**2).sum(2)
    t=distance(X,X)
    U=np.c_[np.ones(len(X)),X]
    A=np.linalg.pinv(U)
    I=np.eye(len(X))
    out=np.c_[np.ones(len(Y)),Y]@A
    L=np.exp(-distance(Y,X)/np.median(t))
    return dict(Affine=out,Kernel=out+L@np.linalg.solve(np.exp(-t/np.median(t))+1.e-8*I,I-U@A),
                Quadratic=(1+Y@X.T/X.shape[1])**2@np.linalg.inv((1+X@X.T/X.shape[1])**2+1.e-8*I))


def field(rho,z):
    p=rho.ndim-1
    n=rho.shape[1]
    g=np.fft.fftfreq(n,d=1/n)
    h=np.indices((n,)*p)
    lap=(g[h]**2).sum(0)
    lap.flat[0]=1
    g[n//2]=0.
    k=physical(z)[1]
    R=np.fft.fftn(rho,axes=tuple(range(1,p+1)),norm='forward')
    return ((abs(R)**2*(g[h]**2).sum(0)/(k*lap)**2).reshape(len(rho),-1)).sum(-1)/2


def extra(y,a):
    def norm(v):return np.linalg.norm(v.reshape(len(v),-1),axis=1).max()
    return [norm(b-c)/norm(c) for b,c in zip(y,a)]


def development(out,r,gate):
    p=r['d']
    n=r['mesh'][0]
    train,dev=[np.random.default_rng(2026122600+p+10*s).random((size,4+4*p)) for s,size in enumerate((24,8))]
    if 'extension' in r:dev=np.concatenate((dev,np.random.default_rng(2026122630+p).random((16,4+4*p))))
    gate.compare(train,r['train'])
    gate.compare(dev,r['params'])
    table=memory(train,dev)
    refs=[dict(np.load(out/f'c{i}.npz')) for i in range(len(dev))]
    peaks={m:[] for m in ['lin','space','half',*table]}
    for i,z in enumerate(refs):
        row=r['rows'][i]
        diagnostic(z,row,p,gate)
        gate.compare(field(z['rho'],dev[i]),z['energy'])
        gate.compare(np.roll(z['view'],1,axis=0),z['view'],'shift')
        gate.compare(refs[i-1]['view'],z['view'],'swap')
        for m in peaks:
            e=norm(z[m+'b'])
            gate.compare(e,row[m])
            if m in table:gate.compare(table[m][i],z[m])
            peaks[m].append(e.max())
    bank=dict(np.load(out/'bank.npz'))
    ids=bank['ids']
    pod=r.get('architecture')=='pod'
    if pod:
        gate.compare(ids.T@ids/len(ids),np.eye(len(ids)))
        U=ids[:,1:]/np.sqrt(len(ids))
        Q=U.T@bank['stats']@U
        gate.compare(Q,np.diag(np.diag(Q)))
        assert max(np.diff(Q.diagonal()))<1e-12
    else:
        scores=bank['stats'].copy()
        for i in range(p):
            scores=np.maximum.accumulate(np.flip(scores,i),axis=i)
            scores=np.flip(scores,i)
        assert np.all(np.diff(scores[tuple(ids.T)])<=0)
        seen=set()
        for a in ids:
            for i in range(p):
                if a[i]:assert tuple(a-np.eye(p,dtype=int)[i]) in seen
            seen.add(tuple(a))
    trials=dict(np.load(out/'trials.npz')) if (out/'trials.npz').exists() else {f.stem[6:]:np.load(f)['a'] for f in out.glob('trial_*.npz')}
    passing={}
    for label,errors in r['trials'].items():
        if errors is None:continue
        method,x,m,b=label.split('_')
        if method=='Tensor' and not pod:assert int(b)==ids[:int(m)].max()+1
        for i,val in enumerate(trials[label]):
            q=val[8*n:-4].reshape(refs[i]['rho'].shape)
            e=val[-4:]
            gate.compare(field(q,dev[i]),e)
            gate.compare(np.r_[norm(val[:8*n].reshape(4,2,n)),extra((q,e),(refs[i]['rho'],refs[i]['energy']))],errors[i])
        if len(errors)==len(dev) and np.max(errors)<=.01:passing[method]=dict(x=int(x),m=int(m),b=int(b))
    for m,z in passing.items():
        assert all(r['choices'][m][k]==v for k,v in z.items())
    f=trials['floor']
    floor=np.sqrt(np.maximum(0,1-f[:,:,1:]/f[:,:,:1])).max((0,1))
    return dict(peaks=peaks,floor=floor,linear=np.median(peaks['lin']),choice=r['choices'],
                space=max(peaks['space']),temporal=max(peaks['half'])/15,
                table={m:max(peaks[m]) for m in table})



def reference(out,r,gate,prefix=''):
    p=r['d']
    z=np.random.default_rng(2026122620+p).random((4,4+4*p))
    gate.compare(z,r['params'])
    data=[dict(np.load(out/f'{prefix}c{i}.npz')) for i in range(4)]
    summary=[]
    for i,y in enumerate(data):
        row=r['rows'][i]
        diagnostic(y,row,p,gate)
        gate.compare(field(y['rho'],z[i]),y['energy'])
        gate.compare(y['raw'],data[i-1]['raw'],'swap')
        gate.compare(np.roll(y['raw'],1,0),y['raw'],'shift')
        metrics=[]
        for tag in ('space','half','lin'):
            q=norm(y[tag+'b'])
            gate.compare(q,row[tag])
            metrics.append(q.max())
        summary.append(metrics)
    e=np.array(summary)
    return data,dict(space=e[:,0].max(),temporal=e[:,1].max()/15,linear=e[:,2],linear_median=np.median(e[:,2]))


def check_detail(y,data,p,n,last):
    count=1 if last else 4
    B=2*n*count
    raw=y[B:B+count*3**(2*p)]
    e=norm(y[:B].reshape(count,2,n))
    if last:return np.repeat(e,6),raw.reshape(count,-1)
    i=B+len(raw)
    g=y[i:i+B].reshape(count,2,n).sum(-1)
    ene=y[i+B:i+B+4]
    h=np.sqrt(np.max(g[:,0])/np.max(g[:,1]))
    a=max(abs(ene-data['energy']))/max(abs(data['energy']))
    return np.r_[e,h,a],raw.reshape(count,-1)


def screen(out,r,gate):
    data,ref=reference(out,r,gate)
    p=r['d']
    n=r['mesh'][0]
    records={}
    for f in sorted(out.glob('proof*.npz')):
        records.update(dict(np.load(f)))
    peaks={}
    for label,z in r['trials'].items():
        raw=[]
        last=label.startswith('last_')
        for i,val in enumerate(z['errors']):
            e,s=check_detail(records[label][i],data[i],p,n,last)
            gate.compare(e,val)
            raw.append(s)
        if len(raw)>1:
            gate.compare(raw[0],raw[1],'swap')
            if not last:gate.compare(raw[0],np.roll(raw[0],1,0),'shift')
        a=np.asarray(z['errors'])
        peak=[a[:,:4].max(),a[:,4:].max()] if len(a)==4 else [1e30]*2
        gate.compare(peak,z['peak'])
        peaks[label]=peak
    counts=[]
    for label,services in r['picks'].items():
        method,bits=label.split('_')
        hi=10 if method.endswith('4') else 40
        for mode,points in services.items():
            for x,v,num in points:
                last=mode=='state'
                def passed(x,v,c):
                    k=('last_' if last else '')+f'{method}_{x}_{v}_{bits}_{c}'
                    return peaks[k][int(mode=='common')]<=.01
                assert passed(x,v,num)
                assert num==1 or not passed(x,v,num-1)
                for axis,sides in enumerate([[4,6,8,10,12,16,20,24],[8,12,16,20,24,28,32,40]]):
                    pair=[x,v]
                    i=sides.index(pair[axis])
                    if i:
                        pair[axis]=sides[i-1]
                        if passed(*pair,hi*(4 if last else 1)):
                            assert any(j[:2]==pair for j in points)
                counts.append(num)
    return dict(quality=ref,choices=r['picks'],count=len(peaks),cutoffs=len(counts),odd=sum(t%2 for t in counts))

def timings(out,r,gate):
    from pathlib import Path
    from audit import sha
    import json
    from scipy.signal import resample
    from math import lcm
    if 'bydim' in r:
        assert sha(out.parent/'shortlist.json')==sha('checks/wide_shortlist.json')
        results={str(2*int(d)):timings(out,block,gate) for d,block in r['bydim'].items()}
        lin=[s['quality']['linear_median'] for s in results.values()]
        assert len(lin)==3 and max(lin)/min(lin)<=1.5
        return results
    p=r['d']
    n=r['mesh'][0]
    refs,q=reference(out,r,gate,f'd{p}')
    assert q['space']<.0025 and q['temporal']<.001 and q['linear_median']>.15 and min(q['linear'])>.10
    assert len(r['launch'])==31 and min(r['launch'])>0
    bank=json.loads(Path('checks/wide_freeze.json').read_text())[str(p)]
    assert sha(out.parent/f'pod{p}.npz')==bank['hash']
    assert sha(out.parent/f'fit{p}.json')==sha(f'runs/wMore{p}/output/result.json')
    assert bank['choices']==r['width']
    service_coverage(r["times"],p,r["width"],json.loads((out.parent/"shortlist.json").read_text())[str(p)])
    results={}
    moments={}
    for name,cfg in bank['choices'].items():
        Q=np.load(out.parent/f'pod{p}.npz')['ids'][:,:cfg['m']]
        k=lcm(len(Q),n)
        V=resample(Q,k,axis=0)[::k//n]
        for i in range(4):
            a=dict(np.load(out/f'd{p}{name}raw{i}.npz'))
            gate.compare(a['cpu'],a['gpu'])
            gate.compare(V,a['V'])
            values=a['space']
            moments[name,i]=values[(...,)+(0,)*p]*12**p
            for _ in range(p):values=np.tensordot(values,V[::6].T,axes=(-p,0))
            results[name,i]=values.reshape(4,-1)
    entries={}
    for tag,c in r['times'].items():
        method,x,v,bits=c['spec']
        mode=c['mode']
        proof=np.load(out/(f'd{p}'+tag+'.npz'))['proof']
        batch=c['batch']
        rows=[]
        raw=[]
        parts=[]
        assert len(proof)==4
        for i,sample in enumerate(proof):
            if mode=='common':
                rho=sample[:-4].reshape((4,)+(n,)*p)
                energy=sample[-4:]
                physical_energy=field(rho,r['params'][i])
                if bits==32: np.testing.assert_allclose(physical_energy,energy,atol=2e-7,rtol=2e-6)
                else: gate.compare(physical_energy,energy)
                values=extra([rho,energy],[refs[i]['rho'],refs[i]['energy']])
                err=max(values)
                parts.append(values)
                raw.append(rho)
                if method in ('Tensor','Sobol'):
                    gate.compare(rho[(slice(None),)+(slice(None,None,6),)*p],moments[method,i])
            else:
                frames=1 if mode=='state' else 4
                blocks=sample[:frames*2*n].reshape(frames,2,n)
                parts.append(norm(blocks))
                err=norm(blocks).max()
                raw.append(sample[frames*2*n:].reshape(frames,-1))
                fixed=refs[i]['fixed'][-frames:].reshape(frames,-1)
                subset=np.linalg.norm(raw[-1]-fixed,axis=-1)/np.linalg.norm(fixed,axis=-1)
                gate.compare(subset,c['samples'][i])
                if method in ('Tensor','Sobol'):
                    gate.compare(raw[-1],results[method,i][-frames:])
            rows.append(err)
        gate.compare(rows,c['errors'])
        gate.compare(raw[0],raw[1],'swap')
        if mode!='state':gate.compare(np.roll(raw[0],1,axis=0),raw[0],'shift')
        rep=np.asarray(c['timing'])
        assert rep.shape==((4,3) if batch==1 else (max(1,4//batch),5))
        assert np.all(rep>0) and np.isfinite(rep).all()
        med=np.median(rep,axis=1)
        entries[tag]=dict(peak=max(rows),per_component=np.max(parts,0),median=np.median(rows),errors=rows,ms=np.median(med),
                          slow=int((rep>3*med[:,None]).sum()),spec=c['spec'],mode=mode,count=c['count'],
                          batch=batch,rep=rep)
    return dict(quality=q,entries=entries,cpu={m:np.median(np.median(t,axis=1)) for m,t in r['cpu'].items()})


def service_coverage(records,d,choices,menu):
    """Reconstruct the timing plan from the W4 cutoffs without calling the driver."""
    labels=set()
    for method,cfg in choices.items():
        for mode in ['state','common','dense']:
            labels.add((method,cfg['x'],cfg['m'],64,16,mode))
    for tag,services in menu.items():
        method,bits=tag.split('_')
        assert set(services)=={'state','common','dense'}
        for mode,points in services.items():
            assert points
            for x,v,count in points:labels.add((method,x,v,int(bits),count,mode))
    training=[(24,40),(16,32),(12,24)][d-1]
    for mode in ['state','common','dense']:
        for bits in [32,64]:
            for v,s in [(16,8),(24,16),(32,32)]:
                labels.add(('Lin',0,v,bits,s*(4 if mode=='state' else 1),mode))
            for method in ['Affine','Kernel','Quadratic']:
                labels.add((method,*training,bits,0,mode))
    expected=set()
    for name,x,v,bits,count,mode in labels:
        if name=='Lin':width=2*d*v**d
        elif not count and mode=='common':width=1
        else:width=(x*v)**d
        if mode=='dense':width=max(width,16**(2*d),(16*v)**d)
        batch=64
        while width*batch>2**28:batch//=2
        assert batch>=2
        for size in ({1,2,batch} if d==3 else {1,batch}):
            expected.add((name,x,v,bits,count,mode,size))
    observed=set()
    for key,c in records.items():
        params=(*c['spec'],c['count'],c['mode'],c['batch'])
        assert '_'.join(map(str,params))==key
        observed.add(params)
    assert observed==expected, (expected-observed,observed-expected)
