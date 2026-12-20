"""Independent NumPy score and menu checks for R1."""
import json
from pathlib import Path
import numpy as np
import verify_wide as v

def peak(z):
    return np.sqrt(np.maximum(0,1-z[...,1]/z[...,0])).max()


def development(out,r,gate):
    d=r['d']
    raw=json.loads(Path(f'runs/wMore{d}/output/result.json').read_text())
    gate.compare(raw['params'],r['params'])
    gate.compare(raw['train'],r['train'][:24])
    gate.compare(r['train'],np.random.default_rng(2026122600+d).random((len(r["train"]),4+4*d)))
    learned=dict(np.load(out/'learned.npz'))
    for k in ('X','V'):
        A=learned[k]
        gate.compare(A.T@A,np.eye(A.shape[1]))
    Q0=np.load(f'runs/wMore{d}/output/bank.npz')['ids']
    # Sign and last near-null vectors of the eigenbasis need not agree.
    m=raw['choices']['Tensor']['m']
    Q=learned['Q']
    gate.compare(Q[:,:m]@Q[:,:m].T,Q0[:,:m]@Q0[:,:m].T)
    data=[dict(np.load(out/f'c{i}.npz')) for i in range(24)]
    for i,y in enumerate(data):
        row=r['rows'][i]
        v.diagnostic(y,row,d,gate)
        gate.compare(y['view'],np.load(f'runs/wMore{d}/output/c{i}.npz')['view'])
        gate.compare(v.field(y['rho'],r['params'][i]),y['energy'])
        for tag in ('space','half','lin'):
            gate.compare(v.norm(y[tag+'b']),row[tag])
        gate.compare(y['view'],data[i-1]['view'],'swap')
        gate.compare(np.roll(y['view'],1,0),y['view'],'shift')
    proj=dict(np.load(out/'projection.npz'))
    # Independent spectral decomposition of the small training Gram.
    e,U=np.linalg.eigh(proj['G'])
    k=e>e[-1]*1.e-13
    captured=np.sum((proj['T']@U[:,k])**2/e[k],axis=-1)
    gate.compare(captured,proj['span'][...,1])
    gate.compare(proj['norm'],proj['span'][...,0])
    gate.compare(peak(proj['span']),r['span'])
    floors={}
    for name,z in dict(np.load(out/'floors.npz')).items():
        gate.compare(z[...,0],proj['norm'])
        floors[name]=peak(z)
        gate.compare(floors[name],r['basis'][name])
    energies=np.stack([a['energy'] for a in data])
    summary={}
    for tag,group in [('trials',r['trials']),('tuning',r['tuning'])]:
        for key,item in group.items():
            passing=[]
            service=key.split('_')[-1] if tag=='tuning' else 'all'
            for num,z in item['attempts'].items():
                if tag=='trials':z=z['errors']
                if not z:continue
                b=np.load(out/f'{key}_{num}.npz')['blocks']
                if service=='state':
                    scores=np.asarray([v.norm(row.reshape(1,2,16)) for row in b])
                else:
                    q=b[:,:-4].reshape(len(b),2,4,2,16)
                    g=q[:,1].sum(-1)
                    rho=np.sqrt(g[:,:,0].max(1)/g[:,:,1].max(1))
                    a=energies[:len(b)]
                    electric=np.max(abs(b[:,-4:]-a),1)/np.max(abs(a),1)
                    dense=np.stack([v.norm(row) for row in q[:,0]])
                    scores=np.column_stack([dense,rho,electric])
                    if service=='dense':scores=scores[:,:4]
                    if service=='common':scores=scores[:,4:]
                gate.compare(scores,z)
                ok=len(z)==24 and scores.max()<=.01
                if ok:passing.append(int(num))
                if tag=='trials':
                    assert ok==item['attempts'][num]['pass']
                    if num=='16':
                        summary[key]=dict(worst=scores.max(),dense=scores[:,:4].max(),common=scores[:,4:].max(),cases=len(z))
            assert (min(passing) if passing else None)==item['steps']
            if passing and min(passing)>1:assert str(min(passing)-1) in item['attempts']
    eligible=sorted((int(k.split('_')[1])*int(k.split('_')[2]),int(k.split('_')[1]),k) for k in floors if k.startswith('Factor'))
    for _,_,key in eligible:
        if floors[key]>.01:continue
        if r['trials'][key+'_64']['steps']:
            assert key==r['choices']['Factor']
            break
    for n in sorted({int(k.split('_')[1]) for k in floors if k.startswith('Global_')}):
        tag=f'Global_{n}'
        passes=[k for k in floors if k.startswith(tag+'_') and r['trials'][k+'_64']['steps']]
        assert (min(passes,key=lambda x:int(x.split('_')[-1])) if passes else None)==r['choices'].get(tag)
    return dict(roll=summary,span=r['span'],floors=floors,timing=r['timing'],
                tuned={k:v['steps'] for k,v in r['tuning'].items()},choices=r['choices'])



def timing(out,r,gate):
    from audit import sha
    from math import lcm
    from scipy.signal import resample
    result={}
    assert sha(out.parent/'shortlist.json')==sha('checks/wide_shortlist.json')
    assert sha(out.parent/'freeze.json')==sha('checks/three_freeze.json')
    frozen=json.loads(Path('checks/three_freeze.json').read_text())
    only=r['panel']=='finaltimeL'
    if only:
        assert sha(out.parent/'final.json')==sha('checks/final_freeze.json')
        states=json.loads(Path('checks/final_freeze.json').read_text())
    else: assert frozen==r['width']
    menu=json.loads(Path('checks/wide_shortlist.json').read_text())
    for idx,block in r['bydim'].items():
        p=int(idx)
        refs,quality=v.reference(out,block,gate,'d'+idx)
        for i,a in enumerate(refs):
            base=np.load(f'runs/wBench/output/d{idx}c{i}.npz')
            for k in ('fixed','rho','energy'):gate.compare(a[k],base[k])
        learned=out.parent/f'learned{p}.npz'
        assert sha(learned)==frozen[idx]['sha']
        basis=dict(np.load(learned))
        train=json.loads(Path('runs',frozen[idx]['tag'],'output/result.json').read_text())
        V=basis['V']
        side=train['train_mesh'][1]
        def sample(A,i):
            num=lcm(side,16)
            return np.take(resample(A,num,axis=i),np.arange(0,16,6)*(num//16),axis=i)
        V=V.reshape((side,)*p+(-1,))
        for i in range(p):V=sample(V,i)
        V=V.reshape(3**p,-1)
        Q=sample(basis['Q'],0)
        expected=set()
        for label,points in menu[idx].items():
            method,bits=label.split('_')
            for mode,items in points.items():
                for x,y,num in items:expected.add((method,x,y,int(bits),num,mode))
        for bits in (32,64):
            for y,s in [(16,8),(24,16),(32,32)]:
                for mode in ('state','common','dense'):
                    expected.add(('Lin',0,y,bits,s*(4 if mode=='state' else 1),mode))
        for tag,methods in (states[idx] if only else frozen[idx]["settings"]).items():
            *parts,bits=tag.split('_')
            method=parts[0]
            if method=='Product':
                c=json.loads(Path(f'runs/wMore{p}/output/result.json').read_text())['choices']['Tensor']
                x,y=c['x'],c['m']
            elif method=='Factor':x,y=map(int,parts[1:])
            else:y,x=map(int,parts[1:])
            for mode,count in methods.items():
                if count is not None:expected.add((method,x,y,int(bits),count,mode))
        if only:expected={key for key in expected if key[-1]=='state'}
        batches=[1,2,64] if p<3 else [1,2]
        assert set(block['times'])=={'_'.join(map(str,(*key,size))) for key in expected for size in batches}
        entries={}
        for key,c in block['times'].items():
            method,x,y,bits=c['spec']
            mode=c['mode']
            isrom=method in ['Product','Factor','Global']
            assert key=='_'.join(map(str,(*c['spec'],c['count'],mode,c['batch'])))
            proof=np.load(out/f'd{p}{key}.npz')['proof']
            assert len(proof)==4
            if isrom:
                name=key.rsplit('_',1)[0]+'_'+str(batches[-1])
                rep=np.load(out/f'd{p}{name}_probe.npz')['raw']
                if method=='Product':
                    dense=rep
                    for _ in range(p):dense=np.tensordot(dense,Q[:,:y].T,axes=(-p,0))
                    dense=dense.reshape(4,4 if mode!='state' else 1,-1)
                    rho0=rep[(...,)+(0,)*p]*12**p
                else:
                    dense=rep@V[:,:rep.shape[-1]].T
                    rho0=rep[...,0]*(12/side)**p*np.sqrt(side**p)
            errors=[]
            raw=[]
            for i,z in enumerate(proof):
                if mode=='common':
                    q=z[:-4].reshape((4,)+(16,)*p)
                    E=z[-4:]
                    metric=v.extra([q,E],[refs[i]['rho'],refs[i]['energy']])
                    energy=v.field(q,block['params'][i])
                    if bits==32:np.testing.assert_allclose(energy,E,rtol=2e-6,atol=2e-7)
                    else:gate.compare(energy,E)
                    raw.append(q)
                    if isrom:
                        a=q.reshape(4,-1)[:,0]
                        b=rho0[i]
                else:
                    f=1 if mode=='state' else 4
                    metric=v.norm(z[:32*f].reshape(f,2,16))
                    sub=z[32*f:].reshape(f,-1)
                    target=refs[i]['fixed'][-f:].reshape(f,-1)
                    gate.compare(np.linalg.norm(sub-target,axis=1)/np.linalg.norm(target,axis=1),c['samples'][i])
                    raw.append(sub)
                    if isrom:
                        a=sub[:,:3**p]
                        b=dense[i]
                if isrom:
                    if bits==64:gate.compare(a,b)
                    else:np.testing.assert_allclose(a,b,rtol=1e-4,atol=2e-6)
                errors.append(metric)
            errors=np.asarray(errors)
            gate.compare(errors.max(1),c['errors'])
            gate.compare(raw[0],raw[1],'swap')
            if mode!='state':gate.compare(raw[0],np.roll(raw[0],1,axis=0),'shift')
            T=np.asarray(c['timing'])
            assert T.shape==((4,3) if c['batch']==1 else (max(1,4//c['batch']),5)) and np.all(T>0)
            med=np.median(T,1)
            entries[key]=dict(spec=c['spec'],mode=mode,steps=c['count'],batch=c['batch'],errors=errors.max(1),
                              peak=errors.max(),parts=errors.max(0),rep=T,ms=np.median(med),slow=int((T>med[:,None]*3).sum()))
        result[idx]=dict(quality=quality,entries=entries)
    return result
