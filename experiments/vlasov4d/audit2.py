"""CPU-only checks of the v2 archives. No simulation module imports."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.special import expit
from accept import verify,sha
from score import features

JOBS={'refL':'r2l','refT':'r2t','learnL':'n2lb','learnT':'n2t','matchL':'m2l','matchT':'m2t','scaleL':'s2l','extraL':'x2l','extraT':'x2t','challengeL':'c2l','challengeT':'c2t'}
W = [8,16,24,32,40]
B = [24,32,40,48,64,80,96]
S = [64,128,256,512,1024,2048]


class Gate:
    def __init__(self):
        self.diffs={}
    def compare(self,x,y,tag='real'):
        x,y=np.asarray(x),np.asarray(y)
        assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        diff=abs(x-y)/np.maximum(1,abs(y))
        if tag=='real':
            assert diff.max()<=1e-8,(diff.max(),x,y)
        self.diffs.setdefault(tag,[]).extend(diff.ravel().tolist())

    def finish(self):
        result={}
        for name,d in self.diffs.items():
            z=np.array(d)
            result[name]=dict(count=len(d),failed=int((z>1e-8).sum()),worst=max(d))
            assert (name=='real') == (result[name]['failed']==0),name
        return result


def equilibrium(kind,n):
    v=np.linspace(-6,6,n,endpoint=False)
    def gauss(u,s):
        return np.exp(-u**2/(2*s**2))/np.sqrt(2*np.pi*s**2)
    g=gauss(v,1) if kind=='L' else (gauss(v-1.9,.65)+gauss(v+1.9,.65))/2
    return np.outer(g,g)


def norm(z):
    return np.sqrt((z*z).reshape(len(z),-1).sum(1))


def distances(u,z,den):
    return norm(u-z)/den


def pair(x,y,e):
    return np.column_stack([distances(x,y,norm(y-e)),distances(x,y,norm(y))])


def reference(r,i,d,after,gate):
    row=r['rows'][i]
    f=row['scores']
    for lab in ['time','velocity']:
        diff,amp,full=d[lab+'_blocks'].sum(2)
        gate.compare(np.sqrt(diff[:,None]/np.array([amp,full]).T),f[lab])
    spec=d['spectra']
    gate.compare(np.sqrt(spec[:,:,16:49].sum(-1)/spec.sum(-1)),row['tail'])
    assert np.max(np.array(f['velocity'])[:,0])<.002
    assert np.max(np.array(f['time'])[:,0])/3<.002 and np.max(row['tail'])<.001
    e=equilibrium(r['kind'],16)
    for solver in ('fft','fd'):
        for n in [16,32,48]:
            label=solver+'N'+str(n)
            for tag,u in [('real',d[label]),('swap',after[label]),('shift',np.roll(d[label],1,0))]:
                gate.compare(pair(u,d['base'],e),f[label],tag)
        ref=d[solver+'S1024']
        for s in (32,64,128,256,512):
            label=solver+'S'+str(s)
            gate.compare(pair(d[label],ref,e),f[label])
            gate.compare(distances(d[label],d[solver+'S'+str(2*s)],norm(ref-e)),f['half'+label])
    assert len(f)==28


def decoder(weights,kind,n,old=False):
    if old:
        return (weights['old'].transpose(2,0,1)@features(n,n)[1]).reshape(16,13*n*n)
    v=np.linspace(-np.pi,np.pi,n,endpoint=False)
    phase=np.outer(v,np.arange(1,15))
    z=np.column_stack((np.cos(phase),np.sin(phase)))
    for layer in range(3):
        z=z@weights['w'+str(layer)]+weights['b'+str(layer)]
        if layer!=2:
            z=z*expit(z)
    return (64*(z@weights['core']@z.T)).reshape(40,13*n*n)


def project(d,C,mat,n,kind,old=False):
    u=(C@mat[:C.shape[-1]]).reshape(len(C),13,n*n)
    if not old:
        u[:,0]+=equilibrium(kind,n).ravel()
    return u


def score(d,u,n,final=False):
    t=str(n)
    section=slice(-1,None) if final else slice(None)
    err=np.hypot(n*norm(u-d['proj'+t][section]),d['rem'+t][section])
    return np.column_stack((err/d['amp'+t][section],err/d['norm'+t][section]))


def learned(r,i,d,after,gate,mats):
    row=r['rows'][i]
    keys=[f'{w}_96_{s}_{l}' for w in W for s in S for l in [0,1]]
    keys+=[f'40_{q}_512_1' for q in B[:-1]]+['0_36_2048_1']
    extra=r["panel"].startswith("extra")
    rules=B
    if extra:
        rules=[96,128,160,192,224]
        assert r["extra_steps"]==[8192,16384] and r["extra_rules"]==rules
        keys=[f"{w}_96_{s}_{l}" for w in W for s,l in [(8192,1),(16384,1),(16384,0)]]
        keys+=[f"40_{b}_512_1" for b in rules]
    assert set(row['scores'])==set(keys)==set(row['stats'])
    kind=r['kind']
    units={}
    invalid=[]
    for key in keys:
        old=key.startswith('0_')
        mat=mats[0 if old else 64]
        if row["scores"][key] is None:
            assert key=="40_24_512_1" and kind=="L" and (not np.isfinite(d[key]).all() or np.max(abs(d[key]))>1e140)
            invalid.append(key)
            continue
        u=project(d,d[key],mat,64,kind,old)
        assert d[key].shape==(4,16 if old else int(key.split('_')[0]))
        gate.compare(score(d,u,64),row['scores'][key])
        gate.compare(score(d,project(d,after[key],mat,64,kind,old),64),row['scores'][key],'swap')
        gate.compare(score(d,np.roll(u,1,0),64),row['scores'][key],'shift')
        if row['stats'][key][0]>r['tolerances'][int(key[-1])]:
            invalid.append(key)
        units[key]=u
    for n in (() if extra else (16,32,64)):
        u=project(d,d['40_96_2048_1'],mats[n],n,kind)
        gate.compare(score(d,u,n),row['mesh'][str(n)])
    def gap(x,y):
        if x in invalid or y in invalid:
            return None
        return float(np.max(64*norm(units[x]-units[y])/d['amp64']))
    info={'invalid':invalid}
    for w in W:
        if extra:
            info[str(w)]=dict(anchor=gap(f"{w}_96_8192_1",f"{w}_96_16384_1"),
                              noise=gap(f"{w}_96_16384_1",f"{w}_96_16384_0"))
            continue
        base=[f'{w}_96_{s}_0' for s in S]
        tight=[f'{w}_96_{s}_1' for s in S]
        info[str(w)]=dict(dist=[gap(x,y) for x,y in zip(base,base[1:])],
                          noise=[gap(x,y) for x,y in zip(base,tight)],anchor=gap(*tight[-2:]))
    q=[f'40_{b}_512_1' for b in rules]
    info['quad']=dict(next=[gap(x,y) for x,y in zip(q,q[1:])],finest=[gap(x,q[-1]) for x in q[:-1]])
    return info


def timed(r,i,d,after,gate,mats,scale):
    row=r['rows'][i]
    kind=r['kind']
    keys=['_'.join(map(str,x)) for x in r['menu']]
    challenge=r['panel'].startswith('challenge')
    assert len(set(keys))==len(keys)==(21 if scale else (116 if challenge else 80))
    if scale:
        menu={(a,n,n,64) for n in (32,48,64,80,96,112,128) for a in ("fft","fd","w40")}
    else:
        grids=[(n,n) for n in (16,24,32,40,48,64)]+[(8,32),(12,48),(16,64)]
        menu={(a,n,m,s) for n,m in grids for a in ("fft","fd") for s in (32,64,128,256)}
        menu.update((f"w{w}",64,64,256) for w in W+[0])
        menu.update(("w40",64,64,s) for s in (64,128))
        if challenge:
            menu={(a,n,m,s) for a,n,m,s in menu if a.startswith('w') and s==256}
            menu.update(('fft',n,m,s) for n in [4,6,8] for m in [40,48] for s in
                        [32,48,64,68,72,80,128,144,152,160,168,176,192,224,232,240,256])
            menu.update(('fft',*x) for x in [(12,48,32),(12,48,64),(16,64,64),(8,32,64),(12,48,256)])
            menu.update(('fd',*x) for x in [(12,48,32),(16,16,32),(8,32,32)])
    assert set(map(tuple,r["menu"]))==menu and r["reps"]==3
    assert set(keys)==set(row['scores'])==set(row['times'])
    for key in keys:
        arm,n,m,s=key.split('_')
        isnet=arm[0]=='w'
        secs=np.asarray(row['times'][key])
        assert secs.shape==(3,3 if isnet else 1) and np.all(secs>0) and np.isfinite(secs).all()
        scores=row['scores'][key]
        if isnet:
            assert all(0<=err<=1e-10 for err,it in row['stats'][key])
            gate.compare(secs[:,0],secs[:,1]+secs[:,2])
            old=arm=='w0'
            mesh=16 if scale else 64
            def reconstruct(data,t):
                return project(d,data[key][:,t],mats[0 if old else mesh],mesh,kind,old)
            u=reconstruct(d,-1)
            if scale:
                z=(features(16,16)[0]@u).reshape(-1,16,16,16,16)
                ref=np.repeat(d['ref'],3,axis=0)
                gate.compare(pair(z,ref,equilibrium(kind,16)),scores)
            else:
                gate.compare(score(d,u,64,True),scores)
                gate.compare(score(d,reconstruct(after,-1),64,True),scores,'swap')
                gate.compare(score(d,reconstruct(d,-2),64,True),scores,'shift')
        elif scale:
            err=pair(d[key],d['ref'],equilibrium(kind,16))
            gate.compare(np.repeat(err,3,axis=0),scores)
        else:
            norm0=np.array([d['amp64'][0],d['norm64'][0]])
            for tag,data in [('real',d),('row_swap',after)]:
                err=np.sqrt(sum(data[key]))/norm0
                gate.compare(np.tile(err,(3,1)),scores,tag)


def bank_audit(r,weights,out,gate):
    mats={n:decoder(weights,r['kind'],n) for n in (16,32,64)}
    mats[0]=decoder(weights,r['kind'],64,True)
    # Independently re-evaluate the retained Fourier energy and minimality
    # for each prefix on the training grid.
    y=mats[64].reshape(40,13,64,64)
    gate.compare(mats[64]@mats[64].T/64**2,np.eye(40))
    z=np.linspace(-np.pi,np.pi,64,endpoint=False)
    phase=np.outer(z,np.arange(1,33))
    F=np.column_stack([np.ones(64),np.sqrt(2)*np.cos(phase[:,:31]),np.cos(phase[:,31]),
                       np.sqrt(2)*np.sin(phase[:,:31])])/64
    A=(F.T@y@F).reshape(40,-1).T
    tests=np.load(out/'tests.npz')
    for name in tests.files:
        w=int(name)
        ix=tests[name]
        energy=A[:,:w]**2
        meta=r['settings'][name+'_96']
        assert len(ix)==len(set(ix))==meta['M'] and len(ix)>=4*w and len(ix)%4==0
        assert energy[ix].sum(0).min()>=.98-1e-10
        gate.compare(energy[ix].sum(0).min(),meta['seen'])
        assert len(ix)==4*w or energy[ix[:-4]].sum(0).min()<.98+1e-10
        rest=np.setdiff1d(np.arange(len(A)),ix)
        assert energy[ix].sum(1).min()+1e-10>=energy[rest].sum(1).max()
    return mats


def verify2(a):
    out,r,rec=verify(a)
    assert r['panel'] in JOBS and a==JOBS[r['panel']]
    panel=r['panel'][:-1]
    kind=r['kind']
    assert r['T']==16 and r['widths']==W and r['steps']==S and r['rules']==B
    assert r['tolerances']==[1e-10,1e-13] and r['reference']==[64,1024]
    assert (out.parent/'DESIGN-v2.md').read_bytes()==subprocess.check_output(
        ['git','show',r['commit']+':experiments/vlasov4d/DESIGN-v2.md'])
    lo,hi,seed=([.0008,.48],[.0012,.52],2026121801) if kind=='L' else ([.0003,.30],[.0006,.33],2026121811)
    for label,sd,n in [('train',seed,10),('test',seed+1,6)]:
        assert r['seeds'][label]==sd and np.array_equal(r[label],np.random.default_rng(sd).uniform(lo,hi,(n,2)))
    assert len(set(map(tuple,np.round(r['train']+r['test'],12))))==16
    assert [row['case'] for row in r['rows']]==list(range(1 if panel=='scale' else 6))
    return out,r,rec


def check(a):
    path=Path('checks')/('accept-'+a+'.json')
    path.unlink(missing_ok=True)
    out,r,rec=verify2(a)
    panel=r['panel'][:-1]
    gate=Gate()
    if panel!='ref':
        checkpoint=out/'weights.npz' if panel=='learn' else out.parent/'weights.npz'
        weights=dict(np.load(checkpoint))
        if panel!='learn':
            assert sha(checkpoint)==r['weight_sha']
            trained=Path('runs')/JOBS['learn'+r['kind']]/'output/weights.npz'
            origin=dict(np.load(trained))
            for key in ['core','old','w0','w1','w2','b0','b1','b2']:
                np.testing.assert_allclose(weights[key],origin[key],atol=1e-10,rtol=1e-10)
        mats=bank_audit(r,weights,out,gate)
    details=[]
    for i in range(len(r['rows'])):
        d=dict(np.load(out/f'case{i}.npz'))
        after=np.load(out/f'case{(i+1)%len(r["rows"])}.npz')
        assert np.array_equal(d['params'],r['test'][i])
        if panel=='ref':
            reference(r,i,d,after,gate)
        elif panel in ('learn','extra'):
            details.append(learned(r,i,d,after,gate,mats))
        else:
            timed(r,i,d,after,gate,mats,panel=='scale')
        after.close()
    rec.update(gate=gate.finish(),details=details)
    assert panel=='scale' or {'swap','shift'}<=set(rec['gate'])
    path.write_text(json.dumps(rec,indent=1,allow_nan=False)+'\n')
    print(a,rec['gate'],[x['invalid'] for x in details])


if __name__=='__main__':
    for a in sys.argv[1:]:
        check(a)
