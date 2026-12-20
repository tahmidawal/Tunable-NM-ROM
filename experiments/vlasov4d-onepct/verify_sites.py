"""CPU replay of compact S1 evidence with direct checks on sampled velocity traces."""
import sys,json
from pathlib import Path
import numpy as np
import audit

def norms(d,common=False):
    y=d.sum(-1)
    if common:y=y.max(-2)
    return np.sqrt(y[...,0]/y[...,1])

def controls(g,sub,truth):
    # Reference swap and one-output time shift. Require actual corrupted trace to miss 1%.
    for a,k in [(np.roll(truth,1,0),'swap'),(np.roll(truth,1,1),'shift')]:
        err=np.linalg.norm((a-sub).reshape(len(a),-1),axis=1)/np.linalg.norm(a.reshape(len(a),-1),axis=1)
        assert np.min(err)>.01,(k,np.min(err))
        for x in err:g.compare(np.array(x),np.array(0.),k)

def checkjob(tag,check):
    out,r,job=audit.verify(tag)
    g=audit.Gate()
    p,n=r['p'],r['n']
    zs=np.array(r['params'])
    test='times' in r
    repeat=tag.startswith('yR')
    ncase=72 if repeat and not test else 24
    assert zs.shape==(ncase,4*p+4)
    if test:
        expected=np.random.default_rng(r['seeds'][-1]).random(zs.shape)
        assert np.array_equal(zs,expected)
        fr=json.load(open(out.parent/'freeze.json'))
        assert fr==json.load(open('checks/sites_repeat.json' if repeat else 'checks/sites_freeze.json')) and fr[str(100*p+n)]==r['freeze']
        assert sorted(r['times'].keys()|r['omitted'].keys())==sorted('_'.join(map(str,[*spec,k,m,b])) for spec,k in r['freeze']['picks'] for m in ['state','common','dense'] for b in [1,2,8,64])
    else:
        expected=np.vstack([np.random.default_rng(r['seeds'][i]).random((size,len(zs.T))) for i,size in [(1,8),(2,16)]])
        if repeat:expected=np.vstack([expected,np.random.default_rng(2026123202).random((48,4*p+4))])
        assert np.array_equal(zs,expected)
    ref=dict(np.load(out/'reference.npz'))
    energy=np.stack([ref['energy'+str(i)] for i in range(ncase)])
    sub=np.stack([ref['sub'+str(i)] for i in range(ncase)])
    for i,q in enumerate(r['quality']):
        for k,v in q.items():g.compare(norms(ref[k+str(i)]),v)
        if 'cache'+str(i) in ref:assert norms(ref['cache'+str(i)]).max()<1.e-6
    assert np.isfinite(energy).all()
    a=np.load(out/('times.npz' if test else 'screen.npz'))
    sampled={}
    checked=0
    for k,t in r['times' if test else 'screen'].items():
        if not test and t['count']==0:
            assert not t['ok']
            continue
        values=a[k]
        rows=len(values)
        mode=t['mode'] if test else 'both'
        ns=1 if mode=='state' else 4
        both=mode=='both'
        joint=[]
        if mode!='common':
            D=values[:,:ns*2*n].reshape(rows,ns,2,n)
            joint.append(norms(D).max(1))
            pos=(16*n+4 if both else ns*2*n)
            S=values[:,pos:pos+ns*20].reshape(rows,ns,4,5)
            if rows==len(zs) and t['peak']<=.01 and ns==4 and not checked:
                controls(g,S,sub)
                checked+=1
            if test and 'C'+k in a:
                H=a['H'+'_'.join(map(str,t['spec']))].astype(float)
                vel=a['C'+k].astype(float)@H.T
                # f32 background added by decoder, then subtracted in f64 for scoring
                gap=np.max(abs(vel-S[:,0,0]))
                assert gap<(5e-7 if t['spec'][-1]==32 else 1e-11),gap
                sampled[k]=gap
        if mode in ('common','both'):
            base=8*n if both else 0
            A=values[:,base:base+8*n].reshape(rows,4,2,n)
            E=values[:,base+8*n:base+8*n+4]
            joint.extend([norms(A,True),np.max(abs(E-energy[:rows]),axis=1)/np.max(abs(energy[:rows]),axis=1)])
        v=np.max(joint,axis=0)
        g.compare(v.max(),t['peak'])
        if test:
            assert rows==len(zs)
            target=np.stack([ref['rho'+str(i)] for i in range(ncase)]) if mode=='common' else sub[:,-ns:]
            target=target.astype(float).reshape(rows,-1)
            err=values[:,-target.shape[-1]:]-target
            g.compare(np.sqrt(np.sum(err**2,axis=1)/np.sum(target**2,axis=1)),t['probes'])
            g.compare(np.median(v),t['med'])
            assert np.sum(v>.01)==t['misses']
            times=np.array(t['timing'])
            assert times.min()>0 and times.shape[1]==max(1,24//t['batch'])
            g.compare(np.median(np.median(times,0)),t['ms'])
        else:assert t['ok']==bool(rows==ncase and v.max()<=(.005 if repeat else .008))
    assert checked
    summary=dict(rows=len(r['times' if test else 'screen']),traces=len(sampled),gap=max(sampled.values(),default=0.))
    if not test:
        for spec,k in r['picks']:
            label='_'.join(map(str,spec))+'_'
            assert r['screen'][label+str(k)]['ok']
            if k>1:assert not r['screen'][label+str(k-1)]['ok']
            if spec[0] in ['Sample','POD']:
                for i in range(4,spec[3]):
                    assert not r['screen']['_'.join(map(str,[*spec[:3],i,64,16]))]['ok']
    print(tag,summary,g.finish(),flush=True)
    audit.write(tag,dict(job=job,gate=g.finish(),summary=summary),check)
    return dict(tag=tag,hash=job['result_sha256'],picks=r.get('picks',[]))

if __name__=='__main__':
    sel={}; extra={}
    for path in sorted(Path('runs').glob('y*/output/COMPLETE')):
        tag=path.parents[1].name
        if '--only' in sys.argv and tag not in sys.argv:continue
        q=checkjob(tag,'--check' in sys.argv)
        if tag.startswith('yD'):sel[tag[-3:]]=q
        if tag.startswith('yRD'):extra[tag[-3:]]=q
    if '--freeze' in sys.argv:
        assert sorted(sel)=='116 124 132 216 224 232 316 324'.split()
        audit.write('sites_freeze',sel,'--check' in sys.argv)

    if '--repeat' in sys.argv:
        assert sorted(extra)==['216','224','232']
        primary=json.load(open('checks/sites_freeze.json'))
        for k,q in extra.items():
            assert set(s[0] for s,t in q['picks'])=={'Full','Sample'}
            q['base']=primary[k]['hash']
            q['picks']+=[pair for pair in primary[k]['picks'] if pair[0][0] not in ('Full','Sample')]
        audit.write('sites_repeat',extra,'--check' in sys.argv)
