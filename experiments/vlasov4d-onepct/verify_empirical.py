"""E1 independent CPU checks. Read only development inputs when freezing."""
from pathlib import Path
import sys,json
import numpy as np
import audit
from verify_sites import norms,controls

def name(s):return '_'.join(map(str,s))
def points(p,x,v,k,a):
    method,r,m,n=k.split('_')
    n,r,m=map(int,[n,r,m])
    rule=a['rule']
    for side,t in ([('x',rule['x'])] if rule else [])+[('v',u) for u in rule.get('v',[])]:
        ids=t['ids']
        assert len(set(ids))==len(ids)<=t['budget'] and min(ids)>=0 and max(ids)<(x if side=='x' else v)**p
        if method.endswith('EQ'):
            assert len(ids)==len(t['w']) and np.min(t['w'])>0 and np.isfinite(t['w']).all()
        else:assert 'w' not in t and len(ids)==t['budget']
    z=len(rule['x']['ids']) if rule else n**p
    count=z
    nonlinear=p*r*m*(2*z+m)
    if method.startswith('Joint'):
        assert len(rule['v'])==2
        count=sum(len(q['ids'])*len(rule['x']['ids'][i::2]) for i,q in enumerate(rule['v']))
        nonlinear=m*(2*r*z+(p+1)*count)
    matrices=2*{1:256,2:3072}[p]*r*m if method in ('POD','PodEQ') else 0
    assert (a['positions'],a['points'],a['stage'])==(z,count,nonlinear+p*r*m*(r+m)+matrices)

def distinct(p,z):
    def gen(k,n):return np.random.default_rng(k).random((n,z.shape[1]))
    old=[gen(2026122600+p,{1:384,2:768,3:384}[p]),gen(2026122610+p,8),gen(2026122620+p,4),
         gen(2026122630+p,16),gen(2026123100+p,24)]
    if p==2:old.extend([gen(2026123202,48),gen(2026123302,24)])
    assert set(map(tuple,z)).isdisjoint(map(tuple,np.vstack(old)))
    assert np.array_equal(z,gen(2027011000+p,24)) and len(set(map(tuple,z)))==24

def timed(out,r,g,sub):
    frozen=json.load(open(out.parent/'efreeze.json'))
    assert frozen==json.load(open('checks/empirical_freeze.json'))
    p=r['p']
    assert r['freeze']==frozen[str(p)]
    distinct(p,np.array(r['params']))
    assert r['times'].keys()|r['omitted'].keys()=={name([*spec,k,m,b]) for spec,k in r['freeze']['picks']
                                      for m in ['state','dense'] for b in (1,2,8,64)}
    gaps=[]; done=False
    a=np.load(out/'times.npz')
    for k,t in r['times'].items():
        spec=t['spec']
        ns=1 if t['mode']=='state' else 4
        assert k==name([*spec,t['steps'],t['mode'],t['batch']])
        val=a[k]
        scores=norms(val[:,:ns*32].reshape(24,ns,2,16)).max(1)
        S=val[:,ns*32:].reshape(24,ns,4,5)
        if ns==4 and not done and scores.max()<=.01:
            controls(g,S,sub)
            done=True
        u=sub[:,-ns:].reshape(24,-1)
        g.compare(np.linalg.norm(S.reshape(24,-1)-u,axis=1)/np.linalg.norm(u,axis=1),t['probes'])
        if ns==1 and len(spec)==5:
            gap=np.max(abs(a['C'+k].astype(float)@a['H'+name(spec)].astype(float).T-S[:,0,0]))
            assert gap<(5.e-7 if spec[-1]==32 else 1.e-11),gap
            gaps.append(gap)
        g.compare(scores.max(),t['peak'])
        g.compare(np.median(scores),t['med'])
        assert (scores>.01).sum()==t['misses']
        times=np.array(t['timing'])
        assert times.min()>0 and times.shape==(5 if t['batch']>=8 else 3,max(1,24//t['batch']))
        g.compare(np.median(np.median(times,0)),t['ms'])
    return dict(rows=len(r['times']),traces=len(gaps),gap=max(gaps,default=0.))

def checkjob(tag,check):
    out,r,job=audit.verify(tag)
    g=audit.Gate()
    p=r['p']
    assert r['n']==16 and r['targets']==[.01,.005,.0025]
    z=np.array(r['params'])
    ref=np.load(out/'reference.npz')
    sub=np.stack([ref['sub'+str(i)] for i in range(len(z))])
    for i,q in enumerate(r['quality']):
        for k,v in q.items():g.compare(norms(ref[k+str(i)]),v)
    if 'times' in r:
        summary=timed(out,r,g,sub)
    else:
        expected=np.vstack([np.random.default_rng(r['seeds'][i]).random((n,4*p+4)) for i,n in [(1,8),(2,16)]])
        if p==2:expected=np.vstack([expected,np.random.default_rng(2026123202).random((48,12))])
        assert np.array_equal(z,expected)
        a=np.load(out/'blocks.npz')
        assert set(a.files)==set(r['screen'])|{'trace'}
        controls(g,a['trace'],sub)
        for k,t in r['screen'].items():
            assert k==name([*t['spec'],t['steps']])
            b=a[k]
            assert b.shape==(t['cases'],4,2,4)
            valid=b[:,0,1].sum(-1)>0
            v=norms(b[valid]).max() if valid.all() else 1.e99
            g.compare(v,t['peak'])
            assert (v>1)==t['unstable']
        for spec,k,target in r['picks']:
            t=r['screen'][name([*spec,k])]
            assert t['cases']==len(z) and t['peak']<=.8*target
            if k>1:assert r['screen'][name([*spec,k-1])]['peak']>.8*target
            if len(spec)==5:
                key=name(spec[:-1])
                selected=r['rules'][key]['points']
                for candidate,stats in r['attempts'].items():
                    if stats['points']>=selected or candidate.split('_')[0]!=spec[0]:continue
                    t0=r['screen'][candidate+'_64_16']
                    # Comparisons stay on the declared support and conditional
                    # position choice. Also reject any smaller fully tested pass.
                    fixed=candidate.split('_')[:3]==key.split('_')[:3]
                    if spec[0].startswith('Joint'):
                        fixed &= int(candidate.split('_')[-1])//10000==spec[3]//10000
                    if fixed or t0['cases']==len(z):assert t0['peak']>.8*target,(key,candidate,target)
        for key,b in r['rules'].items():points(p,*r['mesh'],key,b)
        if r['floors']:
            proof=np.load(out/'span.npz')
            for key,w in r['floors'].items():
                d=proof[key]
                g.compare(np.sqrt(np.maximum(0,1-d[:,:,1]/d[:,:,0])).max(),w)
        summary=dict(rows=len(r['screen']),picks=len(r['picks']),rules=len(r['rules']))
    print(tag,summary,flush=True)
    audit.write(tag,dict(job=job,gate=g.finish(),summary=summary),check)
    return r,job['result_sha256']

def freeze(allruns,check):
    freeze={}
    for p in (1,2,3):
        data=dict(hashes={},picks=[],rules={},dev={})
        for arm in ('GE' if p==3 else 'GEQ' if p==1 else 'GEP'):
            tag='z'+arm+str(p)
            r,h=allruns[tag]
            if arm in 'EQ':
                before,sha=allruns['z'+{'E':'F','Q':'P'}[arm]+str(p)]
                assert before['params']==r['params'] and all(x in r['picks'] for x in before['picks'])
                assert all(k in r['rules'] and t['points']==r['rules'][k]['points'] for k,t in before['rules'].items())
            data['hashes'][tag]=h
            data['rules'].update(r['rules'])
            for spec,k,target in r['picks']:
                if [spec,k] not in data['picks']:data['picks'].append([spec,k])
                key=name([*spec,k])
                data['dev'][key]=r['screen'][key]['peak']
        freeze[str(p)]=data
        print(p,len(data['picks']),'settings')
    audit.write('empirical_freeze',freeze,check)

if __name__=='__main__':
    check='--check' in sys.argv
    allruns={}
    for f in sorted(Path('runs').glob('z*/output/COMPLETE')):
        tag=f.parents[1].name
        if '--only' in sys.argv and tag not in sys.argv:continue
        allruns[tag]=checkjob(tag,check)
    if '--freeze' in sys.argv:freeze(allruns,check)
