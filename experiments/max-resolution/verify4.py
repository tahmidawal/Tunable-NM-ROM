"""CPU-only A4 verification. Score the two lattices independently of the job."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import numpy as np
from verify import digest,manifest


def selection(d):
    c=d['config']
    rows=d['rows']
    idx={r['id']:r for r in rows}
    assert len(idx)==len(rows)
    assert [t['seed'] for t in d['training']]==c['train']
    assert all(t['minimum']>1e-12 and t['seed']!=c['seed'] for t in d['training'])
    if d["panel"]=="cal":
        for n in c["sizes"]:
            a,b=sorted((r for r in rows if r["side"]==n),key=lambda r:r["mode"])
            assert [a["mode"],b["mode"]]==["direct","legacy"] and a["accepted"] and b["accepted"]
            np.testing.assert_allclose(a["peaks"],b["peaks"],atol=1e-10,rtol=0)
        return
    assert set(d['rank'])==set(c['cap'])|set(c['models'])
    assert set(d['selected'])==set(map(str,c['sizes']))
    for name,rank in d['rank'].items():
        model=name in c['models']
        trial=[r for r in rows if r['dev'] and r['method']==name]
        if model:
            assert [[r['width'],r['rule'],r['steps']] for r in trial if r['mesh']==c['decode'][-1]]==c['models'][name]
        valid=[r for r in trial if r['qualifies']]
        assert set(rank)=={r['id'] for r in valid}
        if valid:
            if model:
                groups={}
                for r in sorted(valid,key=lambda r:-r['mesh']):
                    groups[r['width'],r['rule'],r['steps']]=r
                win=min(groups.values(),key=lambda r:r['ms'])
            else:
                win=min(valid,key=lambda r:(r['mesh'],r['steps']))
            assert win['id']==rank[0]
            assert [idx[k]['ms'] for k in rank[1:]]==sorted(r['ms'] for r in valid if r!=win)
        for n in c['sizes']:
            sub=[r for r in rows if not r['dev'] and r['method']==name and r['side']==n]
            tests=[r for r in sub if r['mode']=='transfer']
            allowed=rank or ([d['diagnostic'][name]] if model else [])
            candidates=[i for i in allowed if idx[i]['mesh']<=n]
            assert [r['source'] for r in tests]==candidates[:len(tests)]
            assert len(tests)==len(candidates) or tests[-1]['qualifies']
            assert not any(r['qualifies'] for r in tests[:-1])
            for r in sub:
                source=idx[r['source']]
                assert all(source[k]==r[k] for k in ('steps','method','width','rule'))
                assert r['mesh']==(n if r['mode'] in ('direct','float32') else source['mesh'])
                assert r['work']==(128 if name=='Head' else c['work'] if model else r['mesh'])
            choice=d['selected'][str(n)].get(name)
            if tests:
                pick=next((r for r in tests if r['qualifies']),next((r for r in tests if r['accepted']),tests[-1]))
                assert choice==pick['id']
                if c['d']!=4:
                    assert [r['source'] for r in sub if r['mode']=='restriction']==[pick['source']]
            else:
                assert choice is None
            if model:
                assert sum(r['mode']=='direct' for r in sub)==1
                assert sum(r['mode']=='float32' for r in sub)==int(d['panel'].startswith('b'))


def norm(x):
    return np.sqrt(np.sum(x*x,axis=-1))


def errors(y,ref,bg,c):
    d=c['d']
    wall=c['name'].startswith('Burgers')
    k=(c['score']+int(wall))**d*(1 if wall or d==4 else d)
    parts=[slice(0,k)] if k==y.shape[-1] else [slice(0,k),slice(k,None)]
    result=[]
    for sl in parts:
        z=ref[:,sl]
        scale=norm(z[0]) if bg is None else norm(z-bg[:,sl])
        result.append(norm(y[:,sl]-z)/scale)
    return np.array(result)


def evidence(folder,data):
    hashes=manifest(folder/'archive'/'OUTPUTS.sha256')
    archive=folder/'evidence.tar'
    pack=digest(archive)
    if archive.stat().st_size>50_000_000:
        assert manifest(Path('LARGE_FILES.sha256'))[str(archive)]==pack
    tar=tarfile.open(archive)
    arrays={x for x in hashes if x.endswith(('.npy','.npz'))}
    assert set(tar.getnames())==arrays
    read=set()
    def load(file):
        name='output/'+file
        raw=tar.extractfile(name).read()
        assert hashlib.sha256(raw).hexdigest()==hashes[name]
        read.add(name)
        return np.load(io.BytesIO(raw),allow_pickle=False)
    c,plan=data['config'],data['plan']
    sealed=data.get('protocol')
    fresh=sealed or data.get('delivery')
    refs={}
    bg={}
    if sealed:
        byphase={}
        n=c['anchor']
        for phase,co in data['cohorts'].items():
            rg=[load(f'{phase}_ref_{n}_{i}.npy') for i in range(c['count'])]
            assert all(v.dtype==np.float64 and np.isfinite(v).all() for v in rg)
            eq=None
            if c['d']==4:
                eq=load(f'{phase}_equilibrium_{n}.npy')
                for i,ref in enumerate(rg):
                    e=errors(load(f'{phase}_alt_{n}_{i}.npy'),ref,eq,c)
                    np.testing.assert_allclose(e.max(),co['disagreement'][str(n)][i],rtol=1e-10,atol=1e-13)
            byphase[phase]=(rg,eq)
    for n in ([] if sealed else c['sizes']):
        refs[n]=[load(f'ref_{n}_{i}.npy') for i in range(c['count'])]
        bg[n]=load(f'equilibrium_{n}.npy') if c['d']==4 else None
        assert all(v.dtype==np.float64 and np.isfinite(v).all() for v in refs[n])
        if fresh and c['d']==4:
            for i,ref in enumerate(refs[n]):
                e=errors(load(f'alt_{n}_{i}.npy'),ref,bg[n],c)
                np.testing.assert_allclose(e.max(),data['disagreement'][str(n)][i],rtol=1e-10,atol=1e-13)
    pos=c['outputs']
    entries=[]
    for row in data['rows']:
        cases=list(range(plan['dev']) if row['dev'] else range(plan['dev'],c['count']))
        parts=['total','split'] if row['model'] and not row['dev'] else ['total']
        reps=1 if row['dev'] and not row['model'] else plan['reps']
        records=row['runs']
        n=row['side']
        if fresh:
            cases=list(range(c['dev']) if row['dev'] else range(c['dev'],c['count']))
            at_anchor=n==c['anchor'] and row['series']=='single' and not row['dev']
            parts=['total','split'] if row['model'] and at_anchor else ['total']
            reps=fresh['anchor_reps'] if at_anchor else fresh['reps']
            assert reps==row['reps']
            if row['mode']=='batch':
                reps*=row['batch']//c['count'] if sealed else 2
            if sealed:
                cases=list(range(c['count']))
                refs[n],bg[n]=byphase['dev' if row['dev'] else 'eval']
        assert sorted((r['case'],r['part'],r['rep']) for r in records)==sorted(
            (i,p,k) for i in cases for p in parts for k in range(reps))
        delta=0.
        controls=[]
        cache={}
        peaks=[]
        for ix,i in enumerate(cases):
            subset=[r for r in records if r['case']==i]
            peak=[]
            ref=refs[n][i]
            for r in subset:
                times=r['seconds']
                assert np.isfinite(list(times.values())).all() and min(times.values())>=0.
                if r['part']=='split':
                    np.testing.assert_allclose(times['staged'],sum(times[k] for k in ['encode','solve','decode']),rtol=1e-12)
                if fresh:
                    total=times.get('staged',times.get('total'))
                    np.testing.assert_allclose(total,times['core']+times['output'],rtol=1e-12)
                    np.testing.assert_allclose(times['core'],times['native']+times['convert'],rtol=1e-12)
                    if r['part']=='split':
                        np.testing.assert_allclose(times['native'],sum(times[k] for k in ('encode','solve','bank')),rtol=1e-12)
                    if row['mesh']==c['interface'] or row['mode']=='float32':
                        assert times['convert']==0
                    if row['mode']=='single' and n!=c['interface']:
                        assert times['output']>0
                if 'solver' in times:
                    np.testing.assert_allclose(times['total'],times['solver']+times['interpolate'],rtol=1e-12)
                key=r['archive']
                assert key.startswith(f"{row['id']}_{i}_")
                if key not in cache:
                    with load(key) as z:
                        if sealed:
                            bits=np.ascontiguousarray(z['delta'].T).view(np.uint64).reshape(ref.shape)
                            y=(bits^ref.view(np.uint64)).view(np.float64)
                        else:
                            y=z['sample']
                        assert y.shape==ref.shape and y.dtype==np.float64
                        if row['model']:
                            assert 'w' in z
                        if row['accepted']:
                            for k,v in row['counts'][str(i)].items():
                                np.testing.assert_allclose(np.mean(z[k]),v,rtol=1e-12)
                    if r['errors'] is None:
                        cache[key]=None
                    else:
                        e=errors(y,ref,bg[n],c)
                        cache[key]=e
                        assert e.shape==(1+int(n>c['score']),len(y))
                        if row['accepted']:
                            shifted=y.copy()
                            shifted[-pos:]=np.concatenate([y[-1:],y[-pos:-1]])
                            wrong=refs[n][cases[(ix+1)%len(cases)]]
                            controls.append([np.max(abs(err[:,-pos:]-e[:,-pos:])) for err in
                                             (errors(y,wrong,bg[n],c),errors(shifted,ref,bg[n],c))])
                if r['errors'] is None:
                    assert not row['accepted'] and not r['ok']
                    continue
                e=cache[key]
                assert np.isfinite(e).all()
                delta=max(delta,np.max(abs(e-r['lattices'])),np.max(abs(e.max(0)-r['errors'])))
                if r['part']=='total':
                    peak.append(e[:,-pos:].max())
                if row['accepted']:
                    assert r['ok'] and e[:,-pos:].max()<=1.
            peaks.append(max(peak) if len(peak)==reps else None)
            for k,t in row['times'].items():
                val=[r['seconds'][k] for r in subset if k in r['seconds'] and
                     (not fresh or k not in ('native','convert','core','output') or r['part']=='total')]
                assert len(val)==reps
                np.testing.assert_allclose(np.median(val),t[ix],atol=1e-13,rtol=1e-12)
        ms=np.median(row['times']['total'])*1000
        np.testing.assert_allclose(ms,row['ms'],rtol=1e-12)
        if 'solve' in row['times']:
            gap=abs(1000*sum(np.median(row['times'][k]) for k in ('encode','solve','decode'))/ms-1)
            np.testing.assert_allclose(gap,row['gap'],atol=1e-14,rtol=1e-12)
        if row['error'] is not None:
            np.testing.assert_allclose(peaks,row['peaks'],atol=1e-9,rtol=1e-11)
            np.testing.assert_allclose(np.median(peaks),row['error'],atol=1e-9,rtol=1e-11)
        assert row['qualifies']==bool(row['accepted'] and row['error']<=plan['target'])
        if row['accepted']:
            audit=row['audit']
            f32=row['mode']=='float32'
            from menu import A4
            limit=A4['fp32_audit'] if f32 else plan['audit']
            assert delta<plan['audit'] and audit['worst']<limit
            assert len(controls)>=len(cases) and np.min(controls)>plan['negative']
            assert np.min(audit['controls'])>plan['negative']
            entries.append([delta,audit['worst'],*np.min(controls,axis=0),len(cache),int(f32)])
    assert read==arrays
    tar.close()
    z=np.array(entries)
    return dict(accepted=len(z),rejected=len(data['rows'])-len(z),replays=int(z[:,4].sum()),
                local_max=max(z[:,0]),job_max=max(z[z[:,5]==0,1]),float_max=max(z[z[:,5]==1,1],default=None),
                swap_min=min(z[:,2]),shift_min=min(z[:,3]),result_sha=hashes['output/result.json'],pack_sha=pack)
