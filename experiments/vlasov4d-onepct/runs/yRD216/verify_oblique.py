"""Replay coupled waves with NumPy, without loading any JAX simulation modules."""
import re
from pathlib import Path
import numpy as np
from audit import axis,interp,sha,background
from verify_model import block_score
from verify_dim import sample,relative,modes
from matched import panel


def xy(d,n):
    r=np.ones((d,d))
    for i in range(1,d): r[i,i]=-1
    z=np.indices((n,)*d).reshape(d,-1).T@r.T*(2*np.pi/n)
    return np.column_stack((np.cos(z),np.sin(z)))


def values(bank,d,n):
    V=interp(bank['V'],n)
    labels='ijk'[:d]
    targets='abc'[:d]
    expr='wx'+labels+','+','.join(a+b for a,b in zip(targets,labels))+'->wx'+targets
    return np.einsum(expr,bank['core'],*([V]*d),optimize=True).reshape(len(bank['core']),-1)


def parameters(r,d,group):
    more=r['panel'].startswith('more')
    seed=r['seeds'][str(d)][group]
    assert seed==2026122100+d+10*['train','dev','test'].index(group)+(100 if more and group!='train' else 0)
    z=np.random.default_rng(seed).random((16 if group=='train' else 64 if more and group=='dev' else 4,2*d+1))
    return np.c_[.48+.04*z[:,0],(.0008+.0004*z[:,1:d+1])/np.sqrt(d),2*np.pi*z[:,d+1:]]


def training(out,r,gate):
    result={}
    for row in r['rows']:
        d=row['d']
        params=parameters(r,d,'dev')
        gate.compare(row['params'],params)
        gate.compare(row['meta']['train'],parameters(r,d,'train'))
        bank=dict(np.load(out/f'bank{d}.npz'))
        more=r['panel']=='morefitL'
        if more:
            orig=Path('runs/obfit/output')
            import json
            assert sha(orig/f'bank{d}.npz')==sha(out.parent/f'bank{d}.npz')
            old=dict(np.load(orig/f'bank{d}.npz'))
            for name in old:
                if name not in ('width','rule','A','L','J'): gate.compare(bank[name],old[name])
            row['meta']=json.loads((orig/'result.json').read_text())['rows'][d-1]['meta']
        fit=dict(np.load((orig if more else out)/f'fit{d}.npz'))
        V=axis(bank,24,'v')/np.sqrt(24)
        gate.compare(V,bank['V'])
        gate.compare(V.T@V,np.eye(12))
        gate.compare(np.linalg.eigvalsh(V.T@fit['cov']@V),np.linalg.eigvalsh(fit['cov'])[-12:])
        B=bank['core'].reshape(len(bank['core']),-1)
        gate.compare(B@B.T,np.eye(len(B)))
        codes=fit['codes']
        gate.compare((codes@B.T).T@(codes@B.T),np.diag(fit['spectrum'][:len(B)]**2))
        assert codes.size==row['meta']['codes']
        assert row['meta']['values']==len(codes)*np.prod(r['training'][:2])**d
        sweep=dict(np.load(out/f'sweep{d}.npz'))
        assert set(sweep)=={k for k,v in row['trials'].items() if v}
        stats={tag:[] for tag in sweep}
        minima={}
        for n in r['mesh']:
            if more:
                chunks=[dict(np.load(out/f'd{d}n{n}part{i}.npz')) for i in range(0,len(params),4)]
                z={k:np.concatenate([x[k] for x in chunks]) for k in chunks[0]}
            else: z=dict(np.load(out/f'd{d}n{n}.npz'))
            Y=z['h'].reshape(len(params),4,-1)
            amp=z['amp']
            gate.compare(np.sum(Y*Y,-1)+z['rem'],amp)
            P=values(bank,d,n)
            G=P@P.T
            dot=Y@P.T
            choices=[]
            for tag,C in sweep.items():
                w,b=map(int,re.fullmatch('w([0-9]+)b([0-9]+)',tag).groups())
                assert C.shape==(len(params),4,w)
                def score(A):
                    sq=np.sum((A@G[:w,:w]-2*dot[:,:,:w])*A,-1)
                    return np.sqrt(np.maximum(0.,1+sq/amp))
                e=score(C)
                gate.compare(e,row['trials'][tag][str(n)])
                gate.compare(score(np.roll(C,1,0)),e,'swap')
                gate.compare(score(np.roll(C,1,1)),e,'shift')
                if e.max()<=.01: choices.append([w,b])
                stats[tag].append(e.max())
            if choices: minima[str(n)]=min(choices)
        assert row['minima']==minima
        choices=sorted([list(map(int,re.findall('[0-9]+',k))) for k,v in stats.items() if max(v)<=.01])
        selected=choices[0] if choices else None
        assert row['choice']==selected
        if selected:
            w,b=selected
            assert w==bank['width'] and b==bank['rule']
            key=f'w{w}b{b}'
            C=sweep[key]
            gate.compare(C,np.load(out/f'coef{d}.npz')['C'])
            for i,param in enumerate(params):
                a,phi=np.split(param[1:],2)
                c=bank['A']@np.r_[a*np.cos(phi),-a*np.sin(phi)]
                k=param[0]/np.sqrt(d)
                M=(k*bank['L']+bank['J']/k)*r['T']/(2*r['steps'])
                E=np.eye(w)
                block=np.linalg.matrix_power(np.linalg.solve(E-M,E+M),32)
                for x in C[i]:
                    c=block@c
                    gate.compare(c,x)
        result[2*d]=dict(choice=selected,by_side=minima,
                         errors={k:max(v) for k,v in stats.items()},
                         rejected=len(row['trials'])-len(sweep),meta=row['meta'],seconds=row['seconds'])
        print('development',d,selected,minima)
    return result


def sample_check(f,u,other,cell,gate,d):
    v=np.arange(4)*3-6
    h=np.exp(-.5*v*v)/np.sqrt(2*np.pi)
    F=np.prod(h[np.indices((4,)*d)],axis=0)
    norm=lambda a:np.linalg.norm(a.reshape(len(a),-1),axis=1)
    for z,kind in [(u,'real'),(other,'swap'),(np.roll(u,1,0),'shift')]:
        gate.compare(norm(f-z)/norm(z-F),cell['sample_score'],kind)


def linear(C,v,n,d):
    a=C.reshape(len(C),d,*([v]*d))
    for _ in range(d):
        a=np.moveaxis(interp(np.moveaxis(a,2,0),n),0,-1)
    return np.concatenate([a.real,-a.imag],axis=1).reshape(len(C),2*d,-1)


def evaluate(out,r,gate):
    sym=r['panel']=='symL'
    results={}
    if sym:
        common=Path('runs/cL/output')
        import json
        assert r['params']==json.loads((common/'result.json').read_text())['params']
        bank=dict(np.load(out/'readout.npz'))
        gate.compare(axis(dict(np.load(out.parent/'weights.npz')),64),bank['Z'])
        gate.compare(np.linalg.svd(bank['coordinates'],compute_uv=False),bank['spectrum'])
        original=json.loads(Path('checks/cL.json').read_text())['summary']
    for d in (1,2,3):
        rows=[row for row in r['rows'] if row['pairs']==d]
        assert [q['case'] for q in rows]==list(range(4))
        if sym:
            fine,temporal=[original[str(2*d)][q] for q in ('fine','time')]
        else:
            name=f'bank{d}.npz'
            fit='morefit' if r['panel']=='moretestL' else 'obfit'
            assert sha(out.parent/name)==sha(Path(f'runs/{fit}/output')/name)
            bank=dict(np.load(out.parent/name))
            assert r['settings'][str(d)]==dict(width=int(bank['width']),rule=int(bank['rule']))
            gate.compare([row['param'] for row in rows],parameters(r,d,'test'))
            gaps=[]
            for row in rows:
                ref=np.load(out/('ref%dd%d.npz'%(row['case'],d)))
                for tag in ('fine','half'): gate.compare(block_score(ref[tag]),row['checks'][tag])
                gaps.append([max(np.array(row['checks']['fine'])[:,0]),max(np.array(row['checks']['half'])[:,0])/3])
            fine,temporal=np.max(gaps,axis=0)
        grids={}
        floors={}
        for n in r['mesh']:
            items={}
            h=np.sqrt(np.diag(background('L',n)))
            if sym:
                V=interp(bank['Z'],n)
            else:
                V=values(bank,d,n)[:int(bank['width'])]
                F=np.prod(h[np.indices((n,)*d)],axis=0)
                sub=(slice(None),)+(slice(None,None,n//4),)*d
            ds=[dict(np.load(out/f'c{i}d{d}n{n}.npz')) for i in range(4)]
            if not sym:
                floors[n]=[]
                Q=np.linalg.qr(V.T,mode='reduced')[0]
                for sample0 in ds:
                    h0=sample0['h'].reshape(4,-1)
                    pred=(h0@Q)@Q.T
                    floor=np.sqrt((np.sum((pred-h0)**2,1)+sample0['rem'])/sample0['amp'])
                    floors[n].append(dict(oracle=max(floor),omitted=np.sqrt(sample0['rem']/sample0['amp']).max()))
            menu=r['menu'][str(n)]
            lists=[[a[1:] for a in menu if a[0]==m] for m in ('Real','FFT','Delta','FD8')]
            assert lists[0] and all(x==lists[0] for x in lists)
            for i,row in enumerate(rows):
                y=ds[i]
                if sym:
                    old=np.load(common/f'c{i}d{d}n{n}.npz')
                    for label in ('proj','amp'): gate.compare(y[label],old[label])
                else:
                    gate.compare(np.sum(y['h']**2,axis=(1,2))+y['rem'],y['amp'])
                data=row['panels'][str(n)]
                assert set(data)=={'_'.join(map(str,q)) for q in menu}
                for key,cell in data.items():
                    method,x,v,t=key.split('_')
                    score=block_score(y[key+'_blocks'])
                    gate.compare(score,cell['error'])
                    gate.compare(y[key+'_wave'],cell['wave'])
                    sm=y[key+'_sample']
                    if method in ('Bank','Marg','Lin2','Lin4'):
                        C=y[key+'_C']
                        if sym:
                            if method=='Bank':
                                pred=modes(n)@np.einsum('tr,rxv->txv',C,bank['core'][:C.shape[1]])@V.T
                            elif method=='Marg':
                                H=np.sqrt(np.diag(background('L',int(v))))
                                pred=interp((C-H).transpose(1,0,2),n).transpose(1,0,2)
                                pred=interp(pred.transpose(2,0,1),n).transpose(1,2,0)
                            else:
                                z0=np.exp(2j*np.pi*np.arange(n)/n)
                                pred=(z0[None,:,None]*interp(C.T,n).T[:,None,:]).real
                            raw=sample(pred,h,d)
                            e=relative(pred,h,y,d)
                        else:
                            Y=(C@V).reshape(y['h'].shape) if method=='Bank' else linear(C,int(v),n,d)
                            e=np.sqrt((np.sum((Y-y['h'])**2,axis=(1,2))+y['rem'])/y['amp'])
                            subY=Y.reshape(4,2*d,*([n]*d))[(slice(None),)+sub]
                            raw=(xy(d,4)@subY.reshape(4,2*d,-1)).reshape(sm.shape)+F[sub[1:]]
                        gate.compare(raw,sm)
                        gate.compare(e,score[:,0])
                        if not sym and method=='Bank':
                            assert floors[n][i]['oracle']<=max(e)+1e-10
                        sm=raw
                    sample_check(sm,y['truth'],ds[(i+1)%4]['truth'],cell,gate,d)
                    times=np.array(cell['times'])*1000
                    assert times.shape==(3,4) and np.all(times[:,0]>0)
                    gate.compare(times[:,0],times[:,1:].sum(1))
                    items.setdefault(key,[]).append(dict(ms=np.median(times,axis=0),error=max(score[:,0]),
                        full=max(score[:,1]),field=None,slow=int(sum(times[:,0]>3*np.median(times[:,0])))))
            grids[n]=panel(items,n)
            for tag,cell in grids[n]['cells'].items():
                arm,x,v,_=tag.split('_')
                cell['points']=(max(1,int(x))*int(v))**(1 if arm=='Marg' else d)
            grid=grids[n]
            solos={}
            for code in grid['matches']:
                method,mode=code.split('_')
                ok={tag:a for tag,a in grid['cells'].items() if not tag.startswith('Bank') and
                    (method=='Any' or tag.startswith(method+'_')) and a['worst']<=.01 and
                    (mode=='all' or a['source']==('coarse' if mode=='smallest' else mode))}
                solos[code]=min(ok,key=lambda tag:((ok[tag]['points'] if mode=='smallest' else 0),
                                                   ok[tag]['ms'][0],tag)) if ok else None
                if grid['cells'][grid['bank']]['worst']<=.01:
                    assert solos[code]==grid['matches'][code]['winner']
            grid['solo']=solos
            print('checked',d,n,len(items),flush=True)
        worst=max(q['cells'][q['bank']]['worst'] for q in grids.values())
        results[2*d]=dict(grids=grids,fine=fine,time=temporal,worst=worst,floors=floors,
            qualified=bool(fine<.0025 and temporal<.001 and worst<=.01))
    return results
