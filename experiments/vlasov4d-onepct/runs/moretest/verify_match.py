"""Independent trajectory checks on the FD ladder and paired timing archives."""
from pathlib import Path
import json
import numpy as np
from audit import interp, background
from verify_model import energy,block_score,proof


def order(out,r,gate):
    ds=[dict(np.load(out/f'case{i}.npz')) for i in range(2)]
    peaks=[]
    for i,case in enumerate(r['rows']):
        k=r['params'][i][1]
        e=[]
        for n,cell in zip(r['mesh'],case):
            score=block_score(ds[i][f'b{n}'])
            gate.compare(score,cell['errors'])
            gate.compare(energy('L',ds[i][f'r{n}'],k),cell['moment'])
            gate.compare(energy('L',ds[1-i][f'r{n}'],k),cell['moment'],'swap')
            gate.compare(np.roll(score,1,0),cell['errors'],'shift')
            e.append(max(score[:,0]))
        peaks.append(e)
    med=np.median(peaks,axis=0)
    obs=np.log2(med[:-1]/med[1:])
    symbols=np.array(r['symbols'])
    slopes=np.log2(abs((symbols[:-1]-1)/(symbols[1:]-1)))
    ok=1.7<=obs[-1]<=2.3 and np.all((slopes[-1]>=7.4)&(slopes[-1]<=8.6))
    print('Order',obs,slopes,ok)
    return dict(median=med,worst=np.max(peaks,axis=0),observed=obs,symbols=slopes,qualified=bool(ok))


def lin_decode(C,n,kind):
    dx=n//4
    dv=n//16
    x=np.arange(0,n,dx)*2*np.pi/n
    y=x[::2]
    z=interp(C.T,n).T[:,::dv][:,::3]
    H=np.sqrt(np.diag(background(kind,n)))[::dv][::3]
    a=np.real(np.exp(1j*x[:,None])*z[:,None,:])
    b=np.real(np.exp(1j*y[:,None])*z[:,None,:])
    return H[:,None]*H+np.einsum('txi,j->txij',a,H)[:,:,None]+np.einsum('tyj,i->tyij',b,H)[:,None]


def match(out,r,gate):
    kind=r['family']
    aroot=Path('runs/a'+kind+'/output')
    ar=json.loads((aroot/'result.json').read_text())
    common=r['panel'].startswith(('common','focus'))
    if common: assert set(r['mesh'])<=set(ar['mesh'])
    for name in ('params','mesh','steps','width','rule','reference','frames'):
        if common and name=='mesh': continue
        assert ar[name]==r[name]
    for name in ('m','M'): assert ar['tests'][name]==r['tests'][name]
    for name in ('condition','seen'):
        np.testing.assert_allclose(ar['tests'][name],r['tests'][name],atol=1e-12,rtol=1e-12)
    assert len(r['rows'])==4
    w=dict(np.load(out.parent/'weights.npz'))
    grids={}
    for n in r['mesh']:
        cases=[dict(np.load(out/f'c{i}n{n}.npz')) for i in range(4)]
        menu=['_'.join(map(str,spec)) for spec in r['menu'][str(n)]]
        assert len(set(menu))==len(menu)
        if 'screen' in r:
            from verify_revision import rejects
            rejects(out,r,n,cases,menu,gate)
        totals={tag:[] for tag in menu}
        if common:
            shapes=[{tuple(z[1:]) for z in r.get('candidates',r['menu'])[str(n)] if z[0]==method} for method in ('FFT','FD8','Delta','Real')]
            assert shapes[0] and all(q==shapes[0] for q in shapes)
        for i,c in enumerate(cases):
            a,k=r['params'][i]
            entries=r['rows'][i][str(n)]
            assert set(entries)==set(menu)
            ref=energy(kind,c['rr'],k)
            init=energy(kind,c['rho0'],k)
            for tag,cell in entries.items():
                arm=tag.split('_')[0]
                d={key[len(tag)+1:]:v for key,v in c.items() if key.startswith(tag+'_')}
                e=block_score(d['blocks'])
                gate.compare(e,cell['error'])
                gate.compare(init,cell['init'])
                gate.compare(ref,cell['reference'])
                gate.compare(.5*d['power'].sum(1),np.array(cell['moment'])[:,1])
                gate.compare(d['wave'],np.array(cell['moment'])[:,0])
                gate.compare(cases[(i+1)%4][tag+'_wave'],d['wave'],'swap')
                gate.compare(np.roll(d['wave'],1),d['wave'],'shift')
                if common:
                    from verify_revision import check_raw
                    check_raw(c,cases[(i+1)%4],d,tag,kind,n,w,cell,gate)
                if arm=='Bank':
                    # The design, bank, cases, reference and grid are identical to A.
                    # Use A's independently archived projections for a second full rescore.
                    x=dict(np.load(aroot/f'c{i}n{n}.npz'))
                    gate.compare(d['C'],x['C'])
                    gate.compare(d['sample'],x['slice'][:,:,::2,::3,::3])
                    x.update(C=d['C'],e=e)
                    proof(x,w,kind,n,gate,cases[(i+1)%4][tag+'_C'])
                    assert cell['info'][0]<=1e-10
                if arm.startswith('Lin'):
                    gate.compare(lin_decode(d['C'],n,kind),d['sample'])
                t=np.array(cell['times'])*1000
                assert t.shape==(3,4) and np.all(t[:,0]>0) and np.all(t[:,1:]>=0)
                gate.compare(t[:,0],t[:,1:].sum(1))
                field=np.max(abs(np.array(cell['moment'])[:,1]-ref[:,1]))/max(max(ref[:,1]),init[1])
                totals[tag].append(dict(error=e[:,0].max(),full=e[:,1].max(),field=field,
                    ms=np.median(t,axis=0),slow=int(sum(t[:,0]>3*np.median(t[:,0])))))
        grids[n]=totals
        print(kind,n,len(totals),'checked')
    return grids
