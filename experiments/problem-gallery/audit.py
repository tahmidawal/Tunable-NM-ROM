"""CPU reporting pass over retrieved records. No solver or training imports."""
from pathlib import Path
import json, hashlib, subprocess, sys
import numpy as np
from scipy.optimize import root, least_squares
from scipy.special import wofz
from signal_check import rates,energy
from controls import MIN_RATIO, gate, spatial_controls

D=Path(__file__).resolve().parent
E=D.parent
load=lambda p:json.loads(p.read_text())
plan=load(D/'plan.json')
def theory(tag,k):
    # e^(i k x - i omega t), one longitudinal wave of the product distribution.
    s,mu=(1.,[0.]) if tag=='landau' else (.65,[-1.9,1.9])
    def f(z):
        u=((z[0]+1j*z[1])/k-np.array(mu))/(np.sqrt(2)*s)
        d=1+np.mean(1+u*(1j*np.sqrt(np.pi)*wofz(u)))/(k*s)**2
        return [d.real,d.imag]
    ans=root(f,[1.4,-.15] if tag=='landau' else [0.,.2])
    assert ans.success and np.linalg.norm(f(ans.x))<1e-9
    return ans.x

def fit(tag,density,k):
    n=density.shape[-1]
    t=np.arange(1,len(density)+1)*16/len(density)
    h=energy(density,k)
    assert np.all(h>0)
    om,gamma=theory(tag,k)
    if tag=='landau':
        sig=2*np.fft.fft2(density,norm='forward')[:,1,0].real
        use=t>=3
        x=t[use]
        y=sig[use]/max(abs(sig))
        def fun(z):
            g,w,a,b=z
            return np.exp(g*x)*(a*np.cos(w*x)+b*np.sin(w*x))-y
        opt=least_squares(fun,[gamma,om,1.,0.],gtol=1e-13,ftol=1e-13,xtol=1e-13)
        assert opt.success
        rate=opt.x[0]
        misfit=np.linalg.norm(opt.fun)/np.linalg.norm(y)
    else:
        use=t>=8
        x=t[use]
        y=np.log(h[use])
        p=np.polyfit(x,y,1)
        rate=p[0]/2
        misfit=np.linalg.norm(np.polyval(p,x)-y)/np.linalg.norm(y-y.mean())
    return dict(rate=rate,misfit=misfit,theory=gamma,frequency=om)

def background(tag,m):
    s,centers={'landau':(1.,[0.]),'stream':(.65,[-1.9,1.9]),'beam':(.128,[-3.,3.])}[tag]
    v=np.arange(m)*12/m-6
    h=np.mean([np.exp(-.5*((v-u)/s)**2) for u in centers],axis=0)/s/np.sqrt(2*np.pi)
    return np.outer(h,h)

def control_record(old, true, swapped, shifted, arm, lattice, other):
    record=gate(old['replay'],true,swapped,shifted)
    if 'swap' in old:
        # Validate the historical diagnostics without using them as acceptance criteria.
        np.testing.assert_allclose([np.max(abs(v-true)) for v in (swapped,shifted)],
                                   [old['swap'],old['shift']],rtol=1e-8,atol=1e-10)
    else:
        for key in record:
            np.testing.assert_allclose(record[key],old[key],rtol=1e-8,atol=1e-10)
    return dict(arm=arm,lattice=lattice,other=other,**record)

def kinetic(tag,i,z,res,out):
    c=res['config']
    n,m=c['ref'] if tag=='beam' else (64,64)
    a,k=res['parameters'][i]
    K=k/13 if tag=='beam' else k
    ii=int(z['slice_index'])
    yy=z['ref'][1:]
    bg=background(tag,m)
    arm_rows=res['rows'][i]['arms']
    out['rates']={}
    for arm in ['ref',*arm_rows]:
        if tag!='beam':
            den=z[arm+'_dense']
            frames=z['density'][1:] if arm=='ref' else z[arm+'_rho']
            np.testing.assert_allclose(den[15::16],frames,atol=1e-10,rtol=0)
            out['rates'][arm]=fit(tag,den,k)
        if arm=='ref': continue
        # Reconstruct the score and both controls from archived block sums.
        r=rates(z[arm+'_blocks'])
        row=arm_rows[arm]
        for w,key in enumerate(['scores','sample']):
            v=r[:,w,:]
            np.testing.assert_allclose(v[:,0],row[key],atol=1e-8,rtol=0)
            if w and tag!='beam':v=v[1::2]
            assert v[:,1].max()<1e-8
            if w and tag=='beam':continue  # same lattice and outputs
            cycle=len(c['target']) if i<len(c['target']) else len(res['rows'])
            out['controls'].append(control_record(row[key+'_gate'],v[:,0],v[:,2],v[:,3],
                                                   arm,'sample' if w else 'full',(i+1)%cycle))
        assert z[arm].shape==yy.shape and np.isfinite(z[arm]).all()
        assert np.isfinite(energy(z[arm+'_rho'],K)).all()
    out.update(v2=12*ii/m-6,scores=arm_rows['accuracy']['scores'],
               saved=arm_rows['timed']['sample'][1::2] if tag!='beam' else arm_rows['accuracy']['scores'])
    if tag!='beam':out['timed']=arm_rows['timed']['scores']

def context(tag):
    c=plan[tag]
    if tag in ('b2','b3'):
        obj=load(E/'conv-complexity/checks/fits.json')['q4_floor']['floors']['2d|R128' if tag=='b2' else '3d|W256']
        return obj['median'],obj['cases']
    if tag in ('easy','shear'):
        v='v2' if tag=='easy' else 'v3'
        obj=load(E/f'conv-ns2d/{v}/checks/fits.json')
        a=obj['q4']['LSPG'] if tag=='easy' else obj['extension']['refined']
        return a['median'][1],a['cases']
    if tag=='hard':
        obj=load(E/'conv-ns3d/v2/checks/pair128.json')['result']['128_5']['rows']
        num=load(E/'conv-ns3d/v2/plan.json')['heldcount']
        return next(x['target'] for x in obj if x['stat']=='median' and x['arm']=='r96_head'),num
    return np.median(np.max(c.get('accuracy',c['target']),axis=1)),len(c.get('accuracy',c['target']))

def process(path,tag):
    res=load(path/'result.json')
    c=plan[tag]
    assert c==res['config'] and res['jax_backend']=='gpu' and res['dtype']=='float64' and res['precision']=='highest'
    log=(path.parent/'logs'/f"{res['job']}.out").read_text()
    assert 'jax_backend=gpu' in log and 'REPLAY PASSED' in log and 'ALL-DONE' in log
    assert res['commit']==(path.parent/'COMMIT.txt').read_text().strip()
    for f in ['ARCHIVE.sha256','OUTPUTS.sha256']:
        subprocess.run(['sha256sum','--quiet','-c',f],check=True,cwd=path.parent)
    # Verify the entire projection archive against its actual historical output, not just a median.
    items=[]
    checks=[]
    diffs=[]
    if tag!='beam':
        old=E/'cost-split/runs'/f'{tag}_1/archive/output'
        assert hashlib.sha256((old/'result.json').read_bytes()).hexdigest()==c['history']['sha']
        with np.load(old/'references.npz') as orig:historical=[orig[str(i)] for i in range(4)]
    for i,row in enumerate(res['rows']):
        out={'case':i,'controls':[]}
        with np.load(path/f'case{i}.npz') as z:
            if c['d']==4:
                kinetic(tag,i,z,res,out)
                for a,s in row['arms'].items():
                    checks.extend(s[key+'_gate'] for key in ('scores','sample'))
                if tag!='beam':
                    diffs.extend(abs(np.asarray(out['scores'])-c['accuracy'][i]))
            else:
                checks.append(row)
                r=z['ref']
                x=z['model']
                ref_scale=np.sqrt(np.sum(r[0]**2))
                score=lambda y:np.sqrt(((y-r)**2).reshape(len(r),-1).sum(1))/ref_scale
                err=score(x)
                np.testing.assert_allclose(err,np.r_[row['ic'],row['scores']],atol=1e-10,rtol=0)
                with np.load(old/f'Model_{c["side"]}_{i}.npz') as prev:
                    out['field_gap']=max(np.linalg.norm(prev['sample']-x),np.linalg.norm(historical[i]-r))/ref_scale
                assert out['field_gap']<1.e-8
                other=(i+1)%len(res['rows'])
                with np.load(path/f'case{other}.npz') as pair:
                    wrong,roll=spatial_controls(x,r,pair['ref'])
                out['controls'].append(control_record(row,err[1:],wrong,roll,'timed','score',other))
                out.update(ic=err[0],scores=err[1:],saved=err[1:])
        if i<len(c['target']):
            diffs.extend(abs(np.asarray(out['saved'])-c['target'][i]))
        items.append(out)
    worst=max(g['replay'] for g in checks)
    assert worst<1e-8
    controls=[g for item in items for g in item['controls']]
    swap=min(g['swap_ratio'] for g in controls)
    shift=min(g['shift_ratio'] for g in controls)
    err=np.array([max(o['saved']) for o in items[:len(c['target'])]])
    obj=dict(tag=tag,items=items,job=res['job'],gpu=res['gpu'].split(',')[0],
             commit=res['commit'],folder=str(path.relative_to(D)),replay=worst,
             swap_ratio=swap,shift_ratio=shift,historical=max(diffs),checks=len(controls),
             failed_controls=sum(not g['passed'] for g in controls),
             median=np.median(err),maximum=max(err),outliers=int(sum(err>3*np.median(err))),
             accuracy=context(tag),setup=res['setup'])
    if c['d']==4:
        obj['ablations']={}
        for arm,*_ in res['arms']:
            s=[r['arms'][arm] for r in res['rows']]
            obj['ablations'][arm]=[np.median([max(v['sample'][1::2]) for v in s[:4]]),
                                   np.median([max(v['scores']) for v in s[:4]]),
                                   np.median([max(v['scores']) for v in s])]
    else:
        obj['inclusive']=np.median([max(it['ic'],max(it['scores'])) for it in items])
    return obj

def build(partial=False):
    attempts=[]
    panels={}
    for run in sorted((D/'runs').glob('*_*')):
        if not (run/'removed.txt').exists():
            assert partial,run
            continue
        job,name,state,seconds,*_=(run/'accounting.txt').read_text().strip().split('|')
        attempts.append(dict(job=job,name=name,state=state,seconds=int(seconds)))
        if state!='COMPLETED':continue
        tag=run.name.split('_')[0]
        assert tag not in panels
        obj=process(run/'archive/output',tag)
        panels[tag]=obj
        print(tag,obj['median'],obj['accuracy'],obj['historical'],obj.get('ablations',''))
    assert partial or set(panels)==set(plan)
    total=sum(r['seconds'] for r in attempts)
    assert total<=54000
    # Each case and scoring window remains in the record even on a failed control.
    for tag,pan in panels.items():
        for item in pan['items']:
            for g in item['controls']:
                if not g['passed']:
                    print('CONTROL FAIL',tag,item['case'],g['arm'],g['lattice'],
                          'swap',g['swap_ratio'],'shift',g['shift_ratio'])
    return dict(panels=panels,attempts=attempts,seconds=total,control_min_ratio=MIN_RATIO)
if __name__=='__main__':
    partial='--partial' in sys.argv
    text=json.dumps(build(partial),indent=2,allow_nan=False,default=lambda x:np.asarray(x).tolist())+'\n'
    path=D/'checks'/('partial.json' if partial else 'audit.json')
    if '--check' in sys.argv:assert path.read_text()==text
    else:path.write_text(text)
