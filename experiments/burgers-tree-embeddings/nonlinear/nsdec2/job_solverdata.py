"""Independent thin-family training leaves from the actual polynomial FFT solver.

No development/reference trajectory is read. New seeded family members are
regenerated on the allocated GPU. Both states and tested weak rates use the
same discrete action and quadrature as the online solver.
"""
import argparse,time
from pathlib import Path
import numpy as np
import common as C
import nsgen as G
from solver import Solver,blocks
import jax.numpy as jnp


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--tag',default='solver2')
    ap.add_argument('--ntrain',type=int,default=16);ap.add_argument('--nval',type=int,default=4)
    ap.add_argument('--N',type=int,default=256);ap.add_argument('--perframe',type=int,default=128)
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);dst=C.SHARED/'data'/a.tag;assert not dst.exists();dst.mkdir(parents=True)
    result=dict(meta=C.metadata(),config=dict(vars(a),q=4,storage='float64'),seed=G.SEED,times=G.TIMES,status='running',cases=[],checks=[],files=[],source='independent seeded polynomial FFT solver states and weak rates')
    data={split:{l:[] for l in C.LEVELS} for split in ('train','val')};rates={split:{l:[] for l in C.LEVELS} for split in data};infos={split:{l:[] for l in C.LEVELS} for split in data}
    rng=np.random.default_rng(2026120607);t0=time.perf_counter()
    cases=[]
    for split,count,start in (('train',a.ntrain,200),('val',a.nval,1100)):
        selected=[];ci=start
        while len(selected)<count:
            case=G.case(ci);ci+=1
            if max(case['rho1'],case['rho2'])>=65:selected.append((split,ci-1,case))
        cases+=selected
    x=(np.arange(a.N)+.5)/a.N;X,Y=np.meshgrid(x,x,indexing='ij')
    for split,ci,case in cases:
        sv=Solver(case['nu'],N=a.N,p=3,tol=.001,lmin=2,lmax=6,check_dt=.025,predictor=.025)
        saved,info=sv.run(lambda:G.vorticity(X,Y,case),G.TIMES[1:])
        for ti,groups in enumerate(saved):
            field=sv.render_numpy(groups);rate=np.asarray(sv.rhs_grid(jnp.asarray(field)))
            assert np.isfinite(field).all() and np.isfinite(rate).all()
            for l in C.LEVELS:
                vv=blocks(field,l);rr=blocks(rate,l);n=len(vv);std=vv.std((1,2));prob=np.maximum(std,.02*max(std.max(),1e-12))
                selected=rng.choice(n,min(a.perframe,n),replace=False,p=prob/prob.sum());bi=sv.table(l,4)[1]
                cc=np.einsum('ax,nxy,by->nab',bi,vv[selected],bi,optimize=True)
                dd=np.einsum('ax,nxy,by->nab',bi,rr[selected],bi,optimize=True)
                data[split][l].append(cc);rates[split][l].append(dd);infos[split][l].append(np.tile([ci,ti,case['nu']],(len(selected),1)))
        result['cases'].append(dict(case,split=split,solver_info={k:v for k,v in info.items() if k!='history'}))
        C.save(out/'data.json',result);print(case['case'],split,round(time.perf_counter()-t0,2),flush=True)
    for split in data:
        for l in C.LEVELS:
            for name,chunks in ((f'{split}_L{l}',data[split][l]),(f'rate_{split}_L{l}',rates[split][l]),(f'info_{split}_L{l}',infos[split][l])):
                path=dst/(name+'.npy');np.save(path,np.concatenate(chunks).astype(np.float64))
                result['files'].append(dict(path=str(path),sha256=C.sha(path),bytes=path.stat().st_size))
    result.update(status='complete',seconds=time.perf_counter()-t0,data_dir=str(dst))
    C.save(out/'data.json',result)

if __name__=='__main__':main()
