"""Generate training flows only after polynomial cylinder-force admission."""
import common as C
from step_schedule import Schedule
import argparse,json,time
from pathlib import Path
import numpy as np
from implicit import Solver
from data import extract,FORBIDDEN_REYNOLDS
from job_poly import burn

def admission(path):
    path=Path(path);r=json.loads(path.read_text())
    assert r.get('evidence_audit',{}).get('accepted'), 'admission requires provenance, GPU log and retained/cleaned evidence audit'
    eligible=[x for x in r['rows'] if x.get('invocation_config',r['config']).get('re')==100. and x.get('scheme') in ('explicit','implicit') and x['status']=='ok' and x.get('statistics',{}).get('cycles',0)>=4
              and x['statistics'].get('period_spread',1)<.005 and x['statistics'].get('cycle_amplitude_spread',1)<.005 and x.get('force_admitted',False) and set(x.get('errors',{}))=={'CD_max','CL_max','St','dp'}
              and all(v is not None and v<=.02 for v in x['errors'].values())]
    assert eligible,'No developed polynomial row meets all four 2% force targets; do not train yet'
    for name in ('solver.py','pressure.py','viscous.py','implicit.py'):
        key=str((C.HERE/name).relative_to(C.LANE));assert r['meta']['sources'].get(key)==C.sha(C.HERE/name),(name,'physics changed since admission')
    return dict(path=str(path),sha256=C.sha(path),source=r['meta'],eligible_settings=[x['setting'] for x in eligible],eligible_configurations=[x.get('invocation_config',r['config']) for x in eligible])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--startup-factor',type=float,default=.8);ap.add_argument('--startup-until',type=float,default=0.);ap.add_argument('--admission',required=True)
    ap.add_argument('--re',type=float,required=True);ap.add_argument('--plan',default='3:.003:5');ap.add_argument('--end',type=float,default=8.)
    ap.add_argument('--q',type=int,default=8);ap.add_argument('--base',type=int,default=4);ap.add_argument('--per-level',type=int,default=8192)
    ap.add_argument('--dt-factor',type=float,default=.8);a=ap.parse_args();assert a.re not in FORBIDDEN_REYNOLDS
    admitted=admission(a.admission);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    result=dict(meta=C.metadata(),config=vars(a),admission=admitted,status='running',training_reynolds=a.re)
    C.save(out/'result.json',result);p,tol,lmax=a.plan.split(':');rng=np.random.default_rng(2026120701+int(a.re))
    sv=Solver(p=int(p),lmax=int(lmax),tol=float(tol),re=a.re,dt_factor=a.dt_factor,poisson_tol=1e-8,regrid_time=.05)
    schedule=Schedule(sv,a.dt_factor,a.startup_factor,a.startup_until)
    reservoirs={};last=[0.];seen={}
    def snapshot(t,lev,idx,u,pressure):
        schedule.update(t)
        if t<2. or t-last[0]<.05-1e-10:return
        last[0]=t;v=extract(a.re,lev,idx,u,q=a.q,base=a.base)
        for level in np.unique(v['level']):
            take=(v['level']==level)&(v['high_norm']>1e-7)
            if not take.any():continue
            rec=dict(x=v['complement'][take],coefficients=v['coefficients'][take],level=v['level'][take],idx=v['idx'][take],floor=v['floor'][take],high_norm=v['high_norm'][take],
                     reynolds=v['reynolds'][take],t=np.full(take.sum(),t),priority=rng.random(take.sum()))
            seen[int(level)]=seen.get(int(level),0)+int(take.sum())
            if int(level) in reservoirs:
                rec={k:np.concatenate([reservoirs[int(level)][k],val]) for k,val in rec.items()}
            keep=np.argsort(rec['priority'])[:a.per_level];reservoirs[int(level)]={k:val[keep] for k,val in rec.items()}
        result.update(progress_time=t,seen_by_level=seen,retained_by_level={k:len(v['x']) for k,v in reservoirs.items()})
        C.save(out/'result.json',result)
    burn();state,info=sv.run(a.end,.002,log=f'train_Re{a.re:g}',snapshot=snapshot)
    assert reservoirs
    arrays={k:np.concatenate([v[k] for v in reservoirs.values()]) for k in next(iter(reservoirs.values()))}
    arrays.update(q=np.array(a.q),base=np.array(a.base));np.savez_compressed(out/'training_leaves.npz',**arrays)
    hist=np.asarray(info.pop('history'));np.savez_compressed(out/'flow_history.npz',history=hist)
    np.savez_compressed(out/'flow_final.npz',lev=state[0],idx=state[1],u=state[2],p=state[3])
    result.update(status='complete',time_step_schedule=schedule.events,flow=info,dataset_sha256=C.sha(out/'training_leaves.npz'),samples=len(arrays['x']))
    C.save(out/'result.json',result)
if __name__=='__main__':main()
