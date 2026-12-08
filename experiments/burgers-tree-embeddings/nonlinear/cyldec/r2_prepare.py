"""Independent interface-compatible model selection and optimal POD control."""
import common as C
import argparse,json,pickle,shutil
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
import model as M
from r2_interfaces import make,projected_pod

RULE='Before target scores: k>10; mean gate fraction/(actual fixed+k), equal levels1/2/3, thresholds .01/.003/.001, patterns0/1/2/4/8; p99 projected tangent condition<=1e4, median additivity>=1e-4, parameter change>=1e-3; within2% best choose smaller q then state.'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--inputs',required=True);a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);inp=Path(a.inputs)
    summary=json.loads((inp/'training.json').read_text());sources=[];raw=[]
    for re in (90,110,80):
        p=inp/f'donor{re}.npz'
        with np.load(p) as v:
            assert np.all(v['reynolds']==re)
            raw.append((re,v['coefficients'].copy(),v['level'].copy()))
        sources.append(dict(reynolds=re,sha256=C.sha(p)))
    result=dict(meta=C.metadata(),rule=RULE,datasets=sources,training_summary_sha256=C.sha(inp/'training.json'),status='running',candidates=[])
    C.save(out/'result.json',result)
    for q in (6,8):
        for k in (12,16):
            name=f'q{q}_f8_k{k}';entry=next(v for v in summary['models'] if v['name']==name)
            path=inp/f'{name}.pkl';assert C.sha(path)==entry['model_sha256']
            with path.open('rb') as f:artifact=pickle.load(f)
            assert artifact['round']==2 and set(artifact['training_reynolds'])=={90.,110.}
            F,E=artifact['F'],artifact['E'];bank=make(q,F,E);train=[];vl=None
            for re,field,level in raw:
                flat=field[:,:,:q,:q].reshape(len(field),-1);X=flat@E;norm=np.linalg.norm(X,axis=1)
                floor=np.maximum(np.sum(field**2,axis=(1,2,3))-np.sum((flat@F)**2,axis=1)-norm**2,0.)
                valid=(norm>1e-9)&np.isin(level,(0,1,2,3));record=(X[valid]/norm[valid,None],level[valid],norm[valid],floor[valid])
                if re==80:vl=record
                else:train.append(record)
            X=np.concatenate([v[0] for v in train]);lev=np.concatenate([v[1] for v in train])
            cov={l:X[lev==l].T@X[lev==l] for l in range(4)}
            pod=projected_pod(cov,bank,k);artifact.update(interfaces=bank,pod_pattern=pod,interface_control_optimal=True,interface_selection_rule=RULE)
            X,lev,norm,floor=vl;params=jax.tree_util.tree_map(jnp.asarray,artifact['params'])
            @jax.jit
            def evaluate(x,c):
                z=M.encode(params,x,c);y,J=M.value_jacobian(params,z,c);other=jnp.roll(z,1,axis=0)
                return y,J,M.decode(params,z+other,c)-y-M.decode(params,other,c),jnp.linalg.norm(y,axis=1)+jnp.linalg.norm(M.decode(params,other,c),axis=1)
            rows=[];reject=[]
            if entry['parameter_relative_change']<1e-3:reject.append('parameter change')
            for l in (1,2,3):
                ids=np.flatnonzero(lev==l);xx=X[ids];ys=[];js=[];defects=[];denoms=[]
                for start in range(0,len(ids),512):
                    n=min(512,len(ids)-start);chunk=np.pad(xx[start:start+n],((0,512-n),(0,0)))
                    y,J,d,den=evaluate(jnp.asarray(chunk),M.feature(jnp.full(512,l)))
                    ys.append(np.asarray(y)[:n]);js.append(np.asarray(J)[:n]);defects.append(np.asarray(d)[:n]);denoms.append(np.asarray(den)[:n])
                y=np.concatenate(ys);J=np.concatenate(js);d=np.concatenate(defects);den=np.concatenate(denoms)
                for pattern in (0,1,2,4,8):
                    G=bank['G'][pattern];P=np.eye(E.shape[1])-G@G.T;B=pod[l][pattern]
                    ny=y@P;target=xx@P;ne=np.sum((ny-target)**2,axis=1);pe=np.sum((target-target@B@B.T)**2,axis=1)
                    singular=np.linalg.svd(np.einsum('ab,nbk->nak',P,J[:512]),compute_uv=False)
                    cond=singular[:,0]/np.maximum(singular[:,-1],1e-300);add=np.linalg.norm(d@P,axis=1)/np.maximum(den,1e-30)
                    if np.quantile(cond,.99)>1e4:reject.append(f'tangent level{l} pattern{pattern}')
                    if np.median(add)<1e-4:reject.append(f'nonlinearity level{l} pattern{pattern}')
                    ni=np.sqrt(floor[ids]+ne*norm[ids]**2)*2.**(3-l)/1.5;pi=np.sqrt(floor[ids]+pe*norm[ids]**2)*2.**(3-l)/1.5
                    rows.append(dict(level=l,pattern=pattern,fixed_count=int(bank['fixed_count'][pattern]),trained_mse=float(ne.mean()),pod_mse=float(pe.mean()),
                        p99_condition=float(np.quantile(cond,.99)),median_additivity=float(np.median(add)),samples=len(ids),gates=[dict(threshold=t,trained_fraction=float(np.mean(ni<=.8*t)),pod_fraction=float(np.mean(pi<=.8*t))) for t in (.01,.003,.001)]))
            score=float(np.mean([g['trained_fraction']/(r['fixed_count']+k) for r in rows for g in r['gates']]))
            dest=out/name;dest.mkdir(exist_ok=True)
            with (dest/'model.pkl').open('wb') as f:pickle.dump(artifact,f)
            row=dict(name=name,q=q,k=k,score=score,rejections=reject,validation=rows,raw_model_sha256=C.sha(path),model_sha256=C.sha(dest/'model.pkl'))
            result['candidates'].append(row);C.save(out/'result.json',result);print(name,'score',score,'reject',reject,flush=True)
    eligible=[r for r in result['candidates'] if not r['rejections']];assert eligible,'No eligible independent candidate'
    best=max(r['score'] for r in eligible);chosen=min([r for r in eligible if r['score']>=.98*best],key=lambda r:(r['q'],r['k']))
    order=[chosen]+sorted([r for r in eligible if r is not chosen],key=lambda r:-r['score'])
    shutil.copyfile(out/chosen['name']/'model.pkl',out/'selected.pkl')
    result.update(status='complete',selected=chosen['name'],model_sha256=C.sha(out/'selected.pkl'),fallback_order=[r['name'] for r in order])
    C.save(out/'result.json',result)
if __name__=='__main__':main()
