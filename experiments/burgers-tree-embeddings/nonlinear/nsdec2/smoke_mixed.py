"""Conservation and tangent checks on a mixed tree with level jumps."""
import numpy as np
import argparse
import common as C
import model as M
from solver import Solver,blocks
import jax
import jax.numpy as jnp
jax.config.update('jax_enable_x64',True)
ap=argparse.ArgumentParser();ap.add_argument('--base-p',type=int,default=0);ap.add_argument('--homogeneous',action='store_true');ap.add_argument('--trained-base',action='store_true');a=ap.parse_args()
rng=np.random.default_rng(7);q=4;k=3
basis=np.eye(q*q)[:,1:]
if a.trained_base:
    assert a.base_p>0
    base=[q*i+j for i in range(a.base_p+1) for j in range(a.base_p+1)]
    basis=np.eye(q*q)[:,np.setdiff1d(np.arange(q*q),base)]
params=M.init(jax.random.PRNGKey(1),k,basis,16)
model=dict(params=params,k=k,q=q,pod={l:basis for l in C.LEVELS},architecture='homogeneous' if a.homogeneous else 'standard')
if a.trained_base:model['trained_base_p']=a.base_p
sv=Solver(.001,N=64,model=model,leaf='dec',lmin=1,lmax=2,adapt=False,base_p=a.base_p)
t=rng.normal(size=(4,sv.NT))*.15
if not a.homogeneous:t[:,-1]=1.2
groups=[dict(level=1,kind='poly',ids=np.array([0,1,2]),theta=rng.normal(size=(3,16))*.05),
        dict(level=2,kind='dec',ids=np.array([10,11,14,15]),theta=t)]
state,ids,masks=sv.pack(groups)
advance,rhs,render=sv.kernel(groups)
rr=rhs(state,ids,masks)
eps=1e-7
plus=render(tuple(x+eps*y for x,y in zip(state,rr)),ids,masks)
minus=render(tuple(x-eps*y for x,y in zip(state,rr)),ids,masks)
rate=np.asarray((plus-minus)/(2*eps));w=np.asarray(render(state,ids,masks))
rgrid=np.asarray(sv.rhs_grid(w))
R=dict(mean_rate=float(rate.mean()),grid_mean_rate=float(rgrid.mean()),
       enstrophy_rate=float(np.mean(w*rate)),grid_enstrophy_rate=float(np.mean(w*rgrid)),
       enstrophy_action_difference=float(np.mean(w*(rate-rgrid))),
       render_numpy_difference=float(np.max(np.abs(sv.render_numpy(groups)-w))))
Bi=sv.table(2,q)[1]
dc=np.einsum('ax,nxy,by->nab',Bi,blocks(rgrid,2)[groups[1]['ids']],Bi).reshape(4,-1)
projected=sv.increment_batch(t,dc,2)
thrate=np.asarray(rr[1])[:4]
cf=jnp.full(4,float(C.condition(2,sv.nu)))
fd=(np.asarray(sv.redrender(jnp.asarray(t+eps*thrate),cf))-np.asarray(sv.redrender(jnp.asarray(t-eps*thrate),cf)))/(2*eps)
R['sensor_vs_solver_tangent_difference']=float(np.max(np.abs(projected-fd)))
assert R['sensor_vs_solver_tangent_difference']<1e-7,R
new=advance(state,ids,masks,1e-5,4)
wn=np.asarray(render(new,ids,masks))
R['integrated_mean_drift']=float(wn.mean()-w.mean())
R['integrated_enstrophy_change']=float(np.mean(wn**2-w**2))
cheap=Solver(.001,N=64,model=model,leaf='dec',lmin=2,lmax=2,tol=1e-8,leaf_policy='economical',base_p=a.base_p)
cg,_=cheap.project_tree(np.full((64,64),.7))
R['economical_leaves']=sum(len(g['ids']) for g in cg)
R['economical_decoder_leaves']=sum(len(g['ids']) for g in cg if g['kind']=='dec')
R['economical_cover_difference']=float(np.max(np.abs(cheap.render_numpy(cg)-.7)))
assert R['economical_leaves']==16 and R['economical_decoder_leaves']==16,R
assert R['economical_cover_difference']<1e-10,R
assert abs(R['mean_rate'])<1e-7,R
assert R['enstrophy_rate']<0,R
assert abs(R['enstrophy_action_difference'])<1e-7,R
assert R['render_numpy_difference']<1e-12,R
assert abs(R['integrated_mean_drift'])<1e-8,R
assert R['integrated_enstrophy_change']<0,R
R['status']='passed';R['meta']=C.metadata();R['base_p']=a.base_p
name='smoke_mixed.json' if not a.base_p else f'smoke_mixed_base{a.base_p}.json'
if a.homogeneous:
    z=jnp.asarray(rng.normal(size=(8,k)));c=jnp.ones(8)*.3
    R['homogeneity_error']=float(jnp.max(jnp.abs(M.decode(params,7*z,c,True)-7*M.decode(params,z,c,True))))
    assert R['homogeneity_error']<1e-12,R
    th=jnp.concatenate([7*z,jnp.ones((8,len(sv.base_ids)))*.7],axis=1)
    target=sv.redrender(th,c)
    fitted,reconstructed,_=sv.fit(target,c,th,jnp.ones(8,dtype=bool))
    R['homogeneous_warm_projection_error']=float(jnp.max(jnp.abs(reconstructed-target)))
    assert R['homogeneous_warm_projection_error']<1e-10,R
    name=f'smoke_homogeneous_base{a.base_p}.json'
if a.trained_base:
    name=f'smoke_trainedbase{a.base_p}.json'
    x=(np.arange(64)+.5)/64;X,Y=np.meshgrid(x,x,indexing='ij')
    low=.7+.1*X+.2*Y+.1*X*Y
    if a.base_p==2:low+=.1*X**2+.03*Y**2+.02*X**2*Y**2
    for mode in ('dec','pod'):
        sp=Solver(.001,N=64,model=model,leaf=mode,lmin=2,lmax=2,tol=1e-8,leaf_policy='economical',base_p=a.base_p)
        gg,_=sp.project_tree(low)
        R[mode+'_low_moment_reconstruction_error']=float(np.max(np.abs(sp.render_numpy(gg)-low)))
        assert all(g['kind']==mode for g in gg),gg
        assert R[mode+'_low_moment_reconstruction_error']<1e-10,R
        if mode=='pod':
            st,ii,mm=sp.pack(gg);_,rh,renderp=sp.kernel(gg)
            pp=rh(st,ii,mm)
            ratep=(np.asarray(renderp(tuple(v+eps*r for v,r in zip(st,pp)),ii,mm))-np.asarray(renderp(tuple(v-eps*r for v,r in zip(st,pp)),ii,mm)))/(2*eps)
            R[mode+'_low_moment_mean_rate']=float(ratep.mean())
            assert abs(R[mode+'_low_moment_mean_rate'])<1e-7,R
C.save(C.HERE/'out'/name,R);print(R,flush=True)
