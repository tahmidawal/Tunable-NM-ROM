"""Independent NumPy replay of retained replacement coordinates and fields."""
import common as C
import argparse,json,pickle
import numpy as np

def decoder(params,z,level):
    radius=np.sqrt(np.sum(z*z,axis=1,keepdims=True)+1e-30)
    x=np.column_stack([z/radius,(level-2)/2])
    for layer in params['dec'][:-1]:
        a=x@layer['w']+layer['b'];x=.5*a*(1+np.tanh(np.sqrt(2/np.pi)*(a+.044715*a**3)))
    x=x@params['dec'][-1]['w']+params['dec'][-1]['b']
    return z@params['basis'].T+radius*x

def audit(row,model):
    history=C.HERE/row['history_path'];coords=history.with_name(row['key']+'_coordinates.npz');state=history.with_name(row['key']+'_state.npz')
    with np.load(coords) as data:a={k:data[k] for k in data.files}
    with np.load(state) as data:lev=data['lev'];idx=data['idx'];field=data['u']
    assert np.array_equal(lev,a['lev']) and np.array_equal(idx,a['idx'])
    r=a['reduced'];pat=a['pattern'];fixed=a['backbone'];latent=a['latent'];rank=a['rank'];bank=model['interfaces'];q=model['q']
    assert np.array_equal(a['fixed_count'][r],bank['fixed_count'][pat[r]])
    unused=np.arange(18)[None,:]>=a['fixed_count'][r,None]
    ghost_fixed=np.max(abs(fixed[r][unused]),initial=0.);ghost_native_latent=np.max(abs(latent[~r]),initial=0.)
    ghost_rank=np.max(abs(latent[r][np.arange(latent.shape[1])[None,:]>=rank[r,None]]),initial=0.)
    assert ghost_fixed==ghost_native_latent==ghost_rank==0.
    assert np.all(rank[r]>a['fixed_count'][r]) and np.linalg.norm(latent[r])>0
    high=decoder(model['params'],latent[r],lev[r]);G=bank['G'][pat[r]]
    skip=latent[r]@model['params']['basis'].T
    high-=np.einsum('ndr,nr->nd',G,np.einsum('ndr,nd->nr',G,high))
    skip-=np.einsum('ndr,nr->nd',G,np.einsum('ndr,nd->nr',G,skip))
    learned=high@model['E'].T
    skip_field=skip@model['E'].T;nonlinear_field=learned-skip_field
    rebuilt=np.zeros_like(field);rebuilt[~r,:,:3,:3]=fixed[~r].reshape(-1,2,3,3)
    low=np.einsum('nvd,nd->nv',bank['F'][pat[r]],fixed[r]);rebuilt[r]=(low+learned).reshape(-1,2,q,q)
    h=2.**-lev[:,None]*(np.array([2.2,.41])/np.array([16,3]))[None];vol=h.prod(1);lo=idx*h;hi=lo+h
    wake=(lo[:,0]>=.26)&(hi[:,0]<=1.8)&(lo[:,1]>0)&(hi[:,1]<.41)
    assert np.all(wake[r])
    error=float(np.sqrt(np.sum(vol[:,None,None,None]*(field-rebuilt)**2)/np.sum(vol[:,None,None,None]*field**2)))
    assert error<1e-11,error
    total=18*int((~r).sum())+int(a['fixed_count'][r].sum())+int(rank[r].sum())
    wake_total=18*int((wake&~r).sum())+int(a['fixed_count'][r].sum())+int(rank[r].sum())
    energy=np.sum(field*field,axis=(1,2,3));nonmean=np.maximum(0.,energy-np.sum(field[:,:,0,0]**2,axis=1))
    learned_energy=float(np.sum(vol[r,None]*learned**2));wake_energy=float(np.sum(vol[wake]*energy[wake]));wake_nonmean=float(np.sum(vol[wake]*nonmean[wake]))
    skip_energy=float(np.sum(vol[r,None]*skip_field**2))
    nonlinear_energy=float(np.sum(vol[r,None]*nonlinear_field**2))
    cross=float(np.sum(vol[r,None]*skip_field*nonlinear_field))
    assert abs(skip_energy+nonlinear_energy+2*cross-learned_energy)<1e-12*max(learned_energy,1e-30)
    return dict(state_sha256=C.sha(state),coordinates_sha256=C.sha(coords),relative_field_replay_error=error,
        final_trained_leaves=int(r.sum()),final_learned_coordinates=int(rank[r].sum()),final_evolved_unknowns=total,
        final_learned_full_fraction=float(rank[r].sum()/total),final_learned_wake_fraction=float(rank[r].sum()/wake_total),
        inactive_fixed_max=float(ghost_fixed),inactive_native_latent_max=float(ghost_native_latent),inactive_rank_max=float(ghost_rank),
        minimum_learned_minus_fixed=int(np.min(rank[r]-a['fixed_count'][r])),
        terminal_learned_fraction_of_total_wake_kinetic_energy=learned_energy/max(wake_energy,1e-30),
        terminal_learned_fraction_of_within_leaf_nonmean_wake_energy=learned_energy/max(wake_nonmean,1e-30),
        linear_skip_relative_field_norm=float(np.sqrt(skip_energy/max(learned_energy,1e-30))),
        nonlinear_branch_relative_field_norm=float(np.sqrt(nonlinear_energy/max(learned_energy,1e-30))),
        twice_skip_branch_inner_product_over_learned_energy=2*cross/max(learned_energy,1e-30),
        branch_scope='Volume-weighted norms after the actual interface projection. The stored linear skip and nonlinear residual need not be orthogonal; their squared norm ratios are not additive energy shares. This diagnostic does not select weights or qualify a learned win.',
        scope='Terminal post-regrid field only. Energy of the learned component is orthogonal to fixed directions. Within-leaf nonmean energy subtracts each leaf velocity mean and depends on the mesh; it is not a global turbulent fluctuation energy or a learned-win criterion.')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--comparison',default='evidence/r2-comparison.json');a=ap.parse_args()
    file=C.HERE/a.comparison;comparison=json.loads(file.read_text());model_file=C.HERE/'models/selected_r2.pkl'
    with model_file.open('rb') as stream:model=pickle.load(stream)
    assert C.sha(model_file)==json.loads((C.HERE/'models/r2_provenance.json').read_text())['model_sha256']
    rows=[]
    for panel in comparison['panels']:
        for phase in ('cold','median_warm_invocation'):
            row=panel['methods']['trained'][phase]
            if row is None or row['status']!='ok':continue
            assert row['model_sha256']==C.sha(model_file)
            rows.append(dict(job=panel['job'],reynolds=panel['reynolds'],phase=phase,key=row['key'],**audit(row,model)))
    C.save(C.HERE/'evidence/r2-state-replay.json',dict(comparison_sha256=C.sha(file),model_sha256=C.sha(model_file),
        numpy_replay=True,jax_used=False,rows=rows,passed=bool(rows)))
    for row in rows:print(row['reynolds'],row['phase'],row['relative_field_replay_error'],row['final_learned_wake_fraction'])
if __name__=='__main__':main()
