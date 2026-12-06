import numpy as np
import jax.numpy as jnp
import common as C
from job_round2 import uniform_galerkin
from bench import ns_spectral as NR
case=dict(case='operator_fixture',rho=30.,nu=5e-4,delta=.05)
N=32;run,_=uniform_galerkin(case,N,1.,[.3]);saved,info=run();K=(N-1)//3;ix=np.r_[np.arange(K+1),np.arange(N-K,N)]
wh=np.zeros((N,N//2+1),complex);wh[ix,:K+1]=saved[0]
reference=NR.make(N,case['nu'],info['dt'])(jnp.asarray(wh),info['steps'])
full=np.zeros_like(wh);full[ix,:K+1]=saved[-1]
error=float(np.linalg.norm(full-np.asarray(reference))/np.linalg.norm(reference));assert error<1e-12
row=dict(relative_operator_difference=error,active_real_modes=info['mean_unknowns'],fft_grid_values=N*N,initial_projection_grid=info['initial_projection_grid'])
print(row);C.save(C.HERE/'out/r2_spectral_smoke.json',row)
