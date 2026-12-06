"""Short local numerical fixtures; never a source of performance claims."""
import argparse
import numpy as np
import common as C
import jax
import jax.numpy as jnp
import spectral
from solver import Solver
import model as M
jax.config.update('jax_enable_x64',True)

ap=argparse.ArgumentParser();ap.add_argument('--out',default=str(C.HERE/'out/smoke.json'));a=ap.parse_args()
N=64;x=(np.arange(N)+.5)/N;X,Y=np.meshgrid(x,x,indexing='ij')
w=np.sin(2*np.pi*X)*np.cos(2*np.pi*Y)
f,vel=spectral.operators(N,1e-3)
r=np.asarray(f(w)); exact=-8*np.pi**2*1e-3*w
R=dict(spectral_eigenfunction_max_error=float(np.max(np.abs(r-exact))))
checker=(-1.)**np.arange(N)[:,None]*np.ones((1,N))
R['nyquist_diffusion_max_error']=float(np.max(np.abs(np.asarray(f(checker))+1e-3*(np.pi*N)**2*checker)))
u,v=map(np.asarray,vel(w))
kx=2*np.pi*np.fft.fftfreq(N,1/N)[:,None];ky=2*np.pi*np.fft.rfftfreq(N,1/N)[None,:]
div=np.fft.irfft2(1j*kx*np.fft.rfft2(u)+1j*ky*np.fft.rfft2(v),(N,N))
R['velocity_divergence_max']=float(np.max(np.abs(div)))
sv=Solver(1e-3,N=N,p=3,lmin=3,lmax=3,adapt=False,dt=.001,check_dt=.005)
groups,_=sv.project_tree(w);state,ids,masks=sv.pack(groups)
advance,rhs,render=sv.kernel(groups)
rr=rhs(state,ids,masks)
eps=1e-7
wp=np.asarray(render(tuple(x+eps*y for x,y in zip(state,rr)),ids,masks))
wm=np.asarray(render(tuple(x-eps*y for x,y in zip(state,rr)),ids,masks))
rate=(wp-wm)/(2*eps);wg=np.asarray(render(state,ids,masks))
R['polynomial_weak_mass_drift']=float(np.mean(rate))
R['polynomial_enstrophy_rate']=float(np.mean(wg*rate))
saved,info=sv.run(w,[.01])
R['heat_fixture_relative_error']=float(np.linalg.norm(sv.render_numpy(saved[-1])-w*np.exp(-8*np.pi**2*1e-3*.01))/np.linalg.norm(w))
q=4;k=3;basis=np.eye(q*q)[:,1:]
params=M.init(jax.random.PRNGKey(0),k,basis,16)
fit,render=M.fitting_functions(params,k,10)
theta=jnp.array([[.2,-.3,.1,.7,1.2]])
cc=render(theta,jnp.array([.2]))
tt,fc,err=fit(cc,jnp.array([.2]),theta,jnp.array([True]))
R['decoder_warm_projection_identity']=float(jnp.max(jnp.abs(fc-cc)))
R['decoder_fit_mean_error']=float(jnp.abs(fc[0,0]-cc[0,0]))
assert R['spectral_eigenfunction_max_error']<1e-10,R
assert R['nyquist_diffusion_max_error']<1e-10,R
assert R['velocity_divergence_max']<1e-10,R
assert abs(R['polynomial_weak_mass_drift'])<1e-8,R
assert R['polynomial_enstrophy_rate']<0,R
assert R['heat_fixture_relative_error']<1e-4,R
assert R['decoder_warm_projection_identity']<1e-10,R
R['status']='passed';R['meta']=C.metadata();C.save(a.out,R);print(R,flush=True)
