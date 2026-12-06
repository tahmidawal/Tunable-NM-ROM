"""Accuracy qualification of the auxiliary Fourier action and its full polynomial limit.

The direct uniform grid is evolved ONLY in this diagnostic, never counted as a
reduced solver result. Compare its Fourier-interpolated error with the uniform
finest polynomial leaf limit, including the latter's actual scoring operator.
No diagnostic timings are used in efficiency comparisons.
"""
import argparse
from pathlib import Path
import numpy as np
import common as C
import spectral
from solver import Solver
from job_solve import references,relative,score_tree
from bench import ns_cases as NS,ns_spectral as NR
import jax
import jax.numpy as jnp


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True)
    ap.add_argument('--grids',default='128,256,512');a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    res=dict(meta=C.metadata(),config=vars(a),status='running',rows=[])
    for case in NS.CASES:
        ref,_,refhash=references(case)
        for N in map(int,a.grids.split(',')):
            x=(np.arange(N)+.5)/N;X,Y=np.meshgrid(x,x,indexing='ij')
            initial=NS.vorticity(X,Y,case)
            rhs,_=spectral.operators(N,case['nu'])
            @jax.jit
            def advance(w,dt,n):
                def step(_,v):
                    a=rhs(v);b=rhs(v+.5*dt*a);c=rhs(v+.5*dt*b);d=rhs(v+dt*c)
                    return v+dt/6*(a+2*b+2*c+d)
                return jax.lax.fori_loop(0,n,step,w)
            direct=[]
            for factor in (1.,.5):
                bound=factor*min(.4/(1.5*N),.4/(case['nu']*(np.pi*N)**2))
                n=int(np.ceil(.025/bound));dt=.025/n
                w=jnp.asarray(initial);frames=[np.asarray(w)]
                for _ in NS.OUTPUTS:
                    w=advance(w,dt,12*n);frames.append(np.asarray(w))
                kx,ky=NR.wavenumbers(N);phase=np.exp(-.5j*(kx+ky)/N)
                errors=[relative(NR.velocity_grid(np.fft.rfft2(v)*phase,N,1024)[:2],rr) for v,rr in zip(frames,ref)]
                row=dict(case=case['case'],method='direct_grid',N=N,unknowns=N*N,dt_factor=factor,dt=dt,
                         errors=errors,worst_evolved=max(errors[1:]),reference_sha256=refhash)
                direct.append((row,frames));res['rows'].append(row);print(row,flush=True)
                C.save(out/'gridcheck.json',res)
            # At four samples per tensor-cubic leaf, this is a complete nodal
            # space. Its reconstructed grid must agree with the direct action.
            level=int(np.log2(N))-2
            sv=Solver(case['nu'],N=N,p=3,lmin=level,lmax=level,adapt=False)
            saved,info=sv.run(initial,NS.OUTPUTS)
            errors=score_tree(sv,saved,ref)
            differences=[float(np.linalg.norm(sv.render_numpy(g)-v)/np.linalg.norm(v)) for g,v in zip(saved,direct[0][1])]
            row=dict(case=case['case'],method='full_poly_limit',N=N,unknowns=N*N,dt_factor=1.,
                     errors=errors,worst_evolved=max(errors[1:]),reference_sha256=refhash,
                     grid_difference_by_time=differences,max_grid_difference=max(differences),steps=info['steps'])
            res['rows'].append(row);print(row,flush=True);C.save(out/'gridcheck.json',res)
            assert max(differences)<1e-8,row
    res['status']='complete';C.save(out/'gridcheck.json',res)


if __name__=='__main__':main()
