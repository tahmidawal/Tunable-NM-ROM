"""Physical invariants of the admissible learned complement, not a learned win."""
import common as C
import numpy as np
from atree import dg,tree as T
from bench import cylinder_case as CY
import pressure as PR
from solenoidal import complement,table

def main():
    rows=[]
    for q,base in ((8,3),(8,4)):
        E,info=complement(q,base);ref=dg.Ref(q-1,2*q);pref=dg.Ref(base-2,2*q)
        roots=np.array(CY.ROOTS);lengths=np.array(CY.LENGTHS);l,ii=T.uniform(0,2,roots)
        mark=np.zeros(len(l),bool);mark[4]=True;l,ii,*_=T.regrid(l,ii,mark,np.zeros(len(l),bool),False,roots)
        D,mass,bc=PR.divergence(ref,pref,l,ii,roots,lengths,CY.inflow)
        coef=E.reshape(2,q,q,-1);v=table(ref.x,q);d=table(ref.x,q,True)
        div=np.einsum('xa,yb,abk->xyk',d,v,coef[0])/(lengths[0]/roots[0])+np.einsum('xa,yb,abk->xyk',v,d,coef[1])/(lengths[1]/roots[1])
        normal=[]
        for side in range(2):
            normal.extend([np.max(abs(np.einsum('a,yb,abk->yk',ref.e[side],v,coef[0]))),
                           np.max(abs(np.einsum('xa,b,abk->xk',v,ref.e[side],coef[1])))])
        # Put arbitrary complement coordinates on all leaves, independently.
        z=np.random.default_rng(2026120701).normal(size=(len(l),E.shape[1]));u=z@E.T
        weak=float(np.max(abs(D@u.ravel())))
        info.update(pointwise_divergence_max=float(np.max(abs(div))),normal_trace_max=float(max(normal)),mixed_weak_divergence_max=weak)
        print(info,flush=True);rows.append(info)
        assert info['pointwise_divergence_max']<1e-9 and max(normal)<1e-11 and weak<1e-11
    C.save(C.HERE/'evidence/complement.json',dict(meta=C.metadata(),checks=rows,note='Architectural polynomial constraints only. No training or flow result.'))
if __name__=='__main__':main()
