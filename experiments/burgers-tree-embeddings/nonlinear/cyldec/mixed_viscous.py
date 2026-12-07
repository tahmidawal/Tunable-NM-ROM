"""Low velocity block of degree-aware LDG with richer reduced-leaf gradients."""
import common
import numpy as np
import scipy.sparse as sp
from atree import dg,tree as T
import pressure as PR

def assemble(ref,gref,l,ii,reduced,roots,lengths,bc,mask,nu,eta):
    n=len(l);P=ref.P;Q=gref.P;d=P*P;e=Q*Q
    assert ref.G==gref.G
    h=2.**-l[:,None]*(np.asarray(lengths)/roots)[None];vol=h.prod(1)
    mass=np.repeat(vol,d);active=np.broadcast_to(np.asarray(reduced)[:,None,None],(n,Q,Q)).copy();active[:,:P,:P]=True
    im=sp.diags((active.reshape(n,e)/vol[:,None]).ravel());fc=T.faces(l,ii,False,roots)
    cross=gref.B.T@(ref.w[:,None]*ref.B);der=gref.D.T@(ref.w[:,None]*ref.B)
    K=sp.csr_matrix((n*d,n*d));force=np.zeros((n*d,2))
    for axis,f in enumerate(fc):
        local=-np.kron(der,cross) if axis==0 else -np.kron(cross,der)
        blocks={(i,i):h[i,1-axis]*local for i in range(n)};jump={};bg=np.zeros((n,e,2));jg=np.zeros((n,d,2))
        def add(b,i,j,v):
            if (i,j) in b:b[i,j]+=v
            else:b[i,j]=v.copy()
        for m,p,cm,cp,ls in zip(f['m'],f['p'],f['cm'][:,0],f['cp'][:,0],f['ls']):
            vm=PR.face(ref,axis,1,cm);vp=PR.face(ref,axis,0,cp)
            gm=PR.face(gref,axis,1,cm);gp=PR.face(gref,axis,0,cp)
            hf=2.**-int(ls)*lengths[1-axis]/roots[1-axis];tau=2.**int(ls)*roots[axis]/lengths[axis]
            w=ref.w[:,None]*hf;mm=vm.T@(w*vm);mp=vm.T@(w*vp);pp=vp.T@(w*vp)
            add(blocks,m,m,gm.T@(w*vm));add(blocks,p,m,-gp.T@(w*vm))
            add(jump,m,m,tau*mm);add(jump,m,p,-tau*mp);add(jump,p,m,-tau*mp.T);add(jump,p,p,tau*pp)
        for side,label in enumerate(('lo','hi')):
            v=PR.face(ref,axis,side,0);gv=PR.face(gref,axis,side,0);sgn=2*side-1;kind,fn=bc[(axis,side)]
            assert np.all(kind==kind[0])
            for i in f[label]:
                w=ref.w[:,None]*h[i,1-axis];mat=v.T@(w*v)
                if kind[0]==0:add(blocks,i,i,sgn*gv.T@(w*v))
                else:
                    pts=np.zeros((ref.G,2));pts[:,axis]=side*lengths[axis];pts[:,1-axis]=(ii[i,1-axis]+ref.x)*h[i,1-axis]
                    values=fn(pts).T;bg[i]+=sgn*gv.T@(w*values)
                    add(jump,i,i,mat/h[i,axis]);jg[i]+=(v.T@(w*values))/h[i,axis]
        B=PR.blocks_matrix(blocks,n,n,e,d);J=PR.blocks_matrix(jump,n,n,d,d)
        K+=nu*(B.T@im@B+J);force+=nu*(-B.T@(im@bg.reshape(n*e,2))+jg.reshape(n*d,2))
    pts=dg.points(ref,2,l,ii,roots,lengths);chi=mask(pts.reshape(-1,2)).reshape(3,n,ref.G,ref.G).transpose(1,0,2,3)
    V=np.einsum('xa,yb->xyab',ref.B,ref.B).reshape(ref.G**2,d);w=np.outer(ref.w,ref.w).ravel()
    coeff=(chi[:,0]/eta+chi[:,1]).reshape(n,-1)
    damping=vol[:,None,None]*np.einsum('ga,ng,g,gb->nab',V,coeff,w,V,optimize=True)
    K+=sp.block_diag(list(damping),format='csr');force[:,0]+=(vol[:,None]*((chi[:,1]*chi[:,2]).reshape(n,-1)@(w[:,None]*V))).ravel()
    return K.tocsr(),force,mass
