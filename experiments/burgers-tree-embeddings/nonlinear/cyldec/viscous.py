"""Sparse assembly of the released alternating LDG diffusion, with forcing.

This builds the same weak operator as dg.make_rhs, not a different Laplacian.
"""
import common
import numpy as np
import scipy.sparse as sp
from atree import dg,tree as T
import pressure as PR
import jax,jax.numpy as jnp

def assemble(ref,l,ii,roots,lengths,bc,mask,nu,eta):
    n=len(l);P=ref.P;d=P*P;h=2.**-l[:,None]*(np.asarray(lengths)/roots)[None];vol=h.prod(1)
    mass=np.repeat(vol,d);im=sp.diags(1/mass);fc=T.faces(l,ii,False,roots)
    der=ref.D.T@(ref.w[:,None]*ref.B);K=sp.csr_matrix((n*d,n*d));force=np.zeros((n*d,2))
    for axis,f in enumerate(fc):
        local=-np.kron(der,np.eye(P)) if axis==0 else -np.kron(np.eye(P),der)
        blocks={(i,i):h[i,1-axis]*local for i in range(n)};jump={};bg=np.zeros((n,d,2));jg=np.zeros_like(bg)
        def add(b,i,j,v):
            if (i,j) in b:b[i,j]+=v
            else:b[i,j]=v.copy()
        for m,p,cm,cp,ls in zip(f['m'],f['p'],f['cm'][:,0],f['cp'][:,0],f['ls']):
            vm=PR.face(ref,axis,1,cm);vp=PR.face(ref,axis,0,cp)
            hf=2.**-int(ls)*lengths[1-axis]/roots[1-axis];tau=2.**int(ls)*roots[axis]/lengths[axis]
            w=ref.w[:,None]*hf;mm=vm.T@(w*vm);mp=vm.T@(w*vp);pp=vp.T@(w*vp)
            add(blocks,m,m,mm);add(blocks,p,m,-mp.T)
            add(jump,m,m,tau*mm);add(jump,m,p,-tau*mp);add(jump,p,m,-tau*mp.T);add(jump,p,p,tau*pp)
        for side,label in enumerate(('lo','hi')):
            v=PR.face(ref,axis,side,0);sgn=2*side-1;kind,fn=bc[(axis,side)]
            assert np.all(kind==kind[0]),'same boundary type for both velocity components required'
            for i in f[label]:
                hf=h[i,1-axis];w=ref.w[:,None]*hf;mat=v.T@(w*v)
                if kind[0]==0:add(blocks,i,i,sgn*mat)
                else:
                    pts=np.zeros((ref.G,2));pts[:,axis]=side*lengths[axis];pts[:,1-axis]=(ii[i,1-axis]+ref.x)*h[i,1-axis]
                    values=fn(pts).T;load=v.T@(w*values);bg[i]+=sgn*load
                    add(jump,i,i,mat/h[i,axis]);jg[i]+=load/h[i,axis]
        B=PR.blocks_matrix(blocks,n,n,d,d);J=PR.blocks_matrix(jump,n,n,d,d)
        K+=nu*(B.T@im@B+J);force+=nu*(-B.T@(im@bg.reshape(n*d,2))+jg.reshape(n*d,2))
    pts=dg.points(ref,2,l,ii,roots,lengths);chi=mask(pts.reshape(-1,2)).reshape(3,n,ref.G,ref.G).transpose(1,0,2,3)
    V=np.einsum('xa,yb->xyab',ref.B,ref.B).reshape(ref.G**2,d);w=np.outer(ref.w,ref.w).ravel()
    coeff=(chi[:,0]/eta+chi[:,1]).reshape(n,-1)
    damping=vol[:,None,None]*np.einsum('ga,ng,g,gb->nab',V,coeff,w,V,optimize=True)
    K+=sp.block_diag(list(damping),format='csr')
    force[:,0]+=(vol[:,None]*((chi[:,1]*chi[:,2]).reshape(n,-1)@(w[:,None]*V))).ravel()
    return K.tocsr(),force,mass

def device(K,force,mass,d):
    n=len(mass)//d;npad=dg.bucket(n);size=npad*d
    diag=np.zeros((npad,d,d));diag[:n]=np.stack([K[i*d:(i+1)*d,i*d:(i+1)*d].toarray() for i in range(n)])
    return dict(K=PR.pad_sparse(K,size,size),mass=jnp.asarray(np.r_[mass,np.ones(size-len(mass))]),
                diagonal=jnp.asarray(diag),force=jnp.asarray(np.pad(force,((0,size-len(mass)),(0,0)))))

def make_solve(tolerance=1e-10,maxiter=200):
    def solve(b,guess,dt,alpha,g):
        d=g['diagonal'].shape[-1];mass=g['mass'];di=g['diagonal']
        inv=jnp.linalg.inv(alpha*mass.reshape(-1,d)[:,:,None]*jnp.eye(d)[None]+dt*di)
        def mat(x):return alpha*mass[:,None]*x+dt*(g['K']@x)
        def pre(x):return jnp.einsum('nij,njc->nic',inv,x.reshape(-1,d,2)).reshape(x.shape)
        r=b-mat(guess);norm=jnp.maximum(jnp.linalg.norm(b,axis=0),1e-30);z=pre(r)
        def cond(s):return (s[0]<maxiter)&jnp.any(jnp.linalg.norm(s[2],axis=0)>tolerance*norm)
        def body(s):
            it,x,r,p,rz=s;ap=mat(p);active=jnp.linalg.norm(r,axis=0)>tolerance*norm
            step=jnp.where(active,rz/jnp.maximum(jnp.sum(p*ap,axis=0),1e-300),0.)
            x=x+p*step;r=r-ap*step;z=pre(r);new=jnp.sum(r*z,axis=0)
            p=z+p*jnp.where(active,new/jnp.maximum(rz,1e-300),0.)
            return it+1,x,r,p,new
        it,x,r,p,rz=jax.lax.while_loop(cond,body,(jnp.array(0),guess,r,z,jnp.sum(r*z,axis=0)))
        return x,it,jnp.max(jnp.linalg.norm(b-mat(x),axis=0)/norm)
    return jax.jit(solve)
