"""Compatible mixed DG projection on a nonperiodic quadtree.

D is the integrated weak divergence with central interior normal traces,
prescribed normal inflow/walls and interior outflow trace. Its mass adjoint
is the pressure gradient. A=D M^-1 D^T is solved by multilevel-preconditioned
CG. No dense fine-grid inverse and no uniform-grid field occur online.
"""
import common
import numpy as np
import scipy.sparse as sp
import jax
import jax.numpy as jnp
from jax.experimental.sparse import BCSR
from atree import dg,tree as T
jax.config.update('jax_enable_x64',True)

def face(ref,axis,side,code):
    if axis==0:a=np.einsum('i,gj->gij',ref.e[side],ref.T[code])
    else:a=np.einsum('gi,j->gij',ref.T[code],ref.e[side])
    return a.reshape(ref.G,-1)

def blocks_matrix(blocks,nrow,ncol,br,bc):
    rr=[];cc=[];vv=[]
    for (i,j),v in blocks.items():
        rr.append(np.repeat(np.arange(br)+br*i,bc));cc.append(np.tile(np.arange(bc)+bc*j,br));vv.append(v.ravel())
    a=sp.coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(nrow*br,ncol*bc)).tocsr()
    a.eliminate_zeros();return a

def divergence(ref,pref,lev,idx,roots,lengths,inflow):
    n=len(lev);P=ref.P;Q=pref.P;dv=2*P*P;dp=Q*Q
    h=2.**-lev[:,None]*(np.asarray(lengths)/roots)[None];vol=h.prod(1)
    mass=np.repeat(vol,dv)
    cross=pref.B.T@(ref.w[:,None]*ref.B);der=pref.D.T@(ref.w[:,None]*ref.B)
    bx=-np.kron(der,cross);by=-np.kron(cross,der)
    blocks={(i,i):np.concatenate((h[i,1]*bx,h[i,0]*by),axis=1) for i in range(n)}
    bc=np.zeros((n,dp));fc=T.faces(lev,idx,False,roots);T.check_faces(lev,idx,fc,False)
    def add(i,j,b,axis):
        if (i,j) not in blocks:blocks[i,j]=np.zeros((dp,dv))
        blocks[i,j][:,axis*P*P:(axis+1)*P*P]+=b
    for axis,f in enumerate(fc):
        for m,p,cm,cp,ls in zip(f['m'],f['p'],f['cm'][:,0],f['cp'][:,0],f['ls']):
            hf=2.**-int(ls)*lengths[1-axis]/roots[1-axis]
            qm=face(pref,axis,1,cm);qp=face(pref,axis,0,cp)
            vm=face(ref,axis,1,cm);vp=face(ref,axis,0,cp);w=ref.w[:,None]*hf*.5
            add(m,m,qm.T@(w*vm),axis);add(m,p,qm.T@(w*vp),axis)
            add(p,m,-qp.T@(w*vm),axis);add(p,p,-qp.T@(w*vp),axis)
        for side,label in enumerate(('lo','hi')):
            q=face(pref,axis,side,0);v=face(ref,axis,side,0);sgn=2*side-1
            for i in f[label]:
                hf=h[i,1-axis]
                if axis==0 and side==1:add(i,i,hf*q.T@(ref.w[:,None]*v),axis)
                elif axis==0:
                    y=(idx[i,1]+ref.x)*h[i,1]
                    bc[i]+=sgn*hf*(q.T@(ref.w*inflow(y)))
    return blocks_matrix(blocks,n,n,dp,dv),mass,bc.ravel()

def pad_sparse(a,nrow,ncol,identity=False):
    a=sp.coo_matrix(a);r=a.row;c=a.col;d=a.data
    if identity and nrow>a.shape[0]:
        extra=np.arange(a.shape[0],nrow);r=np.r_[r,extra];c=np.r_[c,extra];d=np.r_[d,np.ones(len(extra))]
    out=sp.coo_matrix((d,(r,c)),shape=(nrow,ncol)).tocsr();out.eliminate_zeros()
    # Bucket the sparse data length as well as the vector length. Extra zeros
    # belong to the final padded row and never alter active rows.
    size=dg.bucket(out.nnz,256);extra=size-out.nnz
    data=np.r_[out.data,np.zeros(extra)];indices=np.r_[out.indices,np.zeros(extra,dtype=np.int32)]
    indptr=out.indptr.astype(np.int32);indptr[-1]+=extra
    return BCSR((jnp.asarray(data),jnp.asarray(indices,dtype=jnp.int32),jnp.asarray(indptr)),shape=out.shape)

def prolongation(pref,lev,idx,nl,ni):
    """Fine pressure values from one-step coarsened tree coefficients."""
    q=pref.P**2;look=T.Index(nl,ni);blocks={}
    same=look.find(lev,idx)
    for i,(l,ii) in enumerate(zip(lev,idx)):
        if same[i]>=0:blocks[i,int(same[i])]=np.eye(q)
        else:
            j=look.find(np.array([l-1]),(ii//2)[None])[0];assert j>=0
            blocks[i,int(j)]=np.kron(pref.child[ii[0]%2],pref.child[ii[1]%2])
    return blocks_matrix(blocks,len(lev),len(nl),q,q)

def geometry(ref,lev,idx,roots,lengths,inflow,pressure_degree=None):
    pref=dg.Ref(ref.p-1 if pressure_degree is None else pressure_degree,ref.G)
    q=pref.P**2;n=len(lev);npad=dg.bucket(n);vsize=2*ref.P**2
    D,mass,bc=divergence(ref,pref,lev,idx,roots,lengths,inflow)
    A=(D@sp.diags(1/mass)@D.T).tocsr();A=(A+A.T)*.5
    levels=[];l=lev.copy();ii=idx.copy();a=A
    for depth in range(int(lev.max())+1):
        ncur=len(l);npcur=dg.bucket(ncur)
        if l.max()==0:break
        nl,ni,_,_=T.regrid(l,ii,np.zeros(ncur,bool),l>0,False,roots)
        if len(nl)==ncur:break
        pr=prolongation(pref,l,ii,nl,ni)
        diag=np.stack([a[i*q:(i+1)*q,i*q:(i+1)*q].toarray() for i in range(ncur)])
        inv=np.zeros((npcur,q,q));inv[:ncur]=np.linalg.inv(diag);inv[ncur:]=np.eye(q)
        levels.append(dict(a=pad_sparse(a,npcur*q,npcur*q,True),inv=jnp.asarray(inv),
                           p=pad_sparse(pr,npcur*q,dg.bucket(len(nl))*q),
                           pt=pad_sparse(pr.T,dg.bucket(len(nl))*q,npcur*q)))
        a=(pr.T@a@pr).tocsr();l,ii=nl,ni
    # Fixed root pressure inverse is auxiliary, charged during every geometry build.
    small=a.toarray();small=(small+small.T)*.5
    ci=np.zeros((dg.bucket(len(l))*q,)*2);ci[:len(small),:len(small)]=np.linalg.inv(small)
    return pref,dict(D=pad_sparse(D,npad*q,npad*vsize),DT=pad_sparse(D.T,npad*vsize,npad*q),
                     A=pad_sparse(A,npad*q,npad*q,True),
                     imass=jnp.asarray(np.r_[1/mass,np.zeros((npad-n)*vsize)]),
                     bc=jnp.asarray(np.r_[bc,np.zeros((npad-n)*q)]),levels=levels,ci=jnp.asarray(ci)),dict(
                     pressure_coefficients=n*q,pressure_auxiliary_padded=npad*q,coarse_coefficients=len(small),
                     sparse_nonzeros=A.nnz,levels=len(levels)+1)

def make_solver(tol=1e-8,maxiter=500,smooth=2):
    def pre(b,g):
        def cycle(r,k):
            if k==len(g['levels']):return g['ci']@r
            lev=g['levels'][k];q=lev['inv'].shape[-1]
            def relax(x):
                e=r-lev['a']@x
                return x+.45*jnp.einsum('nij,nj->ni',lev['inv'],e.reshape(-1,q)).ravel()
            x=jnp.zeros_like(r)
            for _ in range(smooth):x=relax(x)
            x+=lev['p']@cycle(lev['pt']@(r-lev['a']@x),k+1)
            for _ in range(smooth):x=relax(x)
            return x
        return cycle(b,0)
    def solve(b,guess,g):
        r=b-g['A']@guess;norm=jnp.maximum(jnp.linalg.norm(b),1e-30)
        active=jnp.linalg.norm(r)>tol*norm
        z=jax.lax.cond(active,lambda r:pre(r,g),jnp.zeros_like,r)
        def body(state):
            it,x,r,p,rz=state;ap=g['A']@p
            alpha=rz/jnp.maximum(jnp.dot(p,ap),1e-300)
            x=x+alpha*p;r=r-alpha*ap
            z=jax.lax.cond(jnp.linalg.norm(r)>tol*norm,lambda r:pre(r,g),jnp.zeros_like,r)
            new=jnp.dot(r,z);p=z+new/jnp.maximum(rz,1e-300)*p
            return it+1,x,r,p,new
        def cond(s):return (s[0]<maxiter)&(jnp.linalg.norm(s[2])>tol*norm)
        it,x,r,p,rz=jax.lax.while_loop(cond,body,(jnp.array(0),guess,r,z,jnp.dot(r,z)))
        return x,it,jnp.linalg.norm(b-g['A']@x)/norm
    return jax.jit(solve)
