"""Static weak operators for native quadratic / eight-moment replacement leaves.

The native and reduced fixed bases are orthonormal. Inactive padded coordinates
are identically zero. Pressure uses the actual divergence in these coordinates;
the learned pressure kernel and its face-conformity guard are checked, not
assumed. Diffusion is projected from the same alternating LDG action as hp_flux.
"""
import common as C
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import jax,jax.numpy as jnp
from atree import dg,tree as T
import pressure as PR
import direct_pressure as DP

def finer_neighbor_guard(l,ii,reduced,roots):
    bad=np.zeros(len(l),bool)
    for face in T.faces(l,ii,False,roots):
        m,p=face['m'],face['p']
        bad[m]|=np.asarray(reduced)[m]&(l[m]<l[p])
        bad[p]|=np.asarray(reduced)[p]&(l[p]<l[m])
    return bad

def face_patterns(l,ii,roots):
    patterns=np.zeros(len(l),np.int32)
    for axis,face in enumerate(T.faces(l,ii,False,roots)):
        m,p=face['m'],face['p']
        take=l[m]<l[p];np.bitwise_or.at(patterns,m[take],1<<(2*axis+1))
        take=l[p]<l[m];np.bitwise_or.at(patterns,p[take],1<<(2*axis))
    return patterns

def bases(q,F,reduced,patterns=None,bank=None):
    n=len(reduced);B=np.zeros((n,2*q*q,18));native=np.zeros((2,q,q,18))
    for c in range(2):
        for i in range(3):
            for j in range(3):native[c,i,j,c*9+i*3+j]=1.
    B[:]=native.reshape(2*q*q,18);B[reduced]=0.
    if bank is None:B[reduced,:,:F.shape[1]]=F
    else:B[reduced]=bank['F'][patterns[reduced]]
    return B

def geometry(ref,l,ii,reduced,F,E,roots,lengths,inflow,backend='direct',bank=None):
    from r2_interfaces import make
    if bank is None:bank=make(ref.P,F,E)
    patterns=face_patterns(l,ii,roots)
    pref=dg.Ref(1,ref.G);n=len(l);npad=dg.bucket(n);q=ref.P;dv=2*q*q;dp=4
    full,mass,bc=PR.divergence(ref,pref,l,ii,roots,lengths,inflow)
    # Remove only quadrature roundoff in theoretically zero modal couplings.
    threshold=float(np.max(abs(full.data)))*1e-13
    discarded=float(np.linalg.norm(full.data[abs(full.data)<threshold]))
    full.data[abs(full.data)<threshold]=0.;full.eliminate_zeros()
    kernel=0.;csc=full.tocsc()
    for i in np.flatnonzero(reduced):
        block=csc[:,i*dv:(i+1)*dv].tocsr();rows=np.unique(block.nonzero()[0])
        G=bank['G'][patterns[i]];projected=E-(E@G)@G.T
        kernel=max(kernel,float(np.max(abs(block[rows].toarray()@projected),initial=0.)))
    assert kernel<1e-11,('Learned field changes pressure divergence',kernel)
    B=bases(q,F,reduced,patterns,bank);P=sp.block_diag(list(B),format='csr')
    D=(full@P).tocsr();D.data[abs(D.data)<threshold]=0.;D.eliminate_zeros()
    vol=(2.**-l[:,None]*(np.asarray(lengths)/roots)[None]).prod(1)
    vmass=np.repeat(vol,18);A=(D@sp.diags(1/vmass)@D.T).tocsr();A=(A+A.T)*.5
    g=dict(D=PR.pad_sparse(D,npad*dp,npad*18),DT=PR.pad_sparse(D.T,npad*18,npad*dp),
           A=PR.pad_sparse(A,npad*dp,npad*dp,True),
           imass=jnp.asarray(np.r_[1/vmass,np.zeros((npad-n)*18)]),
           bc=jnp.asarray(np.r_[bc,np.zeros((npad-n)*dp)]),
           patterns=jnp.asarray(np.pad(patterns,(0,npad-n))),
           fixed_count=jnp.asarray(np.r_[np.where(reduced,bank['fixed_count'][patterns],18),np.zeros(npad-n,int)]))
    info=dict(pressure_coefficients=n*dp,pressure_auxiliary_padded=npad*dp,
        sparse_nonzeros=A.nnz,learned_pressure_kernel_max=kernel,
        pressure_roundoff_prune_threshold=threshold,pressure_discarded_roundoff_norm=discarded,
        fixed_reduced_coordinates=int(np.sum(bank['fixed_count'][patterns[reduced]])),
        maximum_fixed_reduced_coordinates=int(np.max(bank['fixed_count'][patterns[reduced]],initial=0)),
        interface_pattern_histogram={str(p):int(np.sum(reduced&(patterns==p))) for p in range(16)})
    if backend=='direct':
        factor=splu(A.tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.)
        key=next(DP._keys);DP._factors[key]=factor
        while len(DP._factors)>4:DP._factors.popitem(last=False)
        g['factor_key']=jnp.asarray(key,dtype=jnp.int64)
        info.update(pressure_backend='host_sparse_lu',direct_factor_nonzeros=factor.L.nnz+factor.U.nnz,levels=0,coarse_coefficients=0)
    else:
        assert backend=='cg';levels=[];ll=l.copy();jj=ii.copy();a=A
        for _ in range(int(l.max())+1):
            nn=len(ll);npcur=dg.bucket(nn)
            if ll.max()==0:break
            nl,ni,_,_=T.regrid(ll,jj,np.zeros(nn,bool),ll>0,False,roots)
            if len(nl)==nn:break
            pr=PR.prolongation(pref,ll,jj,nl,ni)
            diagonal=np.stack([a[i*dp:(i+1)*dp,i*dp:(i+1)*dp].toarray() for i in range(nn)])
            inverse=np.zeros((npcur,dp,dp));inverse[:nn]=np.linalg.inv(diagonal);inverse[nn:]=np.eye(dp)
            levels.append(dict(a=PR.pad_sparse(a,npcur*dp,npcur*dp,True),inv=jnp.asarray(inverse),
                p=PR.pad_sparse(pr,npcur*dp,dg.bucket(len(nl))*dp),
                pt=PR.pad_sparse(pr.T,dg.bucket(len(nl))*dp,npcur*dp)))
            a=(pr.T@a@pr).tocsr();ll,jj=nl,ni
        small=a.toarray();small=(small+small.T)*.5
        ci=np.zeros((dg.bucket(len(ll))*dp,)*2);ci[:len(small),:len(small)]=np.linalg.inv(small)
        g.update(levels=levels,ci=jnp.asarray(ci));info.update(pressure_backend='tree_multilevel_cg',levels=len(levels)+1,coarse_coefficients=len(small))
    return pref,g,info,B

def diffusion(ref,l,ii,reduced,B,roots,lengths,bc,mask,nu,eta):
    """Mass-weighted fixed/native weak diffusion and boundary/body forcing."""
    n=len(l);q=ref.P;e=q*q;d=18
    h=2.**-l[:,None]*(np.asarray(lengths)/roots)[None];vol=h.prod(1)
    active=np.broadcast_to(np.asarray(reduced)[:,None,None],(n,q,q)).copy();active[:,:3,:3]=True
    im=sp.diags((active.reshape(n,e)/vol[:,None]).ravel())
    cross=ref.B.T@(ref.w[:,None]*ref.B);der=ref.D.T@(ref.w[:,None]*ref.B)
    K=sp.csr_matrix((n*d,n*d));force=np.zeros(n*d);faces=T.faces(l,ii,False,roots)
    def add(blocks,i,j,x):
        if (i,j) in blocks:blocks[i,j]+=x
        else:blocks[i,j]=x.copy()
    for axis,f in enumerate(faces):
        local=-np.kron(der,cross) if axis==0 else -np.kron(cross,der)
        for c in range(2):
            trial=B[:,c*e:(c+1)*e];blocks={(i,i):h[i,1-axis]*(local@trial[i]) for i in range(n)}
            jump={};bg=np.zeros((n,e));jg=np.zeros((n,d))
            for m,p,cm,cp,ls in zip(f['m'],f['p'],f['cm'][:,0],f['cp'][:,0],f['ls']):
                vm=PR.face(ref,axis,1,cm);vp=PR.face(ref,axis,0,cp)
                um=vm@trial[m];up=vp@trial[p]
                hf=2.**-int(ls)*lengths[1-axis]/roots[1-axis];tau=2.**int(ls)*roots[axis]/lengths[axis]
                w=ref.w[:,None]*hf
                add(blocks,m,m,vm.T@(w*um));add(blocks,p,m,-vp.T@(w*um))
                mm=um.T@(w*um);mp=um.T@(w*up);pp=up.T@(w*up)
                add(jump,m,m,tau*mm);add(jump,m,p,-tau*mp);add(jump,p,m,-tau*mp.T);add(jump,p,p,tau*pp)
            for side,label in enumerate(('lo','hi')):
                v=PR.face(ref,axis,side,0);sgn=2*side-1;kind,fn=bc[(axis,side)]
                assert np.all(kind==kind[0])
                for i in f[label]:
                    u=v@trial[i];w=ref.w[:,None]*h[i,1-axis]
                    if kind[0]==0:add(blocks,i,i,sgn*v.T@(w*u))
                    else:
                        pts=np.zeros((ref.G,2));pts[:,axis]=side*lengths[axis];pts[:,1-axis]=(ii[i,1-axis]+ref.x)*h[i,1-axis]
                        value=fn(pts)[c];bg[i]+=sgn*(v.T@(w[:,0]*value))
                        add(jump,i,i,(u.T@(w*u))/h[i,axis]);jg[i]+=(u.T@(w[:,0]*value))/h[i,axis]
            G=PR.blocks_matrix(blocks,n,n,e,d);J=PR.blocks_matrix(jump,n,n,d,d)
            K+=nu*(G.T@im@G+J);force+=nu*(-G.T@(im@bg.ravel())+jg.ravel())
    pts=dg.points(ref,2,l,ii,roots,lengths);chi=mask(pts.reshape(-1,2)).reshape(3,n,ref.G,ref.G).transpose(1,0,2,3)
    V=np.einsum('xa,yb->xyab',ref.B,ref.B).reshape(ref.G**2,e);w=np.outer(ref.w,ref.w).ravel()
    values=np.einsum('ga,ncad->ncgd',V,B.reshape(n,2,e,d),optimize=True)
    damping=vol[:,None,None]*np.einsum('ncga,ng,g,ncgb->nab',values,(chi[:,0]/eta+chi[:,1]).reshape(n,-1),w,values,optimize=True)
    K+=sp.block_diag(list(damping),format='csr')
    force+=(vol[:,None]*np.einsum('ng,g,ngd->nd',(chi[:,1]*chi[:,2]).reshape(n,-1),w,values[:,0],optimize=True)).ravel()
    return K.tocsr(),force,vol

def device(K,force,vol,reduced,fixed_counts=None):
    n=len(vol);npad=dg.bucket(n);size=npad*18
    eigenvalues=np.zeros((npad,18));vectors=np.broadcast_to(np.eye(18),(npad,18,18)).copy()
    count=np.where(reduced,8,18) if fixed_counts is None else np.asarray(fixed_counts)
    active=np.zeros((npad,18),bool);active[:n]=np.arange(18)[None,:]<count[:,None]
    for i in range(n):
        block=K[i*18:(i+1)*18,i*18:(i+1)*18].toarray()
        a=(block+block.T)/(2*vol[i]);ev,Q=np.linalg.eigh(a)
        assert ev.min()>-1e-9*max(ev.max(),1.),('Indefinite weak diffusion block',i,ev.min())
        eigenvalues[i]=np.maximum(ev,0.);vectors[i]=Q
    return dict(K=PR.pad_sparse(K,size,size),mass=jnp.asarray(np.r_[np.repeat(vol,18),np.ones(size-n*18)]),
                vol=jnp.asarray(np.r_[vol,np.ones(npad-n)]),eigenvalues=jnp.asarray(eigenvalues),vectors=jnp.asarray(vectors),active=jnp.asarray(active),
                reduced=jnp.asarray(np.r_[reduced,np.zeros(npad-n,bool)]),
                force=jnp.asarray(np.r_[force,np.zeros(size-n*18)]))

def make_velocity_solver(tol=1e-10,maxiter=200):
    @jax.jit
    def solve(b,guess,dt,alpha,g):
        def mat(x):return alpha*g['mass']*x+dt*(g['K']@x)
        def pre(x):
            x=x.reshape(-1,18);y=jnp.einsum('nij,ni->nj',g['vectors'],x)
            y/=g['vol'][:,None]*(alpha+dt*g['eigenvalues'])
            return (jnp.einsum('nij,nj->ni',g['vectors'],y)*g['active']).ravel()
        r=b-mat(guess);norm=jnp.maximum(jnp.linalg.norm(b),1e-30);z=pre(r)
        def body(s):
            it,x,r,p,rz=s;ap=mat(p);a=rz/jnp.maximum(jnp.dot(p,ap),1e-300)
            x=x+a*p;r=r-a*ap;z=pre(r);new=jnp.dot(r,z)
            return it+1,x,r,z+new/jnp.maximum(rz,1e-300)*p,new
        def cond(s):return (s[0]<maxiter)&(jnp.linalg.norm(s[2])>tol*norm)
        it,x,r,p,rz=jax.lax.while_loop(cond,body,(jnp.array(0),guess,r,z,jnp.dot(r,z)))
        return x,it,jnp.linalg.norm(b-mat(x))/norm
    return solve
