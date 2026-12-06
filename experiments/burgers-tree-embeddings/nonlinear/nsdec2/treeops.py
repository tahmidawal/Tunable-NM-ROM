"""Periodic tree-local SIP Poisson, DG transport and LDG diffusion.

Only balanced quadtree leaves and their face neighbours occur in the fine
operator. A fixed level-two DG coarse space preconditions GPU CG;
there are no uniform-grid values or FFTs in this module.
"""
import numpy as np
import common as C
from atree import dg,tree as T
import jax
import jax.numpy as jnp
jax.config.update('jax_enable_x64',True)


def face_tables(ref,axis,side,code,h=1.):
    e=ref.e[side];de=ref.dphi(np.array([float(side)]))[0]/h
    b=ref.T[code]
    if axis==0:
        v=np.einsum('a,gb->gab',e,b);d=np.einsum('a,gb->gab',de,b)
    else:
        v=np.einsum('ga,b->gab',b,e);d=np.einsum('ga,b->gab',b,de)
    return v.reshape(ref.G,-1),d.reshape(ref.G,-1)


def geometry(ref,lev,idx,penalty=4.):
    """Symmetric block-sparse SIP stiffness and additive Schwarz/coarse data."""
    lev=np.asarray(lev);idx=np.asarray(idx);L=len(lev);P=ref.P;D=P*P
    fc=T.faces(lev,idx,True);T.check_faces(lev,idx,fc,True)
    mesh=dg.Mesh(ref,lev,idx,2,True);Lp=mesh.Lp
    gram=ref.D.T@(ref.w[:,None]*ref.D)
    vol=np.kron(gram,np.eye(P))+np.kron(np.eye(P),gram)
    diagonal=np.broadcast_to(vol,(Lp,D,D)).copy();diagonal[L:]=np.eye(D)
    edges=[];mins=[];plus=[]
    h=2.**-lev
    for axis,f in enumerate(fc):
        for m,p,cm,cp,ls in zip(f['m'],f['p'],f['cm'][:,0],f['cp'][:,0],f['ls']):
            vm,dm=face_tables(ref,axis,1,cm,h[m]);vp,dp=face_tables(ref,axis,0,cp,h[p])
            hf=2.**-int(ls);tau=penalty*P*P/hf;w=ref.w[:,None]
            diagonal[m]+=hf*(-.5*(vm.T@(w*dm)+dm.T@(w*vm))+tau*vm.T@(w*vm))
            diagonal[p]+=hf*( .5*(vp.T@(w*dp)+dp.T@(w*vp))+tau*vp.T@(w*vp))
            edges.append(hf*(-.5*vm.T@(w*dp)+.5*dm.T@(w*vp)-tau*vm.T@(w*vp)))
            mins.append(m);plus.append(p)
    E=dg.bucket(len(edges),2*Lp);edge=np.zeros((E,D,D));edge[:len(edges)]=edges
    mi=np.full(E,Lp-1,np.int32);pi=mi.copy();mi[:len(edges)]=mins;pi[:len(edges)]=plus
    # Geometric coarse space: all tensor-cubic coefficients on level two.
    # Prolongation is block-sparse (one ancestor per fine leaf), so applying
    # the two-level preconditioner remains local plus a fixed 256x256 solve.
    coarse=np.zeros((Lp,D,D));coarse_ids=np.zeros(Lp,np.int32)
    assert lev.min()>=2
    for row,(l,ii) in enumerate(zip(lev,idx)):
        depth=int(l)-2;parent=ii//2**depth;coarse_ids[row]=parent[0]*4+parent[1]
        transform=np.eye(D)
        for step in range(depth-1,-1,-1):
            dx,dy=(ii//2**step)%2
            transform=np.kron(ref.child[dx],ref.child[dy])@transform
        coarse[row]=transform
    blocks=np.zeros((16,16,D,D))
    local=np.einsum('nai,nab,nbj->nij',coarse,diagonal,coarse,optimize=True)
    np.add.at(blocks,(coarse_ids,coarse_ids),local)
    off=np.einsum('nai,nab,nbj->nij',coarse[mi],edge,coarse[pi],optimize=True)
    np.add.at(blocks,(coarse_ids[mi],coarse_ids[pi]),off)
    np.add.at(blocks,(coarse_ids[pi],coarse_ids[mi]),off.transpose(0,2,1))
    kc=blocks.transpose(0,2,1,3).reshape(16*D,16*D)
    gauge=np.zeros((16,D));gauge[:,0]=.25
    ci=np.linalg.inv(kc+np.outer(gauge.ravel(),gauge.ravel()))
    mass=np.zeros(Lp);mass[:L]=h*h
    null=np.zeros((Lp,D));null[:L,0]=1/np.sqrt(L)
    return mesh,dict(diagonal=jnp.asarray(diagonal),edge=jnp.asarray(edge),mi=jnp.asarray(mi),pi=jnp.asarray(pi),
                     inverse=jnp.asarray(np.linalg.inv(diagonal)),coarse=jnp.asarray(coarse),coarse_ids=jnp.asarray(coarse_ids),ci=jnp.asarray(ci),
                     mass=jnp.asarray(mass),null=jnp.asarray(null),L=L)


def make_poisson(tolerance=1e-9,maxiter=400,skip_converged_pre=True):
    def mat(x,g):
        y=jnp.einsum('nij,nj->ni',g['diagonal'],x)
        y=y.at[g['mi']].add(jnp.einsum('nij,nj->ni',g['edge'],x[g['pi']]))
        y=y.at[g['pi']].add(jnp.einsum('nji,nj->ni',g['edge'],x[g['mi']]))
        return y+g['null']*jnp.sum(g['null']*x)
    def pre(r,g):
        # Symmetric damped block-Jacobi / Galerkin coarse / block-Jacobi
        # V-cycle. The two smoothing passes keep the PCG preconditioner SPD.
        z=.5*jnp.einsum('nij,nj->ni',g['inverse'],r)
        residual=r-mat(z,g)
        local=jnp.einsum('nia,ni->na',g['coarse'],residual)
        c=jnp.zeros((16,r.shape[1])).at[g['coarse_ids']].add(local)
        correction=(g['ci']@c.ravel()).reshape(c.shape)[g['coarse_ids']]
        z+=jnp.einsum('nia,na->ni',g['coarse'],correction)
        z+=.5*jnp.einsum('nij,nj->ni',g['inverse'],r-mat(z,g))
        return z-g['null']*jnp.sum(g['null']*z)
    def solve(omega,guess,g):
        b=omega*g['mass'][:,None]
        b=b-g['mass'][:,None]*jnp.eye(omega.shape[1])[0][None]*jnp.sum(b[:,0])
        x=guess-g['null']*jnp.sum(g['null']*guess)
        r=b-mat(x,g);norm=jnp.maximum(jnp.linalg.norm(b),1e-30)
        if skip_converged_pre:
            active=jnp.linalg.norm(r)>tolerance*norm
            z=jax.lax.cond(active,lambda r:pre(r,g),jnp.zeros_like,r);rz=jnp.sum(r*z)
            def cond(v):return v[-1]
            def body(v):
                it,x,r,p,rz,_=v;ap=mat(p,g);alpha=rz/jnp.maximum(jnp.sum(p*ap),1e-300)
                x=x+alpha*p;r=r-alpha*ap
                active=(it+1<maxiter)&(jnp.linalg.norm(r)>tolerance*norm)
                z=jax.lax.cond(active,lambda r:pre(r,g),jnp.zeros_like,r);new=jnp.sum(r*z)
                p=z+(new/jnp.maximum(rz,1e-300))*p
                return it+1,x,r,p,new,active
            it,x,r,p,rz,_=jax.lax.while_loop(cond,body,(jnp.array(0),x,r,z,rz,active))
            # At zero iterations r is already the actual b-Ax computed above.
            residual=jax.lax.cond(it==0,lambda _:jnp.linalg.norm(r)/norm,
                                  lambda _:jnp.linalg.norm(b-mat(x,g))/norm,None)
            x=x-jnp.eye(x.shape[1])[0][None]*jnp.sum(x[:,0]*g['mass'])
            return x,it,residual
        z=pre(r,g);rz=jnp.sum(r*z)
        def cond(v):return (v[0]<maxiter)&(jnp.linalg.norm(v[2])>tolerance*norm)
        def body(v):
            it,x,r,p,rz=v;ap=mat(p,g);alpha=rz/jnp.maximum(jnp.sum(p*ap),1e-300)
            x=x+alpha*p;r=r-alpha*ap;z=pre(r,g);new=jnp.sum(r*z)
            p=z+(new/jnp.maximum(rz,1e-300))*p
            return it+1,x,r,p,new
        it,x,r,p,rz=jax.lax.while_loop(cond,body,(jnp.array(0),x,r,z,rz))
        # Report actual residual, not only its recursively updated estimate.
        residual=jnp.linalg.norm(b-mat(x,g))/norm
        x=x-jnp.eye(x.shape[1])[0][None]*jnp.sum(x[:,0]*g['mass'])
        return x,it,residual
    return jax.jit(solve),jax.jit(mat)


def make_action(ref,nu,psi_ref=None,hp=False):
    psi_ref=psi_ref or ref
    PB,PD,Pe=map(jnp.asarray,(psi_ref.B,psi_ref.D,psi_ref.e))
    Pdt=jnp.asarray(np.stack([psi_ref.dphi(ref.x),psi_ref.dphi(ref.x/2),psi_ref.dphi(.5+ref.x/2)]))
    B,Bt,Dt,D,e,Tf,Tt=map(jnp.asarray,(ref.B,ref.Bt,ref.Dt,ref.D,ref.e,ref.T,ref.Tt))
    de=jnp.asarray(np.stack([ref.dphi(np.array([0.]))[0],ref.dphi(np.array([1.]))[0]]))
    zero=lambda u:jnp.zeros((2,)+u.shape)
    diffusion,_=dg.make_rhs(ref,2,1,zero,lambda u,k:jnp.zeros(u.shape[:1]+u.shape[2:]),nu,penalty=1.)
    def trace(U,cells,side,codes,axis,derivative=False,ih=None):
        v=jnp.moveaxis(U,1+axis,1)[cells]
        t=jnp.einsum('nab,a->nb',v,de[side] if derivative else e[side])
        t=jnp.einsum('nb,ngb->ng',t,Tf[codes[:,0]])
        return t if ih is None else t*ih[cells,None]
    def lift(f,side,codes,axis):
        v=jnp.einsum('ng,nbg->nb',f,Tt[codes[:,0]])
        v=e[side][None,:,None]*v[:,None,:]
        return jnp.moveaxis(v,1,1+axis)
    def rhs(omega,psi,invh,geo,active=None):
        w=dg.apply(omega,[B,B]);u=dg.apply(psi,[PB,PD])*invh[:,1,None,None]
        v=-dg.apply(psi,[PD,PB])*invh[:,0,None,None]
        R=invh[:,0,None,None]*dg.apply(u*w,[Dt,Bt])+invh[:,1,None,None]*dg.apply(v*w,[Bt,Dt])
        for axis,g in enumerate(geo):
            wm=trace(omega,g['m'],1,g['cm'],axis);wp=trace(omega,g['p'],0,g['cp'],axis)
            # Normal velocity from tangential streamfunction differentiation.
            def vel(cells,side,codes):
                pp=jnp.moveaxis(psi,1+axis,1)[cells]
                pp=jnp.einsum('nab,a->nb',pp,Pe[side])
                # Derivative along tangential coordinate, with the subface map.
                # T uses whole/half samples but derivative is in cell coordinates.
                dtab=Pdt
                return (1 if axis==0 else -1)*jnp.einsum('nb,ngb->ng',pp,dtab[codes[:,0]])*invh[cells,1-axis,None]
            um=vel(g['m'],1,g['cm']);up=vel(g['p'],0,g['cp']);un=.5*(um+up)
            flux=un*.5*(wm+wp)-.5*jnp.maximum(jnp.abs(um),jnp.abs(up))*(wp-wm)
            R=R.at[g['m']].add(-g['sm'][:,None,None]*lift(flux,1,g['cm'],axis))
            R=R.at[g['p']].add(g['sp'][:,None,None]*lift(flux,0,g['cp'],axis))
        if not hp:return R+diffusion(omega[:,None],invh,geo,jnp.zeros(1))[:,0]
        # Periodic hp-LDG: the auxiliary gradient lives in each cell's actual
        # polynomial space. Cubic fallback cells must not retain degree-seven
        # lifting modes before taking its divergence.
        for axis,g in enumerate(geo):
            mats=[Bt,Bt];mats[axis]=Dt;ih=invh[:,axis,None,None]
            wm=trace(omega,g['m'],1,g['cm'],axis);wp=trace(omega,g['p'],0,g['cp'],axis)
            Q=-ih*dg.apply(w,mats)
            Q=Q.at[g['m']].add(g['sm'][:,None,None]*lift(wm,1,g['cm'],axis))
            Q=Q.at[g['p']].add(-g['sp'][:,None,None]*lift(wm,0,g['cp'],axis))
            Q*=active
            q=dg.apply(Q,[B,B]);R-=nu*ih*dg.apply(q,mats)
            qp=trace(Q,g['p'],0,g['cp'],axis)
            qh=qp+g['tau'][:,None]*(wp-wm)
            R=R.at[g['m']].add(nu*g['sm'][:,None,None]*lift(qh,1,g['cm'],axis))
            R=R.at[g['p']].add(-nu*g['sp'][:,None,None]*lift(qh,0,g['cp'],axis))
        return R*active
    return jax.jit(rhs)
