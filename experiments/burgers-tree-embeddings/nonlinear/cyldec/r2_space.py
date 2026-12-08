"""Replacement leaf states, including their changing normal traces.

Native leaves evolve eighteen quadratic velocity coefficients. Reduced leaves
evolve ONLY seven pressure-visible moments and k learned/POD coordinates. Native buffers
on reduced leaves and reduced buffers on native leaves must remain zero.
"""
import common as C
import numpy as np
import jax,jax.numpy as jnp
import model as M

class Space:
    def __init__(self,artifact,kind='trained'):
        assert artifact['round']==2 and artifact['fixed_moments']==7
        assert kind in ('trained','pod','bubble','poly')
        assert not set(artifact['training_reynolds'])&{95.,100.}
        self.kind=kind;self.q=int(artifact['q']);self.base=3;self.fixed=7
        self.F=jnp.asarray(artifact['F']);self.E=jnp.asarray(artifact['E'])
        self.k=self.E.shape[1] if kind=='bubble' else int(artifact['k'])
        self.params=jax.tree_util.tree_map(jnp.asarray,artifact['params'])
        self.levels=sorted(artifact['pod'])
        self.pod=jnp.zeros((1,1,1)) if kind=='bubble' else jnp.asarray(np.stack([artifact['pod'].get(l,np.zeros((self.E.shape[1],self.k))) for l in range(max(self.levels)+1)]))
        self.fit=jax.jit(self._fit);self.decode=jax.jit(self._decode)
        self.frame=jax.jit(self._frame);self.rate=jax.jit(self._rate)

    def high(self,z,level):
        if self.kind=='bubble':return z
        if self.kind=='pod':return jnp.einsum('ndk,nk->nd',self.pod[level],z)
        if self.kind=='trained':return M.decode(self.params,z,M.feature(level))
        return jnp.zeros((len(z),self.E.shape[1]))

    def _fit(self,full,level):
        x=full.reshape(len(full),-1);a=x@self.F;high=x@self.E
        if self.kind=='trained':z=M.encode(self.params,high,M.feature(level))
        elif self.kind=='pod':z=jnp.einsum('ndk,nd->nk',self.pod[level],high)
        elif self.kind=='bubble':z=high
        else:z=jnp.zeros((len(full),self.k))
        rendered=a@self.F.T+self.high(z,level)@self.E.T
        return a,z,jnp.sum((x-rendered)**2,axis=1)

    def _decode(self,b,a,z,level,reduced,sparse):
        # Inactive entries are storage padding, not an extra evolved low block.
        full=jnp.zeros((len(b),2,self.q,self.q)).at[:,:,:3,:3].set(b*(1-reduced[:,None,None,None]))
        if self.kind=='poly':return full
        ids=sparse['ids'];valid=sparse['valid']
        fields=(a[ids]@self.F.T+self.high(z[ids],level[ids])@self.E.T)*valid[:,None]
        return full.at[ids].add(fields.reshape(-1,2,self.q,self.q))

    def _frame(self,z,level,sparse):
        ids=sparse['ids']
        if self.kind=='trained':_,J=M.value_jacobian(self.params,z[ids],M.feature(level[ids]))
        elif self.kind=='pod':J=self.pod[level[ids]]
        elif self.kind=='bubble':J=jnp.broadcast_to(jnp.eye(self.k),(len(ids),self.k,self.k))
        else:J=jnp.zeros((len(ids),self.E.shape[1],self.k))
        gram=jnp.einsum('ndk,ndl->nkl',J,J)
        diag=jnp.diagonal(gram,axis1=-2,axis2=-1)
        inverse=jnp.linalg.inv(gram+1e-10*(diag[:,None,:]+1e-12)*jnp.eye(self.k))
        return dict(J=J,inverse=inverse)

    def coordinates(self,field,frame,sparse):
        ids=sparse['ids'];x=field[ids].reshape(len(ids),-1)
        a=x@self.F;load=x@self.E
        rhs=jnp.einsum('ndk,nd->nk',frame['J'],load)
        z=jnp.einsum('nkl,nl->nk',frame['inverse'],rhs)
        return a*sparse['valid'][:,None],z*sparse['valid'][:,None]

    def image(self,a,z,frame,sparse,n):
        high=jnp.einsum('ndk,nk->nd',frame['J'],z)
        x=(a@self.F.T+high@self.E.T)*sparse['valid'][:,None]
        return jnp.zeros((n,2,self.q,self.q)).at[sparse['ids']].add(x.reshape(-1,2,self.q,self.q))

    def _rate(self,field,frame,reduced,sparse):
        b=field[:,:,:3,:3]*(1-reduced[:,None,None,None])
        aa,zz=self.coordinates(field,frame,sparse)
        a=jnp.zeros((len(field),7)).at[sparse['ids']].add(aa)
        z=jnp.zeros((len(field),self.k)).at[sparse['ids']].add(zz)
        return b,a,z

    def project_field(self,field,frame,reduced,sparse):
        native=jnp.zeros_like(field).at[:,:,:3,:3].set(field[:,:,:3,:3]*(1-reduced[:,None,None,None]))
        a,z=self.coordinates(field,frame,sparse)
        return native+self.image(a,z,frame,sparse,len(field))

    def active(self,reduced):
        mask=jnp.broadcast_to(reduced[:,None,None,None],(len(reduced),1,self.q,self.q))
        return mask.at[:,:,:3,:3].set(1.)

    def counts(self,reduced):
        r=int(np.sum(reduced));n=len(reduced)
        return dict(evolved_unknowns=18*(n-r)+(7+self.k)*r,
                    native_unknowns=18*(n-r),fixed_reduced_unknowns=7*r,
                    learned_unknowns=self.k*r if self.kind=='trained' else 0,
                    pod_unknowns=self.k*r if self.kind=='pod' else 0,
                    untrained_full_field_unknowns=self.k*r if self.kind=='bubble' else 0)
