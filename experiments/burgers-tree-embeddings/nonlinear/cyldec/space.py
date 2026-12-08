"""Batched polynomial + trained/POD solenoidal-complement leaf representation."""
import common as C
import numpy as np
import jax,jax.numpy as jnp
import model as M
from solenoidal import complement

class Space:
    def __init__(self,artifact,kind='trained'):
        assert kind in ('trained','pod','poly','bubble')
        self.kind=kind;self.q=int(artifact['q']);self.base=int(artifact['base'])
        self.E=jnp.asarray(complement(self.q,self.base)[0]);self.k=self.E.shape[1] if kind=='bubble' else int(artifact['k'])
        self.params=jax.tree_util.tree_map(jnp.asarray,artifact['params']);self.levels=sorted(artifact['pod'])
        self.pod=jnp.zeros((1,1,1)) if kind=='bubble' else jnp.asarray(np.stack([artifact['pod'].get(l,np.zeros((self.E.shape[1],self.k))) for l in range(max(self.levels)+1)]))
        self.decode=jax.jit(self._decode);self.fit=jax.jit(self._fit);self.rate=jax.jit(self._rate)
        self.decode_sparse=jax.jit(self._decode_sparse)
    def high(self,z,level):
        if self.kind=='poly':return jnp.zeros((len(z),self.E.shape[1]))
        if self.kind=='bubble':return z
        if self.kind=='trained':return M.decode(self.params,z,M.feature(level))
        return jnp.einsum('ndk,nk->nd',self.pod[level],z)
    def _decode(self,base,z,level,reduced):
        high=self.high(z,level)*reduced[:,None]
        full=(high@self.E.T).reshape(-1,2,self.q,self.q)
        return full.at[:,:,:self.base,:self.base].add(base)
    def _fit(self,full,level):
        base=full[:,:,:self.base,:self.base]
        high=full.reshape(len(full),-1)@self.E
        if self.kind=='poly':z=jnp.zeros((len(full),self.k))
        elif self.kind=='bubble':z=high
        elif self.kind=='trained':z=M.encode(self.params,high,M.feature(level))
        else:z=jnp.einsum('ndk,nd->nk',self.pod[level],high)
        rendered=self._decode(base,z,level,jnp.ones(len(full)))
        err=jnp.sum((full-rendered)**2,axis=(1,2,3))
        return base,z,err
    def _rate(self,full_rate,z,level,reduced):
        base=full_rate[:,:,:self.base,:self.base]
        load=full_rate.reshape(len(full_rate),-1)@self.E
        if self.kind=='poly':dz=jnp.zeros_like(z)
        elif self.kind=='bubble':dz=load
        elif self.kind=='trained':dz=M.tangent_project(self.params,z,level,load)
        else:dz=jnp.einsum('ndk,nd->nk',self.pod[level],load)
        return base,dz*reduced[:,None]
    def _decode_sparse(self,base,z,level,sparse):
        if self.kind=='poly':return self._decode(base,z,level,jnp.zeros(len(base)))
        ids=sparse['ids'];high=self.high(z[ids],level[ids])*sparse['valid'][:,None]
        fields=(high@self.E.T).reshape(-1,2,self.q,self.q)
        full=jnp.zeros((len(base),2,self.q,self.q)).at[ids].add(fields)
        return full.at[:,:,:self.base,:self.base].add(base)
    def _rate_sparse(self,full_rate,z,level,sparse):
        base=full_rate[:,:,:self.base,:self.base]
        if self.kind=='poly':return base,jnp.zeros_like(z)
        ids=sparse['ids'];load=full_rate[ids].reshape(len(ids),-1)@self.E
        if self.kind=='bubble':dz=load
        elif self.kind=='trained':dz=M.tangent_project(self.params,z[ids],level[ids],load)
        else:dz=jnp.einsum('ndk,nd->nk',self.pod[level[ids]],load)
        return base,jnp.zeros_like(z).at[ids].add(dz*sparse['valid'][:,None])
    def active(self,reduced):
        mask=jnp.broadcast_to(reduced[:,None,None,None],(len(reduced),1,self.q,self.q))
        return mask.at[:,:,:self.base,:self.base].set(1.)
    def counts(self,reduced):return 2*self.base**2*len(reduced)+self.k*int(np.sum(reduced))
