"""Nested active coordinates of one shared constrained trained decoder."""
import numpy as np
import jax,jax.numpy as jnp
import model as M
from r2_space import Space as FixedSpace

class Space(FixedSpace):
    def __init__(self,artifact,kind='trained'):
        assert artifact.get('hierarchical') is True
        super().__init__(artifact,kind)
        self.rank_options=np.asarray(artifact['rank_options'],int)
        assert self.rank_options[-1]==artifact['k'] and np.all(np.diff(self.rank_options)>0)
        self.fit_candidates=jax.jit(self._fit_candidates)

    def candidate_ranks(self,patterns):
        if self.kind=='bubble':return self.bank_np['free_count'][np.asarray(patterns)][:,None]
        return np.broadcast_to(self.rank_options[None,:],(len(patterns),len(self.rank_options))).copy()

    def _fit_candidates(self,full,level,patterns):
        if self.kind=='bubble':
            a,z,e=super()._fit(full,level,patterns)
            return a,z[:,None,:],e[:,None]
        x=full.reshape(len(full),-1);F=self.Fbank[patterns];a=jnp.einsum('nv,nvd->nd',x,F);high=x@self.E
        if self.kind=='trained':encoded=M.encode(self.params,high,M.feature(level))
        else:encoded=jnp.einsum('ndk,nd->nk',self.pod_basis(level,patterns),high)
        ranks=jnp.asarray(self.rank_options);z=encoded[:,None,:]*(jnp.arange(self.k)[None,None,:]<ranks[None,:,None])
        n,s,_=z.shape;levels=jnp.repeat(level,s);pp=jnp.repeat(patterns,s)
        high_rendered=self.high(z.reshape(n*s,self.k),levels,pp).reshape(n,s,-1)
        fixed=jnp.einsum('nvd,nd->nv',F,a)
        image=fixed[:,None,:]+high_rendered@self.E.T;error=jnp.sum((x[:,None,:]-image)**2,axis=2)
        legal=ranks[None,:]>self.fixed_count[patterns,None]
        return a,z,jnp.where(legal,error,jnp.inf)

    def _frame(self,z,level,patterns,sparse):
        ids=sparse['ids'];pat=patterns[ids]
        if self.kind=='trained':
            _,J=M.value_jacobian(self.params,z[ids],M.feature(level[ids]));J=self.project(J,pat)
        elif self.kind=='pod':J=self.pod_basis(level[ids],pat)
        elif self.kind=='bubble':J=self.Vbank[pat]
        else:J=jnp.zeros((len(ids),self.E.shape[1],self.k))
        J*=jnp.arange(self.k)[None,None,:]<sparse['rank'][ids,None,None]
        gram=jnp.einsum('ndk,ndl->nkl',J,J);diag=jnp.diagonal(gram,axis1=-2,axis2=-1)
        inverse=jnp.linalg.inv(gram+1e-10*(diag[:,None,:]+1e-12)*jnp.eye(self.k))
        return dict(J=J,inverse=inverse)

    def counts(self,reduced,patterns,ranks):
        result=super().counts(reduced,patterns);r=np.asarray(reduced,bool);latent=int(np.sum(np.asarray(ranks)[r]))
        result['evolved_unknowns']+=latent-result['reduced_coordinates'];result['reduced_coordinates']=latent
        result['learned_unknowns']=latent if self.kind=='trained' else 0;result['pod_unknowns']=latent if self.kind=='pod' else 0
        return result
