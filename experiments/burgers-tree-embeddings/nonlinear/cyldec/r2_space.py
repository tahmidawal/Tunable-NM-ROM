"""Replacement states with exact, counted coarse/fine pressure constraints."""
import common as C
import numpy as np
import jax,jax.numpy as jnp
import model as M
from r2_interfaces import make

class Space:
    def __init__(self,artifact,kind='trained'):
        assert artifact['round']==2 and artifact['fixed_moments']==8
        assert kind in ('trained','pod','bubble','poly')
        assert not set(artifact['training_reynolds'])&{95.,100.}
        self.kind=kind;self.q=int(artifact['q']);self.base=3;self.fixed=8
        self.F=jnp.asarray(artifact['F']);self.E=jnp.asarray(artifact['E'])
        self.bank_np=artifact.get('interfaces') or make(self.q,np.asarray(self.F),np.asarray(self.E))
        self.Fbank=jnp.asarray(self.bank_np['F']);self.Gbank=jnp.asarray(self.bank_np['G']);self.Vbank=jnp.asarray(self.bank_np['V'])
        self.fixed_count=jnp.asarray(self.bank_np['fixed_count']);self.free_count=jnp.asarray(self.bank_np['free_count'])
        self.k=self.E.shape[1] if kind=='bubble' else int(artifact['k'])
        self.params=jax.tree_util.tree_map(jnp.asarray,artifact['params']);self.levels=sorted(artifact['pod'])
        self.optimal_pod='pod_pattern' in artifact
        if self.optimal_pod:
            self.pod=jnp.asarray(np.stack([artifact['pod_pattern'][l] for l in range(max(self.levels)+1)]))
        else:self.pod=jnp.asarray(np.stack([artifact['pod'][l] for l in range(max(self.levels)+1)]))
        self.fit=jax.jit(self._fit);self.decode=jax.jit(self._decode);self.frame=jax.jit(self._frame)

    def project(self,x,patterns):
        G=self.Gbank[patterns]
        if x.ndim==2:return x-jnp.einsum('ndr,nr->nd',G,jnp.einsum('ndr,nd->nr',G,x))
        return x-jnp.einsum('ndr,nrk->ndk',G,jnp.einsum('ndr,ndk->nrk',G,x))

    def pod_basis(self,level,patterns):
        return self.pod[level,patterns] if self.optimal_pod else self.project(self.pod[level],patterns)

    def high(self,z,level,patterns):
        if self.kind=='bubble':return jnp.einsum('ndk,nk->nd',self.Vbank[patterns],z)
        if self.kind=='pod':return jnp.einsum('ndk,nk->nd',self.pod_basis(level,patterns),z)
        if self.kind=='trained':return self.project(M.decode(self.params,z,M.feature(level)),patterns)
        return jnp.zeros((len(z),self.E.shape[1]))

    def _fit(self,full,level,patterns):
        x=full.reshape(len(full),-1);F=self.Fbank[patterns];a=jnp.einsum('nv,nvd->nd',x,F);high=x@self.E
        if self.kind=='trained':z=M.encode(self.params,high,M.feature(level))
        elif self.kind=='pod':
            B=self.pod_basis(level,patterns);gram=jnp.einsum('ndk,ndl->nkl',B,B)
            load=jnp.einsum('ndk,nd->nk',B,high)
            z=jnp.linalg.solve(gram+1e-12*jnp.eye(self.k),load[...,None])[...,0]
        elif self.kind=='bubble':z=jnp.einsum('ndk,nd->nk',self.Vbank[patterns],high)
        else:z=jnp.zeros((len(full),self.k))
        rendered=jnp.einsum('nvd,nd->nv',F,a)+self.high(z,level,patterns)@self.E.T
        return a,z,jnp.sum((x-rendered)**2,axis=1)

    def fixed_image(self,c,reduced,patterns):
        native=jnp.zeros((len(c),2,self.q,self.q)).at[:,:,:3,:3].set((c*(1-reduced[:,None])).reshape(-1,2,3,3))
        fields=jnp.einsum('nvd,nd->nv',self.Fbank[patterns],c*reduced[:,None])
        return native+fields.reshape(native.shape)

    def _decode(self,c,z,level,reduced,patterns,sparse):
        full=self.fixed_image(c,reduced,patterns)
        if self.kind=='poly':return full
        ids=sparse['ids'];high=self.high(z[ids],level[ids],patterns[ids])*sparse['valid'][:,None]
        return full.at[ids].add((high@self.E.T).reshape(-1,2,self.q,self.q))

    def _frame(self,z,level,patterns,sparse):
        ids=sparse['ids'];pat=patterns[ids]
        if self.kind=='trained':
            _,J=M.value_jacobian(self.params,z[ids],M.feature(level[ids]));J=self.project(J,pat)
        elif self.kind=='pod':J=self.pod_basis(level[ids],pat)
        elif self.kind=='bubble':J=self.Vbank[pat]
        else:J=jnp.zeros((len(ids),self.E.shape[1],self.k))
        gram=jnp.einsum('ndk,ndl->nkl',J,J);diag=jnp.diagonal(gram,axis1=-2,axis2=-1)
        inverse=jnp.linalg.inv(gram+1e-10*(diag[:,None,:]+1e-12)*jnp.eye(self.k))
        return dict(J=J,inverse=inverse)

    def _rate(self,field,frame,reduced,patterns,sparse):
        c=field[:,:,:3,:3].reshape(-1,18)*(1-reduced[:,None])
        c+=jnp.einsum('nv,nvd->nd',field.reshape(len(field),-1),self.Fbank[patterns])*reduced[:,None]
        ids=sparse['ids'];x=field[ids].reshape(len(ids),-1)@self.E
        rhs=jnp.einsum('ndk,nd->nk',frame['J'],x)
        dz=jnp.einsum('nkl,nl->nk',frame['inverse'],rhs)*sparse['valid'][:,None]
        return c,jnp.zeros((len(field),self.k)).at[ids].add(dz)

    def active(self,reduced):
        mask=jnp.broadcast_to(reduced[:,None,None,None],(len(reduced),1,self.q,self.q))
        return mask.at[:,:,:3,:3].set(1.)

    def counts(self,reduced,patterns):
        r=np.asarray(reduced,bool);pat=np.asarray(patterns);f=int(np.sum(self.bank_np['fixed_count'][pat[r]]))
        latent=int(np.sum(self.bank_np['free_count'][pat[r]])) if self.kind=='bubble' else self.k*int(r.sum())
        return dict(evolved_unknowns=18*int((~r).sum())+f+latent,native_unknowns=18*int((~r).sum()),
                    fixed_reduced_unknowns=f,reduced_coordinates=latent,
                    learned_unknowns=latent if self.kind=='trained' else 0,pod_unknowns=latent if self.kind=='pod' else 0)
