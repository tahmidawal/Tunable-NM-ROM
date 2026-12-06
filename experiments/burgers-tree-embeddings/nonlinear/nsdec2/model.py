"""A trained scalar coefficient decoder, shared across levels and viscosities.

The output is in an orthonormal tensor Legendre basis. No analytic layer/front
shape is imposed. The learned nonlinear map is initialized as POD plus a small
MLP correction. The coefficient mean is zero; physical mean is explicit, while
amplitude is either separate or carried by the homogeneous latent vector. All
computations use double precision.
"""
import numpy as np
import jax
import jax.numpy as jnp
jax.config.update('jax_enable_x64', True)


def dense(key, ni, no, gain=1.):
    return dict(w=gain*jax.random.normal(key, (ni,no), dtype=jnp.float64)/np.sqrt(ni), b=jnp.zeros(no))


def network(layers, x):
    for p in layers[:-1]:
        x = jax.nn.gelu(x@p['w']+p['b'])
    return x@layers[-1]['w']+layers[-1]['b']


def init(key, k, basis, width=128):
    keys = jax.random.split(key, 6)
    D = basis.shape[0]
    return dict(enc=[dense(keys[0],D+1,width),dense(keys[1],width,width),dense(keys[2],width,k,.01)],
                dec=[dense(keys[3],k+1,width),dense(keys[4],width,width),dense(keys[5],width,D,.01)],
                basis=jnp.asarray(basis[:,:k]))


def encode(p, coef, c):
    inputs=jnp.concatenate([coef,c[...,None]],-1)
    z=coef@p['basis']+network(p['enc'],inputs)
    return z+network(p['enc_refine'],inputs) if 'enc_refine' in p else z


def decode(p, z, c, homogeneous=False):
    if homogeneous:
        # Amplitude is the radial latent coordinate, not a separate scale with
        # a singular inverse in the ODE. The nonlinear angular map is trained.
        radius=jnp.sqrt(jnp.sum(z*z,axis=-1,keepdims=True)+1e-30)
        correction=radius*network(p['dec'],jnp.concatenate([z/radius,c[...,None]],-1))
    else:
        correction=network(p['dec'],jnp.concatenate([z,c[...,None]],-1))
    y = z@p['basis'].T+correction
    return y.at[...,0].set(0.)


def normalize(coef):
    mean = coef[...,0]
    cc = coef.at[...,0].set(0.)
    scale = jnp.sqrt(jnp.sum(cc*cc,axis=-1)+1e-24)
    return cc/scale[...,None], mean, scale


def augment(coef, key):
    """Exact orthogonal square symmetries in the polynomial basis."""
    q = int(np.sqrt(coef.shape[-1]))
    cc = coef.reshape((-1,q,q))
    keys = jax.random.split(key,3)
    draw = lambda k: jax.random.bernoulli(k,.5,(len(cc),1,1))
    parity = (-1.)**jnp.arange(q)
    cc = jnp.where(draw(keys[0]),-cc.transpose(0,2,1),cc)
    cc = jnp.where(draw(keys[1]),-cc*parity[None,:,None],cc)
    cc = jnp.where(draw(keys[2]),-cc*parity[None,None,:],cc)
    return cc.reshape(coef.shape)


def autoencoder_loss(p,x,c,key,direction=None,rate_weight=0.,homogeneous=False,base_p=0):
    """State loss, optionally with the physical normalized-rate directional derivative.

    Matching the derivative of decode(encode(x)) forces the decoder tangent to
    contain physical rates. It uses independent generated flows only. Square
    symmetries transform the state and its rate together.
    """
    x=augment(x,key)
    z=encode(p,x,c)
    def high(z):
        y=decode(p,z,c,homogeneous)
        if base_p:
            q=int(np.sqrt(y.shape[-1]));base=jnp.asarray([i*q+j for i in range(base_p+1) for j in range(base_p+1)])
            y=y.at[...,base].set(0.)
        return y
    rec=high(z)
    loss=jnp.mean(jnp.sum((rec-x)**2,axis=1))+1e-7*jnp.mean(z*z)
    if rate_weight:
        d=augment(direction,key)
        _,dr=jax.jvp(lambda v:high(encode(p,v,c)),(x,),(d,))
        loss+=rate_weight*jnp.mean(jnp.sum((dr-d)**2,axis=1))
    return loss


def fitting_functions(params, k, iters=8, base_p=0, homogeneous=False,normalize_base=False,fused_solve=True):
    """Conservative nonlinear L2 projection; previous latents can warm-start.

    Polynomial base coefficients are explicit. Standard leaves fit scale with
    the latent; homogeneous leaves carry amplitude in their latent vector.
    Every LM step accepts only a reduced residual.
    """
    p = jax.tree_util.tree_map(jnp.asarray,params)
    q=int(np.sqrt(p['basis'].shape[0]))
    base=jnp.asarray([i*q+j for i in range(base_p+1) for j in range(base_p+1)])
    def high(z,c):return decode(p,z,c,homogeneous).at[...,base].set(0.)
    def f(t,c):
        return high(t,c) if homogeneous else t[-1]*high(t[:k],c)
    def fit1(coef,c,previous,use_previous):
        y,mean,scale = normalize(coef.at[base].set(0.) if normalize_base else coef)
        # Initialize with the original full-profile encoder. Polynomial low
        # moments, when requested, are then independent physical coordinates.
        z = encode(p,y,c)
        y=y.at[base].set(0.)
        guess = z if homogeneous else jnp.concatenate([z,jnp.ones(1)])
        prev = previous[:k]/scale if homogeneous else jnp.concatenate([previous[:k],(previous[-1]/scale)[None]])
        cost = lambda t: jnp.sum((f(t,c)-y)**2)
        guess = jnp.where(use_previous & (cost(prev)<cost(guess)),prev,guess)
        def body(_, carry):
            t,lam,err = carry
            r = f(t,c)-y
            J = jax.jacfwd(f)(t,c)
            A = J.T@J
            d = jnp.diag(A)
            matrix=A+jnp.diag(lam*(d+1e-10));load=-J.T@r
            step = small_spd_solve(matrix,load) if homogeneous and fused_solve else jnp.linalg.solve(matrix,load)
            trial = t+step
            val = cost(trial)
            ok = jnp.isfinite(val)&(val<err)
            return jnp.where(ok,trial,t),jnp.clip(jnp.where(ok,lam*.3,lam*5),1e-12,1e6),jnp.where(ok,val,err)
        t,_,err = jax.lax.fori_loop(0,iters,body,(guess,jnp.array(1e-3),cost(guess)))
        theta = jnp.concatenate([scale*t,coef[base]]) if homogeneous else jnp.concatenate([t[:k],coef[base],(scale*t[-1])[None]])
        cc = f(t,c)*scale
        return theta,cc.at[base].set(coef[base]),err*scale**2
    fit = jax.jit(jax.vmap(fit1))
    def render1(th,c):
        v=high(th[:,:k],c)
        if not homogeneous:v=th[:,-1,None]*v
        return v.at[:,base].set(th[:,k:k+len(base)])
    render = jax.jit(render1)
    return fit,render


def homogeneous_value_jacobian(p,z,c):
    """Fused exact value/Jacobian of our tanh-approximate GELU radial map.

    This avoids a separate forward-mode trace for each latent. It preserves
    the trained function and the small-radius regularizer exactly.
    """
    k=z.shape[-1];r=jnp.sqrt(jnp.sum(z*z,axis=-1,keepdims=True)+1e-30)
    x=jnp.concatenate([z/r,jnp.asarray(c)[...,None]],axis=-1)
    J=jnp.broadcast_to(jnp.eye(k+1)[:,:k],x.shape[:-1]+(k+1,k))
    for layer in p['dec'][:-1]:
        a=x@layer['w']+layer['b'];J=jnp.einsum('...ik,io->...ok',J,layer['w'])
        t=jnp.tanh(np.sqrt(2/np.pi)*(a+.044715*a**3))
        slope=.5*(1+t)+.5*a*(1-t*t)*np.sqrt(2/np.pi)*(1+3*.044715*a*a)
        x=.5*a*(1+t);J*=slope[...,None]
    f=x@p['dec'][-1]['w']+p['dec'][-1]['b']
    A=jnp.einsum('...ik,io->...ok',J,p['dec'][-1]['w'])
    y=z@p['basis'].T+r*f
    jac=p['basis']+f[..., :,None]*(z/r)[...,None,:]+A-jnp.einsum('...ik,...k->...i',A,z)[..., :,None]*z[...,None,:]/(r*r)[...,None]
    return y.at[...,0].set(0.),jac.at[...,0,:].set(0.)


def small_spd_solve(matrix,load):
    """Fused double-precision LDL elimination for small leaf tangent systems.

    The caller supplies its regularized symmetric positive-definite Gram.
    Static tiny dimensions avoid a batched vendor LU call at every RK stage.
    """
    a=matrix;b=load;k=load.shape[-1];indices=jnp.arange(k)
    for i in range(k):
        column=jnp.where(indices>i,a[..., :,i],0.)
        pivot=a[...,i,i]
        a=a-column[..., :,None]*column[...,None,:]/pivot[...,None,None]
        b=b-column*(b[...,i]/pivot)[...,None]
    x=jnp.zeros_like(b)
    for i in range(k-1,-1,-1):
        x=x.at[...,i].set((b[...,i]-jnp.sum(a[...,i,:]*x,axis=-1))/a[...,i,i])
    return x


def render_batches(render,theta,condition,batch=64):
    """Host reconstruction with one fixed JIT batch signature.

    This preserves the decoder. Dummy rows are discarded before assembly.
    """
    theta=np.asarray(theta);condition=np.broadcast_to(np.asarray(condition),(len(theta),))
    assert len(theta)>0
    values=[]
    for start in range(0,len(theta),batch):
        count=min(batch,len(theta)-start)
        th=np.pad(theta[start:start+count],((0,batch-count),(0,0)))
        cc=np.pad(condition[start:start+count],(0,batch-count))
        values.append(np.asarray(render(jnp.asarray(th),jnp.asarray(cc)))[:count])
    return np.concatenate(values)
