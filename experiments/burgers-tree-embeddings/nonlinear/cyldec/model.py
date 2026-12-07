"""Shared trained homogeneous decoder in admissible velocity-complement coordinates.

POD skip, encoder and angular nonlinear correction are all fitted from independent
flows. Polynomial conservation constraints live in solenoidal.py. The design
follows the independently retained nsdec2 homogeneous model, adapted to vectors.
"""
import numpy as np
import jax,jax.numpy as jnp
jax.config.update('jax_enable_x64',True)

def dense(key,ni,no,gain=1.):
    return {'w':gain*jax.random.normal(key,(ni,no),dtype=jnp.float64)/np.sqrt(ni),'b':jnp.zeros(no,dtype=jnp.float64)}

def network(layers,x):
    for layer in layers[:-1]:x=jax.nn.gelu(x@layer['w']+layer['b'])
    return x@layers[-1]['w']+layers[-1]['b']

def init(key,basis,width=32):
    D,k=basis.shape;keys=jax.random.split(key,6)
    return dict(basis=jnp.asarray(basis),enc=[dense(keys[0],D+1,width),dense(keys[1],width,width),dense(keys[2],width,k,.01)],
                dec=[dense(keys[3],k+1,width),dense(keys[4],width,width),dense(keys[5],width,D,.01)])

def feature(level):return (jnp.asarray(level)-2)/2

def encode(params,x,c):
    radius=jnp.sqrt(jnp.sum(x*x,axis=-1,keepdims=True)+1e-30);shape=x/radius
    return radius*(shape@params['basis']+network(params['enc'],jnp.concatenate([shape,c[...,None]],-1)))

def decode(params,z,c):
    radius=jnp.sqrt(jnp.sum(z*z,axis=-1,keepdims=True)+1e-30)
    return z@params['basis'].T+radius*network(params['dec'],jnp.concatenate([z/radius,c[...,None]],-1))

def value_jacobian(params,z,c):
    """Fused exact derivative, with the same GELU and radius regularizer."""
    k=z.shape[-1];r=jnp.sqrt(jnp.sum(z*z,axis=-1,keepdims=True)+1e-30)
    x=jnp.concatenate([z/r,c[...,None]],-1)
    J=jnp.broadcast_to(jnp.eye(k+1)[:,:k],x.shape[:-1]+(k+1,k))
    for layer in params['dec'][:-1]:
        a=x@layer['w']+layer['b'];J=jnp.einsum('...ik,io->...ok',J,layer['w'])
        t=jnp.tanh(np.sqrt(2/np.pi)*(a+.044715*a**3))
        slope=.5*(1+t)+.5*a*(1-t*t)*np.sqrt(2/np.pi)*(1+3*.044715*a*a)
        x=.5*a*(1+t);J*=slope[...,None]
    f=x@params['dec'][-1]['w']+params['dec'][-1]['b'];A=jnp.einsum('...ik,io->...ok',J,params['dec'][-1]['w'])
    y=z@params['basis'].T+r*f
    jac=params['basis']+f[...,:,None]*(z/r)[...,None,:]+A-jnp.einsum('...ik,...k->...i',A,z)[...,:,None]*z[...,None,:]/(r*r)[...,None]
    return y,jac

def loss(params,x,c):
    prediction=decode(params,encode(params,x,c),c)
    return jnp.mean(jnp.sum((prediction-x)**2,axis=-1))

def fit(params,x,level):
    """One encoder pass, no iterative nonlinear fit."""
    c=feature(level);z=encode(params,x,c);rec=decode(params,z,c)
    return z,rec,jnp.sum((rec-x)**2,axis=-1)

def tangent_project(params,z,level,load,damping=1e-10):
    _,J=value_jacobian(params,z,feature(level));gram=jnp.einsum('...ik,...il->...kl',J,J)
    diag=jnp.diagonal(gram,axis1=-2,axis2=-1)
    rhs=jnp.einsum('...ik,...i->...k',J,load)
    return jnp.linalg.solve(gram+damping*(diag[...,None,:]+1e-12)*jnp.eye(z.shape[-1]),rhs[...,None])[...,0]
