"""NS adaptation of conv-complexity/selfconv.py. Reload each trajectory and
evaluate it in Fourier space independently of the physical-space query.
"""
from functools import partial
import hashlib
import numpy as np
import jax, jax.numpy as j


def halving_pairs(dts):
    s = sorted(dts, reverse=True)
    return [(a,b) for a,b in zip(s,s[1:]) if abs(a/b-2.) < 1e-9]


def distance(a,b,norm):
    assert a.shape == b.shape and len(a) > 1
    x = j.linalg.norm((a-b).reshape(len(a),-1),axis=1)/norm
    return np.asarray(x)


def gap(a,b,norm):
    return float(distance(a,b,norm)[1:].max())


def spectral_basis(G,n):
    return j.fft.fftn(G.T.reshape(-1,3,n,n,n),axes=(-3,-2,-1),norm="forward")


@partial(jax.jit,static_argnums=(3,))
def independent(Ghat, w, c, size):
    n = Ghat.shape[-1]
    lim = min(n,size)//2
    k = j.arange(1-lim,lim)
    def frame(x):
        a,s = x
        h = j.tensordot(a[:-3],Ghat,axes=1)
        # Evaluate the retained spectrum in increasing signed-frequency order.
        for axis in (1,2,3):
            h = j.take(h,k % n,axis=axis)
        phase = j.exp(-2j*j.pi*(s[:,None]*k[None,:]))
        h = h * phase[0,:,None,None] * phase[1,None,:,None] * phase[2,None,None,:]
        lo = size//2-lim+1
        z = j.pad(h, ((0,0),)+((lo,lo-1),)*3)
        return j.fft.ifftn(j.fft.ifftshift(z,axes=(1,2,3)),axes=(1,2,3),norm="forward").real
    return jax.lax.map(frame,(w,c))


def second_score(a,b,initial):
    # Use a different reduction and recompute the denominator.
    norm2 = j.vdot(initial,initial).real
    return np.asarray(j.sqrt(j.sum(j.square(a-b),axis=(1,2,3,4))/norm2))


def full_score(pred,truth):
    score = distance(pred,truth,j.linalg.norm(truth[0]))
    check = second_score(pred,truth,truth[0])
    err = float(np.max(np.abs(score-check)))
    assert err <= 1e-9, err
    return dict(errors=score.tolist(),e=float(score[1:].max()),replay=err)


def witness(path, states, fields, Ghat, ref, stride, neg=None):
    """The primary score is evaluated on the actual invocation's fields."""
    initial = ref[0]
    score = distance(fields,ref,j.linalg.norm(initial))
    w,c,info = map(np.asarray,states)
    np.savez(path,w=w,centers=c,info=info)
    with np.load(path) as z:
        # Reconstruct the accumulated shift from increments, independent of scan.
        cent = (z["centers"][0]+np.cumsum(z["w"][:,-3:],axis=0)) % 1
        assert np.max(np.abs(np.exp(2j*np.pi*cent)-np.exp(2j*np.pi*z["centers"]))) < 1e-10
        rebuilt = independent(Ghat,j.asarray(z["w"][::stride]),j.asarray(cent[::stride]),ref.shape[-1])
    check = second_score(rebuilt,ref,initial)
    worst = float(np.max(np.abs(score-check)))
    field_gap = float(distance(rebuilt,fields,j.linalg.norm(initial)).max())
    assert max(worst,field_gap) <= 1e-9, (path,worst,field_gap)
    out = dict(e=float(score[1:].max()),errors=score.tolist(),recheck=check.tolist(),
               replay=worst,field_gap=field_gap,file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if neg is not None:
        with np.load(neg) as z:
            other = independent(Ghat,j.asarray(z["w"][::stride]),j.asarray(z["centers"][::stride]),ref.shape[-1])
        shifted = j.roll(rebuilt[1:],1,axis=0)
        out["negative"] = [float(np.max(np.abs(second_score(x,ref[1:],initial)-score[1:])))
                           for x in (other[1:],shifted)]
        assert min(out["negative"]) > 1e-9
    return out, rebuilt


def comparator_score(pred, truth):
    """A1. Preserve the comparison even if the absolute norm check fails."""
    score = distance(pred,truth,j.linalg.norm(truth[0]))
    check = second_score(pred,truth,truth[0])
    if not (np.isfinite(score).all() and np.isfinite(check).all()):
        return dict(e=None,failed="nonfinite")
    err = float(np.max(np.abs(score-check)))
    result = dict(errors=score.tolist(),e=float(score[1:].max()),replay=err,recheck=check.tolist())
    if err>1e-9:
        result["failed"]="score"
    return result
