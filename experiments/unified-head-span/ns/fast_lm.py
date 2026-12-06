"""Compiled (device-resident) port of legacy_phase.solve and of unified_ns.rollout for fixed-E arms.

Same LM as the host version: diagonally column-scaled Levenberg-Marquardt, initial damping 1e-4,
strict-decrease acceptance plus the same round-off acceptance rule, damping /3 on accept and x10 on
reject, column-normalised stationarity, stagnation at a representable step or damping >= 1e18.
Reasons: 1 stationarity, 2 stagnation, 3 non-finite, 4 budget. Used only to time head and span on
an equal, compiled footing; the in-job identity with the host rollout is the control.
"""
import jax
import jax.numpy as jnp

EPS = jnp.finfo(jnp.float64).eps


def _stat(res, jac):
    den = jnp.maximum(jnp.linalg.norm(jac, axis=0), 1e-30) * jnp.maximum(jnp.linalg.norm(res), 1e-30)
    return jnp.max(jnp.abs(jac.T @ res) / den)


def _direction(res, jac, damping):
    scales = jnp.maximum(jnp.linalg.norm(jac, axis=0), 1e-30)
    js = jac / scales
    mat = js.T @ js + damping * jnp.eye(jac.shape[1])
    return jnp.linalg.solve(mat, -js.T @ res) / scales


def lm(evaluate, x0, gtol, budget):
    res, jac = evaluate(x0)
    cost = .5 * res @ res

    def cond(s):
        return s['go']

    def body(s):
        x, res, jac, cost, damping, it = s['x'], s['res'], s['jac'], s['cost'], s['damping'], s['it']
        gn = _stat(res, jac)
        step = _direction(res, jac, damping)
        xt = x + step
        rt, jt = evaluate(xt)
        trial = .5 * rt @ rt
        fin = jnp.isfinite(trial) & jnp.all(jnp.isfinite(rt)) & jnp.all(jnp.isfinite(jt))
        tgn = jnp.where(fin, _stat(rt, jt), jnp.inf)
        band = 1024 * EPS * jnp.maximum(jnp.maximum(cost, jnp.where(jnp.isfinite(trial), trial, cost)), 1e-300)
        sn = jnp.linalg.norm(step)
        round_acc = fin & jnp.isfinite(tgn) & (gn <= 1e-5) & (trial <= cost + band) & (tgn <= .5 * gn) & (sn <= 1e-6 * (1 + jnp.linalg.norm(x)))
        acc = (fin & jnp.isfinite(tgn) & (trial < cost)) | round_acc
        x = jnp.where(acc, xt, x); res = jnp.where(acc, rt, res); jac = jnp.where(acc, jt, jac); cost = jnp.where(acc, trial, cost)
        damping = jnp.where(acc, jnp.maximum(damping / 3., 1e-14), jnp.minimum(damping * 10., 1e18))
        stagn = (sn <= 1e-15 * (1 + jnp.linalg.norm(x))) | (damping >= 1e18)
        it = it + 1
        gnew = _stat(res, jac)
        nonfin = ~jnp.isfinite(cost + gnew) | ~jnp.all(jnp.isfinite(jac))
        reason = jnp.where(gnew <= gtol, 1, jnp.where(nonfin, 3, jnp.where(stagn, 2, jnp.where(it >= budget, 4, 0))))
        return dict(x=x, res=res, jac=jac, cost=cost, damping=damping, it=it, reason=reason, go=reason == 0)

    g0 = _stat(res, jac)
    r0 = jnp.where(g0 <= gtol, 1, 0)
    s = jax.lax.while_loop(cond, body, dict(x=x0, res=res, jac=jac, cost=cost, damping=jnp.float64(1e-4),
                                            it=jnp.int32(0), reason=r0, go=r0 == 0))
    return s['x'], jnp.array([s['it'], s['reason'], _stat(s['res'], s['jac'])], dtype=jnp.float64)


def make_rollout(ev, k, p, use_head, head_apply, steps, budget):
    """ev(w, prev, ops, hp, E, pen) -> (res, jac); returns jitted rollout(w0, ops, hp, E, pen, gtol)."""
    kk = k if use_head else 0

    def coeff(w, hp, E):
        a = E @ w[kk:kk + p]
        return a + head_apply(hp, w[:k]) if use_head else a

    @jax.jit
    def run(w0, ops, hp, E, pen, gtol):
        def step(carry, _):
            w, old = carry
            prev = coeff(w, hp, E)
            guess = w + (w - old)
            new, st = lm(lambda x: ev(x, prev, ops, hp, E, pen), guess, gtol, budget)
            return (new, w), (new, coeff(new, hp, E), st)
        _, (ws, cs, st) = jax.lax.scan(step, (w0, w0), None, length=steps)
        return (jnp.concatenate((w0[None], ws)), jnp.concatenate((coeff(w0, hp, E)[None], cs)), st)
    return run
