"""A2. E3 LM with only the near-stationary cost band changed."""
from engine import jax, j as jnp
from ns_query import stationarity
def make_lm(evaluate, budget, roundoff_repair):
    """Return solution and [reason,gradient,cost,iterations,accepted,roundoff].

    Reasons: 1 stationarity, 2 stagnation, 3 nonfinite, 4 iteration budget.
    A tiny step or cost-only improvement never certifies convergence.
    """
    def solve(x0, arguments, gtol):
        res, jac = evaluate(x0, *arguments)
        cost = .5*jnp.dot(res, res)
        gradient = stationarity(res, jac)
        finite = jnp.isfinite(cost+gradient) & jnp.all(jnp.isfinite(jac))
        reason = jnp.where(~finite, 3, jnp.where(gradient <= gtol, 1, 0))

        def body(carry):
            x, res, jac, cost, gradient, damping, count, accepted, repaired, reason = carry
            scales = jnp.maximum(jnp.linalg.norm(jac, axis=0), 1e-30)
            normalized = jac / scales
            matrix = normalized.T @ normalized + damping*jnp.eye(jac.shape[1])
            delta = jnp.linalg.solve(matrix, -normalized.T @ res) / scales
            candidate = x + delta
            tr, tj = evaluate(candidate, *arguments)
            trial_cost = .5*jnp.dot(tr, tr)
            trial_gradient = stationarity(tr, tj)
            trial_finite = (jnp.isfinite(trial_cost+trial_gradient)
                            & jnp.all(jnp.isfinite(tj)) & jnp.all(jnp.isfinite(delta)))
            band = 1e-7*jnp.maximum(cost, trial_cost)
            tiny_repair = (roundoff_repair & (gradient <= 1e-5)
                          & (trial_cost <= cost+band) & (trial_gradient <= .5*gradient)
                          & (jnp.linalg.norm(delta) <= 1e-6*(1+jnp.linalg.norm(x))))
            accept = trial_finite & ((trial_cost < cost) | tiny_repair)
            repair_used = accept & (trial_cost >= cost)
            x = jnp.where(accept, candidate, x)
            res = jnp.where(accept, tr, res)
            jac = jnp.where(accept, tj, jac)
            cost = jnp.where(accept, trial_cost, cost)
            gradient = jnp.where(accept, trial_gradient, gradient)
            damping = jnp.where(accept, jnp.maximum(damping/3, 1e-14),
                                jnp.minimum(damping*10, 1e18))
            tiny = jnp.linalg.norm(delta) <= 1e-15*(1+jnp.linalg.norm(x))
            reason = jnp.where(gradient <= gtol, 1,
                               jnp.where(tiny | (damping >= 1e18), 2, 0))
            reason = jnp.where(jnp.isfinite(cost+gradient), reason, 3)
            return (x, res, jac, cost, gradient, damping, count+1,
                    accepted+accept, repaired+repair_used, reason)

        state = jax.lax.while_loop(lambda s: (s[6] < budget) & (s[9] == 0), body,
            (x0, res, jac, cost, gradient, jnp.float64(1e-4), jnp.int32(0),
             jnp.int32(0), jnp.int32(0), reason))
        x, _, _, cost, gradient, _, count, accepted, repaired, reason = state
        reason = jnp.where(reason == 0, 4, reason)
        return x, jnp.array([reason, gradient, cost, count, accepted, repaired])
    return solve


