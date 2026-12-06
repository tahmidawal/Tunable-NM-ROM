"""Burgers M_rule: smallest multiple of 4 such that every ordered bank function (R'=512) has at least
`rule` of its physical (mass) energy in the first M sine tests. Bank-only; no solution data."""
import os, sys, pickle, json, numpy as np
os.environ.setdefault('JAX_ENABLE_X64', 'true')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '../burgers'))
import jax; jax.config.update('jax_enable_x64', True); import jax.numpy as jnp
import core as C; from core import e; import sep_common as sc
rule, n, Mmax = float(sys.argv[1]), 256, 48000
ck = pickle.load(open(os.path.join(HERE, '../burgers/inputs/frozen.pkl'), 'rb')); p = jax.tree_util.tree_map(jnp.asarray, ck['params'])
T = np.load(os.path.join(HERE, '../burgers/inputs/rotation_R512.npz'))['T']
xy = e.coords(n); f = jax.jit(lambda p, x, t: sc.features(p, x) @ t)
G = jnp.concatenate([f(p, jnp.asarray(xy[i:i + 2048]), jnp.asarray(T)) for i in range(0, len(xy), 2048)])
norm2 = np.asarray(jnp.sum(G ** 2, axis=0)) / n ** 2
modes, lam = C.mode_order(n, Mmax)
A = np.concatenate([np.asarray(C.project(G[:, j:j + 64], jnp.asarray(modes), n)) for j in range(0, 512, 64)], axis=1)
cap = np.cumsum(A ** 2, axis=0) / norm2
def m_for(rule):
    first = int(np.nonzero(np.all(cap >= rule, axis=1))[0][0]) + 1
    return int(4 * np.ceil(first / 4))
if len(sys.argv) > 2:   # threshold sweep: write burgers_m_rule_sweep.json, leave the frozen file alone
    out = {str(r): m_for(r) for r in map(float, sys.argv[1:])}
    print(json.dumps(out)); json.dump(out, open(os.path.join(HERE, 'burgers_m_rule_sweep.json'), 'w'), indent=1)
else:
    m = m_for(rule)
    out = dict(rule=rule, M_rule=m, min_energy_at_M_rule=float(cap[m - 1].min()), min_energy_at_8192=float(cap[8191].min()))
    print(json.dumps(out)); json.dump(out, open(os.path.join(HERE, 'burgers_m_rule.json'), 'w'), indent=1)
