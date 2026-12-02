"""Discretization checks on non-uniform trees: exact transfer, conservation, convergence order, stability constants."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from atree import tree as T, dg, solver as S


def random_tree(d, periodic, seed=1, lmax=4, passes=2):
    lev, idx = T.uniform(2, d); rng = np.random.default_rng(seed)
    for _ in range(passes):
        lev, idx, _, _ = T.regrid(lev, idx, (rng.random(len(lev)) < .3) & (lev < lmax), np.zeros(len(lev), bool), periodic)
    return lev, idx


def test_refinement_keeps_the_field_and_coarsening_keeps_the_integral():
    for d in (2, 3):
        ref = dg.Ref(3); lev, idx = random_tree(d, False); rng = np.random.default_rng(0)
        C = rng.standard_normal((len(lev), 1)+(4,)*d); n = 32; before = dg.to_grid(ref, d, lev, idx, C, n)
        l2, i2, kind, src = T.regrid(lev, idx, rng.random(len(lev)) < .4, np.zeros(len(lev), bool)); C2 = dg.transfer(ref, d, C, kind, src, i2)
        assert np.abs(dg.to_grid(ref, d, l2, i2, C2, n)-before).max() < 1e-11                      # children reproduce the parent exactly
        l3, i3, kind, src = T.regrid(l2, i2, np.zeros(len(l2), bool), np.ones(len(l2), bool)); C3 = dg.transfer(ref, d, C2, kind, src, i3)
        assert len(l3) < len(l2) and abs(dg.integral(ref, d, l3, C3)-dg.integral(ref, d, l2, C2)) < 1e-12


def test_periodic_advection_conserves_the_integral():
    for d in (2, 3):
        ref = dg.Ref(2); lev, idx = random_tree(d, True); mesh = dg.Mesh(ref, lev, idx, d, True)
        sv = S.burgers(d, 2, 1e-3, periodic=True); rng = np.random.default_rng(0)
        U = jnp.zeros((mesh.Lp, 1)+(3,)*d).at[:len(lev)].set(jnp.asarray(.1*rng.standard_normal((len(lev), 1)+(3,)*d)))
        R = np.asarray(sv.rhs(U, mesh.invh, mesh.geo, mesh.chi))[:len(lev)]
        assert abs(dg.integral(ref, d, lev, R)) < 1e-11


def test_convergence_order_on_a_smooth_solution():
    """2D heat equation with zero walls: u = exp(-2 nu pi^2 t) sin(pi x) sin(pi y); error should fall like h^(p+1)."""
    nu = .05; errs = []
    for level in (2, 3):
        sv = S.Solver(2, 3, nu, lambda u: jnp.stack([0*u, 0*u]), lambda u, k: 0*u[:, 0], lambda umax: 0., lmax=level, lmin=level)
        fn = lambda pts: (np.sin(np.pi*pts[:, 0])*np.sin(np.pi*pts[:, 1]))[None]
        saved, _ = sv.run(fn, [.05], adapt=False); lev, idx, C = saved[.05]; n = 64; x = (np.arange(n)+.5)/n
        exact = np.exp(-2*nu*np.pi**2*.05)*np.outer(np.sin(np.pi*x), np.sin(np.pi*x)); errs.append(np.abs(dg.to_grid(sv.ref, 2, lev, idx, C, n)-exact).max())
    assert errs[1] < 2e-5 and np.log2(errs[0]/errs[1]) > 3.3, errs


def test_time_step_constants():
    """The largest eigenvalues used in Solver.timestep bound the measured ones on a non-uniform tree."""
    for d, p in ((2, 3), (2, 5), (3, 2)):
        lev, idx = random_tree(d, False); ref = dg.Ref(p); mesh = dg.Mesh(ref, lev, idx, d); rng = np.random.default_rng(1); lam = {}
        for name, nu, a in (('adv', 0., 1.), ('diff', 1., 0.)):
            rhs, _ = dg.make_rhs(ref, d, 1, lambda u: jnp.stack([a*u]*d), lambda u, k: a*jnp.ones_like(u[:, 0]), nu)
            U = jnp.asarray(rng.standard_normal((mesh.Lp, 1)+(p+1,)*d)).at[len(lev):].set(0.)
            for _ in range(300):
                V = rhs(U, mesh.invh, mesh.geo, mesh.chi); lam[name] = float(jnp.linalg.norm(V)/jnp.linalg.norm(U)); U = V/jnp.linalg.norm(V)
        assert lam['adv'] <= 1.2*(p+1)**2*d/mesh.hmin and lam['diff'] <= 2.1*d*(p+1)**4/mesh.hmin**2, (d, p, lam)


if __name__ == '__main__':
    for f in (test_refinement_keeps_the_field_and_coarsening_keeps_the_integral, test_periodic_advection_conserves_the_integral, test_convergence_order_on_a_smooth_solution, test_time_step_constants):
        f(); print('ok', f.__name__)
