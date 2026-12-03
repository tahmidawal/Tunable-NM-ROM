"""Where the decoder solver's time goes: warm milliseconds of one right-hand side and of its parts (local GPU)."""
import json, pickle, time
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import common as C, dsolve as D, model as M

params = pickle.load(open(f'{C.HERE}/out/model_k8.pkl', 'rb')); th3 = np.load(f'{C.HERE}/out/stage1/theta_devB_pulse_L3_main.npy')[3]; th4 = np.load(f'{C.HERE}/out/stage1/theta_devB_pulse_L4_main.npy')[3]; out = []
def ms(f, *a):
    jax.block_until_ready(f(*a)); t = time.perf_counter()
    for _ in range(20): r = f(*a)
    jax.block_until_ready(r); return (time.perf_counter()-t)/20*1e3
for level, th0 in [(3, th3), (4, th4)]:
    for nq in [8, 16, 32]:
        for dt in [jnp.float64, jnp.float32]:
            if level == 4 and nq == 32: continue
            sv = D.Solver(params['dec'], level, nq, dtype=dt); th = jnp.asarray(th0, dt); pd = sv.pd; K = 8; npt = sv.n**2*sv.points_per_leaf
            xi = jnp.asarray(np.random.default_rng(0).random((sv.points_per_leaf, 2)), dt); xv = xi[:nq*nq]; hyp = lambda z: M.hyper(pd, z, sv.c)
            f_h = jax.jit(jax.vmap(lambda t: (hyp(t[:K]), jax.jacfwd(hyp)(t[:K]))))
            def vg1(t):
                H = hyp(t[:K]); dH = jax.jacfwd(hyp)(t[:K])
                def vg(x):
                    gv, (gH, gx) = jax.value_and_grad(lambda HH, y: D.point(pd, HH, y), argnums=(0, 1))(H, x)
                    return gv, gx, sum(jnp.tensordot(a_, b_, a_.ndim) for a_, b_ in zip(gH, dH))
                return jax.vmap(vg)(xi)
            def lap1(t):
                H = hyp(t[:K])
                def lap(x):
                    d2 = lambda v: jax.jvp(lambda a: jax.jvp(lambda y: D.point(pd, H, y), (a,), (v,))[1], (x,), (v,))[1]
                    return d2(jnp.asarray([1., 0.], dt))+d2(jnp.asarray([0., 1.], dt))
                return jax.vmap(lap)(xv)
            A = jnp.asarray(np.random.default_rng(1).random((sv.n**2, 10, 10)))+10*jnp.eye(10); b = jnp.ones((sv.n**2, 10, 1))
            r = dict(level=level, nq=nq, precision='double' if dt == jnp.float64 else 'single', points=npt, rhs_ms=ms(sv.rate, th), hyper_ms=ms(f_h, th), vg_ms=ms(jax.jit(jax.vmap(vg1)), th),
                     lap_ms=ms(jax.jit(jax.vmap(lap1)), th), solve_ms=ms(jax.jit(jnp.linalg.solve), A, b)); out.append(r); print(r, flush=True)
            json.dump(out, open(f'{C.HERE}/out/stage1/profile.json', 'w'), indent=1)
