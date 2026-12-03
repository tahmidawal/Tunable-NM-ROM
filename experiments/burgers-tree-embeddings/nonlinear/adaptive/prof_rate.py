"""Where one right-hand side goes, on this job's GPU: python prof_rate.py --out DIR -> DIR/prof_rate.json (milliseconds, warm, mean of 200 calls).
Uniform level-3 tree (64 leaves) with nd decoder leaves; pieces: network evaluation only, traces (network + polynomial tables + neighbour gather), full rate; and
the adaptive polynomial tree's right-hand side on 64 and 256 leaves for scale."""
import sys, os, json, time, pickle, argparse
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import atsolve as A
from atsolve import C, T, dg
from atree import solver as S
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--model', default=''); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
params = pickle.load(open(f'{C.HERE}/out/model_k8.pkl', 'rb')); rows = []; gpu = os.popen('nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null').read().strip()
def bench(f, *x, n=200):
    jax.block_until_ready(f(*x)); t = time.perf_counter()
    for _ in range(n): o = f(*x)
    jax.block_until_ready(o); return (time.perf_counter()-t)/n*1e3
models = {'k8': params}
for nm in ('h64L', 'h64', 'h32'):
    p = f'{HERE}/out/student_{nm}.pkl'
    if os.path.exists(p): models[nm] = pickle.load(open(p, 'rb'))
for mname, kw in [('k8', dict()), ('k8', dict(lin='gj')), ('k8', dict(face_mode='interp')), ('k8', dict(face_mode='interp', lin='gj')), ('k8', dict(face_mode='interp', lin='gj', nsub=64, sub_mode='gappylap', sub_sel='fixed')),
                  ('k8', dict(face_mode='interp', lin='gj', nsub=100, sub_mode='colloc')), ('k8', dict(face_mode='interp', lin='gj', f32=False)), ('k8', dict(face_mode='interp', jz='fwd'))]+[(n_, dict(face_mode='interp', lin='gj')) for n_ in models if n_ != 'k8']:
    ad = A.Adaptive(models[mname], **kw)
    for nd in (4, 16, 32):
        lev, idx = T.uniform(3, 2); st = ad.new_state(lev, idx, np.random.default_rng(1).normal(size=(64, 4, 4))*.01); d = np.arange(nd)*2; st['isd'][d] = True; st['th'][d, :8] = np.random.default_rng(2).normal(size=(nd, 8))
        th, Cp, m, act, key = ad.pack(st); r = dict(gpu=gpu, model=mname, options=kw, decoder_leaves=nd, padded=key[1], network_ms=bench(ad._decoder, th, m), traces_ms=bench(ad._traces, th, Cp, m), rate_ms=bench(ad.rate, th, Cp, m))
        decf, leaff, ai, tab, act, key = ad.pack_fast(st); t0 = time.perf_counter()
        jax.block_until_ready(ad.step_sense(decf, leaff, ai, tab, 1e-6, 5)); t0 = time.perf_counter()
        for _ in range(20): o = ad.step_sense(decf, leaff, ai, tab, 1e-6, 5); np.asarray(o[2])
        r['chunk_of_5_steps_with_sensing_ms'] = (time.perf_counter()-t0)/20*1e3; rows.append(r); print(r, flush=True); json.dump(rows, open(f'{a.out}/prof_rate.json', 'w'), indent=1)
for p in (3, 2):
    sv = S.burgers(2, p, 1e-3)
    for l in (3, 4):
        lev, idx = T.uniform(l, 2); mesh = sv.mesh(lev, idx); U = jnp.asarray(np.random.default_rng(0).normal(size=(mesh.Lp, 1, p+1, p+1))*.01)
        r = dict(gpu=gpu, model=f'polynomial tree p{p}', leaves=len(lev), rate_ms=bench(sv.rhs, U, mesh.invh, mesh.geo, mesh.chi)); jax.block_until_ready(sv.advance(U, mesh.invh, mesh.geo, mesh.chi, 1e-6, 16)); t0 = time.perf_counter()
        for _ in range(20): np.asarray(sv.advance(U, mesh.invh, mesh.geo, mesh.chi, 1e-6, 16))
        r['chunk_of_16_steps_ms'] = (time.perf_counter()-t0)/20*1e3; rows.append(r); print(r, flush=True); json.dump(rows, open(f'{a.out}/prof_rate.json', 'w'), indent=1)
