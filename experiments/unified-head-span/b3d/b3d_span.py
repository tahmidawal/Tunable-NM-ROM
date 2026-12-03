"""Item 7 (Burgers 3D): the energy-rule span on the paper's 3D Burgers bank (model M2, R'=512).

Both arms use the burgers3d-span query with rule 'exact' (the reference solver's sign-upwind advection at
every interior node, projected with the 3D DST; exact Jacobian), so no tensor is stored:
  span_paperM   tested against the paper's M = complete_M(n, 4 R') tests
  span_rule     tested against M_rule = smallest shell-completed M at which every bank column has >= rule
                of its discrete L2 energy in the first M sine tests
Errors as the paper (rel_errors over the six output times, normalised by the reference at t=0; worst over
all six including t=0, and over the five evolved times). Times: warm full queries (projection + solve +
decode), same implementation for both arms; the 'exact' rule is a grid-sized accuracy instrument, not the
paper's fast online rule, so times are a relative check only.
"""
from __future__ import annotations
import argparse, json, os, pickle, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'burgers3d-span'))
import numpy as np
import common as C
jax, jnp = C.jax, C.jnp


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); cfg = json.loads(a.config.read_text())
    assert jax.default_backend() == 'gpu' and os.environ['JAX_DEFAULT_MATMUL_PRECISION'] == 'highest'
    assert cfg['cohort_seed'] not in (923901, 923701), 'sealed held-out / training seed'
    a.out.mkdir(parents=True, exist_ok=False); t0 = time.perf_counter()
    rep = dict(schema='b3d-span-v1', config=cfg, source_commit=os.environ.get('SOURCE_COMMIT'), job_id=os.environ.get('SLURM_JOB_ID'),
               gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader'], text=True).strip(), cases=[])
    save = lambda: (rep.__setitem__('elapsed', time.perf_counter() - t0), C.dump(a.out / 'summary.json', rep))
    n, Rp = cfg['mesh'], cfg['width']
    b = pickle.loads((HERE / 'inputs/model_M2/bank.pkl').read_bytes())
    params = jax.tree_util.tree_map(jnp.asarray, b['params']); T = np.asarray(b['rotation'])
    order, lam_all = C.mode_order(n)
    ni = n - 2; total = ni ** 3
    m_cap = min(total, cfg['M_cap'])
    mesh = C.build_mesh(n, params, T, None, None, cfg['ladder'], lambda R: m_cap, build_tensor=False, build_eq=False, log=print)
    A = np.asarray(mesh['A'][:, :Rp]); G = mesh['G'][:, :Rp]
    norm2 = np.asarray(jnp.sum(G ** 2, axis=0))
    cap = np.cumsum(A ** 2, axis=0) / norm2[None]
    ok = np.nonzero(np.all(cap >= cfg['energy_rule'], axis=1))[0]
    if not ok.size:
        raise RuntimeError(f'rule not reached within M_cap={m_cap}: min capture {cap[-1].min():.4f}')
    m_rule = C.complete_M(n, int(ok[0]) + 1, order, lam_all)
    m_paper = C.complete_M(n, 4 * Rp, order, lam_all)
    rep['energy'] = dict(M_paper=m_paper, M_rule=m_rule, min_capture_paper=float(cap[m_paper - 1].min()),
                         median_capture_paper=float(np.median(cap[m_paper - 1])), min_capture_rule=float(cap[m_rule - 1].min()))
    print('energy', rep['energy'], flush=True); save()
    arms = {}
    for tag, M in (('span_paperM', m_paper), ('span_rule', m_rule)):
        data = C.arm_data(mesh, 'span', 'exact', Rp, M)
        q, _ = C.make_query(n, 'span', 'exact', Rp, M, gtol=cfg['gtol'], kxyz=mesh['kxyz'])
        arms[tag] = (q, data, M)
    del A, cap
    fom = C.make_fom(n, C.DT, cfg['ref_ntol'], cfg['ref_ltol'])
    tab = C.table(cfg['cohort_seed'], cfg['cohort_count'])
    for j in cfg['cases']:
        u0 = jnp.asarray(C.initial_interior(n, tab, j)); nu = float(tab['nu'][j])
        ref, it, rn = fom(u0, nu)
        ref = np.asarray(ref)
        case = dict(index=j, nu=nu, reference_newton_max=int(np.max(np.asarray(it))), reference_residual_max=float(np.max(np.asarray(rn))), arms={})
        for tag, (q, data, M) in arms.items():
            out = q(u0, nu, data, {}); C.block(out)
            times = []
            for _ in range(cfg['reps']):
                tt = time.perf_counter(); out = q(u0, nu, data, {}); C.block(out); times.append(time.perf_counter() - tt)
            fields, internal, its, reason, gn, rnorm, rej, ic = (np.asarray(x) for x in out)
            e = C.rel_errors(fields, ref)
            case['arms'][tag] = dict(M=M, errors=e.tolist(), max_error=float(e.max()), evolved_max_error=float(e[1:].max()),
                                     seconds=float(np.median(times)), iterations=int(its.sum()),
                                     reasons={str(int(k)): int(np.sum(reason == k)) for k in np.unique(reason)},
                                     max_gradient=float(np.max(gn)))
            print(f"case {j} {tag} M={M} err={e.max():.4e} evolved={e[1:].max():.4e} t={np.median(times):.2f}s reasons={case['arms'][tag]['reasons']}", flush=True)
        rep['cases'].append(case); save()
    rep['complete'] = True; save(); print('done', flush=True)


if __name__ == '__main__':
    main()
