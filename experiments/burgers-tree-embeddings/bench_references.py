"""Benchmark v1 2D references: verified spectral ladders at a fixed viscosity, stored truncated.

--plan "nu:cohorts:Nref:keep;..." e.g. "0.001:dev,train,test:1024:512;0.00025:dev:2048:1024".
Reference = Nref modes at dt <= 1/(8 Nref). Allowance = difference from Nref/2, plus the half-time-step
change at Nref/2, plus the relative size of the coefficients dropped by truncation to `keep` modes.
Classical only; generating sealed-test references scores no method.
"""
import argparse
from common import *
import data, bench_cases as B
from neural.named_references import initial_coefficients, trajectory
from references import relative_difference
from regime_sweep import dt_for, pad


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--plan', required=True)
    ap.add_argument('--limit', type=int); ap.add_argument('--all-times', action='store_true'); ap.add_argument('--smoke', action='store_true'); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    result = dict(meta=meta() if a.smoke else preflight(), status='running', version=B.VERSION, plan=a.plan,
                  cases_sha256=digest(HERE/'bench_cases.py'), named_sha256=digest(HERE/'neural/named_cases.json'),
                  out_idx=B.OUT_IDX, normalization='current-time reference physical L2',
                  sealed='test cohort references are generated but no method is scored on them', rows=[])
    save(out/'result.json', result)
    for item in a.plan.split(';'):
        nu_s, cohorts, nref, keep = item.split(':'); nu = float(nu_s); nref = int(nref); keep = int(keep)
        for name in cohorts.split(','):
            if name.startswith('trainext'):
                import bench_cases_ext as X; full = X.cohort(name)
            else:
                full = B.cohort(name)
            rows = full[:a.limit] if a.limit else full
            for row in rows:
                label = f"{row['case']}_nu{nu:g}"
                b512 = initial_coefficients(row['definition'], 512)
                b0 = lambda n: jnp.asarray(pad(np.asarray(b512), n))
                half = nref//2
                v, sec = timer(lambda: trajectory(nref, dt_for(nref, 8), nu)(b0(nref))); v = np.asarray(v)
                h, _ = timer(lambda: trajectory(half, dt_for(half, 8), nu)(b0(half))); h = np.asarray(h)
                h2, _ = timer(lambda: trajectory(half, dt_for(half, 8)/2, nu)(b0(half))); h2 = np.asarray(h2)
                assert np.isfinite(v).all() and np.isfinite(h).all() and np.isfinite(h2).all(), label
                gap = relative_difference(h, v); temporal = relative_difference(h, h2)
                idx = list(range(11)) if a.all_times else B.OUT_IDX; kept = v[idx][:, :keep-1, :keep-1]
                tail = np.sqrt(np.maximum(0, (v[idx]**2).sum((1, 2))-(kept**2).sum((1, 2)))/(v[idx]**2).sum((1, 2)))
                allowance = float(np.max(gap[1:])+np.max(temporal[1:])+np.max(tail))
                path = out/f'{label}.npz'
                np.savez_compressed(path, coefficients=kept, times=data.TIMES[idx], nu=nu, case=row['case'],
                                    definition_json=json.dumps(row['definition'], sort_keys=True))
                result['rows'].append(dict(label=label, case=row['case'], cohort=name, family=row['family'], nu=nu,
                    definition=row['definition'], reference_N=nref, stored_modes=keep, dt=dt_for(nref, 8), seconds=sec,
                    gap_to_half_resolution=gap, temporal_change_half_dt=temporal, truncation_tail=tail,
                    allowance=allowance, admitted=bool(allowance <= 1e-3), norm=np.sqrt((kept**2).sum((1, 2)))/2,
                    file=path.name, sha256=digest(path), bytes=path.stat().st_size))
                save(out/'result.json', result)
                print('bench reference', label, nref, round(sec, 2), allowance, flush=True)
    result.update(status='complete', all_admitted=all(r['admitted'] for r in result['rows'])); save(out/'result.json', result)


if __name__ == '__main__':
    main()
