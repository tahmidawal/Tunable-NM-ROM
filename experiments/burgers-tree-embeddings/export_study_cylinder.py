"""Condense the 2026-11-06 cylinder study (finite-element reference and reduced models) into one JSON for the released repository."""
import json, subprocess
from pathlib import Path
H = Path(__file__).resolve().parent; SRC = Path('/home/tahmid/Dev/Tunable-NM-ROM-Claude/reports/2026-11-06-cylinder-unsteady/report-numbers.json')
NAME = dict(pod_r8='POD-Galerkin, rank 8', pod_r16='POD-Galerkin, rank 16', pod_r24='POD-Galerkin, rank 24', frozen_bank_r4='Neural bank from the steady campaign (4 modes)', bank_r16='Neural bank retrained on shedding data (16 modes)')


def main():
    d = json.loads(SRC.read_text()); t = d['timing_summary']; out = dict(
        description='DFG 2D-2 cylinder, study of 2026-11-06 (reports/2026-11-06-cylinder-unsteady in Tunable-NM-ROM-Claude). Finite-element reference: curved P4/P3 Taylor-Hood, BDF2. '
                    'Reduced models: trained on finite-element runs at Reynolds 90, 100, 110; scored on the development case Reynolds 95 against the finite-element solution over 1.7 time units. Not re-run from this repository.',
        source_sha256=subprocess.check_output(['sha256sum', str(SRC)], text=True).split()[0],
        finite_element=dict(seconds_warm=t['fe_warm_median_s'], horizon=1.7, re100_vs_featflow={k: dict(ours=v['ours'], reference=v['featflow_finest'], error=v['error'], kind=v['kind']) for k, v in d['R1d'].items() if 'featflow_finest' in v}), reduced_models=[])
    for k, a in d['dev']['arms'].items():
        out['reduced_models'].append(dict(name=NAME.get(k, k), key=k, unknowns=a.get('total_unknowns'), seconds_warm=t['rom'].get(k, {}).get('warm_median_s'), cycle_errors=a.get('cycle_errors'), velocity_error_max=(a.get('e_u') or {}).get('max'), status=a.get('status', 'ok')))
    p = H/'release/adaptive-patch-tree/results/study/cylinder_study.json'; p.write_text(json.dumps(out, indent=1)+'\n'); print('wrote', p); print(json.dumps(out['reduced_models'])[:1200])


if __name__ == '__main__':
    main()
