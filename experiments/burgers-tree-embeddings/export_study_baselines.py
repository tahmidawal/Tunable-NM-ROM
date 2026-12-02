"""Condense retained 2D results of the earlier methods into one JSON for the released repository (no numbers typed by hand)."""
import json, subprocess
from pathlib import Path

H = Path(__file__).resolve().parent; R = H/'results'; J = lambda p: json.loads(Path(p).read_text())
NAME = dict(pod='POD + LSPG', ae='Autoencoder NM-ROM + LSPG', coord='CROM-style coordinate network', fom='Unreduced 256^2 finite-difference solve')


def main():
    out = dict(description='2D Burgers benchmark v1, viscosity 0.001, development cases. Worst relative L2 error over the five output times; warm solve seconds on one A100 GPU. '
                           'Produced in the study repository (Tunable-NM-ROM-Claude, lane exp/2026-11-18-burgers-tree-embeddings); not re-run from this repository.',
               source_commit=subprocess.check_output(['git', '-c', 'gc.auto=0', 'rev-parse', 'HEAD'], cwd=H, text=True).strip(), reduced_models=[], stacked_overlapping_tree=[])
    for j in ('b12romsolve', 'b13podae', 'b13coord'):
        d = J(R/j/'output/result.json'); assert not d['test_cohort_read']
        for m in d['models']:
            for q in m['cases']:
                if q['status'] == 'ok': out['reduced_models'].append(dict(job=j, method=NAME[m['model']], kind=m['model'], size=m['latent'], training_snapshots=d['training_snapshots'], train_seconds=m.get('train_seconds'),
                                                                         case=q['case'], worst_evolved=q['worst_evolved'], wall_seconds=q['wall_seconds']))
    for j in ('b13ours', 'b12a100', 'b12final'):
        for r in J(R/j/'output/result.json')['rows']:
            if r.get('status') == 'ok' and r['adapt'] and r['shapes'] == 'poly21':
                out['stacked_overlapping_tree'].append(dict(job=j, case=r['case'], tol=r['tol'], worst_evolved=r['worst_evolved'], mean_unknowns=r['mean_unknowns'], wall_seconds=r['wall_seconds']))
    p = H/'release/adaptive-patch-tree/results/study/earlier_methods_2d.json'; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(out, indent=1)+'\n')
    print('wrote', p, len(out['reduced_models']), len(out['stacked_overlapping_tree']))


if __name__ == '__main__':
    main()
