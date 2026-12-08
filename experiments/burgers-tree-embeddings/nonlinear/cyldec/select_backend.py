"""Choose pressure coupling from paired donor-flow startup runs, not force scores."""
import common as C
import argparse,json
from pathlib import Path
import numpy as np
from error import gap
from measure import repetition_summary

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    root=Path(a.pilot);source=root/'result.json';r=json.loads(source.read_text());groups={}
    for row in r['rows']:groups.setdefault(row['panel'],[]).append(row)
    complete=all(name in groups and len(groups[name])==4 and all(v['status']=='ok' for v in groups[name]) for name in ('cg','direct'))
    evidence=dict(pilot_result_sha256=C.sha(source),complete=complete,selected='cg',
                  rule='Use direct pressure only if all donor startup repetitions complete, the field gap is below 1e-7, direct residuals are below 1e-10, and the warm median is at least 1.5 times faster than CG.',
                  note='Exploratory coupling selection on Re80 startup; no developed-force qualification or learned-leaf speedup is inferred.')
    if complete:
        summaries={key:repetition_summary([row['seconds_per_time'] for row in values if row['repeat']>0]) for key,values in groups.items()}
        fields=[];states=[]
        for name in ('cg','direct'):
            row=next(v for v in groups[name] if v['repeat']==1)
            file=root/row['subdirectory']/f"{row['key']}_state.npz"
            with np.load(file) as v:fields.append({k:v[k].copy() for k in ('lev','idx','u')})
            states.append(dict(file=str(file.relative_to(root)),sha256=C.sha(file)))
        difference=gap(fields[0],fields[1]);ratio=summaries['cg']['median']/summaries['direct']['median']
        residual=max(row['poisson_residual_max'] for row in groups['direct'])
        use=difference<1e-7 and residual<1e-10 and ratio>=1.5
        evidence.update(selected='direct' if use else 'cg',warm_summaries=summaries,CG_over_direct_warm_ratio=ratio,
                        final_relative_velocity_gap=difference,direct_pressure_residual_max=residual,states=states,
                        mean_reduced_leaves={key:[v['mean_reduced_leaves'] for v in values] for key,values in groups.items()})
    C.save(a.out,evidence);print('pressure coupling selection',json.dumps(evidence,indent=2),flush=True)
if __name__=='__main__':main()
