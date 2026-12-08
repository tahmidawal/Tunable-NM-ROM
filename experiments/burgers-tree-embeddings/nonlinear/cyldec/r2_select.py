"""Apply the pre-scoring donor-validation selection rule, retaining all ranks."""
import common as C
import argparse,json,shutil
from pathlib import Path
import numpy as np

RULE='Mean validation gate fraction at thresholds .01/.003/.001 and levels1/2/3 divided by (8+k); within2% of best choose smaller q then k. Reject p99 tangent condition>1e4, parameter change<1e-3 or any eligible-level median additivity defect<1e-4. No target-flow observation.'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--training',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    root=Path(a.training);source=root/'result.json';data=json.loads(source.read_text());rows=[]
    for entry in data['models']:
        row=dict(name=entry['name'],status=entry['status'],rejections=[])
        if entry['status']=='complete':
            assert sorted(json.loads((root/entry['name']/'result.json').read_text())['train_reynolds'])==[90.,110.]
            if entry['k']<=8:row['rejections'].append('learned coordinates are not a majority')
            if entry['parameter_relative_change']<1e-3:row['rejections'].append('parameter change')
            if any(v['p99_condition']>1e4 for v in entry['validation_tangent']):row['rejections'].append('tangent condition')
            if any(v['additivity_defect_median']<1e-4 for v in entry['validation_tangent']):row['rejections'].append('nonlinearity')
            fractions=[g['trained_fraction'] for v in entry['validation_by_level'] if v['level'] in (1,2,3)
                       for g in v['representation_gates'] if g['threshold'] in (.01,.003,.001)]
            assert len(fractions)==9
            row.update(q=entry['q'],k=entry['k'],state_size=8+entry['k'],score=float(np.mean(fractions)/(8+entry['k'])),
                       gate_fractions=fractions,model_sha256=entry['model_sha256'])
        else:row['rejections'].append('incomplete training')
        rows.append(row)
    eligible=[r for r in rows if not r['rejections']];assert eligible,'No independent candidate passes the predeclared structural checks'
    best=max(r['score'] for r in eligible);tied=[r for r in eligible if r['score']>=.98*best]
    chosen=min(tied,key=lambda r:(r['q'],r['state_size'],r['name']))
    ordered=[chosen]+sorted([r for r in eligible if r is not chosen],key=lambda r:(-r['score'],r['q'],r['state_size']))
    output=Path(a.out);output.mkdir(parents=True,exist_ok=True)
    model=root/chosen['name']/'model.pkl';assert C.sha(model)==chosen['model_sha256']
    shutil.copyfile(model,output/'model.pkl')
    C.save(output/'selection.json',dict(rule=RULE,source_sha256=C.sha(source),selected=chosen,candidates=rows,
        independent_numerical_fallback_order=[r['name'] for r in ordered],
        fallback_note='Only a recorded Re80 numerical rejection before target scoring can move to the next candidate; preserve every rejection.',
        model_sha256=C.sha(output/'model.pkl')))
    print(chosen['name'],chosen['score'])
if __name__=='__main__':main()
