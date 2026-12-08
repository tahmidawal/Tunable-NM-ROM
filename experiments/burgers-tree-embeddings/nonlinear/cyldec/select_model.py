"""Prospective decoder choice from donor validation, before scored evolution."""
import common as C
import argparse,json,pickle
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--training',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--result-file',default='result.json');a=ap.parse_args()
    folder=Path(a.training);source=folder/a.result_file;panel=json.loads(source.read_text());scores=[]
    for item in panel['models']:
        if item['status']!='complete':continue
        path=folder/item['name'];r=json.loads((path/'result.json').read_text())
        assert r['validation_reynolds']==[80.] and not set(r['train_reynolds'])&{80.,95.,100.}
        assert C.sha(path/'model.pkl')==r['model_sha256']==item['model_sha256']
        level2=next(v for v in r['validation_by_level'] if v['level']==2)
        tangent=r['validation_tangent'];condition=max(v['p99_condition'] for v in tangent)
        score=sum(v['trained_fraction'] for v in level2['representation_gates'])/len(level2['representation_gates'])
        scores.append(dict(name=item['name'],q=r['q'],base=r['base'],k=r['config']['k'],validation_gate_score=score,
                           maximum_p99_tangent_condition=condition,admissible=condition<1e6,
                           trained_to_pod_validation_mse=level2['trained_mean_mse']/max(level2['pod_mean_mse'],1e-30),
                           model_sha256=r['model_sha256'],result_sha256=C.sha(path/'result.json')))
    valid=[v for v in scores if v['admissible']];assert valid,'No candidate has an adequate validation tangent'
    best=max(v['validation_gate_score'] for v in valid)
    near=[v for v in valid if v['validation_gate_score']>=.95*best]
    chosen=min(near,key=lambda v:(v['q'],v['k'],-v['validation_gate_score']))
    selected=folder/chosen['name']/'model.pkl'
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    # Preserve the exact bytes and lineage; no refit on any scored flow.
    (out/'model.pkl').write_bytes(selected.read_bytes())
    C.save(out/'selection.json',dict(training_result_file=str(source),training_result_sha256=C.sha(source),candidates=scores,selected=chosen,
             rule='Choose smallest output order/latent size within 95% of the best mean level-two validation representation-gate fraction; require p99 tangent condition below 1e6.',
             validation_reynolds=80.,training_reynolds=[90.,110.],scored_reynolds_excluded=[95.,100.],
             scored_flow_used_for_selection=False,model_sha256=C.sha(out/'model.pkl')))
    print(json.dumps(chosen,indent=2))
if __name__=='__main__':main()
