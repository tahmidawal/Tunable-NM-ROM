"""Retain the small final decoder only after donor/source/checksum audits pass."""
import common as C
import argparse,json
from analyze_run import audit

def main():
    ap=argparse.ArgumentParser();ap.add_argument('job');ap.add_argument('--donors',required=True);a=ap.parse_args()
    assert a.job.startswith('cy') and a.job.isalnum();root=C.HERE/'out/cluster'/a.job/'output'
    source=root/'result.json';r=json.loads(source.read_text());checked=audit(a.job,r)
    assert checked['accepted'] and r['status']=='complete'
    donor_file=C.HERE/a.donors;donors=json.loads(donor_file.read_text());assert donors['accepted']
    hashes={v['dataset_sha256'] for v in donors['donors']};models=[]
    for item in r['models']:
        if item['status']!='complete':
            models.append(dict(name=item['name'],status=item['status'],error=item.get('error')));continue
        folder=root/item['name'];file=folder/'result.json';v=json.loads(file.read_text())
        assert C.sha(file)==item['result_sha256'] and C.sha(folder/'model.pkl')==item['model_sha256']==v['model_sha256']
        assert v['train_reynolds']==[90.,110.] and v['validation_reynolds']==[80.]
        assert {d['sha256'] for d in v['datasets']}==hashes
        assert v['parameter_relative_change']>0 and any(t['additivity_defect_median']>1e-8 for t in v['validation_tangent'])
        models.append(dict(name=item['name'],status='complete',result_sha256=C.sha(file),model_sha256=v['model_sha256'],
                           initial_validation_mse=v['initial_validation_mse'],parameter_relative_change=v['parameter_relative_change'],
                           validation_by_level=v['validation_by_level'],validation_tangent=v['validation_tangent'],
                           train_samples=v['train_samples'],validation_samples=v['validation_samples'],parameter_count=v['parameter_count']))
    selection_file=root/'selected/selection.json';selection=json.loads(selection_file.read_text())
    assert C.sha(selection_file)==r['selection_sha256']
    assert C.sha(root/'models-result.json')==selection['training_result_sha256']
    weights=root/'selected/model.pkl';assert C.sha(weights)==selection['model_sha256'] and weights.stat().st_size<1024**2
    assert selection['scored_flow_used_for_selection'] is False and selection['scored_reynolds_excluded']==[95.,100.]
    target=C.HERE/'models';target.mkdir(parents=True,exist_ok=True);(target/'selected.pkl').write_bytes(weights.read_bytes())
    backend_file=root/'selected/backend.json';assert C.sha(backend_file)==r['backend_selection_sha256']
    backend=json.loads(backend_file.read_text());assert C.sha(root/'backend_pilot/result.json')==backend['pilot_result_sha256']
    C.save(target/'provenance.json',dict(evidence_audit=checked,training_job=a.job,training_result_sha256=C.sha(source),
           donor_audit_sha256=C.sha(donor_file),model_sha256=C.sha(target/'selected.pkl'),model_bytes=weights.stat().st_size,
           candidates=models,selection=selection,backend_selection=backend,
           note='Small final trained weights and equal-size POD bases; no training arrays or optimizer checkpoint are copied into the repository.'))
    print('Final weights retained:',weights.stat().st_size,'bytes;',selection['selected']['name'],'backend',backend['selected'])
if __name__=='__main__':main()
