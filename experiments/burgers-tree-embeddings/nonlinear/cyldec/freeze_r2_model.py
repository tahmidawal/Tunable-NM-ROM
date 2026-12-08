"""Retain the already completed donor-only weight choice before target scores."""
import common as C
import json,pickle,hashlib,shutil
import numpy as np

def tensors(value,prefix='',out=None):
    out={} if out is None else out
    if isinstance(value,dict):
        for key in sorted(value):tensors(value[key],prefix+'/'+str(key),out)
    elif isinstance(value,(list,tuple)):
        for key,child in enumerate(value):tensors(child,prefix+'/'+str(key),out)
    else:out[prefix]=np.asarray(value)
    return out

def fingerprint(tree):
    h=hashlib.sha256()
    for key,value in tensors(tree).items():h.update((key+str(value.shape)+str(value.dtype)).encode());h.update(value.tobytes())
    return h.hexdigest()

def main():
    prefix=C.HERE/'out/r2-final-selection-prefix.json';stage=json.loads(prefix.read_text());selected=C.HERE/'out/r2-final-selected.pkl'
    assert C.sha(selected)==stage['model_sha256']
    assert all(v['status'] in ('complete','rejected','failed') for v in stage['candidates'])
    with selected.open('rb') as f:artifact=pickle.load(f)
    name=stage['selected'];raw=C.HERE/('out/cluster/cyr2train22/output/q6_f8_k16/model.pkl' if name=='constant' else f'out/cluster/cyr2nest26/output/{name}/model.pkl')
    with raw.open('rb') as f:original=pickle.load(f)
    assert set(artifact['training_reynolds'])=={90.,110.} and set(artifact['validation_reynolds'])=={80.}
    a,b=tensors(artifact['params']),tensors(original['params']);assert a.keys()==b.keys()
    assert all(np.array_equal(a[k],b[k]) for k in a),'Selection changed trained parameters'
    assert np.array_equal(artifact['F'],original['F']) and np.array_equal(artifact['E'],original['E'])
    target=C.HERE/'models/selected_r2.pkl';target.parent.mkdir(exist_ok=True);shutil.copyfile(selected,target)
    fixed=artifact['interfaces']['fixed_count'];ranks=artifact['rank_options']
    selection={k:stage[k] for k in ('meta','rule','candidates','selected','model_sha256')}
    selection['online_step_selection']='Still running in the source validation allocation; weight selection is complete and immutable.'
    C.save(C.HERE/'evidence/r2-weight-selection.json',selection)
    C.save(C.HERE/'models/r2_provenance.json',dict(selected=name,model_sha256=C.sha(target),trained_tensor_sha256=fingerprint(artifact['params']),
        raw_training_artifact=str(raw.relative_to(C.HERE)),raw_training_artifact_sha256=C.sha(raw),trained_parameters_unchanged=True,
        training_reynolds=artifact['training_reynolds'],validation_reynolds=artifact['validation_reynolds'],q=artifact['q'],rank_options=ranks,width=artifact['width'],
        native_velocity_coefficients=stage['rows'][0]['leaf_native_coefficients'],
        fixed_count_by_pattern=fixed.tolist(),fixed_moments=artifact['fixed_moments'],
        selection_evidence_sha256=C.sha(C.HERE/'evidence/r2-weight-selection.json'),validation_prefix_sha256=C.sha(prefix),
        target_score_observed_at_weight_freeze=False,rule='Donor-only predeclared count/reconstruction/majority rule. Failed nested candidates remain retained; the constant fallback is an actually trained full-field replacement decoder.',
        control='Optimal fitting-donor POD rebuilt inside the same exact admissible pattern basis; every active fixed and learned coordinate counts.',
        note='Only POD/control matrices and rank-wrapper metadata differ from the raw training artifact. Network, fixed-base and learned-field matrices are byte-identical.'))
    print(name,C.sha(target),fingerprint(artifact['params']))
if __name__=='__main__':main()
