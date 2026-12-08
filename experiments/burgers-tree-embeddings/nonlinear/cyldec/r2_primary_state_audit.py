"""CPU-only replay of the accepted selected primary trained target state."""
import common as C
import json,pickle
from r2_evidence import read_job,row_at
from r2_state_audit import audit

def main():
    selection=json.loads((C.HERE/'evidence/r2-selected100.json').read_text())
    reference=selection['selected']['trained']['base']
    read_job(reference['job'])
    row=row_at(reference)
    assert row['status']=='ok' and row['joint_force_admitted']
    assert row['invocation_config']['re']==100.
    path=C.HERE/'models/selected_r2.pkl'
    assert row['model_sha256']==C.sha(path)
    with path.open('rb') as stream:model=pickle.load(stream)
    result=dict(base=reference,model_sha256=C.sha(path),reynolds=100.,
        phase='selected primary',numpy_replay=True,jax_used=False,
        **audit(row,model),passed=True,
        note='Accepted primary target only; no timing or warm-repeat observation. Does not change weights, threshold selection or the learned-win rule.')
    C.save(C.HERE/'evidence/r2-primary-state-replay100.json',result)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
