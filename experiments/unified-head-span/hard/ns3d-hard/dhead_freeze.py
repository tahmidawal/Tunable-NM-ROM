"""CPU-only: freeze the registered selection from completed development evidence."""
import json
from pathlib import Path
import hashlib

ROOT=Path(__file__).resolve().parents[2]


def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    assert not (ROOT/'DHEAD-FROZEN.json').exists(), 'refuse to overwrite a freeze'
    paths={k:ROOT/'runs'/r/'output/summary.json' for k,r in
           [('development','dh30-development'),('training','dh21-train-dense'),('control','dh20-control')]}
    reports={k:json.loads(p.read_text()) for k,p in paths.items()}
    assert all(v['complete'] for v in reports.values())
    assert all(v['control']['pass_approximate'] for v in reports['control']['ranks'].values()), 'control failed; inspect before freezing'
    dev=reports['development']; train=reports['training']
    assert dev['reference_control']['passed']
    frozen=dict(status='frozen-before-heldout',heldout_seed=2026120622,heldout_cases=64,
                source_hashes={k:sha(p) for k,p in paths.items()},arms={},bank_hashes=dev['bank_hashes_verified'],
                old_bank_sha256=dev['old_bank_sha256'],old_ops_sha256=dev['old_ops_sha256'],
                dense_ops_sha256=dev['operators']['sha256'],
                selection_rule='Minimum worst evolved output-time error, then minimum (steps*iters,M) within 5%.')
    frozen['regeneration_sources']={}
    for i,folder in enumerate(train['config']['coefficient_dirs']):
        path=ROOT/'runs'/f'dh10-data-{i}'/'output/summary.json'
        shard=json.loads(path.read_text())
        assert shard['complete'] and shard['start']==128*i and shard['count']==128
        assert shard['coefficient_sha256']==train['coefficient_hashes'][folder+'/coeff_64.npz']
        frozen['regeneration_sources'][str(i)]=dict(summary_sha256=sha(path),coefficient_sha256=shard['coefficient_sha256'])
    for r,rr in dev['ranks'].items():
        rows=[x for x in rr['development_rows'] if x['output_stats']['finite']]
        best=min(x['output_stats']['evolved_worst'] for x in rows)
        near=[x for x in rows if x['output_stats']['evolved_worst']<=1.05*best]
        selected=min(near,key=lambda x:(x['setting']['steps']*x['setting']['iters'],x['setting']['M']))
        assert selected['setting']==rr['selection']['selected']==rr['settings']['new_head']
        assert selected['setting']['steps']%20==0, 'ten-step winner: protocol requires a dense-output amendment'
        assert rr['checkpoint_sha256']==train['ranks'][r]['checkpoint_sha256']
        assert rr['frozen_error_control']['passed']
        frozen['arms'][r]=dict(setting=selected['setting'],checkpoint_sha256=rr['checkpoint_sha256'],
                               old_checkpoint_sha256=rr['old_checkpoint_sha256'],paper_setting=rr['settings']['frozen_head'],
                               dev_output_stats=selected['output_stats'])
    cfg=json.loads((ROOT/'configs/dh30-development.json').read_text())
    cfg.pop('cohort'); cfg.pop('expected_frozen_errors')
    cfg.update(mode='fresh',seed=frozen['heldout_seed'],cases=64,frozen_file='../DHEAD-FROZEN.json',
               known_seeds=[2026111101,2026111102,2026111111,2026111112,2026111113,2026111131,2026111141,2026111151,2026120501,2026120601],
               dense_ops='/cluster/tufts/paralab/tawal01/hard-dhead-20261206/inputs/ops/ops_dense.npz',
               dense_ops_sha256=dev['operators']['sha256'])
    (ROOT/'DHEAD-FROZEN.json').write_text(json.dumps(frozen,indent=2)+'\n')
    (ROOT/'configs/dh40-heldout.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(json.dumps(frozen,indent=2))


if __name__=='__main__': main()
