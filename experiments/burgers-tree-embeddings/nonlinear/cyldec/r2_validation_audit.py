"""Retain compact independent-validation evidence with exact count replay."""
import common as C
import argparse,json
from analyze_run import audit

def count_replay(row,end):
    last=0.;count=18*row['initial_leaves'];latent=0.;lc=0.;total=0.
    for change in row['changes']:
        t,L,R=change[:3];total+=(t-last)*count;latent+=(t-last)*lc
        count=18*(L-R)+change[7]+change[8];lc=change[8];last=t
    total+=(end-last)*count;latent+=(end-last)*lc
    gaps=dict(mean_unknowns=abs(total/end-row['mean_unknowns']),mean_reduced_coordinates=abs(latent/end-row['mean_reduced_coordinates']))
    assert max(gaps.values())<1e-6,gaps
    return dict(passed=True,absolute_gaps=gaps)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('job');a=ap.parse_args();path=C.HERE/'out/cluster'/a.job/'output/result.json'
    raw=json.loads(path.read_text());result=json.loads(path.read_text());result['evidence_audit']=audit(a.job,raw)
    result['raw_result_sha256']=C.sha(path);result['scope']='Independent Re80 validation only; no developed target-force qualification.'
    pilot=path.parent/'pilot/result.json';pilot_config=None
    if pilot.exists():
        child=json.loads(pilot.read_text());assert child['meta']['sources']==raw['meta']['sources'];pilot_config=child['config'];result['pilot_config']=pilot_config;result['pilot_sha256']=C.sha(pilot)
    for row in result['rows']:
        config=row.get('invocation_config',pilot_config)
        if row['status']=='ok' and 'changes' in row and row.get('replacement_state'):row['event_count_audit']=count_replay(row,config['end'])
        for key in ('intervals','changes','sample_wall_trace'):
            if key in row:row.pop(key)
    C.save(C.HERE/'evidence'/f'{a.job}-validation.json',result)
    print(a.job,result['evidence_audit'])
    for row in result['rows']:print(row.get('panel'),row['key'],row['status'],row.get('mean_unknowns'),row.get('learned_coordinate_fraction'),row.get('wake_reduced_coordinate_fraction'),row.get('seconds_per_time'))
if __name__=='__main__':main()
