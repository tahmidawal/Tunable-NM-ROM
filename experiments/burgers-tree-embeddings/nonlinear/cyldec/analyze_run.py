"""Derive force qualification from explicitly named retained raw histories."""
import common as C
import argparse,json,re
from pathlib import Path
import numpy as np
from measure import assess,repetition_summary
from bench import cylinder_case as CY


def analyze(name):
    assert re.fullmatch(r'cy[A-Za-z0-9]+',name),name
    directory=C.HERE/'out/cluster'/name/'output';source=directory/'result.json'
    original=json.loads(source.read_text());derived=json.loads(source.read_text())
    derived['derived_from']=dict(job=name,result_sha256=C.sha(source),retained_path=str(source.relative_to(C.HERE)))
    for row in derived['rows']:
        config=row.get('invocation_config',original['config'])
        reference=CY.REFERENCE if config.get('re')==100. else row.get('reference',original.get('reference'))
        child=directory/row.get('subdirectory','');file=child/f"{row['key']}_history.npz"
        if file.is_file():
            with np.load(file) as v:h=np.column_stack([v[k] for k in ('t','cd','cl','dp','leaves','divergence')])
            row.update(assess(h,reference,config.get('window',2.)))
            row['history_sha256']=C.sha(file);row['weak_divergence_max']=float(h[:,5].max())
            row['history_path']=str(file.relative_to(C.HERE))
            if 'implicit_force_gaps' in row:
                gaps=np.asarray(row['implicit_force_gaps']);late=gaps[gaps[:,0]>=h[-1,0]-2.]
                row['developed_tentative_force_gap_max']=dict(CD=float(abs(late[:,1]).max()),CL=float(abs(late[:,2]).max()))
            row['raw_sample_count']=len(h)
        elif row['status']=='ok':raise FileNotFoundError(file)
    groups={}
    for row in derived['rows']:
        if row['status']!='ok':continue
        group=(row.get('scheme',row.get('kind','unknown')),row['setting'],row.get('dt_factor',row.get('invocation_config',original['config']).get('dt_factor')),row.get('panel'))
        groups.setdefault(group,[]).append(row)
    derived['repetition_summaries']=[]
    for key,rows in groups.items():
        warm=[r['seconds_per_time'] for r in rows if r['repeat']>0]
        derived['repetition_summaries'].append(dict(method=key[0],setting=key[1],dt_factor=key[2],panel=key[3],
             warm_count=len(warm),warm=repetition_summary(warm) if warm else None,
             qualified_warm_count=sum(r['repeat']>0 and r.get('force_admitted',False) for r in rows),
             cold_seconds_per_time=next((r['seconds_per_time'] for r in rows if r['repeat']==0),None)))
    return derived


def sensitivity(first,second,reference=CY.REFERENCE,tolerance=.003):
    differences={k:abs(first['statistics'][k]-second['statistics'][k])/v
                 for k,v in reference.items() if k in first.get('statistics',{}) and k in second.get('statistics',{})}
    complete=set(differences)==set(reference)
    return dict(differences=differences,threshold=tolerance,all_below_threshold=complete and all(v<=tolerance for v in differences.values()),
                both_force_admitted=bool(first.get('force_admitted') and second.get('force_admitted')),
                note='Statistic agreement alone does not establish spatial convergence or equal accuracy.')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('job');ap.add_argument('--out');a=ap.parse_args()
    result=analyze(a.job);target=Path(a.out) if a.out else C.HERE/'evidence'/f'{a.job}-forces.json'
    assert target.resolve().is_relative_to(C.HERE)
    C.save(target,result)
    for row in result['rows']:
        print(row['key'],row['status'],row.get('errors'),row.get('force_admission_reasons'))
