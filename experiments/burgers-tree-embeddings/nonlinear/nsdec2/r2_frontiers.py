"""Both released error tiers, using only the final same-allocation measurements."""
import argparse
import common as C
from r2_report import read_comparisons,caps,qualification,pod_identity
from r2_close import short


def at_cap(item,cap):
    value=short(item)
    if value is not None:value.update(qualified=qualification(item,True,cap),error_cap=cap)
    return value


def main():
    ap=argparse.ArgumentParser();ap.add_argument('job');a=ap.parse_args()
    rows=[i for i in read_comparisons()[0] if i['job']==a.job]
    assert rows and all(i['measurement_status']=='complete' and i['config']['repeats']>=6 for i in rows)
    entries=[];shared={}
    for tier,limits in (('fine',caps()),('coarse',caps(True))):
        winning={form:[] for form in ('fft','tree')}
        for case,cap in limits.items():
            for form in ('fft','tree'):
                group=[i for i in rows if i['row']['case']==case and (i['row']['backend']=='fft' if form=='fft' else i['row']['backend'].startswith('tree'))]
                eligible=[i for i in group if qualification(i,True,cap)=='qualified']
                poly=[i for i in eligible if i['row']['method'] in ('poly','poly7','polyhp')]
                candidates=[]
                for nn in (i for i in eligible if i['row']['method']=='dec'):
                    info=nn['row']['repetitions'][nn['row']['representative_repeat']]['info']
                    if info['mean_decoder_leaves']<=0:continue
                    pod=[i for i in eligible if i['row']['method']=='pod' and pod_identity(i)==pod_identity(nn)]
                    controls=[]
                    for name,pool in (('polynomial',poly),('POD',pod)):
                        if not pool:controls.append(dict(control=name,available=False));continue
                        fast=min(pool,key=lambda i:i['row']['warm_seconds_median']);few=min(pool,key=lambda i:i['row']['mean_unknowns'])
                        controls.append(dict(control=name,available=True,fastest=at_cap(fast,cap),fewest=at_cap(few,cap),
                            time_ratio=nn['row']['warm_seconds_median']/fast['row']['warm_seconds_median'],
                            count_ratio=nn['row']['mean_unknowns']/few['row']['mean_unknowns']))
                    value=at_cap(nn,cap)
                    candidates.append(dict(trained=value,controls=controls,win=all(c.get('available') and c['time_ratio']<1 and c['count_ratio']<1 for c in controls)))
                winners=[c for c in candidates if c['win']]
                winning[form].append({c['trained']['model'] for c in winners})
                selected=min(winners or candidates,key=lambda c:c['trained']['seconds']) if candidates else None
                entry=dict(tier=tier,case=case,form=form,cap=cap,selected=selected,candidates=candidates)
                if form=='tree':
                    spectral=[i for i in rows if i['row']['case']==case and i['row']['backend'].startswith('uniform') and qualification(i,True,cap)=='qualified']
                    if spectral and eligible:
                        fast_tree=min(eligible,key=lambda i:i['row']['warm_seconds_median']);few_tree=min(eligible,key=lambda i:i['row']['mean_unknowns'])
                        fast_spec=min(spectral,key=lambda i:i['row']['warm_seconds_median']);few_spec=min(spectral,key=lambda i:i['row']['mean_unknowns'])
                        entry['tree_vs_spectral']=dict(tree_fastest=at_cap(fast_tree,cap),tree_fewest=at_cap(few_tree,cap),spectral_fastest=at_cap(fast_spec,cap),spectral_fewest=at_cap(few_spec,cap),
                            time_ratio=fast_tree['row']['warm_seconds_median']/fast_spec['row']['warm_seconds_median'],count_ratio=few_tree['row']['mean_unknowns']/few_spec['row']['mean_unknowns'])
                entries.append(entry)
        shared[tier]={form:sorted(set.intersection(*models)) for form,models in winning.items()}
    C.save(C.HERE/'out/r2_frontiers.json',dict(job=a.job,entries=entries,shared_winning_models=shared,
        rule='actual released coarse/fine ceilings; one common decoder must beat both controls in both cases; no interpolation; half-step and tighter-Poisson gates scale with the ceiling'))
    print('Both-tier shared winning models:',shared)

if __name__=='__main__':main()
