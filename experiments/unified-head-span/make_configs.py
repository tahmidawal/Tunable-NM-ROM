"""Write the per-job configs from configs/criteria.json (knob grids fixed in the protocol)."""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
crit = json.loads((HERE / 'configs/criteria.json').read_text())
K = crit['knobs']


def fmt(v):
    return f'{v:g}'


def arm(method, knob=None, init='consistent'):
    tag = method if knob is None else f'{method}_{fmt(knob)}'
    if init == 'common':
        tag += '_common'
    d = {'method': method, 'init': init, 'tag': tag}
    if knob is not None:
        d['knob'] = knob
    return d


BASE = [arm('head'), arm('span'), arm('span', init='common')]
FAMILIES = {
    'A': [arm('A', m) for m in K['A_mu']] + [arm('A', m, 'common') for m in (0, 1e-2, 1e-1, 1e8)],
    'Aw': [arm('Aw', m) for m in K['Aw_mu']],
    'B': [arm('B', t) for t in K['B_tau']],
}


def identities(fam, problem):
    pairs = [['head', 'legacy_head_common'], ['span', 'legacy_span_native'], ['span_common', 'legacy_span_common']] \
        if problem == 'ns' else []
    if fam == 'A':
        pairs += [['A_1e+08', 'head'], ['A_0', 'span'], ['A_1e+08_common', 'head'], ['A_0_common', 'span_common']]
    if fam == 'Aw':
        pairs += [['Aw_1e+08', 'head'], ['Aw_0', 'span']]
    if fam == 'B':
        pairs += [['B_2', 'head'], ['B_0', 'span']]
    if fam == 'C':
        top = 64 if problem == 'ns' else 512
        pairs += [['C_0', 'head'], [f'C_{top}', 'span']]
    return pairs


def ns(cohorts, fam, name, subset=None):
    fams = dict(FAMILIES, C=[arm('C', r) for r in K['C_width_ns']])
    cfg = json.loads((HERE / 'ns/configs/fresh-phase.json').read_text())
    out = {'schema': 'unified-ns-config-v1', 'problem': 'ns', 'family': fam, 'cohorts': cohorts,
           'n': 64, 'k': 8, 'horizon': .2, 'dt': .01, 'rows': 584, 'expanded_rows': 1168,
           'fit_gtols': cfg['fit_gtols'], 'solver_gtols': cfg['solver_gtols'], 'budget': cfg['budget'],
           'reference': {'dt': cfg['reference']['dt'], 'check_dt': cfg['reference']['check_dt']},
           'legacy_controls': True, 'arms': BASE + fams[fam], 'identities': identities(fam, 'ns')}
    if subset:
        out['case_subset'] = subset
    (HERE / 'configs' / f'{name}.json').write_text(json.dumps(out, indent=1) + '\n')


def burgers(cohort, fam, name, subset=None):
    fams = dict(FAMILIES, C=[arm('C', r) for r in K['C_width_burgers']])
    out = {'schema': 'unified-burgers-config-v1', 'problem': 'burgers', 'family': fam, 'cohort': cohort,
           'n': 256, 'width': 512, 'rows': 8192, 'dt': .005, 'horizon': .25,
           'solver_gtols': {'tight': 1e-7, 'tighter': 1e-8}, 'budget': 200,
           'reference_tolerances': [[1e-12, 1e-10], [1e-14, 1e-12]], 'reference_max_disagreement': 1e-8,
           'head_fit': {'starts': 8, 'gtols': [1e-8, 1e-10], 'budget': 400},
           'arms': BASE + fams[fam], 'identities': identities(fam, 'burgers')}
    if subset is not None:
        out['case_subset'] = subset
    (HERE / 'configs' / f'{name}.json').write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    dev = crit['cohorts']['ns_dev']
    for fam in ('A', 'Aw', 'B', 'C'):
        for seed, count in dev:
            ns([[seed, count]], fam, f'ns-dev-{fam}-{seed}')
        burgers('dev6', fam, f'burgers-dev-{fam}')
    ns([dev[0]], 'A', 'smoke-ns', subset=[[dev[0][0], 0]])
    burgers('dev6', 'C', 'smoke-burgers', subset=[0])
