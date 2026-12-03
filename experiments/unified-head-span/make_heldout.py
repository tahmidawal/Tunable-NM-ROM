"""Held-out configs from configs/knob-selection.json (written before any held-out run)."""
import json
from pathlib import Path
from make_configs import arm, BASE, HERE
sel = json.loads((HERE / 'configs/knob-selection.json').read_text())
fresh = json.loads((HERE / 'ns/configs/fresh-phase.json').read_text())


def arms_for(problem):
    out, ids = list(BASE), []
    for key in ('selection', 'interior'):
        for fam, v in sel[key].items():
            if v[problem] and all(a['tag'] != v[problem]['tag'] for a in out):
                out.append(arm(fam, v[problem]['knob']))
    if problem == 'burgers':  # diagnostics only: best-accuracy interior points on dev
        out += [arm('A', 0.1), arm('C', 256)]
    for a in out[3:]:
        lim = {'ns': {'A': 1e8, 'Aw': 1e8, 'C': 0}, 'burgers': {'A': 0, 'Aw': 0, 'C': 512}}[problem]
        if a.get('knob') == lim.get(a['method']):
            ids.append([a['tag'], 'head' if problem == 'ns' else 'span'])
    if problem == 'ns':
        ids += [['head', 'legacy_head_common'], ['span', 'legacy_span_native'], ['span_common', 'legacy_span_common']]
    return out, ids


a, ids = arms_for('ns')
for j in range(4):
    cfg = {'schema': 'unified-ns-config-v1', 'problem': 'ns', 'family': 'heldout', 'cohorts': [[2026112301, 32]],
           'case_subset': [[2026112301, i] for i in range(8 * j, 8 * j + 8)],
           'n': 64, 'k': 8, 'horizon': .2, 'dt': .01, 'rows': 584, 'expanded_rows': 1168,
           'fit_gtols': fresh['fit_gtols'], 'solver_gtols': fresh['solver_gtols'], 'budget': fresh['budget'],
           'reference': {'dt': fresh['reference']['dt'], 'check_dt': fresh['reference']['check_dt']},
           'legacy_controls': True, 'arms': a, 'identities': ids}
    (HERE / f'configs/ns-heldout-{j}.json').write_text(json.dumps(cfg, indent=1) + '\n')
a, ids = arms_for('burgers')
base = json.loads((HERE / 'configs/burgers-dev-C.json').read_text())
for i in range(8):
    cfg = dict(base, family='heldout', cohort='fresh8', case_subset=[i], arms=a, identities=ids)
    (HERE / f'configs/burgers-heldout-{i}.json').write_text(json.dumps(cfg, indent=1) + '\n')
print([x['tag'] for x in arms_for('ns')[0]], [x['tag'] for x in arms_for('burgers')[0]])
