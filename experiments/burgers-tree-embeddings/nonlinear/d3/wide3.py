"""Wide k=16 decoder (d3trk16w, H1=96, H=256, 150k steps) against the k=16 decoder used in the solver tables: fitted-leaf error of a uniform
tiling, worst over the saved evolved times, per development case and level (same leaves, same fit, from the stage-0 evaluation files).

  python wide3.py BASE_NPZ_DIR WIDE_NPZ WIDE_TRAIN_JSON   -> out/wide_k16.json
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
src, wide, wtrain = sys.argv[1:4]
Z = {}
for f in (f'{src}/leaf_base.npz', f'{src}/leaf_dec_k16.npz', wide):
    Z.update({k: v for k, v in np.load(f).items() if '|lat_' not in k})
cases = [c for c, s in json.load(open(f'{src}/eval_cases.json')).items() if s == 'dev']
times = lambda c: sorted({int(k.split('|')[1][1:]) for k in Z if k.startswith(c+'|')})
err = lambda c, k, l, r: float(np.sqrt(Z[f'{c}|t{k}|L{l}|{r}'].sum()/Z[f'{c}|t{k}|energy']))
out = dict(rows=[])
for c in cases:
    for l in (2, 3, 4, 5):
        out['rows'].append(dict(case=c, level=l, **{r: max(err(c, k, l, r) for k in times(c)) for r in ('dec_k16', 'dec_k16w', 'poly_p3')}))
T = json.load(open(wtrain)); out['train_k16w'] = dict(val_rms=[float(np.sqrt(x)) for x in T['log'][-1]['val_nmse']], steps=T['steps'], n_decoder_params=T.get('n_decoder_params'))
json.dump(out, open(f'{HERE}/out/wide_k16.json', 'w'), indent=1)
for r in out['rows']: print(r)
print(out['train_k16w'])
