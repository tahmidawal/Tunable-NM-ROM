"""Stages for job3.py: each entry is [script, tag, args...]."""
R = '/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3'
F = 'tree=0,tol_up=3e-3,tol_dn=1e-3'
STAGES = dict(
    prep=[['pod3.py', 'pod'], ['oblref.py', 'obl']],
    # fixed octree: mixed leaves at level 2 and 3 for three quadratures; polynomial leaves only in this code and in the released solver on the same octree
    fixA=[['run3.py', 'x', '--tag', f'fix_nq{n}', '--cases', 'dev3B,dev3C,dev3D', '--configs', f'level=2,nq={n},{F};level=3,nq={n},{F}'] for n in (8, 12, 16)],
    fixP=[['run3.py', 'x', '--tag', 'fix_poly_here', '--kind', 'none', '--cases', 'dev3B,dev3C,dev3D', '--configs', 'level=2,nq=6,tree=0;level=3,nq=6,tree=0;level=4,nq=6,tree=0'],
          ['run3.py', 'x', '--tag', 'fix_poly_released', '--cases', 'dev3B,dev3C,dev3D', '--poly', '3:1e-2:2:fixed;3:1e-2:3:fixed;3:1e-2:4:fixed;3:1e-2:6;3:3e-2:6;3:5e-3:6;2:1e-2:7;2:3e-2:7']],
    tests=[['tests3.py', f'nq{n}', '--nq', str(n)] for n in (8, 12, 16)],

)
# ---- adaptive octree. Base setting and one-at-a-time variations (the whole sweep is reported, not the best point)
BASE = dict(nq=12, lmax=5, dlo=2, dhi=3, tol_up=3e-3, tol_dn=1e-3, tol_split=0.1, tol_fit=1e-2, tol_merge=3e-3, cdec=0.02)
VARY = [('tol_up', 1e-3), ('tol_up', 1e-2), ('tol_split', 0.03), ('tol_split', 0.3), ('tol_split', 1e9), ('tol_fit', 3e-3), ('tol_fit', 3e-2), ('tol_fit', 1e9),
        ('dhi', 2), ('dhi', 4), ('tol_merge', 0), ('tol_dn', 3e-4), ('tol_dn', 3e-3), ('cdec', 0.01), ('cdec', 0.04)]
cfg = lambda d: ','.join(f'{k}={v:g}' if isinstance(v, float) else f'{k}={v}' for k, v in d.items())
SWEEP = ';'.join([cfg(BASE)]+[cfg({**BASE, k: v}) for k, v in VARY])
QUAD = ';'.join(cfg({**BASE, **q}) for q in (dict(nq=8), dict(nq=10), dict(nq=16), dict(nq=12, nf=8), dict(nq=10, nf=8), dict(nq=8, nf=6)))
POLY = '3:3e-2:6;3:1e-2:6;3:5e-3:6;2:3e-2:7;2:1e-2:7'; CASES = 'dev3B,dev3C,dev3D,obl3_sheet'
STAGES.update(
    adaA=[['run3.py', 'x', '--tag', 'ada_sweep_decoder', '--cases', CASES, '--configs', SWEEP, '--poly', POLY]],
    adaQ=[['run3.py', 'x', '--tag', 'ada_quad_decoder', '--cases', CASES, '--configs', QUAD, '--poly', POLY]],
    adaP=[['run3.py', 'x', '--tag', 'ada_sweep_pod', '--kind', 'pod', '--cases', CASES, '--configs', ';'.join(f'level={l},nq=12,{F}' for l in (2, 3))+';'+SWEEP, '--poly', POLY]],
)
# ---- second round: settings aimed at accuracy (reduced leaves at 1/8 only, tighter initial fit, earlier switching) and at cost (fewer nodes, cheaper fits)
V2 = [dict(dlo=3), dict(dlo=3, dhi=4), dict(tol_fit=1e-3), dict(tol_fit=3e-3, tol_up=1e-3), dict(tol_fit=1e-3, tol_up=1e-3), dict(dlo=3, tol_up=1e-3), dict(tol_fit=3e-3, cdec=0.01), dict(dlo=3, cdec=0.01),
      dict(nq=8, dlo=3), dict(nq=8, tol_fit=3e-3), dict(nq=8, dhi=2), dict(nq=8, tol_fit=3e-3, check=10, fit_pts=8, fit_iters=6), dict(nq=10, tol_fit=3e-3), dict(nq=10, dlo=3)]
STAGES.update(adaB=[['run3.py', 'x', '--tag', 'ada_round2_decoder', '--cases', 'dev3A,'+CASES, '--configs', ';'.join([cfg(BASE)]+[cfg({**BASE, **v}) for v in V2]), '--poly', POLY]])
# ---- wide k=16 decoder (d3trk16w: H1=96, H=256, 150k steps; fitted leaf error 20-35% lower than model_k16 on the development leaves, out/wide_k16.json)
# through the same solver: fixed octree at levels 2 and 3, and the adaptive base setting plus the most accurate round-2 settings
WIDE = f'{R}/d3trk16w/output/model_k16w.pkl'
VW = [dict(dlo=3), dict(tol_fit=3e-3), dict(tol_fit=1e-3, tol_up=1e-3), dict(dlo=3, tol_up=1e-3)]
STAGES.update(adaW=[['run3.py', 'x', '--tag', 'ada_wide_decoder', '--model', WIDE, '--cases', 'dev3A,'+CASES,
                     '--configs', ';'.join(f'level={l},nq=12,{F}' for l in (2, 3))+';'+';'.join([cfg(BASE)]+[cfg({**BASE, **v}) for v in VW]), '--poly', POLY]])
