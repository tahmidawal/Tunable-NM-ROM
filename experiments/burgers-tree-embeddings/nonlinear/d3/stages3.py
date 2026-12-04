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
