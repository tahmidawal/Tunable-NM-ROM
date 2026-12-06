"""Cluster driver for the adaptive mixed tree (nonlinear/adaptive, step-C code and settings, unchanged) with a chosen decoder.

  python djob.py --out DIR --nu 0.001|0.00025 --models old:red,dvB:full[,name:set=path]

For every model, in this order and on this job's GPU, nonlinear/adaptive/run_adaptive.py is run (separate processes) with the
step-C configurations of nonlinear/adaptive/stages_c.py: set `full` = every configuration of stage f1 (viscosity 0.001) or f2
(0.00025); set `red` = the base setting and one threshold changed at a time (tol_up, tol_split, tol_fit, deepest decoder level);
set `base` = the base setting only. The adaptive polynomial tree runs last in the same job (plans of f1 / f2).
A name ending in `+tr` (e.g. `dvtB+tr:red`) runs the same decoder with the latent trust region of tsolve.py (trun.py; tag <name>tr);
`+tt` adds the out-of-tangent bound to it (tag <name>tt).
Model `old` is nonlinear/out/model_k8.pkl; any other name is $PTB_SHARED/dv/<name>/model.pkl unless a path is given.
Writes DIR/<nu tag>_<name>.json and DIR/polytree_<nu tag>_<last name>/result.json.
"""
import sys, os, subprocess, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); AD = os.path.join(os.path.dirname(HERE), 'adaptive'); sys.path.insert(0, AD)
import stages_c as S
RED1 = S.F1[:9]; RED2 = [S.F2[i] for i in (0, 1, 3, 4, 5, 9)]
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--nu', required=True); ap.add_argument('--models', required=True); ap.add_argument('--cases', default=S.C4); ap.add_argument('--poly', type=int, default=1)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); lo = abs(float(a.nu)-0.00025) < 1e-12; tag = 'nu2.5e-4' if lo else 'nu1e-3'
    sets = dict(full=S.F2 if lo else S.F1, red=RED2 if lo else RED1, base=(S.F2 if lo else S.F1)[:1]); base = [sys.executable, f'{AD}/run_adaptive.py', '--out', a.out, '--cases', a.cases]+(['--nu', '0.00025'] if lo else [])
    items = a.models.split(',')
    for item in items:
        nm, st = item.split(':'); st, _, path = st.partition('='); tr = nm[-3:] if nm[-3:] in ('+tr', '+tt') else ''; nm = nm[:-3] if tr else nm; path = path or (None if nm == 'old' else os.environ.get('PTB_SHARED', '')+f'/dv/{nm}/model.pkl')
        cmd = ([sys.executable, f'{HERE}/trun.py', '--range', f'{HERE}/out/range/{nm}_range.json', '--tangent', str(int(tr == '+tt'))]+base[2:] if tr else base)+['--tag', f'{tag}_{nm}'+tr[1:], '--configs', ';'.join(sets[st])]+(['--model', path.replace('HERE/', HERE+'/')] if path else [])
        if a.poly and item == items[-1]: cmd += ['--poly', S.PF2 if lo else S.PF1]                  # the polynomial tree runs right after the last model, same job, same GPU
        print(' '.join(cmd), flush=True); subprocess.run(cmd, check=False)
