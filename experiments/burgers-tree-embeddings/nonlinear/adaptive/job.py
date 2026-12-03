"""Cluster entry point: python job.py --out DIR --stage NAME. A stage is a list of run_adaptive.py invocations (separate processes, one after
another on the job's GPU, so timings inside a stage are comparable); every invocation writes DIR/<tag>.json."""
import sys, os, subprocess, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
B0 = 'tol_up=3e-3,tol_split=0.05,tol_merge=3e-3,tol_fit=3e-3,dsplit_max=4'; B1 = B0+',face_mode=interp,pad=fine'; G = 'tol_up=3e-3,tol_split=0.02,tol_merge=3e-3,tol_fit=3e-3'
POLY = '3:1e-2:8;3:3e-3:8;2:1e-2:8;2:3e-3:8'; C3 = 'devB,devC,devD'
STAGES = dict(
    e1=[['--impl', 'b', '--tag', 'e1_stepB', '--cases', C3, '--configs', f'{B0};{G}', '--poly', POLY],
        ['--tag', 'e1_host', '--cases', C3, '--configs', f'{B0};{B0},face_mode=interp;{B0},pad=fine;{B1};{G};{G},split_growth=3;{G},split_growth=3,face_mode=interp,pad=fine']],
    e2=[['--tag', 'e2_reduce', '--cases', C3, '--configs', ';'.join([B1]+[f'{B1},nsub={n},sub_mode={m},sub_sel={s}' for m, s, ns in (('gappy', 'lev', (64, 128, 192)), ('gappy', 'fixed', (64, 128, 192)), ('gappylap', 'fixed', (32, 64, 128)), ('gappylap', 'lev', (32, 64))) for n in ns]
                                                                       + [f'{B1},nsub={n},sub_mode=colloc' for n in (100, 144, 196)])]],
    e4=[['--tag', 'e4_tree', '--cases', C3, '--configs', ';'.join([B1]+[f'{B1},{x}' for x in ('check=10', 'check=10,dwell=2', 'check=3', 'merge_pred=3', 'cooldown_double=1', 'merge_pred=3,cooldown_double=1', 'tol_merge=0', 'init_fit=switch', 'sw_iters=2', 'init_fit=switch,sw_iters=2,merge_pred=3,cooldown_double=1')])]],
)
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--stage', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    import stages_c                                                    # later stages are appended there
    for args in {**STAGES, **stages_c.STAGES}[a.stage]:
        args = [x.replace('MODELDIR', f'{HERE}/out') for x in args]
        cmd = [sys.executable, f'{HERE}/{args[0]}', '--out', a.out]+args[1:] if args[0].endswith('.py') else [sys.executable, f'{HERE}/run_adaptive.py', '--out', a.out]+args
        print(' '.join(cmd), flush=True); subprocess.run(cmd, check=False)
