"""Later cluster stages (see job.py)."""
STAGES = dict(prof=[['prof_rate.py']])
B1 = 'tol_up=3e-3,tol_split=0.05,tol_merge=3e-3,tol_fit=3e-3,dsplit_max=4,face_mode=interp,pad=fine'; FAST = 'init_fit=switch,sw_iters=2,merge_pred=3,cooldown_double=1'
def cfg(tol_up='3e-3', tol_split='0.05', tol_fit='3e-3', extra='dsplit_max=4'):
    return f'tol_up={tol_up},tol_split={tol_split},tol_merge=3e-3,tol_fit={tol_fit},face_mode=interp,pad=fine,{FAST}'+(','+extra if extra else '')
C4 = 'devA,devB,devC,devD'; C3 = 'devB,devC,devD'
# viscosity 0.001: accuracy ladder and sensitivity around the base point (one threshold changed at a time), then the polynomial tree on the same GPU
F1 = [cfg(), cfg(tol_up='1e-3'), cfg(tol_up='1e-2'), cfg(tol_split='0.1'), cfg(tol_split='0.025'), cfg(tol_fit='1e-2'), cfg(tol_fit='1e-3'), cfg(extra='dsplit_max=3'), cfg(extra='dsplit_max=5'),
      cfg(tol_split='0.02', extra='split_growth=3'), cfg(tol_split='0.02', extra='split_growth=3,dlo=4'), cfg(extra='dlo=4,dsplit_max=5'), cfg(extra='dlo=4,dsplit_max=4'), cfg(extra='dsplit_max=4,cdec=0.03'), cfg(extra='dsplit_max=4,cdec=0.04')]
PF1 = '3:1e-2:8;3:5e-3:8;3:3e-3:8;2:1e-2:8;2:5e-3:8;2:3e-3:8;3:3e-2:8;2:3e-2:8'
# viscosity 0.00025 (zero-shot: decoder leaves only at levels 5..8, where c is in the trained range)
lo = lambda **k: cfg(**{**dict(extra='lmax=9,dsplit_max=6'), **k})
F2 = [lo(), lo(tol_split='0.02'), lo(tol_split='0.01'), lo(tol_up='1e-3'), lo(tol_up='1e-2'), lo(extra='lmax=9,dsplit_max=5'), lo(tol_split='0.02', extra='lmax=9,dsplit_max=7'), lo(tol_split='0.02', extra='lmax=9,dlo=6,dsplit_max=7'),
      lo(tol_split='0.02', extra='lmax=9,split_growth=3,dsplit_max=8'), lo(tol_fit='1e-2'), lo(extra='lmax=9,dsplit_max=6,cdec=0.03')]
PF2 = '3:1e-2:9;3:5e-3:9;3:3e-3:9;3:1e-3:9;2:1e-2:9;2:5e-3:9;2:3e-3:9;2:1e-3:9'
STAGES.update(
    f1=[['--tag', 'f1_nu1e-3', '--cases', C4, '--configs', ';'.join(F1), '--poly', PF1]],
    f2=[['--tag', 'f2_nu2.5e-4', '--nu', '0.00025', '--cases', C4, '--configs', ';'.join(F2), '--poly', PF2]],
)
# distilled decoders in the solver (same settings as the base points of f1 and f2), teacher first for the same-job reference
S1 = [x for nm in ('', 'student_h64.pkl', 'student_h32.pkl') for x in (
    ['--tag', 's1_nu1e-3_'+(nm[8:-4] or 'k8'), '--cases', C3, '--configs', ';'.join([cfg(), cfg(extra='dsplit_max=3'), cfg(tol_split='0.02', extra='split_growth=3')])]+(['--model', 'MODELDIR/'+nm] if nm else []),
    ['--tag', 's1_nu2.5e-4_'+(nm[8:-4] or 'k8'), '--nu', '0.00025', '--cases', C3, '--configs', ';'.join([lo(), lo(tol_split='0.02')])]+(['--model', 'MODELDIR/'+nm] if nm else []))]
STAGES.update(s1=S1)
