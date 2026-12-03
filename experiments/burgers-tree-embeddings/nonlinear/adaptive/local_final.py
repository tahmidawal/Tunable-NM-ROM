"""The base points of the final cluster stages on the LOCAL GPU, with the polynomial tree in the same process chain: python local_final.py -> out/local/."""
import sys, os, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import stages_c as S
for args in (['--tag', 'l1_nu1e-3', '--cases', S.C4, '--configs', ';'.join([S.cfg(), S.cfg(extra='dsplit_max=3'), S.cfg(tol_split='0.02', extra='split_growth=3')]), '--poly', S.PF1],
             ['--tag', 'l2_nu2.5e-4', '--nu', '0.00025', '--cases', S.C4, '--configs', ';'.join([S.lo(), S.lo(tol_split='0.02')]), '--poly', S.PF2]):
    subprocess.run([sys.executable, f'{HERE}/run_adaptive.py', '--out', f'{HERE}/out/local']+args, check=False)
