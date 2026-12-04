"""Cluster entry point: python job.py --out DIR --stage NAME. Every stage runs, one after another on the job's GPU:
  1. the timing anchor: the decoder tree at its base setting and the polynomial tree's ladder (nonlinear/adaptive/run_adaptive.py, the
     retained settings of its stage f1; nothing about the decoder is changed or tuned), so every POD time has a same-job reference;
  2. POD-leaf trees (run_pod.py) for the listed (kind, k) over the listed threshold settings.
Settings: F1 = the 15 settings of the decoder study's sweep at viscosity 0.001 (nonlinear/adaptive/stages_c.py, imported), plus
EXTRA = settings that let linear leaves refine further or sit only at finer levels (where a linear basis is more adequate)."""
import sys, os, subprocess, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); AD = os.path.join(os.path.dirname(HERE), 'adaptive'); sys.path.insert(0, AD)
import stages_c as S
cfg = S.cfg; C4 = S.C4
EXTRA = [cfg(extra='dsplit_max=6'), cfg(tol_split='0.02', extra='dsplit_max=6'), cfg(tol_split='0.01', extra='dsplit_max=6'),
         cfg(extra='dlo=5,dsplit_max=6'), cfg(tol_split='0.02', extra='dlo=5,dsplit_max=6'), cfg(extra='dlo=6,dsplit_max=6')]
FULL = S.F1+EXTRA
SUB = [S.F1[i] for i in (0, 7, 8, 9, 11)]+EXTRA                      # base, dsplit_max=3, dsplit_max=5, no cap with growing threshold, dlo=4; and EXTRA
ANCHOR = [AD+'/run_adaptive.py', '--tag', 'anchor_decoder_k8', '--cases', C4, '--configs', ';'.join([S.F1[0], S.F1[11]]), '--poly', S.PF1]
pod = lambda kind, k, cfgs, nu=None, cases=C4: [HERE+'/run_pod.py', '--k', str(k), '--kind', kind, '--tag', f'pod_{kind}_k{k}'+('_nu'+nu if nu else ''), '--cases', cases, '--configs', ';'.join(cfgs)]+(['--nu', nu] if nu else [])
# viscosity 0.00025 (the decoder is used zero-shot there; the POD bases are reused by the same rule: same c bin = level - 2)
lo = S.lo; F2S = [S.F2[i] for i in (0, 1, 7)]+[lo(tol_split='0.02', extra='lmax=9,dsplit_max=8')]; C3 = S.C3   # base, tighter split, decoder leaves from level 6 on; and no cap on the depth of POD leaves
ANCHOR2 = [AD+'/run_adaptive.py', '--tag', 'anchor_decoder_k8_nu2.5e-4', '--nu', '0.00025', '--cases', C3, '--configs', ';'.join([S.F2[0], S.F2[1]]), '--poly', S.PF2]
STAGES = dict(
    a8=[ANCHOR, pod('level', 8, FULL)], a16=[ANCHOR, pod('level', 16, FULL)], a24=[ANCHOR, pod('level', 24, FULL)],
    b=[ANCHOR]+[pod('pooled', k, SUB) for k in (8, 16, 24)]+[pod('level', 9, SUB)],
    c=[ANCHOR2]+[pod('level', k, F2S, nu='0.00025', cases=C3) for k in (8, 24)],
    smoke=[pod('level', 8, S.F1[:1], cases='devB')],
)
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--stage', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for args in STAGES[a.stage]:
        cmd = [sys.executable, args[0], '--out', a.out]+args[1:]; print(' '.join(cmd), flush=True); subprocess.run(cmd, check=False, cwd=HERE)
