"""nonlinear/adaptive/run_adaptive.py (unchanged, same arguments) with the latent trust region of tsolve.py switched on.
usage: trun.py --range out/range/<model>_range.json [--quantile q99.9] [--tangent 0|1] <arguments of run_adaptive.py>"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'adaptive'))
import tsolve
i = sys.argv.index('--range'); rng = json.load(open(sys.argv[i+1])); del sys.argv[i:i+2]; q = 'q99.9'
if '--tangent' in sys.argv: i = sys.argv.index('--tangent'); tsolve.Trust.tangent = bool(int(sys.argv[i+1])); del sys.argv[i:i+2]; print('out-of-tangent bound on:', tsolve.Trust.tangent, flush=True)
if '--quantile' in sys.argv: i = sys.argv.index('--quantile'); q = sys.argv[i+1]; del sys.argv[i:i+2]
tsolve.Trust.zlim = {int(l): v['zmax'][q] for l, v in rng['training_encoder'].items()}; print('trust region |z|_max by trained level:', tsolve.Trust.zlim, flush=True)
tsolve.A.Adaptive = tsolve.Trust
import run_adaptive
run_adaptive.main()
