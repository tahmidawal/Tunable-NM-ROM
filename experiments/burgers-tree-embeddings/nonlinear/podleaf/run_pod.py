"""Adaptive mixed tree with POD leaves in place of decoder leaves: nonlinear/adaptive/run_adaptive.py, unmodified, on a POD "decoder".

  python run_pod.py --k 8 --kind level|pooled [--f32 1] --out DIR --tag T --cases ... --configs "..." [--poly "..."] [--nu ...]

Everything after --k/--kind/--f32 is passed to run_adaptive.main(): same solver (atsolve.py), same sensors and switching, same cases,
same scoring, same JSON. Only the object behind SM.hyper / SM.point / SM.decode / M.encode differs (podmodel.py), and K = k.
"""
import sys, os, pickle, argparse
import podmodel as PM, podcommon as PC

ap = argparse.ArgumentParser(); ap.add_argument('--k', type=int, required=True); ap.add_argument('--kind', default='level'); ap.add_argument('--f32', type=int, default=0)
a, rest = ap.parse_known_args(); out = rest[rest.index('--out')+1]; os.makedirs(out, exist_ok=True)
model = f'{out}/pod_{a.kind}_k{a.k}.pkl'; pickle.dump(PM.make_params(a.k, a.kind), open(model, 'wb'))
sys.modules['atsolve'] = PM.install(a.k, bool(a.f32))                                  # run_adaptive does __import__('atsolve')
sys.path.insert(0, f'{PC.NL}/adaptive'); import run_adaptive
sys.argv = ['run_adaptive.py']+rest+['--model', model]
run_adaptive.main()
