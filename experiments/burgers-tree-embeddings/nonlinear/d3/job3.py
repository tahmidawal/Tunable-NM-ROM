"""Cluster entry point: python job3.py --out DIR --stage NAME. A stage is a list of invocations run one after another on the job's GPU
(separate processes, so timings inside a stage are comparable and GPU memory is measured per invocation)."""
import sys, os, subprocess, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
import stages3
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--stage', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for args in stages3.STAGES[a.stage]:
        cmd = [sys.executable, f'{HERE}/{args[0]}', '--out', a.out if args[0].startswith('run3') else f'{a.out}/{args[1]}']+[x.replace('OUT', a.out).replace('HERE', HERE) for x in args[2:]]
        print(' '.join(cmd), flush=True); subprocess.run(cmd, check=False)
