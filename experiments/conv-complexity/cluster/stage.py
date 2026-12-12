"""Stage one conv-complexity attempt (2D c2order or 3D c3run driver) into runs/<attempt>/.

Adapted from experiments/jcp-combined/cluster/stage.py. The 3D driver is jcp-combined's c3run.py, used unchanged; the 2D
driver is this lane's c2order.py on jcp-combined's c2common (unchanged): every code file is taken from the Git blob at HEAD of this branch and must match the checkout byte for byte.
The attempt config (experiments/conv-complexity/configs/<attempt>.json) is placed beside the driver (3D:
experiments/jcp-combined/configs/, 2D: experiments/conv-complexity/configs/) with its reference path pointed at the staged references
(3D: the first-order refined reference of 923801; 2D: the quadrature-study refdv references, checked per file against
their manifest). Accuracy claims use the E0 references, applied offline by jcp-combined/score.py.
Differences from the jcp-combined stager: own namespace; no A2.12 resource certificate (this lane has no inventory gate;
the dry-run inventory is printed instead); the G-FS2 certificate check and the staged-import check are kept.

    python experiments/conv-complexity/cluster/stage.py <attempt> [--gpu h100|h200|a100|a100-80G] [--mem 128G] [--hours 6]
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LANE = 'experiments/conv-complexity'
DRV = 'experiments/jcp-combined'
NAMESPACE = '/cluster/tufts/paralab/tawal01/conv-cx'
REF3 = ROOT.parent / '2026-10-01-quadrature-burgers3d/experiments/quadrature-burgers3d/runs/ref1/code/output'
V3, VQ = f'{DRV}/vendor/quad3d', f'{DRV}/vendor/quad2d'
REFSRC = ROOT.parent / '2026-10-01-quadrature-study/experiments/quadrature-study/runs/refdv/archive/output'
FILES3 = [f'{DRV}/t2core.py', f'{DRV}/fs3.py', f'{DRV}/timing.py', f'{DRV}/checks/test_fs.json', f'{DRV}/test_fs.py',
          f'{DRV}/test_lmm.py', f'{DRV}/c3common.py', f'{DRV}/c3run.py', f'{V3}/offmesh.py', f'{V3}/qpanel.py',
          f'{V3}/vendor/burgers3d-span/common.py', f'{V3}/vendor/burgers3d-retry/tables.py',
          f'{V3}/vendor/paper-b3d/vendor/b3d_common.py', f'{V3}/inputs/model_M2/bank.pkl', f'{V3}/rules/rules.npz',
          f'{DRV}/inputs/model_W1024/bank.pkl', f'{DRV}/rules3d/rules_extra.npz',
          f'{DRV}/rules3d/rules_gl96.npz', f'{DRV}/rules3d/rules_gl112.npz']
FILES2 = [f'{DRV}/t2core.py', f'{DRV}/fs3.py', f'{DRV}/timing.py', f'{DRV}/checks/test_fs.json', f'{DRV}/test_fs.py',
          f'{DRV}/test_lmm.py', f'{DRV}/c2common.py', f'{DRV}/c2grid.py', f'{DRV}/c2bud.py', f'{DRV}/fom2.py',
          f'{VQ}/qcore.py', f'{VQ}/qstudy.py', f'{VQ}/vendor/arms.py', f'{VQ}/vendor/hops.py', f'{VQ}/vendor/hfast.py',
          f'{VQ}/vendor/bkfast.py', f'{VQ}/vendor/hari_quadrature.py', f'{VQ}/inputs/rotation_R512.npz',
          f'{VQ}/inputs/rule_q0_m1024_qrg304_reachable.npz', 'experiments/mr-burgers2d/engines.py',
          'experiments/mr-burgers2d/iterative_paths.py', 'experiments/separable-decoder/sep_common.py',
          'experiments/separable-decoder/runs/dn256b/out/sep_hfit_dense_mid_N256_dense.pkl']
GRES = {'a100-80G': ('gpu:a100:1', '--constraint=a100-80G'), 'a100': ('gpu:a100:1', None),
        'h100': ('gpu:h100:1', None), 'h200': ('gpu:h200:1', None)}


def git_show(commit, name):
    return subprocess.check_output(['git', '-C', str(ROOT), 'show', f'{commit}:{name}'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('attempt')
    p.add_argument('--gpu', default='h200', choices=sorted(GRES))
    p.add_argument('--mem', default='128G')
    p.add_argument('--hours', type=int, default=6)
    a = p.parse_args()
    assert a.attempt.isalnum(), a.attempt
    out = ROOT / LANE / 'runs' / a.attempt
    assert not out.exists(), f'{out} exists'
    remote = f'{NAMESPACE}/{a.attempt}'
    commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', '--', LANE, DRV], text=True)
    assert not [l for l in dirty.splitlines() if not l[3:].startswith((f'{LANE}/runs', f'{LANE}/audits'))], dirty
    cert = json.loads(git_show(commit, f'{DRV}/checks/test_fs.json'))
    assert cert['all_pass'], 'manufactured tests (G-FS2) did not pass'
    for f, h in cert['source_sha256'].items():
        assert hashlib.sha256(git_show(commit, f'{DRV}/{f}')).hexdigest() == h, f'G-FS2 certificate is for a different {f}'
    src_cfg = f'{LANE}/configs/{a.attempt}.json'
    cfg = json.loads(git_show(commit, src_cfg))
    driver = cfg['driver']
    assert cfg['attempt'] == a.attempt and driver in ('c3run', 'c2order')
    files = FILES3 if driver == 'c3run' else FILES2 + [f'{LANE}/c2order.py']
    rundir = DRV if driver == 'c3run' else LANE          # directory the driver is started from (configs/ beside it)
    for name in files + [src_cfg]:
        assert (ROOT / name).read_bytes() == git_show(commit, name), name
    import numpy as np
    if driver == 'c3run':
        assert cfg['refined_ref'] == 'REF3D'
        r3 = REF3 / f"ref_{cfg['cohort_seed']}.npz"
        dn = json.loads(r3.with_suffix('.done').read_text())
        assert hashlib.sha256(r3.read_bytes()).hexdigest() == dn['sha256'] and dn['accepted']
        reffiles = [r3, r3.with_suffix('.done')]
    else:
        assert cfg['refs'] == 'REFS_DIR'
        man = json.loads((REFSRC / 'result.json').read_text())
        ent = {(x['cohort'], x['case'], x['ref']): x for x in man['cases']}
        reffiles = [REFSRC / 'result.json']
        for coh in cfg['cohorts']:
            for c in range({'dev6': 6, 'val32': 32}[coh]):
                for tag in ('ST', 'S'):
                    f = REFSRC / f'ref_{tag}_{coh}_{c:03d}.npz'
                    z = np.load(f)['f257']
                    assert hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest() == ent[(coh, c, tag)]['f257_sha256'], f
                    reffiles.append(f)
    out.mkdir(parents=True)
    proof = []
    for name in files:
        content = git_show(commit, name)
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        proof.append(dict(source=name, bytes=len(content), sha256=hashlib.sha256(content).hexdigest(), commit=commit))
    if driver == 'c3run':
        cfg['refined_ref'] = f"{remote}/refs/ref_{cfg['cohort_seed']}.npz"
    else:
        cfg['refs'] = f'{remote}/refs'
    content = (json.dumps(cfg, indent=1) + '\n').encode()
    dest = out / rundir / 'configs' / f'{a.attempt}.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)
    proof.append(dict(source=src_cfg, staged_as=str(dest.relative_to(out)), bytes=len(content),
                      sha256=hashlib.sha256(content).hexdigest(), commit=commit, edit='reference path -> staged path'))
    (out / 'refs').mkdir()
    for f in reffiles:
        shutil.copy2(f, out / 'refs' / f.name)
    (out / 'PROVENANCE.json').write_text(json.dumps(proof, indent=2) + '\n')
    (out / 'COMMIT.txt').write_text(commit + '\n')
    (out / 'logs').mkdir()
    gres, constraint = GRES[a.gpu]
    script = f'''#!/bin/bash
#SBATCH --job-name=cx_{a.attempt}
#SBATCH --partition=gpu
#SBATCH --gres={gres}
{('#SBATCH ' + constraint) if constraint else ''}
#SBATCH --exclude=pax007
#SBATCH --cpus-per-task=8
#SBATCH --mem={a.mem}
#SBATCH --time={a.hours:02d}:00:00
#SBATCH --output={remote}/logs/%j.out
#SBATCH --error={remote}/logs/%j.err
set -euo pipefail
TASK_ROOT={remote}
PY=/cluster/tufts/paralab/tawal01/ae-research/venv/bin/python
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
export JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export XDG_CACHE_HOME="$TASK_ROOT/cache" TMPDIR="$TASK_ROOT/tmp"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
cd "$TASK_ROOT"
sha256sum -c MANIFEST.sha256 --quiet
export SOURCE_COMMIT=$(cat COMMIT.txt)
echo "host=$(hostname) source_commit=$SOURCE_COMMIT"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
df -h /cluster/tufts/paralab | tail -1
"$PY" -c "import jax,sys; b=jax.default_backend(); print(f'jax_backend={{b}}',flush=True); sys.exit(0 if b=='gpu' else 42)"
cd {rundir}
"$PY" {driver}.py --config configs/{a.attempt}.json --out "$TASK_ROOT/output"
cd "$TASK_ROOT"
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
echo ALL-DONE
'''
    (out / 'run.sbatch').write_text(script)
    # the staged driver must import lane modules from the staged tree only (jcp-combined code audit 3 item 1)
    env = dict(os.environ, JAX_PLATFORMS='cpu', JAX_DEFAULT_MATMUL_PRECISION='highest', PYTHONPATH='')
    chk = (f'import sys, {driver}; staged = ' + repr(str(out)) + '; '
           'mods = [m.__file__ for m in list(sys.modules.values()) if getattr(m, "__file__", None) and "/experiments/" in m.__file__]; '
           'bad = [f for f in mods if not f.startswith(staged)]; assert not bad, bad; print(len(mods), "lane modules from the staged tree")')
    r_ = subprocess.run(['/home/tahmid/Dev/.venv/bin/python', '-c', chk], cwd=out / rundir, env=env, capture_output=True, text=True)
    assert r_.returncode == 0, r_.stderr[-2000:]
    print(r_.stdout.strip())
    inv = subprocess.run(['/home/tahmid/Dev/.venv/bin/python', f'{driver}.py', '--config', f'configs/{a.attempt}.json',
                          '--out', '/nonexistent-dry-run', '--dry-run'],
                         cwd=out / rundir, env=env, capture_output=True, text=True)
    assert inv.returncode == 0, ('dry-run inventory failed', inv.stderr[-2000:])        # codex-code-1 item 14
    inv_j = json.loads(inv.stdout)
    assert inv_j, 'empty dry-run inventory'
    print('dry-run inventory:', inv.stdout[:1500])
    manifest = [f'{hashlib.sha256(p_.read_bytes()).hexdigest()}  {p_.relative_to(out)}'
                for p_ in sorted(out.rglob('*')) if p_.is_file()]
    (out / 'MANIFEST.sha256').write_text('\n'.join(manifest) + '\n')
    print(out)
    print(remote)


if __name__ == '__main__':
    main()
