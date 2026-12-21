"""Cluster entry point. Every panel starts from a committed bank and case seed."""
import json
import os
import sys
from pathlib import Path
import time
import jax
import numpy as np


def main(attempt, panel):
    started = time.monotonic()
    assert jax.default_backend() == 'gpu' and jax.config.jax_enable_x64
    assert jax.config.jax_default_matmul_precision == 'highest'
    print('x64=True precision=highest', flush=True)
    out = Path('output')
    out.mkdir()
    r = dict(attempt=attempt, panel=panel, job_id=os.environ['SLURM_JOB_ID'],
             commit=os.environ['SOURCE_COMMIT'], gpu=jax.devices()[0].device_kind,
             jax_backend=jax.default_backend(), jax=jax.__version__, precision='highest',
             dtype='float64', rows=[])
    if panel.startswith(('egrid','efit','epod','etime')):
        import empirical_grid as study
    elif panel.startswith(('sites','seal')):
        import sites as study
    elif panel.startswith('final'):
        import final_state as study
    elif panel.startswith('timetrio'):
        import three_clock as study
    elif panel.startswith('trio'):
        import three as study
    elif panel.startswith(('probe','wide','bench','sweep')):
        import wider as study
    elif panel.startswith(('pilot','learn','race','limit')):
        import nonlinear as study
    elif panel in ('obfitL','obtestL','symL','morefitL','moretestL'):
        import oblique as study
    elif panel.startswith(('common','focus','fields')):
        import revision as study
    elif panel.startswith('diag'):
        import diagnose as study
    elif panel in ('trainN','longN'):
        import longer as study
    elif panel.startswith('dim'):
        import dimensions as study
    elif panel.startswith('model'):
        import study
    else:
        import compare as study
    study.run(r, {} if panel.startswith(('sites','seal','egrid','efit','epod','etime')) else dict(np.load('weights.npz')))
    r.update(complete=True, elapsed=time.monotonic()-started)
    (out/'result.json').write_text(json.dumps(r, indent=1, allow_nan=False,
                                             default=lambda x:x.tolist())+'\n')
    (out/'COMPLETE').touch()
    print('Finished',panel,r['elapsed'],flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
