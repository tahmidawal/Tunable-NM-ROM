"""One isolated Tufts experiment, adapting the v2 driver."""
import json
import os
import sys
import time

import jax
import physics as p


def main():
    start = time.monotonic()
    attempt, panel = sys.argv[1:]
    assert jax.default_backend() == 'gpu' and jax.config.jax_enable_x64
    assert jax.config.jax_default_matmul_precision == 'highest'
    print('x64=True precision=highest', flush=True)
    p.OUT.mkdir()
    r = dict(attempt=attempt, panel=panel, job_id=os.environ['SLURM_JOB_ID'],
             commit=os.environ['SOURCE_COMMIT'], gpu=jax.devices()[0].device_kind,
             jax_backend=jax.default_backend(), jax=jax.__version__, precision='highest',
             dtype='float64', T=p.T, family='four cold beams', seeds=p.SEEDS,
             reference=p.REF, fine=p.FINE, steps=p.STEPS, frames=p.FRAMES, modes=p.Q, sigma=p.SIGMA, box=p.BOX)
    if panel == 'pilot' or panel.startswith('ref'):
        p.classical(r)
    elif panel == 'validate':
        import delta
        delta.validate(r)
    elif panel == 'train':
        import neural
        neural.train(r)
    else:
        import measure
        measure.run(r)
    r.update(complete=True, elapsed=time.monotonic()-start)
    (p.OUT/'result.json').write_text(json.dumps(r, indent=1, allow_nan=False,
                                               default=lambda a: a.tolist())+'\n')
    (p.OUT/'COMPLETE').touch()
    print('Finished', panel, r['elapsed'], flush=True)


if __name__ == '__main__':
    main()
