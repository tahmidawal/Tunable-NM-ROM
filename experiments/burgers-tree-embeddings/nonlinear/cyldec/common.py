"""Owned paths, JSON and provenance; importing this module does not initialize JAX."""
import sys, os, json, hashlib, subprocess, datetime
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
LANE=HERE.parents[1]
sys.path.insert(0,str(LANE/'release/adaptive-patch-tree'))
sys.dont_write_bytecode=True

def save(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');t.replace(p)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def metadata():
    import jax
    assert jax.config.x64_enabled and str(jax.config.jax_default_matmul_precision)=='highest'
    assert jax.default_backend()=='gpu'
    try: gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader'],text=True).strip()
    except Exception: gpu=str(jax.devices())
    try: processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_gpu_memory','--format=csv,noheader'],text=True).strip()
    except Exception as exc:processes='unavailable: '+str(exc)
    return dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),jax=jax.__version__,backend=jax.default_backend(),gpu=gpu,
                commit=os.environ.get('SOURCE_COMMIT',subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()),
                job=os.environ.get('SLURM_JOB_ID','local'),pid=os.getpid(),gpu_processes=processes,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),x64=True,matmul_precision='highest',seed=2026120701,
                sources={str(p.relative_to(LANE)):sha(p) for p in sorted(HERE.glob('*.py'))+sorted((LANE/'release/adaptive-patch-tree/atree').glob('*.py'))+[LANE/'release/adaptive-patch-tree/bench/cylinder_case.py']})
