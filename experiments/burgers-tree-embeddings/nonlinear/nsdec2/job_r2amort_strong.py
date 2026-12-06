"""Fixed-decoder inverse training and targeted same-allocation step probes."""
import argparse,subprocess,sys
from pathlib import Path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True)
    ap.add_argument('--models',default='r2h13q8fine128:r2a13fine')
    ap.add_argument('--reuse-models',default='')
    ap.add_argument('--leaf-policy',choices=['economical','enrich'],default='economical')
    ap.add_argument('--steps',type=int,default=80000)
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);folder=Path(__file__).parent
    models=[tuple(spec.split(':')) for spec in a.models.split(';') if spec]
    models += [(None,tag) for tag in a.reuse_models.split(',') if tag]
    assert models
    for parent,tag in models:
        assert tag.isalnum() and (parent is None or parent.isalnum())
        if parent is not None:
            subprocess.run([sys.executable,str(folder/'job_encoder.py'),'--out',str(out),'--model',parent,'--tag',tag,'--steps',str(a.steps)],check=True)
            (out/'encoder.json').rename(out/f'encoder_{tag}.json')
        for case,value,steps in [('nsA_thick',.003,(4,8)),('nsB_thin',.002,(2,4))]:
            for fit in (0,1):
                specs=';'.join(f'fft:{value:g}:{factor}:0.05' for factor in steps)
                cmd=[sys.executable,str(folder/'job_round2.py'),'--out',str(out),'--model',tag,'--cases',case,'--modes','dec','--specs',specs,'--fit-iters',str(fit),'--repeats','2','--half','--lmax','6','--leaf-policy',a.leaf_policy]
                print('strong_amortized_probe',tag,case,fit,flush=True);subprocess.run(cmd,check=True)
                (out/'comparison.json').rename(out/f'comparison_{tag}{case[2]}f{fit}.json')
            # The linear controls do not use the fitting iteration argument.
            cmd=[sys.executable,str(folder/'job_round2.py'),'--out',str(out),'--model',tag,'--cases',case,'--modes','poly,pod','--specs',f'fft:{value:g}:{steps[0]}:0.05','--fit-iters','0','--repeats','2','--half','--lmax','6','--leaf-policy',a.leaf_policy]
            print('strong_amortized_controls',tag,case,flush=True);subprocess.run(cmd,check=True)
            (out/'comparison.json').rename(out/f'comparison_{tag}{case[2]}controls.json')

if __name__=='__main__':main()
