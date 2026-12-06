"""Sequential inverse-fit training and matched zero/one-iteration pilots."""
import argparse,subprocess,sys
from pathlib import Path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True)
    ap.add_argument('--models',default='r2h7q4w32:r2a7physical;s2h7q4r25w32:r2a7solver')
    ap.add_argument('--steps',type=int,default=80000)
    ap.add_argument('--specs',default='fft:0.003:2:0.05;fft:0.002:2:0.05;fft:0.001:2:0.05;fft:0.002:4:0.05')
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);folder=Path(__file__).parent
    for spec in a.models.split(';'):
        parent,tag=spec.split(':');assert parent.isalnum() and tag.isalnum()
        subprocess.run([sys.executable,str(folder/'job_encoder.py'),'--out',str(out),'--model',parent,'--tag',tag,'--steps',str(a.steps)],check=True)
        (out/'encoder.json').rename(out/f'encoder_{tag}.json')
        for iters in (0,1):
            cmd=[sys.executable,str(folder/'job_round2.py'),'--out',str(out),'--model',tag,'--specs',a.specs,'--fit-iters',str(iters),'--repeats','2','--half','--lmax','6']
            print('amortized_comparison',tag,iters,flush=True);subprocess.run(cmd,check=True)
            (out/'comparison.json').rename(out/f'comparison_{tag}f{iters}.json')

if __name__=='__main__':main()
