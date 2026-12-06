"""Sequential training ablations on one owned GPU; each model has a unique tag."""
import argparse
from pathlib import Path
import sys
import job_train


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True)
    ap.add_argument('--data',default='rates1');ap.add_argument('--steps',type=int,default=120000)
    ap.add_argument('--architecture',choices=['standard','homogeneous'],default='standard')
    ap.add_argument('--specs',default='k8q8s64:8:8:64:0;k8q8r25:8:8:64:0.25;k8q8r1:8:8:64:1;k4q8r25:4:8:64:0.25;k16q8r25:16:8:64:0.25;k8q8r25w128:8:8:128:0.25')
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    original=sys.argv[:]
    for spec in a.specs.split(';'):
        tag,k,q,width,weight=spec.split(':')
        assert tag.isalnum(),tag
        sys.argv=['job_train.py','--out',str(out),'--data',a.data,'--tag',tag,'--k',k,'--q',q,'--width',width,'--rate-weight',weight,'--steps',str(a.steps),'--architecture',a.architecture]
        print('training_variant',spec,flush=True)
        job_train.main()
        (out/'train.json').rename(out/f'train_{tag}.json')
    sys.argv=original


if __name__=='__main__':main()
