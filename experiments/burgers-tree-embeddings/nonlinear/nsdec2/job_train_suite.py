"""Sequential training ablations on one owned GPU; each model has a unique tag."""
import argparse
from pathlib import Path
import sys
import job_train


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True)
    ap.add_argument('--levels',default='2,3,4,5');ap.add_argument('--resume-map',default='');ap.add_argument('--lr',type=float,default=.001)
    ap.add_argument('--data',default='rates1');ap.add_argument('--steps',type=int,default=120000)
    ap.add_argument('--architecture',choices=['standard','homogeneous'],default='standard')
    ap.add_argument('--base-p',type=int,choices=[0,1,2],default=0)
    ap.add_argument('--specs',default='k8q8s64:8:8:64:0;k8q8r25:8:8:64:0.25;k8q8r1:8:8:64:1;k4q8r25:4:8:64:0.25;k16q8r25:16:8:64:0.25;k8q8r25w128:8:8:128:0.25')
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    original=sys.argv[:];resume=dict(x.split(':') for x in a.resume_map.split(';') if x)
    for spec in a.specs.split(';'):
        fields=spec.split(':');assert len(fields) in (5,6),spec
        tag,k,q,width,weight=fields[:5]
        base_p=int(fields[5]) if len(fields)==6 else a.base_p
        assert base_p in (0,1,2),base_p
        assert tag.isalnum(),tag
        sys.argv=['job_train.py','--out',str(out),'--data',a.data,'--tag',tag,'--k',k,'--q',q,'--width',width,'--rate-weight',weight,'--steps',str(a.steps),'--architecture',a.architecture,'--base-p',str(base_p),'--levels',a.levels,'--lr',str(a.lr)]+(['--resume-model',resume[tag]] if tag in resume else [])
        print('training_variant',spec,flush=True)
        job_train.main()
        (out/'train.json').rename(out/f'train_{tag}.json')
    sys.argv=original


if __name__=='__main__':main()
