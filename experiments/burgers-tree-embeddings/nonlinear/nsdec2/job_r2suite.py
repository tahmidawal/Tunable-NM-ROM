"""Sequential candidate models on one uncontended allocated GPU."""
import argparse,sys
from pathlib import Path
import job_round2

def main():
    ap=argparse.ArgumentParser(add_help=False);ap.add_argument('--models',required=True)
    a,rest=ap.parse_known_args();out=Path(rest[rest.index('--out')+1])
    for model in a.models.split(','):
        assert model.isalnum(),model
        print('candidate_model',model,flush=True)
        sys.argv=['job_round2.py','--model',model]+rest
        job_round2.main()
        (out/'comparison.json').rename(out/f'comparison_{model}.json')

if __name__=='__main__':main()
