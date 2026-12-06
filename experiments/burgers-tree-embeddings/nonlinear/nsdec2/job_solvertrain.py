"""Generate independent solver trajectories, then train matched nonlinear/POD leaves."""
import argparse,sys
from pathlib import Path
import job_solverdata
import job_train_suite


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--tag',default='solver2')
    ap.add_argument('--ntrain',type=int,default=16);ap.add_argument('--nval',type=int,default=4);ap.add_argument('--steps',type=int,default=180000)
    a=ap.parse_args();assert a.tag.isalnum()
    sys.argv=['job_solverdata.py','--out',a.out,'--tag',a.tag,'--ntrain',str(a.ntrain),'--nval',str(a.nval)]
    job_solverdata.main()
    specs='s2h7q4r25w32:7:4:32:0.25;s2h7q4r1w32:7:4:32:1;s2h7q4r25w64:7:4:64:0.25'
    sys.argv=['job_train_suite.py','--out',a.out,'--data',a.tag,'--architecture','homogeneous','--steps',str(a.steps),'--specs',specs]
    job_train_suite.main()

if __name__=='__main__':main()
