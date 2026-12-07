"""Independent donor trajectories in separate subdirectories of one allocation."""
import common as C
import argparse,json,sys,traceback
from pathlib import Path
import job_data

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--admission',required=True)
    ap.add_argument('--reynolds',default='90,110,80');ap.add_argument('--plan',default='2:.01:5');ap.add_argument('--end',type=float,default=8.)
    ap.add_argument('--dt-factor',type=float,default=.8);ap.add_argument('--startup-factor',type=float,default=.8);ap.add_argument('--startup-until',type=float,default=0.)
    ap.add_argument('--q',type=int,default=8);ap.add_argument('--base',type=int,default=3);a=ap.parse_args()
    reynolds=list(map(float,a.reynolds.split(',')));assert len(reynolds)==len(set(reynolds)) and not set(reynolds)&{95.,100.}
    admitted=job_data.admission(a.admission);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    result=dict(meta=C.metadata(),config=vars(a),admission=admitted,status='running',rows=[],donors=[]);C.save(out/'result.json',result)
    for re in reynolds:
        target=out/f'Re{re:g}';row=dict(reynolds=re,status='running',subdirectory=target.name);result['donors'].append(row);C.save(out/'result.json',result)
        try:
            sys.argv=['job_data','--out',str(target),'--admission',a.admission,'--re',str(re),'--plan',a.plan,'--end',str(a.end),
                      '--dt-factor',str(a.dt_factor),'--startup-factor',str(a.startup_factor),'--startup-until',str(a.startup_until),'--q',str(a.q),'--base',str(a.base)]
            job_data.main();child=json.loads((target/'result.json').read_text());assert child['status']=='complete'
            row.update(status='complete',samples=child['samples'],dataset_sha256=child['dataset_sha256'],result_sha256=C.sha(target/'result.json'))
        except Exception as exc:
            row.update(status='failed',error=repr(exc),traceback=traceback.format_exc());result['status']='failed';C.save(out/'result.json',result);raise
        C.save(out/'result.json',result)
    result['status']='complete';C.save(out/'result.json',result)
if __name__=='__main__':main()
