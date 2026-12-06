"""Extend qualified independent physical leaves to level six, then continue training.

Fine leaves are exact polynomial restrictions of the stored order-16 level-five
state/rate fields. Coarse files are truncated to order eight. No new benchmark
or sealed trajectory is read; parent hashes and transforms are preserved.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import common as C
import job_train_suite


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--tag',default='rates6');ap.add_argument('--steps',type=int,default=120000)
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);dst=C.SHARED/'data'/a.tag;assert not dst.exists();dst.mkdir(parents=True)
    parent=C.SHARED/'data/rates1';parent_manifest=C.HERE/'out/ns2rates1/data.json';original=json.loads(parent_manifest.read_text());t0=time.perf_counter();result=dict(meta=C.metadata(),config=dict(tag=a.tag,N=1024,q=8,storage='float64',ntrain=96,nval=8),status='running',seed=original['seed'],times=original['times'],files=[],parent_files=[],checks=[],cases=original['cases'],parent_data_manifest_sha256=C.sha(parent_manifest),parent_dataset='rates1',source='exact dyadic restrictions of independently generated physical state/rate polynomials')
    g,w=np.polynomial.legendre.leggauss(16);x=(g+1)/2;w=w/2;B=C.phi(x,8)
    transform=[(B*w[:,None]).T@C.phi((offset+x)/2,16) for offset in (0,1)]
    for split in ('train','val'):
        for l in (2,3,4,5):
            for kind in ('','rate_','info_'):
                name=f'{kind}{split}_L{l}.npy';src=parent/name;raw=np.load(src,mmap_mode='r');target=dst/name
                np.save(target,np.asarray(raw if kind=='info_' else raw[:,:8,:8]).astype(np.float64))
                result['parent_files'].append(dict(path=str(src),sha256=C.sha(src),transform='identical info or exact leading-order truncation'))
                result['files'].append(dict(path=str(target),sha256=C.sha(target),bytes=target.stat().st_size))
        for kind in ('','rate_'):
            src=parent/f'{kind}{split}_L5.npy';raw=np.load(src,mmap_mode='r');target=dst/f'{kind}{split}_L6.npy'
            child=np.lib.format.open_memmap(target,mode='w+',dtype=np.float64,shape=(4*len(raw),8,8))
            for start in range(0,len(raw),1024):
                v=np.asarray(raw[start:start+1024]);n=len(v)
                for dx in (0,1):
                    for dy in (0,1):
                        child[4*start+2*dx+dy:4*(start+n):4]=np.einsum('ai,nij,bj->nab',transform[dx],v,transform[dy],optimize=True)
            child.flush();del child
            result['parent_files'].append(dict(path=str(src),sha256=C.sha(src),transform='four exact order-16-to-order-8 child projections'))
            result['files'].append(dict(path=str(target),sha256=C.sha(target),bytes=target.stat().st_size))
        info=np.load(parent/f'info_{split}_L5.npy');target=dst/f'info_{split}_L6.npy';np.save(target,np.repeat(info,4,axis=0))
        result['files'].append(dict(path=str(target),sha256=C.sha(target),bytes=target.stat().st_size))
    result.update(status='complete',seconds=time.perf_counter()-t0,qualification='inherits parent physical-flow resolution; local restriction exact on stored polynomials; no new rate-resolution claim')
    C.save(out/'data.json',result)
    specs='r2h9q8fine128:9:8:128:0.25;r2h13q8fine128:13:8:128:0.25'
    resume='r2h9q8fine128:h9q8r25w128;r2h13q8fine128:h13q8r25w128'
    sys.argv=['job_train_suite.py','--out',str(out),'--data',a.tag,'--levels','2,3,4,5,6','--architecture','homogeneous','--specs',specs,'--resume-map',resume,'--steps',str(a.steps),'--lr','0.0002']
    job_train_suite.main()

if __name__=='__main__':main()
