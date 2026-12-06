"""Retain a completed owned job through the lane collector, then clear its staging directory.

Training data/shared models are outside the job directory and are never removed
here. All job outputs and logs first remain locally under results/<name>, with
the lane collector's checksums. Small JSONs and compact deployment weights are
also copied into this folder for versioning.
"""
import argparse
import json
import pickle
import shlex
import subprocess as sp
from pathlib import Path
import common as C


def main():
    ap=argparse.ArgumentParser();ap.add_argument('name');a=ap.parse_args()
    assert a.name.startswith('ns2') and a.name.isalnum()
    manifest=C.LANE/'manifests'/f'retention-{a.name}.json'
    if not manifest.exists():
        sp.run(['/home/tahmid/Dev/.venv/bin/python',str(C.LANE/'cluster/collect.py'),a.name],cwd=C.LANE,check=True)
    record=json.loads(manifest.read_text())
    assert record['name']==a.name and record['local_and_remote_verified']
    source=C.LANE/'results'/a.name
    for row in record['files']:
        path=source/row['file']
        assert path.is_file() and C.sha(path)==row['sha256'],path
    target=C.HERE/'out'/a.name;target.mkdir(parents=True,exist_ok=True)
    retained=[]
    for path in sorted((source/'output').glob('*.json')):
        assert not path.name.startswith('test')
        dst=target/path.name;raw=path.read_bytes();extra={}
        if len(raw)>=3_000_000:
            value=json.loads(raw)
            raw=(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n').encode()
            assert json.loads(raw)==value
            extra['transform']='compact JSON whitespace; identical parsed values and full repetition arrays'
        dst.write_bytes(raw)
        retained.append(dict(file=str(dst.relative_to(C.HERE)),source_sha256=C.sha(path),sha256=C.sha(dst),**extra))
    for path in sorted((source/'output').glob('model_*.pkl')):
        with path.open('rb') as f:payload=pickle.load(f)
        # Retain enough POD columns for all current controls, omitting unused
        # covariance eigenvectors. Neural parameters are preserved verbatim.
        before=pickle.dumps(payload['params'])
        payload['pod']={l:b[:,:64].copy() for l,b in payload['pod'].items()}
        payload['pod_pooled']=payload['pod_pooled'][:,:64].copy()
        assert pickle.dumps(payload['params'])==before
        dst=target/path.name
        with dst.open('wb') as f:pickle.dump(payload,f)
        assert dst.stat().st_size<3_000_000,dst
        retained.append(dict(file=str(dst.relative_to(C.HERE)),source_sha256=C.sha(path),sha256=C.sha(dst),
                             transform='retained first 64 POD columns; identical neural parameters',bytes=dst.stat().st_size))
    C.save(target/'retained.json',dict(name=a.name,job=record['job'],source_commit=record['source_commit'],files=retained))
    if not record['remote_removed']:
        remote=record['remote']
        assert remote.startswith('/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-') and remote.endswith('/'+a.name)
        sp.run(['ssh','tufts-login',f'cd {shlex.quote(remote)} && sha256sum -c {shlex.quote(record["checksum_file"])} --quiet'],check=True)
        sp.run(['ssh','tufts-login',f'rm -rf -- {shlex.quote(remote)} && test ! -e {shlex.quote(remote)}'],check=True)
        record['remote_removed']=True
        record['removal_basis']='all retained files independently rehashed locally and remotely; shared training data and models preserved'
        C.save(manifest,record)
    print(a.name,'retained, staging removed',flush=True)


if __name__=='__main__':main()
