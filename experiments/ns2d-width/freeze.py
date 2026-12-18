"""Materialize the development decision only after the score audits and verification."""
from pathlib import Path
import json
import shutil
from analyze import decision,dump
from accept import sha,load
from plan import C

def main():
    choice=load(Path('checks/decision.json'))
    assert decision([p['attempt'] for p in choice['proofs'].values()])==choice
    win=choice['winner']
    source=Path('runs')/choice['proofs'][win['bank']]['attempt']/'archive'
    file=source/('output/bank.npz' if win['bank']=='refit' else 'frozen.npz')
    assert sha(file)==choice['sha256']
    shutil.copyfile(file,'frozen.npz')
    C.update(which=win['bank'],full=win['test']=='full')
    dump('study.json',C)
    files=['study.json','frozen.npz','checks/decision.json']
    Path('checks/selected.sha256').write_text(''.join(sha(Path(p))+'  '+p+'\n' for p in files))
    print('Ready to commit',win)

if __name__=='__main__': main()
