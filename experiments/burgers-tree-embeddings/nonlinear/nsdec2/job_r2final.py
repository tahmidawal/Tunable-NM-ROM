"""Run a committed recipe sequentially on one A100 allocation.

The parent uses no GPU. Each child records the same Slurm allocation, source
commit and GPU identity, with its own cold pass and five warm repetitions.
"""
import argparse,json,subprocess,sys
from pathlib import Path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--recipe',required=True)
    ap.add_argument('--repeats',type=int,default=6);ap.add_argument('--pilot',action='store_true');a=ap.parse_args()
    assert a.repeats>=(2 if a.pilot else 6) and Path(sys.executable).is_absolute()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);recipe=json.loads(Path(a.recipe).read_text())
    assert len({s['label'] for s in recipe})==len(recipe)
    for stage in recipe:
        label=stage['label'];assert label.isalnum()
        cmd=[sys.executable,str(Path(__file__).with_name('job_round2.py')),'--out',str(out),'--repeats',str(a.repeats),'--half']
        for key,value in stage.items():
            if key=='label':continue
            flag='--'+key.replace('_','-')
            if isinstance(value,bool):
                if value:cmd.append(flag)
            else:cmd+=[flag,str(value)]
        print('final_stage',label,cmd,flush=True)
        subprocess.run(cmd,check=True)
        (out/'comparison.json').rename(out/f'comparison_{label}.json')
    (out/'recipe.json').write_text(json.dumps(recipe,indent=2)+'\n')

if __name__=='__main__':main()
