"""CPU-only deterministic HOAT job configuration and timing-shortlist builder."""
import argparse,json,math
from pathlib import Path
import numpy as np
LANE=Path(__file__).resolve().parents[1]
INPUT=LANE/'hard/hoat-inputs'
NS='/cluster/tufts/paralab/tawal01/hard-hoat-20261206'
MESHES=[32,40,48,56,64,72,80,88,96,100,104,108,112,120,128]
BASE=dict(cohort_seed=2026111151,cases=128,references=NS+'/references')

def write(name,cfg):
 p=LANE/'configs'/f'{name}.json'; assert not p.exists(),p
 p.write_text(json.dumps(cfg,indent=2)+'\n'); print(name)

def initial():
 write('hoat-references',BASE|dict(mode='references'))
 for m in MESHES: write(f'hoat-ladder-m{m}',BASE|dict(mode='ladder',fom_meshes=[m]))
 for n in (64,96,128):
  fz=json.loads((LANE/'hard/ns3d-hard/frozen_rank'/f'frozen_{n}.json').read_text())['arms']
  arms=[k for k,v in fz.items() if v['kind']=='head']
  for seed in (0,1,2): write(f'hoat-rom-s{seed}-n{n}',BASE|dict(mode='rom',model_seed=seed,mesh=n,arms=arms))

def summary(name):
 p=LANE/'runs'/name/'output/summary.json'; j=json.loads(p.read_text()); assert j['complete'],p
 return j

def collect_models(docs,require_full=False):
 panels={}
 for name,v in docs.items():
  cfg=v['config']
  if cfg['mode']!='rom' or cfg.get('smoke') or not v.get('complete'):continue
  key=(cfg['model_seed'],cfg['mesh'])
  if key not in panels:
   panels[key]=dict(config=cfg,arms={},source_runs=[],reference_manifest_sha256=v.get('reference_manifest_sha256'))
  panel=panels[key]
  assert panel['reference_manifest_sha256']==v.get('reference_manifest_sha256'),key
  assert not (panel['arms'].keys() & v['arms'].keys()),f'duplicate completed arms in {name}'
  panel['arms'].update(v['arms']);panel['source_runs'].append(name)
 if require_full:
  assert len(panels)==9,'model panels still missing'
  for (seed,n),panel in panels.items():
   frozen=json.loads((LANE/'hard/ns3d-hard/frozen_rank'/f'frozen_{n}.json').read_text())['arms']
   expected={k for k,v in frozen.items() if v['kind']=='head'}
   assert set(panel['arms'])==expected,f'model seed {seed}, mesh {n}: missing {expected-set(panel["arms"])}'
 return panels

def timing(group='all',intervals=(5,10,20)):
 ladder={k:v for m in MESHES for k,v in summary(f'hoat-ladder-m{m}')['ladder'].items()}
 assert len(ladder)==450
 docs={p.parent.parent.name:json.loads(p.read_text()) for p in (LANE/'runs').glob('hoat-*/output/summary.json')}
 panels=collect_models(docs,require_full=group=='all')
 oldfom=json.loads((INPUT/'fomF_0.json').read_text()); oldladder=oldfom['rows']
 oldtime={f'{r["scheme"]}|{r["n"]}|{r["steps"]}':r['seconds_median']*1000 for r in oldladder}
 original=[json.loads((INPUT/(x+'.json')).read_text()) for x in ('fresh_s0b','fresh_s1b','fresh_s2')]
 calibrations={b:summary(f'hoat-preliminary-b{b}') for b in intervals if b!=5}
 for b,cal in calibrations.items():
  assert len(cal['preliminary'])==sum(v['intervals']%b==0 for v in ladder.values())
  for key,v in cal['preliminary'].items():
   for n in (64,96,128):
    accuracy=ladder[key]; ss=accuracy['stats'][str(n)][str(b)]
    if ss['nonfinite_cases'] or ss['worst']>1:continue
    for c,e in v['errors'][str(n)].items():
     old=np.asarray(accuracy['errors'][str(n)][int(c)])[::accuracy['intervals']//b]
     assert np.max(np.abs(np.asarray(e)-old))<=1e-7,(b,key,n,c)
 for n in (64,96,128):
  frozen=json.loads((LANE/'hard/ns3d-hard/frozen_rank'/f'frozen_{n}.json').read_text())['arms']
  requested={k for k,v in frozen.items() if v['kind']=='head' and (group=='all' or (v['rank']==64)==(group=='parent'))}
  for seed in (0,1,2):
   assert (seed,n) in panels and requested<=panels[seed,n]['arms'].keys(),f'missing {group} accuracy seed {seed} mesh {n}'
  models=[panels[s,n]['arms'] for s in (0,1,2)]
  for b in intervals:
   names=[k for k,v in models[0].items() if k in requested and (b==5 or v['intervals']==b)]
   if not names:continue
   order={k:oldtime[k] if b==5 else calibrations[b]['preliminary'][k]['median_ms'] for k,v in ladder.items() if v['intervals']%b==0}
   targets={}; union=set()
   for seed,model in enumerate(models):
    for name in names:
     arm=model[name]
     for stat in ('worst','median'):
      target=arm['stats'][str(b)][stat]
      eligible=[k for k in order if ladder[k]['stats'][str(n)][str(b)]['nonfinite_cases']==0 and ladder[k]['stats'][str(n)][str(b)]['worst']<=1 and ladder[k]['stats'][str(n)][str(b)][stat]<=target]
      eligible.sort(key=lambda k:order[k])
      short=eligible[:4]+[k for k in eligible if ladder[k]['mesh']==n][:2]
      pub=original[seed]['meshes'][str(n)]['arms'][name]
      for field in ('dev_chosen_key','any_mesh_solve'):
       v=pub.get(field)
       if isinstance(v,dict):key=f'{v["scheme"]}|{v["n"]}|{v["steps"]}'
       elif isinstance(v,list):key='|'.join(map(str,v))
       else:continue
       if key in eligible:short.append(key)
      short=list(dict.fromkeys(short)); union.update(short)
      targets[f'{seed}|{name}|{stat}']=dict(seed=seed,arm=name,stat=stat,target=target,eligible_count=len(eligible),shortlist=short)
   candidates=sorted(union)
   expected_solver={k:{str(c):ladder[k]['errors'][str(n)][c][::ladder[k]['intervals']//b] for c in range(0,128,16)} for k in candidates}
   expected_rom={k:{str(c):models[0][k]['errors'][c][::models[0][k]['intervals']//b] for c in range(0,128,16)} for k in names}
   retained_bytes=8*3*(b+1)*(len(names)*n**3+sum(ladder[k]['mesh']**3 for k in candidates))
   parent_allowed=all(json.loads((LANE/'configs'/f'hoat-rom-s0-n{nn}-parent.json').read_text()).get('allow_parent_models') is True for nn in (64,96,128))
   if any(frozen[k]['rank']==64 for k in names):assert parent_allowed,'parent-model read authorization is still pending'
   cfg=BASE|dict(mode='timing',timing_group=group,preliminary_job=oldfom.get('job_id') if b==5 else calibrations[b]['job_id'],preliminary_source='published fomF_0' if b==5 else f'hoat-preliminary-b{b}',allow_parent_models=parent_allowed,mesh=n,intervals=b,arms=names,candidates=candidates,retained_trajectory_bytes=retained_bytes,
    preliminary_ms={k:order[k] for k in candidates},targets=targets,
    expected_solver_errors=expected_solver,expected_rom_errors=expected_rom,timing_cases=list(range(0,128,16)),reps=9)
   write(f'hoat-timing-n{n}-b{b}'+('' if group=='all' else '-'+group),cfg)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['initial','timing']);ap.add_argument('--group',choices=['all','core','parent'],default='all')
 ap.add_argument('--intervals',type=int,nargs='+',choices=[5,10,20],default=[5,10,20]);a=ap.parse_args()
 if a.mode=='timing':timing(a.group,a.intervals)
 else:initial()
