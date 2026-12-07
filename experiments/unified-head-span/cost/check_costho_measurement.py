"""CPU-only fixtures for development-frozen choices and all-subject confirmation."""
import tempfile,json
from pathlib import Path
import numpy as np
import paired_measurement as P

truth=np.ones((6,2,2),dtype=np.float64)
cases=[P.Case(i,truth[0].copy(),.1,truth.copy()) for i in range(2)]
query=lambda u,nu:np.repeat(u[None],6,axis=0)
subjects=[P.Subject(n,f,2,query) for n,f in [('target','target'),('pod','pod'),('classical_a','classical'),('classical_b','classical')]]
freeze={'target':{g:{'selected':n,'eligible':[n]} for g,n in [('pod','pod'),('same_mesh_classical','classical_b'),('any_mesh_classical','classical_b')]}}
with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'runs') as tmp:
 out=Path(tmp)
 result=P.run_suite(subjects,cases,target_names=['target'],scoring_mesh=2,out=out,burn=lambda:None,
  selection_repetitions=3,confirmation_repetitions=5,metadata={'config':{'frozen_comparators':freeze,'confirm_all_subjects':True}})
 assert json.loads((out/'frozen_comparators.json').read_text())['comparators']==freeze
 assert set(result['confirmation'])==set(s.name for s in subjects)
 assert result['comparisons']['target']['any_mesh_classical']['comparator']=='classical_b'
 assert all(x['invocation_count']==len(cases)*5 for x in result['confirmation'].values())
 assert 'descriptive_comparisons' in result
 print(json.dumps({'fixture_only':True,'development_choice_preserved':True,'all_subjects_confirmed':True,'no_confirmation_repetitions_dropped':True}))
