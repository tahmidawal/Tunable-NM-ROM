"""Index exact retained base/check rows without changing qualification rules."""
import common as C
import argparse,json
from pathlib import Path
from bench import cylinder_case as CY

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checks',required=True);ap.add_argument('--re',type=float,default=100.)
    ap.add_argument('--base',help='Held-out primary repeated evidence, if Re95');ap.add_argument('--out',required=True)
    ap.add_argument('--candidates',default=str(C.HERE/'evidence/re100-candidates.json'));a=ap.parse_args()
    checkfile=Path(a.checks);checked=json.loads(checkfile.read_text());assert checked['evidence_audit']['accepted']
    candidates=json.loads(Path(a.candidates).read_text())['selected']
    entries=[]
    if a.re==95.:
        assert a.base;bp=Path(a.base);bd=json.loads(bp.read_text());assert bd['evidence_audit']['accepted']
        ref=json.loads((C.HERE/'evidence/reference95.json').read_text());assert ref['qualified_reference'];reference=ref['statistics']
    else:assert a.re==100.;reference=CY.REFERENCE
    for method in ('trained','pod','native'):
        if a.re==100.:
            selected=candidates[method];base=dict(file=str(C.HERE/selected['file']),key=selected['key'],panel=selected['panel'])
        else:
            rows=[r for r in bd['rows'] if r['panel']==f'{method}_primary' and r['repeat']==0];assert len(rows)==1
            base=dict(file=str(bp),key=rows[0]['key'],panel=rows[0]['panel'])
        for variant in ('half_step','tight_cg'):
            rows=[r for r in checked['rows'] if r['panel']==f'{method}_{variant}'];assert len(rows)==1
            row=rows[0];assert row['invocation_config']['re']==a.re
            entries.append(dict(kind='half_step' if variant=='half_step' else 'backend',base=base,
                           check=dict(file=str(checkfile),key=row['key'],panel=row['panel'])))
    C.save(a.out,dict(reference=reference,checks=entries));print('Prepared',len(entries),'exact sensitivity pairs')
if __name__=='__main__':main()
