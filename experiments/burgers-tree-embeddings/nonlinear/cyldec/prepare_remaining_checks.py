"""Reuse only exact retained certificates; queue checks for new Re100 candidates."""
import common as C
import argparse,json
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--selection',default=str(C.HERE/'evidence/re100-candidates.json'))
    ap.add_argument('--include-bubble',action='store_true');a=ap.parse_args()
    path=Path(a.selection);selection=json.loads(path.read_text());certificates=[]
    for file in sorted((C.HERE/'evidence').glob('*sensitivity.json')):
        data=json.loads(file.read_text())
        for check in data.get('checks',[]):
            base=check['base'];source=Path(base['file']).resolve()
            if not source.exists() or C.sha(source)!=base['sha256']:continue
            certificates.append((source,base['key'],base.get('panel'),check['kind'],check['qualified'],str(file.relative_to(C.HERE)),C.sha(file)))
    all_plan=json.loads((C.HERE/'plans/checks100.json').read_text());pending=[];methods={}
    wanted=('trained','pod','native','bubble') if a.include_bubble else ('trained','pod','native')
    if a.include_bubble:
        from prepare_comparison import panel
        for variant in ('half_step','tight_cg'):
            all_plan.append(panel('bubble',selection['selected']['bubble']['threshold'],100.,variant,1))
    for method in wanted:
        chosen=selection['selected'][method];source=(C.HERE/chosen['file']).resolve();details={}
        for variant,kind in (('half_step','half_step'),('tight_cg','backend')):
            matches=[v for v in certificates if v[:4]==(source,chosen['key'],chosen['panel'],kind)]
            assert not any(not v[4] for v in matches),('Candidate has a retained failed check: choose and document the next finer eligible setting',method,chosen['threshold'],kind)
            passed=[dict(file=v[5],sha256=v[6]) for v in matches if v[4]]
            details[kind]=passed
            if not passed:
                entries=[v for v in all_plan if v['name']==f'{method}_{variant}'];assert len(entries)==1
                pending.append(entries[0])
        methods[method]=dict(candidate=chosen,exact_certificates=details,qualified=all(details.values()))
    C.save(C.HERE/'plans/checks100-remaining.json',pending)
    C.save(C.HERE/'evidence/re100-qualification.json',dict(selection_sha256=C.sha(path),methods=methods,
        all_selected_qualified=all(v['qualified'] for v in methods.values()),remaining_invocations=len(pending),
        note='Exact source-evidence hashes, row keys and panel identities required for reuse. A different threshold never inherits a check, and a failed check is never erased by a later successful retry.'))
    print('Remaining independent complete checks:',len(pending),{m:v['qualified'] for m,v in methods.items()})
if __name__=='__main__':main()
