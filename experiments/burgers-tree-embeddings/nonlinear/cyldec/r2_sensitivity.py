"""Bind exact selected full trajectories to independent numerical checks."""
import common as C
import argparse,math
from r2_evidence import read_job,pointer,signature,expected_check
from bench import cylinder_case as CY

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base-jobs',required=True);ap.add_argument('--check-jobs',required=True)
    ap.add_argument('--out',default='evidence/r2-sensitivity.json');a=ap.parse_args();bases=[];checks=[];sources=[]
    for group,names in ((bases,a.base_jobs),(checks,a.check_jobs)):
        for name in names.split(','):
            file,data=read_job(name);sources.append(dict(file=file,sha256=C.sha(C.HERE/file)))
            for row in data['rows']:
                if row.get('kind')!='released':group.append((pointer(file,data,row),row))
    results=[]
    for check_ref,check in checks:
        panel=check.get('panel','');variant='tight_cg' if 'tight_cg' in panel else 'half' if 'half' in panel else None
        assert variant,('Check panel must name its variant',panel)
        matches=[(ref,row) for ref,row in bases if expected_check(row,variant)==signature(check)]
        assert matches,('No exact base configuration for check',check_ref)
        for base_ref,base in matches:
            reference=CY.REFERENCE if base['invocation_config']['re']==100. else base['reference']
            stationary={k:abs(base.get('statistics',{}).get(k,math.inf)-check.get('statistics',{}).get(k,-math.inf))/v for k,v in reference.items()}
            literal={k:abs(base.get('single_cycle_statistics',{}).get(k,math.inf)-check.get('single_cycle_statistics',{}).get(k,-math.inf))/v for k,v in reference.items()}
            if base['invocation_config']['re']!=100.:
                import json
                literal_ref=json.loads((C.HERE/'evidence/reference95.json').read_text())['single_cycle_statistics']
                literal={k:abs(base.get('single_cycle_statistics',{}).get(k,math.inf)-check.get('single_cycle_statistics',{}).get(k,-math.inf))/v for k,v in literal_ref.items()}
            complete=base['status']=='ok' and check['status']=='ok'
            force=bool(base.get('joint_force_admitted') and check.get('joint_force_admitted'))
            finite=all(math.isfinite(v) for v in [*stationary.values(),*literal.values()])
            requested=check['invocation_config']['poisson_tol'] if check['invocation_config']['pressure_backend']=='cg' else None
            actual=check.get('poisson_residual_max')
            pressure_converged=actual is not None and math.isfinite(actual) and (requested is None or actual<=1.01*requested)
            qualified=complete and force and finite and pressure_converged and max([*stationary.values(),*literal.values()])<=.003
            results.append(dict(reynolds=base['invocation_config']['re'],kind=base.get('kind','natural'),check=variant,
                base=base_ref,check_row=check_ref,configuration_matched=True,complete=complete,both_force_admitted=force,
                stationary_changes={k:v if math.isfinite(v) else None for k,v in stationary.items()},
                literal_changes={k:v if math.isfinite(v) else None for k,v in literal.items()},
                threshold=.003,qualified=qualified,base_signature=signature(base),
                check_poisson_residual_max=actual,requested_poisson_tolerance=requested,actual_pressure_converged=pressure_converged,
                check_velocity_residual_max=check.get('velocity_residual_max')))
    C.save(C.HERE/a.out,dict(sources=sources,checks=results,
        note='Exact settings, frozen model/reference and current online-source hashes must match. Every complete and failed check is retained. Numerical agreement does not establish immersed-geometry convergence.'))
    for row in results:print(row['reynolds'],row['kind'],row['check'],row['qualified'],row['stationary_changes'],row['literal_changes'])
if __name__=='__main__':main()
