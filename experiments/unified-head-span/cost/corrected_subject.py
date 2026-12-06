"""Instrument the frozen corrected API; never cache the initial fit."""
import sys
from pathlib import Path
import numpy as np
import run_paired as R
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ns'))
import query_adapter as QA
import fit_api as A
from paired_measurement import Subject, QueryResult

AUDIT = {}
REFINED = {}


def compact(record):
    fit = record['fit']
    return {
        'qualified': record['qualified'], 'gtol': record['gtol'],
        'qualification': record['qualification'],
        'direct_gradient': fit['direct_returned_check']['gradient'],
        'anchored_gradient': fit['anchored_returned_check']['gradient'],
        'global_objective_quality': fit['global_original_objective_quality'],
        'ordinary_direct_objective_guard': record['ordinary_direct_objective_guard'],
        'old_new_initial_field_gap': record['old_new_initial_field_gap'],
        'query_initial_output_parity': record.get('query_initial_output_parity'),
        'returned_code': np.asarray(record['code']).tolist(),
        'seed_indices': np.asarray(fit['seed_indices']).tolist(),
    }


def native_subject(name, family, kind, rank, cfg, asset_path, override=None):
    if kind != 'head' or cfg['initial_fit'] == 'original':
        result = R.native_subject(name, family, kind, rank, cfg, asset_path, override)
        if cfg.get('solver_refinement') and kind != 'head':
            refined = R.native_subject(name+'_refined',family,kind,rank,cfg,asset_path,
                {**(override or {}),'gtol':cfg['solver_refinement']['gtol'],'fit_gtol':cfg['solver_refinement']['fit_gtol']})
            REFINED[name] = refined.query
        return result
    settings = dict(cfg['rom']); settings.update(override or {})
    steps = round(cfg['horizon']/settings['dt'])
    query = QA.make_query(n=cfg['n'], rank=rank, latent=8, dt=settings['dt'],
                          steps=steps, output_every=steps//5, budget=settings['budget'])
    assets = R.activate_assets(asset_path, rank, kind, settings['rows'])
    old = R.native_subject(name, family, kind, rank, cfg, asset_path, override)
    state = {}

    def use(u0, viscosity, active, gtol=None, fit_gtol=None):
        value = query(R.jnp.asarray(u0), R.jnp.asarray(viscosity), *active,
                      R.jnp.asarray(settings['gtol'] if gtol is None else gtol),
                      R.jnp.asarray(settings['fit_gtol'] if fit_gtol is None else fit_gtol))
        record, stats = value['initializer'], value['step_info']
        state['last_record'] = record
        diagnostic = {'initializer': compact(record),
                      'step_reasons': stats[:,0].astype(int).tolist(),
                      'step_gradients': stats[:,1].tolist(),
                      'step_iterations': stats[:,3].astype(int).tolist(),
                      'step_roundoff_acceptances': stats[:,5].astype(int).tolist()}
        return QueryResult(value['fields'], bool(value['qualified'] and np.isfinite(stats).all()), diagnostic)

    def qualify(u0, viscosity, primary_fields, path):
        # Decimal points in dt names are suffixes to Path.with_suffix; sanitize the stem.
        path = path.with_name(path.name.replace('.', 'p'))
        path.parent.mkdir(parents=True, exist_ok=True)
        record = state['last_record']
        A.save_invocation(path.with_name(path.name+'_primary'), record, assets[5])
        field2, check = A.fit_initial_field(u0, assets[0], assets[5], assets[6], assets[7], cfg['fit_check_gtol'])
        A.save_invocation(path.with_name(path.name+'_secondary'), check, assets[5])
        original = old.query(u0, viscosity)
        scale = np.linalg.norm(u0)
        gap = float(np.linalg.norm(primary_fields[0]-field2)/scale)
        oldgap = float(np.linalg.norm(primary_fields[0]-original.fields[0])/scale)
        result = {'primary': compact(record), 'secondary': compact(check),
                  'tolerance_pair_field_gap': gap, 'original_compiled_initial_field_gap': oldgap,
                  'original_compiled_diagnostics': original.diagnostics,
                  'passed': bool(record['qualified'] and check['qualified'] and gap<=1e-6 and oldgap<=1e-6)}
        R.write_json(path.with_suffix('.json'), result)
        return result

    if cfg.get('solver_refinement'):
        REFINED[name] = lambda u,nu:use(u,nu,assets,cfg['solver_refinement']['gtol'],cfg['solver_refinement']['fit_gtol'])
    AUDIT[name] = qualify
    return Subject(name, family, cfg['n'], lambda u,nu:use(u,nu,assets),
                   {**old.metadata, 'initialization':'frozen ns/fit_api.py, recomputed every call, all audits included',
                    'corrected_api_sha256':R.sha(A.__file__), 'query_adapter_sha256':R.sha(QA.__file__)},
                   lambda u,nu:use(u,nu,R.activate_assets(asset_path,rank,kind,settings['rows'])))
