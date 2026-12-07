"""CPU-only final audit of retained HOAT measurements and generated aggregates."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import numpy as np

LANE = Path(__file__).resolve().parents[1]
BASE = '8b4db817140234e6d67ca5389bc1010552f17cc2'


def read(path):
    return json.loads(path.read_text())


def git(*args):
    return subprocess.run(['git', *args], check=True, capture_output=True).stdout.decode()


def main(pre_cleanup=False):
    aggregate = LANE / 'report/HOAT-aggregates.json'
    a = read(aggregate)
    checks = {}
    checks['full_measurement_coverage'] = (
        a['status'] == 'complete' and a['coverage']['head_settings'] == 72
        and len(a['records']) == 288 and a['coverage']['ladder_configurations'] == 450
        and a['coverage']['timed_arm_grids'] == 48
        and not a['missing_head_settings'] and not a['missing_timed_arm_grids'])
    checks['matching_eligibility'] = all(
        r['matched_solver_stats'][r['stat']] <= r['error']
        and r['matched_solver_stats']['worst'] <= 1
        and r['matched_solver_stats']['nonfinite_cases'] == 0 for r in a['records'])
    checks['median_ratios_and_timing_seed'] = all(
        r['speedup'] == r['solver_ms'] / r['head_ms'] and r['timing_model_seed'] == 0
        for r in a['records'])
    checks['run_integrity'] = all(v['passed'] for v in a['run_integrity'].values())
    checks['reference_control'] = a['reproduction_gap_max'] < 1e-8
    checks['head_control'] = a['published_errors_reproduced'] and len(a['controls']) == 72
    checks['classical_control'] = all(
        v['finite_mask_equal'] and (v['stable_gap_max'] is None or v['stable_gap_max'] <= 1e-7)
        for v in a['ladder_controls'])
    checks['calibration_control'] = all(v['passed'] for v in a['calibration_controls'])
    checks['timing_qualification_consistent'] = all(
        r['qualified'] == bool(r['matched'] and r['gate_passed'] and r['agreement_passed'] and r['run_integrity_passed'])
        for r in a['records'])
    checks['timing_samples_and_checks'] = all(
        isinstance(v['gate_passed'], bool) and isinstance(v['agreement_passed'], bool)
        and v['samples_per_callable'] == [72]
        for v in a['timing_controls'])
    checks['registered_attempt_stopping_rule'] = all(
        1 <= len(v['attempts_detail']) <= 3
        and all(not t['gate_passed'] for t in v['attempts_detail'][:-1])
        and (v['attempts_detail'][-1]['gate_passed'] or len(v['attempts_detail']) == 3)
        for v in a['timing_controls'])
    checks['parent_frozen_settings'] = a['parent_input_audit']['frozen_settings_match']
    dispositions = a.get('timing_dispositions', {})
    retired = a.get('superseded_records', [])
    retired_count = 0
    dispositions_valid = True
    for name, d in dispositions.items():
        old = read(LANE / 'runs' / name / 'output/summary.json')
        replacement = read(LANE / 'runs' / d['replacement_run'] / 'output/summary.json')
        retired_count += len(old['config']['targets'])
        dispositions_valid &= not old['gate_passed'] and old['agreement_passed'] and len(old['attempts']) == 3
        dispositions_valid &= replacement['config']['technical_replacement_for'] == name
        dispositions_valid &= all(r['timing_job'] != old['job_id'] for r in a['records'])
    checks['technical_dispositions_preserve_failed_measurements'] = bool(
        dispositions_valid and len(retired) == retired_count and all(not r['qualified'] for r in retired))
    input_hashes = {}
    hashes_consistent = True
    for p in (LANE / 'runs').glob('hoat-*/output/summary.json'):
        for source, sha in read(p).get('input_sha256', {}).items():
            hashes_consistent &= source not in input_hashes or input_hashes[source] == sha
            input_hashes[source] = sha
    checks['shared_model_inputs_unchanged_between_jobs'] = bool(hashes_consistent)
    checks['jobs_terminal'] = all(
        j['state'] in ('COMPLETED', 'FAILED') for j in a['accounting']['jobs'])
    checks['budget'] = a['accounting']['allocated_gpu_seconds'] <= a['accounting']['budget_gpu_seconds']
    if not pre_cleanup:
        checks['namespace_deleted'] = bool(
            a['storage']['namespace_removed'] and not a['storage']['namespace_exists_after'])
    exact_samples = True
    for p in (LANE / 'runs').glob('hoat-timing-*/output/summary.json'):
        v = read(p)
        if v['config'].get('smoke'):
            continue
        final = v['attempts'][-1]
        exact_samples &= set(final['cases']) == {str(i) for i in range(0, 128, 16)}
        exact_samples &= all(len(xs) == 9 for case in final['cases'].values() for xs in case.values())
        exact_samples &= all(
            len(c['errors']) == v['config']['intervals'] + 1
            for case in final['checks'].values() for c in case.values())
        for name, pool in v['pooled'].items():
            values = [x for case in final['cases'].values() for x in case[name]]
            exact_samples &= pool['median_ms'] == float(np.median(values))
    checks['timing_cases_frames_and_pooled_medians'] = bool(exact_samples)
    checks['dense_errors_include_outputs'] = all(
        v['stats'][next(k for k in v['stats'] if k != '5')]['worst'] >= v['stats']['5']['worst'] - 1e-14
        for v in a['model_outliers'])
    partition_ok = True
    for scope in ('table', 'all_requested'):
        for b in (5, 10, 20):
            for stat in ('worst', 'median'):
                groups = [a['width_ranges'][f'{scope}_{w}_b{b}_{stat}']['qualified']
                          for w in ('width64', 'without_width64')]
                groups = [g for g in groups if g]
                union = a['width_ranges'][f'{scope}_all_widths_b{b}_{stat}']['qualified']
                partition_ok &= union == a['ranges'][f'{scope}_b{b}_{stat}']['qualified']
                if groups:
                    partition_ok &= union['count'] == sum(g['count'] for g in groups)
                    partition_ok &= union['min'] == min(g['min'] for g in groups)
                    partition_ok &= union['max'] == max(g['max'] for g in groups)
    checks['width_partitions'] = bool(partition_ok)
    relative_lane = str(LANE.relative_to(Path.cwd()))
    changed = set(git('diff', '--name-only', '-z', BASE, '--', relative_lane).split('\0'))
    changed |= set(git('ls-files', '--others', '--exclude-standard', '-z', relative_lane).split('\0'))
    oversized = [p for p in changed if p and Path(p).is_file() and Path(p).stat().st_size > 50_000_000]
    checks['new_or_modified_file_size_limit'] = not oversized
    output = dict(checks=checks, all_passed=all(checks.values()),
                  aggregate_sha256=hashlib.sha256(aggregate.read_bytes()).hexdigest(),
                  scope='Full HOAT measurement coverage, all widths and applicable grids.',
                  stage='before namespace cleanup' if pre_cleanup else 'final after namespace cleanup')
    destination = 'hoat-precleanup-validation.json' if pre_cleanup else 'hoat-validation.json'
    (LANE / 'runs' / destination).write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output, indent=2))
    assert output['all_passed'], checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pre-cleanup', action='store_true')
    main(parser.parse_args().pre_cleanup)
