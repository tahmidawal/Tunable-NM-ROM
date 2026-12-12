"""Extract compact tables for the convergence / complexity study from committed source JSONs (no GPU, no new numbers).

Every source is a file committed on this branch (merged from its lane), pinned by sha256 in data/SOURCES.json.
Errors everywhere are the campaign's metric: e = max_{k=1..5} ||u(t_k) - R_ST(t_k)||_2 / ||R_ST(t_0)||_2 on the scoring
lattice (2D 257^2 nodes, 3D 63^3 interior), against the E0 second-order references (jcp-references, store 3ec3b549).

    /home/tahmid/Dev/.venv/bin/python experiments/conv-complexity/collect_sources.py
Outputs data/*.json and data/SOURCES.json.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DATA = HERE / 'data'

SRC = {
    'c2grid_e0': EXP / 'jcp-combined/checks/scores-c2grid-2d_e0.json',
    'c3grid_e0': EXP / 'jcp-combined/checks/scores-c3grid-3d_e0.json',
    'p1': EXP / 'jcp-p1-scaling/checks/analysis.json',
    'fom2d': EXP / 'jcp-fom2d/checks/match-final.json',
    'speed3d_pm': EXP / 'jcp-speed3d/checks/analysis-pm.json',
    'e0_summary': EXP / 'jcp-references/results/summary.json',
    'c2grid_analysis_e0': EXP / 'jcp-combined/checks/analysis-c2grid-2d_e0.json',
    'c3grid_analysis_e0': EXP / 'jcp-combined/checks/analysis3d-c3grid-3d_e0.json',
}
FOM2D_JOB_CONFIGS = {a: EXP / f'jcp-fom2d/configs/{a}.json' for a in ('fcc', 'fub', 'fub4k')}


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return json.loads(Path(p).read_text())


def put(name, obj):
    (DATA / name).write_text(json.dumps(obj, indent=1, sort_keys=True) + '\n')


def rom2d_time():
    """2D grid (jcp-combined c2grid, 38 cases dev6+val32, mesh 1024^2): per-case E0 errors by setting/form/scheme/dt/level."""
    s = load(SRC['c2grid_e0'])
    assert s['refs'] == '2d_e0'
    out = defaultdict(lambda: defaultdict(dict))
    for k, v in s['scores'].items():
        setting, form, scheme, dt, level, coh, c = k.split('|')
        out[f'{setting}|{form}|{scheme}|{level}'][dt][f'{coh}|{c}'] = v['ST']['worst']
    return dict(source='c2grid_e0', mesh=1024, metric='worst over t_k, k=1..5, vs E0 R_ST', arms={k: dict(v) for k, v in out.items()})


def rom3d_time():
    """3D grid (jcp-combined c3grid, 64 cases of cohort 923801 = E0 val64, mesh 65^3), archived scores ONLY.
    This lane's new runs are read separately by fits.py from their own score files (codex-code-1 item 2)."""
    s = load(SRC['c3grid_e0'])
    assert s['refs'] == '3d_e0'
    out = defaultdict(lambda: defaultdict(dict))
    src = defaultdict(set)

    def add(scores, tag):
        for k, v in scores.items():
            p = k.split('|')
            setting, rule, path = p[0], p[1], p[2]
            if path == 'vendor':
                continue
            if path == 'fs':                      # fs|scheme|dt|K
                _, scheme, dt, K = p[2:6]
                arm, lev = f'{setting}|fs|{scheme}|{K}', 'prod'
            else:                                 # ad|form|scheme|dt|level
                _, form, scheme, dt, lev = p[2:7]
                arm = f'{setting}|{form}|{scheme}|{lev}'
            dtn = f'{float(dt):.10g}'
            assert p[-1] not in out[arm][dtn], ('duplicate archived score', k)
            out[arm][dtn][p[-1]] = v['ref']['worst']
            src[arm].add(tag)
    add(s['scores'], 'c3grid')
    return dict(source=['c3grid_e0'], mesh=65, metric='worst over t_k, k=1..5, vs E0 R_ST (63^3 lattice)',
                arms={k: dict(v) for k, v in out.items()}, sources_per_arm={k: sorted(v) for k, v in src.items()})


def rom2d_mesh():
    """p1-scaling (jcp-p1-scaling): per-case E0 error by mesh and configuration; timing of init / evolve / decode by mesh."""
    a = load(SRC['p1'])
    err = {}
    for k, v in a['configurations'].items():
        mesh, name, scheme = k.split('|')
        if not name.startswith('R') or name.endswith('nom'):
            continue
        err.setdefault(f'{name}|{scheme}', {})[mesh] = v['e0_per_case']
    tim = {}
    for k, v in a['timing']['h_cost_n'].items():
        tim[k] = dict(v['descriptive_seconds'], gpu=a['timing'].get('gpu'), verdict=v['outcome'], R=v['R'], ci=v['ci'])
    return dict(source='p1', errors=err, timing=tim, timing_contract=a['timing']['h_cost_n']['R384|BE|frozen']['contract'])


def rom3d_mesh():
    """speed3d m1 (jcp-speed3d): per-case E0 errors and warm query time of the mesh-free ROM path by mesh; same-mesh FOM."""
    m = load(SRC['speed3d_pm'])['m1']
    rom = {}
    fom = {}
    for L, v in m['per_L'].items():
        for name, r in v['rom'].items():
            rom.setdefault(name, {})[L] = dict(e=r['e'], median=r['median'], worst=r['worst'])
        for key, f in v.get('fom', {}).items():
            fom.setdefault(key, {})[L] = {k: f[k] for k in f if k in ('key', 'median', 'worst', 'seconds_warm', 'n_cases',
                                                                         'scored', 'converged', 'calibration_status')}
    secs = {name: v['seconds'] for name, v in m['H41'].items()}
    return dict(source='speed3d_pm', label=m['label'], gpu=m['gpu'], rom=rom, rom_seconds=secs, fom=fom,
                fom_keys_sample=sorted(fom)[:10])


def fom2d_ladder():
    """jcp-fom2d C1 ladder: every admissible configuration with screening cost, median and worst E0 error (38 cases)."""
    d = load(SRC['fom2d'])
    pts = {fam: d['pareto'][fam]['points'] for fam in d['pareto']}
    jobs = {j['dir'].split('ladder_')[-1]: j['job_id'] for j in d['jobs']}
    owner = {}                                     # configuration (family, L, dt) -> ladder attempt (codex-code-1 item 8)
    for att, f in FOM2D_JOB_CONFIGS.items():
        fd = load(f)['fd']
        fd = json.loads(fd.replace("'", '"')) if isinstance(fd, str) else fd
        for fam, L, dt in fd:
            assert (fam, int(L), float(dt)) not in owner, ('configuration in two jobs', fam, L, dt)
            owner[(fam, int(L), float(dt))] = att
    for fam, P in pts.items():
        for q in P:
            if q['key'].startswith('fd|'):
                _, f_, L, dt, _ = q['key'].split('|')
                att = owner[(f_, int(L[1:]), float(dt))]
                q['attempt'], q['job_id'] = att, jobs[att]
    return dict(source='fom2d', population=d['population'], gpus=d['gpus'], label=d['label'], points=pts, jobs=jobs,
                cost_definition='screening cost = warm lattice-contract time on dev6 cases 0-1 (3 repetitions), one H200 per '
                                'job; configurations of different jobs are not compared in cost fits')


def fom_ref_orders():
    """E0 references (jcp-references): per-case Richardson order p of the full-order central-difference solver at the
    five output times, three nested levels (2D L = 2048/4096/8192, 3D L = 128/256/512). Kind ST: Crank-Nicolson with
    dt proportional to h (space-time order); kind S: backward Euler at fixed dt0 = 0.005 (space order). Cohorts used by
    this lane only (2D dev6 + val32, 3D val64); every accepted case."""
    d = load(SRC['e0_summary'])
    out, excluded = {}, {}
    for dim, cohorts in (('2', ('dev6', 'val32')), ('3', ('val64',))):
        rows = []
        for c in d['dims'][dim]['cases']:
            if c['cohort'] in cohorts and c['outcome'] != 'accepted':
                excluded.setdefault(dim, []).append(dict(cohort=c['cohort'], case=int(c['case']), kind=c['kind'],
                                                         outcome=c['outcome']))
            if c['cohort'] in cohorts and c['outcome'] == 'accepted':
                rows.append(dict(cohort=c['cohort'], case=int(c['case']), kind=c['kind'], p=[float(x) for x in c['p']],
                                 levels=[int(x) for x in c['levels']], refined=bool(c['refined'])))
        out[dim] = rows
    calib = {dim: {k: d['calib'][dim][k] for k in ('d1', 'x1') if k in d['calib'][dim]} for dim in ('2', '3')}
    g2 = [g for g in d['gates'] if g.get('gate') == 'G2']
    return dict(source='e0_summary', store_version=d['store_version'], cases=out, excluded=excluded, calibration=calib,
                G2=g2, note='G2 = manufactured-solution order gate (true and observed orders, effectivity); calib d1/x1 '
                            'as stored by the E0 lane (not used for claims here)')


def anchors():
    """Distance between the two time-converged anchors (GAL-BDF2 at dt0/8 and dt0/16, tight) per width, as computed by
    jcp-combined's analyses: 2D median only (analysis-c2grid-2d_e0 'anchor_median_all' of the dt0/16 arm); 3D per case
    ('anchor' list of the dt0/16 arm of each setting). Used to bound the residual time error of the width floor."""
    a2 = load(SRC['c2grid_analysis_e0'])['arms']
    a3 = load(SRC['c3grid_analysis_e0'])['settings']
    out = {'2d': {}, '3d': {}}
    for w in ('R128', 'R256', 'R384', 'R512'):
        x = a2[f'{w}|GAL|BDF2|0.0003125|tight']
        out['2d'][w] = dict(anchor_distance_median=float(x['anchor_median_all']), median_ST=float(x['median_ST']),
                            cases=int(x['cases']), verified=int(x['verified']))
    for w in ('W256', 'W512', 'W768', 'W1024'):
        x = a3[w]['arms']['ad|GAL|BDF2|0.000625|tight']
        out['3d'][w] = dict(anchor_distance=[float(v) for v in x['anchor']], anchor_distance_median=float(x['anchor_median_all']),
                            median_ref=float(x['median_ref']), valid=x['valid'])
    return dict(source=['c2grid_analysis_e0', 'c3grid_analysis_e0'], anchors=out)


def quadrature():
    a = load(SRC['p1'])['p1e']
    return dict(source='p1', p1e=a)


def kernels():
    a = load(SRC['p1'])
    return dict(source='p1', kernels_2d=a['kernels_2d']['verdicts'], kernels_3d=a['kernels_3d']['verdicts'],
                order_check=a['order'])


def main():
    DATA.mkdir(exist_ok=True)
    put('rom2d_time.json', rom2d_time())
    put('rom3d_time.json', rom3d_time())
    put('rom2d_mesh.json', rom2d_mesh())
    put('rom3d_mesh.json', rom3d_mesh())
    put('fom2d_ladder.json', fom2d_ladder())
    put('quadrature.json', quadrature())
    put('kernels.json', kernels())
    put('fom_ref_orders.json', fom_ref_orders())
    put('anchors.json', anchors())
    srcs = {k: dict(path=str(v.relative_to(EXP.parent)), sha256=sha_file(v)) for k, v in SRC.items()}
    srcs.update({f'fom2d_config_{a}': dict(path=str(v.relative_to(EXP.parent)), sha256=sha_file(v))
                 for a, v in FOM2D_JOB_CONFIGS.items()})
    put('SOURCES.json', srcs)
    print('wrote', sorted(p.name for p in DATA.glob('*.json')))


if __name__ == '__main__':
    main()
