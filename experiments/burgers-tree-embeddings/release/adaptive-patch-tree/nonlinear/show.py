import sys, json
for f in sys.argv[1:]:
    for r in json.load(open(f)):
        print(r['tag'], r['case'][:4], 'L%d' % r['level'], 'nq', r['nq'], 'dt', r['dt'], 'pen', r['pen'], 'refit', r['refit'], 'f32', r['f32'], r['status'][:8], [round(100*e, 2) for e in r['errors']], 'rep', [round(100*e, 2) for e in r.get('representation', [])], 'warm', round(r['warm_seconds'], 2), 'solve', round(r['solve_seconds'], 2), 'cond', round(max(d['max'] for d in r['diag']), 1))
