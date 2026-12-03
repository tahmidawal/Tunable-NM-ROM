"""Compact view of run_adaptive JSON files: python show.py FILE.json [...]; one line per config, columns per case: worst error % / warm s / steps."""
import sys, json
for f in sys.argv[1:]:
    rows = json.load(open(f)); cfgs = list(dict.fromkeys(r['config'] for r in rows)); cases = list(dict.fromkeys(r['case'] for r in rows)); base = cfgs[0]
    print('==', f, rows[0]['meta'].get('gpu'), '| base:', base, '| cases:', ' '.join(cases))
    for c in cfgs:
        cells = []
        for k in cases:
            r = [x for x in rows if x['config'] == c and x['case'] == k]
            cells.append('%5.2f%% %5.2fs %4d st %5d unk' % (100*r[0]['worst_evolved'], r[0]['warm_seconds'], r[0]['steps'], r[0]['mean_unknowns']) if r and 'worst_evolved' in r[0] else ('  FAILED: '+r[0]['status'][:12] if r else '   -   '))
        short = c.replace(base+',', '+ ') if c != base else '(base)'
        print('  %-58s' % short[:58], ' | '.join(cells))
