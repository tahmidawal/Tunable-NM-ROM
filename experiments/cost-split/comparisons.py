"""Descriptive summaries derived from accepted query medians and the offline benchmark."""
from math import isclose, isfinite
from statistics import median


def compare(p):
    rows = [r for r in p['observations'] if r['accepted']]
    top = p['config']['sizes'][-1]
    end = {r['method']:r for r in rows if r['side']==top}
    model = end['Model']
    classical = end[p['claim']['fastest']]
    def query(r):
        method = r['method']
        key = 'total' if method=='Model' else method
        t = median(r['medians'][key])
        c = p['curves'][key]
        assert isclose(t,c['seconds'][c['sides'].index(r['side'])],rel_tol=1e-13)
        assert isfinite(t) and t>0 and median(r['errors'])==r['median']
        return dict(method=method,side=r['side'],seconds=t,median_error=r['median'],steps=r['steps'])
    rom = query(model)
    ref = query(classical)
    eligible = [query(r) for r in rows if r['method']!='Model' and r['median']<=model['median']]
    pick = min(eligible,key=lambda r:(r['seconds'],r['side'],r['method'])) if eligible else None
    return dict(job=p['job']['id'],model=rom,classical=ref,
                error_ratio=rom['median_error']/ref['median_error'],
                post_data=dict(eligible=len(eligible),selected=pick,
                               time_multiple=pick['seconds']/rom['seconds'] if pick else None))


def build_summary(data,basis):
    plan = data['plan']
    if basis:
        assert (basis['jax_backend'],basis['dtype'],basis['precision'])==('gpu','float64','highest')
        assert basis['reps']==plan['reps'] and basis['burn']==plan['burn']
    builds = []
    for tag in ('b2','b3'):
        cfg = plan['panels'][tag]
        if basis:
            measured = basis['panels'][tag]
            assert measured['config']==cfg and measured['simulation']==data['panels'][tag]['job']['id']
            assert [r['side'] for r in measured['rows']]==cfg['sizes']
        for i,L in enumerate(cfg['sizes']):
            nrows = (L-1)**cfg['d']
            size = nrows*cfg['width']*8
            cell = dict(tag=tag,side=L,rows=nrows,width=cfg['width'],bytes=size,GB=size/1e9)
            if basis:
                row = measured['rows'][i]
                assert row['bytes']==size and len(row['seconds'])==len(row['checks'])==plan['reps']
                assert all(t>0 and isfinite(t) for t in row['seconds'])
                for check in row['checks']:
                    assert check['worst']<plan['audit']
                    assert len(check['controls'])==plan['cases']
                    assert all(len(pair)==2 and min(pair)>plan['negative'] for pair in check['controls'])
                cell.update(seconds=median(row['seconds']),minimum=min(row['seconds']),
                            maximum=max(row['seconds']),worst=max(c['worst'] for c in row['checks']))
            builds.append(cell)
    return dict(panels={k:compare(p) for k,p in data['panels'].items()},
                basis_job=basis['job'] if basis else None,basis=builds)
