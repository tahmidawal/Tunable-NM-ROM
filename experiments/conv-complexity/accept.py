"""Acceptance record of one production attempt (A2.6, codex-code-3 items 1-3): written by process.sh only after every
processing step succeeded; fits.py admits an attempt only with a valid record whose hashes match the files on disk.

Checks: the result's configuration equals configs/<attempt>.json except the staged reference-path placeholders; the
output manifest lists exactly the files present in output/ and every hash matches; the job's own log shows the GPU
preflight, x64, highest precision and ALL-DONE; the gate passed (2D: G1a too; 3D: every setting's G-FS1 'exact'); score
keys equal the result rows exactly (both directions); the self-convergence file covers every configured setting with at
least one time ladder. Records the sha256 of result.json, every coefficient archive, the gate, the E0 scores and the
self-convergence file.

    python accept.py --attempt <attempt>          (exit 1 and no record on any failure)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROD = ['c2oR128', 'c2oR256', 'c2oR384', 'c2oR512', 'c3fW256', 'c3fW512', 'c3fW768', 'c3fW1024']
PLACEHOLDER = {'refined_ref': ('REF3D', 'refs/ref_923801.npz'), 'refs': ('REFS_DIR', 'refs')}
NS = '/cluster/tufts/paralab/tawal01/conv-cx'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def halving(dts):
    s = sorted(set(dts), reverse=True)
    return sorted(x for x, y in zip(s, s[1:]) if abs(x / y - 2.) < 1e-9)


def expected_ladders(dim, res):
    """{setting: {time: {tag: [coarse steps]}, cases: n, quad: bool}} derived from the result rows alone."""
    from collections import defaultdict
    lad = defaultdict(lambda: defaultdict(set))
    cases, quad = defaultdict(set), defaultdict(bool)
    for r in res['rows']:
        n = r['setting']
        if dim == 2:
            p = r['run'].split('|')
            cases[n].add(f"{r['cohort']}|{r['case']}")
            if len(p) > 4:
                quad[n] = True
                continue
            lad[n][f'{p[0]}|{p[1]}|{p[3]}'].add(float(p[2]))
        else:
            p = r['spec'].split('|')
            cases[n].add(r['case'])
            if p[0] == 'vendor':
                continue
            if p[0] == 'fs':
                lad[n][f'fs|{p[1]}|{p[3]}'].add(float(p[2]))
            else:
                lad[n][f'ad-{p[1]}|{p[2]}|{p[4]}'].add(float(p[3]))
    out = {}
    for n in cases:
        t = {tag: halving(d) for tag, d in lad[n].items()}
        out[n] = dict(time={k: v for k, v in t.items() if v}, cases=len(cases[n]), quad=quad[n])
    return out


def record_path(a):
    return HERE / 'checks' / f'accept-{a}.json'


def verify(a):
    """Return (record, problems). The record is what accept-<a>.json must contain."""
    probs = []
    dim = 2 if a.startswith('c2o') else 3
    D = HERE / 'runs' / a / 'archive'
    out = D / 'output'
    res = json.loads((out / 'result.json').read_text())
    cfg, reg = res['config'], json.loads((HERE / 'configs' / f'{a}.json').read_text())
    for k, (lit, _) in PLACEHOLDER.items():                      # a literal placeholder in a result is never accepted
        if cfg.get(k) == lit:
            probs.append(f'unsubstituted placeholder {k}')
    for k in set(cfg) | set(reg):
        if cfg.get(k) == reg.get(k):
            continue
        ph = PLACEHOLDER.get(k)
        if ph and reg.get(k) == ph[0] and cfg.get(k) == f'{NS}/{a}/{ph[1]}':
            continue
        probs.append(f'config differs from configs/{a}.json at {k!r}')
    if not res.get('complete') or cfg.get('smoke') or cfg.get('attempt') != a:
        probs.append('result incomplete, smoke, or attempt name mismatch')
    man = {}
    for line in (D / 'OUTPUTS.sha256').read_text().splitlines():
        h, p = line.split(None, 1)
        man[p.strip()] = h
    present = {f'output/{p.name}' for p in out.iterdir() if p.is_file()}
    if set(man) != present:
        probs.append(f'manifest {sorted(man)} != files present {sorted(present)}')
    for p, h in man.items():
        if (D / p).exists() and sha(D / p) != h:
            probs.append(f'hash mismatch {p}')
    log = (D / 'logs' / f"{res['job_id']}.out").read_text()
    for pat in ('jax_backend=gpu', 'x64=True', 'precision=highest', 'ALL-DONE'):
        if pat not in log:
            probs.append(f'job log lacks {pat}')
    C = HERE / 'checks'
    files = dict(gate=C / (f'gscore-{a}.json' if dim == 2 else f'scores-{a}-3d_first_order.json'),
                 e0=C / f'scores-{a}-{dim}d_e0.json', selfconv=C / f'selfconv-{a}.json')
    g, e, s = (json.loads(files[k].read_text()) for k in ('gate', 'e0', 'selfconv'))
    rsha = sha(out / 'result.json')
    for k, x in (('gate', g), ('e0', e), ('selfconv', s)):
        if x.get('result_sha256') != rsha:
            probs.append(f'{k} not bound to this result.json')
    if g['gate']['status'] != 'pass':
        probs.append('gate not passed')
    if dim == 2:
        if not g['gate'].get('g1a_all_passed'):
            probs.append('G1a not passed')
        rows = {f"{r['setting']}|{r['run']}|{r['cohort']}|{r['case']}" for r in res['rows']}
    else:
        for n, v in res['settings'].items():
            if v.get('G_FS1', {}).get('outcome') != 'exact':
                probs.append(f'G-FS1 of {n} not exact')
        rows = {f"{r['setting']}|{r['rule']}|{r['spec']}|{r['case']}" for r in res['rows']}
    if set(e['scores']) != rows:
        probs.append(f'E0 score keys != result rows ({len(set(e["scores"]) - rows)} extra, {len(rows - set(e["scores"]))} missing)')
    names = {x['name'] for x in cfg['settings']}
    if set(s['settings']) != names:
        probs.append('self-convergence settings differ from the configuration')
    else:
        exp = expected_ladders(dim, res)                         # exact ladder / step / case coverage (codex-code-4 item 1)
        for n in names:
            S = s['settings'][n]
            got = {tag: sorted(float(d) for d in byd) for tag, byd in S['time'].items()}
            if got != exp[n]['time']:
                probs.append(f'self-convergence ladders of {n} differ from the result rows')
            ncase = exp[n]['cases']
            if any(len(v) != ncase for byd in S['time'].values() for v in byd.values()):
                probs.append(f'self-convergence case count of {n} differs from {ncase}')
            if dim == 2 and bool(S.get('quad')) != exp[n]['quad']:
                probs.append(f'quadrature panel of {n} missing or unexpected')
    rec = dict(attempt=a, dim=dim, job_id=res['job_id'], result_sha256=rsha,
               archives={p.name: sha(p) for p in sorted(out.glob('W_*.npz'))},
               files={k: dict(path=str(p.relative_to(HERE)), sha256=sha(p)) for k, p in files.items()})
    return rec, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--attempt', required=True, choices=PROD)
    a = ap.parse_args().attempt
    record_path(a).unlink(missing_ok=True)
    rec, probs = verify(a)
    if probs:
        print('NOT ACCEPTED', a, *probs, sep='\n  ')
        sys.exit(1)
    record_path(a).write_text(json.dumps(rec, indent=1, sort_keys=True) + '\n')
    print('ACCEPTED', a)


if __name__ == '__main__':
    main()
