"""In-memory smoke. Historical numbers as fixtures only. Do not write report files."""
from make_report import render
from combine import describe,load,C,clean,Path
from xml.etree import ElementTree
d=load(Path('checks/decision.json'))
prior=load(Path('../conv-ns2d/v3/checks/fits.json'))
original=dict(GAL=prior['q4']['GAL'],LSPG=prior['extension']['refined'],projection=prior['extension']['projection'],match=prior['match'])
jobs={'match':dict(prior['inventory']['match2'],attempt='match')}
levels={}
for k in ('GAL','LSPG'):
    levels[k]=[dict(original[k],slope=original[k]['rate'],repaired=False,converged=True,steps=C['steps'][-1],projection=original['projection'],checks=[[0]*4]*3)]
fixture=dict(config=C,baseline=dict(same_fields=True,width_fits=True,classical_calls=0),criteria=dict(rise=.1,upper=.1,confidence=.95),choice=d,post=describe(d['proofs']),old=original,history=prior['inventory'],floors=levels,match=prior['match'],rep_gaps=[0,0],jobs=jobs,hours=0,reserved=0)
fixture.update(training=load(Path("runs/refitx2/archive/output/result.json"))["meta"]["training"],banks={k:load(Path("runs")/(k+"x2")/"archive/output/result.json")["meta"]["bank"] for k in ("original","refit")})
r=render(clean(fixture))
assert r==render(clean(fixture))
ElementTree.fromstring(r['widths.svg'])
print('In-memory render using archival fixtures passed')
