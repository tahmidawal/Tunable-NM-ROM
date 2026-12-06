"""Plot one checksum-retained, same-job sweep without mixing hardware timings."""
import argparse
import json
import os
from pathlib import Path
import common as C
os.environ['MPLCONFIGDIR']=str(C.HERE/'out/.mplcache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ap=argparse.ArgumentParser();ap.add_argument('job');a=ap.parse_args()
assert a.job.startswith('ns2') and a.job.isalnum()
src=C.HERE/'out'/a.job/'solve.json';d=json.loads(src.read_text())
keep=json.loads(src.with_name('retained.json').read_text())
assert C.sha(src)==next(r['sha256'] for r in keep['files'] if r['file']==str(src.relative_to(C.HERE)))
assert d['status']=='complete'
names={'released':'Released compressible polynomial','poly':'Incompressible polynomial','dec':'Trained nonlinear','pod':'Equal-size POD'}
colors={'released':'#292d34','poly':'#2374ab','dec':'#d36135','pod':'#43865c'}
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
for i,case in enumerate(('nsA_thick','nsB_thin')):
    for mode in names:
        modes=[r for r in d['rows'] if r['case']==case and r['method']==mode]
        for N in sorted({r.get('N',0) for r in modes}):
            rows=[r for r in modes if r.get('N',0)==N]
            rows.sort(key=lambda r:r.get('tol',float(r.get('setting','0:0:0').split(':')[1])),reverse=True)
            if not any(r['status']=='ok' for r in rows):continue
            # A failed threshold breaks the line; never interpolate across it.
            x=np.array([100*r['worst_evolved'] if r['status']=='ok' else np.nan for r in rows])
            label=names[mode]+(f' (N={N})' if N else '')
            style=dict(color=colors[mode],marker='o' if N<=256 else 's',markersize=4,linewidth=1.3,label=label)
            axes[i,0].plot(x,[r['mean_unknowns'] if r['status']=='ok' else np.nan for r in rows],**style)
            y=np.array([r['warm_seconds_median'] if r['status']=='ok' else np.nan for r in rows])
            lo=np.array([min(r['warm_seconds']) if r['status']=='ok' else np.nan for r in rows]);hi=np.array([max(r['warm_seconds']) if r['status']=='ok' else np.nan for r in rows])
            axes[i,1].errorbar(x,y,yerr=[y-lo,hi-y],capsize=2,**style)
    failures=[f"{m}: {sum(r['status']!='ok' for r in d['rows'] if r['case']==case and r['method']==m)}" for m in names if any(r['status']!='ok' for r in d['rows'] if r['case']==case and r['method']==m)]
    for j in range(2):
        ax=axes[i,j];ax.set_xscale('log');ax.set_yscale('log')
        ax.set_title(case);ax.set_xlabel('Worst output-time velocity error (%)')
        ax.set_ylabel('Mean evolved unknowns' if j==0 else 'Median warm solve seconds')
        ax.grid(True,which='major',alpha=.2)
        if failures:ax.text(.02,.02,'Failed/ineligible settings — '+', '.join(failures),transform=ax.transAxes,fontsize=8)
for ax in axes[:,0]:
    if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
fig.suptitle(f"{a.job} · Slurm {keep['job']} · all methods on the same A100\nLines follow refinement thresholds; whiskers show every warm repetition; failures remain in SUMMARY.md",fontsize=11)
dst=C.HERE/'out/figures';dst.mkdir(parents=True,exist_ok=True)
fig.savefig(dst/f'{a.job}.png',dpi=180)
print(dst/f'{a.job}.png')
