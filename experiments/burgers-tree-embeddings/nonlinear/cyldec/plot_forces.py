"""Generate a phase-aligned force inspection figure from named retained histories."""
import common as C
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench import cylinder_case as CY

fig,axs=plt.subplots(1,3,figsize=(12,3.7),constrained_layout=True)
for job,label in [('cypoly02','Cubic, maximum level 4'),('cypoly03','Quadratic, maximum level 5')]:
    record=json.loads((C.HERE/'evidence'/f'{job}-forces.json').read_text());row=record['rows'][0]
    path=C.HERE/row['history_path'];assert C.sha(path)==row['history_sha256']
    cycle=row['statistics']['complete_cycles'][-1];t0=cycle['begin'];t1=cycle['end'];phase=np.linspace(0,1,501)
    with np.load(path) as h:
        for ax,key in zip(axs,('cd','cl','dp')):
            ax.plot(phase,np.interp(t0+(t1-t0)*phase,h['t'],h[key]),label=label,lw=1.8)
for ax,key,label in zip(axs,('CD_max','CL_max','dp'),(r'$C_D$',r'$C_L$',r'$\Delta p$')):
    if key!='dp':ax.axhline(CY.REFERENCE[key],ls='--',c='black',lw=1,label='Benchmark maximum')
    else:ax.plot(.5,CY.REFERENCE[key],'k*',ms=10,label='Benchmark at half period')
    ax.set(xlabel='Phase from positive lift maximum',ylabel=label,xlim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=7,loc='best')
fig.suptitle('Developed Re100 force cycles — numerical sensitivity checks pending')
(C.HERE/'figures').mkdir(exist_ok=True);fig.savefig(C.HERE/'figures/polynomial-forces.png',dpi=170);plt.close(fig)
