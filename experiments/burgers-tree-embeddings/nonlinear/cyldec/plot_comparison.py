"""Plot the actual final cold force histories; no solver or timing is rerun."""
import common as C
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    source=C.HERE/'evidence/final-comparison.json';data=json.loads(source.read_text());proof=[]
    for panel in data['panels']:
        re=next(iter(panel['methods'].values()))['cold']['invocation_config']['re']
        if re==95.:
            ref=json.loads((C.HERE/'evidence/reference95.json').read_text())['single_cycle_statistics']
        else:
            assert re==100.
            original=json.loads((C.HERE/'evidence'/f"{panel['job']}-forces.json").read_text())
            ref=original['rows'][0]['reference']
        fig,axs=plt.subplots(1,3,figsize=(12,3.7),constrained_layout=True);rows=[]
        for method,label,color in [('trained','Trained nonlinear','#7352b0'),('pod','Same-size POD','#c57427'),('native','Natural polynomial','#18856a')]:
            row=panel['methods'][method]['cold'];assert row['status']=='ok'
            path=C.HERE/row['history_path'];assert C.sha(path)==row['history_sha256']
            t0,t1=row['single_cycle_interval'];phase=np.linspace(0,1,501)
            with np.load(path) as h:
                for ax,key in zip(axs,('cd','cl','dp')):
                    ax.plot(phase,np.interp(t0+(t1-t0)*phase,h['t'],h[key]),label=label,c=color,lw=1.7)
            rows.append(dict(method=method,key=row['key'],panel=row['panel'],history=row['history_path'],
                             history_sha256=row['history_sha256'],cycle=[t0,t1]))
        for ax,key,label in zip(axs,('CD_max','CL_max','dp'),(r'$C_D$',r'$C_L$',r'$\Delta p$')):
            if key=='dp':ax.plot(.5,ref[key],'k*',ms=9,label='Reference at half period')
            else:ax.axhline(ref[key],ls='--',c='black',lw=1,label='Reference maximum')
            ax.set(xlabel='Phase from positive lift maximum',ylabel=label,xlim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=7,loc='best')
        fig.suptitle(f'Final cold Re{re:g}: last complete developed force period')
        image=C.HERE/'figures'/f'final-forces-{re:g}.png';fig.savefig(image,dpi=170);plt.close(fig)
        proof.append(dict(job=panel['job'],reynolds=re,rows=rows,figure=str(image.relative_to(C.HERE)),figure_sha256=C.sha(image)))
    C.save(C.HERE/'evidence/final-force-figures.json',dict(comparison_sha256=C.sha(source),figures=proof,
        note='Phase-aligned cold histories only. Lines use interpolation for display; tabulated extrema use the recorded quadratic estimator.'))
if __name__=='__main__':main()
