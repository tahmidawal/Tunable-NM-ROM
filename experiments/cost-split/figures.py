"""All numerical inputs for each figure come from its sibling JSON."""
import io
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, FuncFormatter
import numpy as np

DIR = Path(__file__).resolve().parent/'figures'
INK = '#172a40'
STYLE = {
    'encode':('#26869a','s','--'), 'solve':('#bd4b25','o','-'),
    'decode':('#7550a6','^','-.'),'I/O':('#267952','x',':'),'total':('#071b35','D','-'),
    'CC':('#3973c2','s','-'),'UB':('#ac7411','v','--'),
    'CNAB2':('#3973c2','s','-'),'FD-FFT':('#ac7411','v','--'),
    'Strip':('#88517d','<','-.'),'CG':('#7a7773','P','--'),'MGPCG':('#9d3459','*','-'),
    'Centered':('#ac7411','v','--'),'Strang':('#3973c2','s','-')
}
LABELS = {'CNAB2':'Spectral','Strip':'Spectral strip','I/O':'Encode + decode','MGPCG':'FD MG-PCG',
          'CG':'FD CG','FD-FFT':'FD FFT','Strang':'Spectral Strang','Centered':'Centered Strang',
          'solve':'March','encode':'Encode','decode':'Decode','total':'ROM total'}
NAMES = {'newton':'Newton','bicgstab':'BiCGStab','pressure':'pressure','viscous':'diffusion'}


def make(path):
    panels = json.loads(path.read_text())
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#adbac5',
                         'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
                         'axes.spines.right':False,'axes.spines.top':False,'axes.titleweight':'bold'})
    fig, axs = plt.subplots(len(panels),2,figsize=(12.8,5.4*len(panels)),squeeze=False,
                            gridspec_kw={'width_ratios':[1.48,1]})
    fig.subplots_adjust(left=.078,right=.982,bottom=.15/len(panels),top=1-.15/len(panels),
                        hspace=.64,wspace=.24)
    for (ax,it), p in zip(axs,panels):
        cfg = p['config']
        leg = cfg['name']+'   ·   width '+str(cfg['width'])
        ax.set_title(leg,loc='left',fontsize=13,pad=14)
        it.set_title('Iterations per time step',loc='left',fontsize=12,pad=14)
        d = cfg['d']
        for a in (ax,it):
            a.set_xscale('log')
            a.grid(True,which='major',color='#dde5e9',lw=.8)
            a.set_axisbelow(True)
            a.set_xlabel(r'Problem size $n=L^d$')
            a.set_xlim(cfg['sizes'][0]**d*.8,cfg['sizes'][-1]**d*1.22)
            a.tick_params(length=3)
        ax.set_yscale('log')
        ax.set_ylabel('Wall time per query (ms)')
        if p['curves']['solve']['registered']:
            sizes = p['curves']['solve']['sizes']
            ax.axvspan(sizes[0]**d,sizes[-1]**d,color='#ebf2f6',zorder=-1)
        for name,curve in p['curves'].items():
            x = [n**d for n in curve['sides']]
            if not x:
                continue
            color,marker,line = STYLE[name]
            ax.plot(x,1000*np.array(curve['seconds']),line,color=color,marker=marker,
                    lw=2.1 if name in ('total','solve') else 1.5,ms=5,label=LABELS.get(name,name))
        series = {}
        for row in sorted(p['observations'],key=lambda y:y['side']):
            if not row['accepted']:
                continue
            for name,vals in row['iterations'].items():
                series.setdefault((row['method'],name),[]).append((row['n'],np.median(vals)))
        vals = [v for pairs in series.values() for n,v in pairs]
        if vals and min(vals)>0 and max(vals)/min(vals)>12:
            it.set_yscale('log')
            it.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{y:g}'))
            it.yaxis.set_major_locator(LogLocator(base=10,subs=(1,2,5)))
        elif vals:
            it.set_ylim(0,max(vals)*1.2)
        for (method,k),pairs in series.items():
            color,m,line = STYLE['solve' if k=='model' else method]
            if k=='model':
                label = ('Fixed sweeps' if p['tag'] in ('hard','fine') else 'Fixed point' if d==4 else 'ROM LM')
            else:
                label = method+' '+NAMES[k]
            x,y = zip(*pairs)
            first = k in ('model','newton','pressure')
            it.plot(x,y,'-' if first else '--',marker=m if first else '^',color=color,ms=5,
                    mfc=color if first else 'white',label=label,lw=1.7)
        it.set_ylabel('Median case average')
        for a,ncol in ((ax,4),(it,2)):
            a.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.185),
                     borderaxespad=0,ncol=ncol,fontsize=8.3,columnspacing=1.,handlelength=2.)
    buf = io.BytesIO()
    fig.savefig(buf,format='png',dpi=175,bbox_inches='tight',pad_inches=.22,facecolor='white')
    plt.close(fig)
    return buf.getvalue()


def render(check):
    for path in sorted(DIR.glob('*.json')):
        data = make(path)
        dst = path.with_suffix('.png')
        if check:
            assert dst.read_bytes()==data,dst
        else:
            dst.write_bytes(data)


if __name__=='__main__':
    render('--check' in sys.argv)
