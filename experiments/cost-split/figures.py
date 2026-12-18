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
from comparisons import compare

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

def error_panel(ax,p):
    """One error per physical prediction at the last valid point of its curve."""
    ax.set_axis_off()
    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    ax.set_title('Median error',loc='left',fontsize=12,pad=26)
    ax.text(0,1.035,'Last accepted side  ·  provisional',fontsize=9,color='#516678')
    def label(y,method,side,error,color,weight):
        for x,s,align in [(.07,method,'left'),(.67,side,'right'),(1.,error,'right')]:
            ax.text(x,y,s,va='center',ha=align,fontsize=8.8,color=color,fontweight=weight)
    label(.942,'Output',r'$L$','Error','#526779','bold')
    ax.axhline(.888,color='#bfccd5',lw=.8)
    obs = {(r['method'],r['side']):r for r in p['observations'] if r['accepted']}
    names = ['total']+[k for k in p['curves'] if (k,p['curves'][k]['sides'][-1]) in obs]
    for idx,key in enumerate(names):
        method = 'Model' if key=='total' else key
        L = p['curves'][key]['sides'][-1]
        row = obs[method,L]
        y = .824-idx*.097
        color,marker,_ = STYLE[key]
        ax.plot(.02,y,marker,color=color,ms=5)
        label(y,'ROM' if key=='total' else LABELS.get(key,key),f'{L}',f"{100*row['median']:.4g}%",
              INK,'bold' if key=='total' else 'normal')
    ax.axhline(.26,color='#bfccd5',lw=.8)
    k = p['claim']['fastest']
    c = compare(p)
    ax.text(0,.196,f"Error ratio at $L={c['model']['side']}$",fontsize=9,color='#506679')
    ax.text(0,.113,f"ROM / {LABELS.get(k,k)}     {c['error_ratio']:.4g}×",fontsize=10.2,fontweight='bold')
    ax.text(0,.012,'Accuracy differs across methods.',fontsize=8.8,color='#7c492c')


def guides(ax):
    """Place exact power laws in open parts of the log–log plot."""
    xlim,ylim = np.log(ax.get_xlim()),np.log(ax.get_ylim())
    dx,dy = np.diff(xlim).item(),np.diff(ylim).item()
    x = np.linspace(.02,.98,161)
    traces = []
    for curve in ax.lines:
        u,v = np.log(curve.get_xydata()).T
        traces.append(np.interp(x,(u-xlim[0])/dx,(v-ylim[0])/dy,left=10.,right=10.))
    for power in (1,0):
        best = None
        for left in np.linspace(.035,.72,14):
            right = left+.18
            mask = (x>=left-.012)&(x<=right+.075)
            slopes = power*dx/dy*(np.minimum(x,right)-right)
            for top in np.linspace(.94,.13,21):
                v = top+slopes
                if min(v[mask])<.05:
                    continue
                gap = np.min(np.abs(np.asarray(traces)[:,mask]-v[mask]))
                score = min(gap,.15)-.04*left+.02*top
                if best is None or score>best[0]:
                    best = score,left,right,top,mask,v
        _,left,right,top,mask,v = best
        traces.append(np.where(mask,v,10.))
        u = np.array([left,right])
        ax.plot(np.exp(xlim[0]+dx*u),np.exp(ylim[0]+dy*top+power*dx*(u-right)),
                color='#465b6b',ls=(0,(3,2)),lw=1.25,scalex=False,scaley=False)
        ax.text(right+.012,top,fr'$n^{power}$',transform=ax.transAxes,va='center',
                fontsize=10,color='#31495d')




def make(path):
    panels = json.loads(path.read_text())
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#adbac5',
                         'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
                         'axes.spines.right':False,'axes.spines.top':False,'axes.titleweight':'bold'})
    fig, axs = plt.subplots(len(panels),3,figsize=(16.4,5.65*len(panels)),squeeze=False,
                            gridspec_kw={'width_ratios':[1.65,1.08,.85]})
    fig.subplots_adjust(left=.062,right=.982,bottom=.15/len(panels),top=1-.15/len(panels),
                        hspace=.71,wspace=.255)
    for (ax,it,err), p in zip(axs,panels):
        cfg = p['config']
        leg = cfg['name']+'   ·   width '+str(cfg['width'])
        ax.set_title(leg,loc='left',fontsize=12.5,pad=26)
        it.set_title('Iterations per time step',loc='left',fontsize=12,pad=26)
        error_panel(err,p)
        fit = p['curves']['solve']
        lo,hi = fit['sizes'][0],fit['sizes'][-1]
        mode = 'Registered' if fit['registered'] else 'Post-data' if fit['post_data'] else 'Descriptive'
        shade = '#dfeff4' if fit['registered'] else '#f7ecdc'
        ax.text(0,1.035,f'{mode} march fit shaded  ·  $L={lo}$ to $L={hi}$  ·  Different errors, no matched speedup',
                transform=ax.transAxes,fontsize=9,color='#516678')
        it.text(0,1.035,'Same fit window  ·  counts per solver step',transform=it.transAxes,
                fontsize=9,color='#516678')
        d = cfg['d']
        for a in (ax,it):
            a.axvspan(lo**d,hi**d,color=shade,zorder=-1)
            a.set_xscale('log')
            a.grid(True,which='major',color='#dde5e9',lw=.8)
            a.set_axisbelow(True)
            a.set_xlabel(r'Problem size $n=L^d$')
            a.set_xlim(cfg['sizes'][0]**d*.8,cfg['sizes'][-1]**d*1.22)
            a.tick_params(length=3)
        ax.set_yscale('log')
        ax.set_ylabel('Wall time per query (ms)')
        for name,curve in p['curves'].items():
            x = [n**d for n in curve['sides']]
            if not x:
                continue
            color,marker,line = STYLE[name]
            ax.plot(x,1000*np.array(curve['seconds']),line,color=color,marker=marker,
                    lw=2.1 if name in ('total','solve') else 1.5,ms=5,label=LABELS.get(name,name))
        guides(ax)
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
