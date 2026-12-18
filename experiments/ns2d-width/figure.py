"""A deterministic log-scale figure built entirely from the paired fit summaries."""
import math

def chart(f):
    cfg=f['config']
    widths=cfg['widths']
    old=f['old']
    panels=[]
    for method in ('GAL','LSPG'):
        a=f['floors'][method][-1]
        panels.append((method+('' if a['converged'] else ' (time unresolved)'),
                       (old[method],a,old['projection'],a['projection'])))
    colors=['#ad4814','#006a6d','#ad4814','#006a6d']
    ticks=[]
    series=[x for _,group in panels for x in group]
    low=min(min(s['median_ci'][0]) for s in series)
    high=max(max(s['median_ci'][1]) for s in series)
    for j in range(math.floor(math.log10(low))-1,math.ceil(math.log10(high))+1):
        for m in (1,2,5):
            t=m*10.**j
            if low/1.45<t<high*1.4: ticks.append(t)
    lo=math.log(min([low,*ticks])/1.2)
    hi=math.log(max([high,*ticks])*1.18)
    y=lambda v:367-260*(math.log(v)-lo)/(hi-lo)
    line=[]
    add=line.append
    add('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 451" width="980" height="451" role="img" aria-label="Median peak errors by width for the v3 learned bank and the training POD bank via the refit network">')
    add('<rect width="980" height="451" fill="#fff"/><g font-family="DejaVu Sans, sans-serif" fill="#173144">')
    def text(x,h,label,size=14,anchor='middle',weight=400):
        add(f'<text x="{x}" y="{h:.2f}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">{label}</text>')
    text(24,30,'Peak error on held-out cases',21,'start',650)
    text(24,55,'Median across cases · log scale',14,'start')
    for i,label in enumerate(('v3 learned rollout','Training POD rollout','v3 learned projection','Training POD projection')):
        x=471+i%2*240
        h=23+25*(i//2)
        dash='' if i<2 else 'stroke-dasharray="6 4"'
        add(f'<path d="M{x},{h}h42" stroke="{colors[i]}" stroke-width="3" {dash}/>')
        text(x+52,h+5,label,14,'start')
    for col,(title,group) in enumerate(panels):
        start=93+col*483
        pos=[start+12+342*(r-widths[0])/(widths[-1]-widths[0]) for r in widths]
        text(start+183,90,title,17,'middle',650)
        for tick in ticks:
            h=y(tick)
            text(start-9,h+4,f'{100*tick:g}%',13,'end')
            add(f'<path d="M{start},{h:.2f}h366" stroke="#dce3e6"/>')
        for x,r in zip(pos,widths): text(x,390,r)
        text(start+183,418,'Bank width',15)
        for i,s in enumerate(group):
            color=colors[i]
            points=' '.join(f'{x:.2f},{y(v):.2f}' for x,v in zip(pos,s['median']))
            dash='' if i<2 else 'stroke-dasharray="6 4"'
            add(f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="2.8" {dash}/>')
            if i<2:
                for x,v,l,u in zip(pos,s['median'],*s['median_ci']):
                    add(f'<path d="M{x-5},{y(l):.2f}h10m-5,0V{y(u):.2f}m-5,0h10" stroke="{color}" stroke-width="1.8" fill="none"/>')
                    add(f'<circle cx="{x}" cy="{y(v):.2f}" r="4.8" fill="{color}" stroke="white"/>')
    text(490,443,'Whiskers show paired case-bootstrap intervals for rollout medians.',12)
    add('</g></svg>')
    return '\n'.join(line)+'\n'
