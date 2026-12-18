"""Deterministic vector plots with numeric labels sourced from fits.json."""
from math import log10


def chart(F):
    c, cost, quad = F['config'], F['q5']['n'], F['q6']
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="420" viewBox="0 0 1040 420">',
             '<rect width="100%" height="100%" fill="#fbfcfd"/>',
             '<g font-family="sans-serif" font-size="13" fill="#193044">']
    def text(x, y, label, align='middle', style=''):
        lines.append(f'<text x="{x}" y="{y}" text-anchor="{align}" {style}>{label}</text>')

    def panel(left, title, ticks, scale, ymin, ymax, labels, series, caption):
        width, height = 408, 245
        X = lambda i: left+width*log10(scale[i]/scale[0])/log10(scale[-1]/scale[0])
        Y = lambda y: 310-height*(log10(y)-ymin)/(ymax-ymin)
        text(left, 32, title, 'start', 'font-weight="bold" font-size="17"')
        for k in range(ymin, ymax+1):
            y = Y(10.**k)
            lines.append(f'<path d="M{left} {y}h{width}" stroke="#d6dfe6"/>')
            text(left-10, y+5, f'{10.**k:g}', 'end')
        for i, label in enumerate(ticks):
            text(X(i), 335, label)
        for j, (values, color) in enumerate(series):
            pts = ' '.join(f'{X(i):.2f},{Y(v):.2f}' for i,v in enumerate(values))
            lines.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.7"/>')
            for i,v in enumerate(values):
                lines.append(f'<circle cx="{X(i)}" cy="{Y(v)}" r="4.2" fill="{color}" stroke="white"/>')
            text(left+(width/(len(series)-1))*j, 398, labels[j],
                 'start' if j==0 else 'end' if j==len(series)-1 else 'middle',
                 f'fill="{color}" font-weight="bold"')
        text(left+width/2, 364, caption)
    blue, red, teal = '#2555a0', '#b74918', '#007268'
    panel(64, 'Warm query time (ms)', c['grids'], cost['fft']['x'], -1, 3,
          ['Spectral', 'Complete model', 'Model decode'],
          [([t*1000 for t in cost[key]['median']], col)
           for key, col in zip(['fft','model','decode'], [red,blue,teal])],
          'Nodes per axis, log scale')
    panel(590, 'Quadrature and model error (%)', quad['m'], quad['m'], -3, 2,
          ['Distance to finest', 'Error against reference'],
          [([x*100 for x in s['median']], col) for s,col in [(quad['finest'],blue),(quad['error'],red)]],
          'Quadrature points, log scale')
    return '\n'.join(lines+['</g></svg>'])+'\n'
