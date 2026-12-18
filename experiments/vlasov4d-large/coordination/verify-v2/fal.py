import json,numpy as np
from scipy.signal import resample
d=json.load(open('/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-vlasov4d-large/experiments/vlasov4d-large/v2/runs/v2ma/output/result.json'))
for k in ['real_80_120_8','real_80_128_8','real_72_128_8','real_64_128_8','real_112_128_8','w16_112_128_48','fft_80_112_8']:
    print(k,[round(100*s,4) for s in d['rows'][0]['results'][k]['scores'][0]])
s=0.128
def H(u): return 0.5*(np.exp(-(u-3)**2/(2*s*s))+np.exp(-(u+3)**2/(2*s*s)))/np.sqrt(2*np.pi*s*s)
def grid(n): return -6+12*np.arange(n)/n
a=0.032
F128=H(grid(128))
for n in [96,112,120,124,128]:
    Fn=H(grid(n))
    # trig interpolation n->128 via LCM upsample then stride is heavy; use FFT padding
    c=np.fft.fft(Fn)/n
    k=np.fft.fftfreq(n,1/n)
    x=grid(128)
    # evaluate full trig interpolant with split Nyquist
    val=np.zeros(128)
    for kk,cc in zip(k,c):
        if n%2==0 and abs(kk)==n//2:
            val+= (cc*np.cos(2*np.pi*kk*(x+6)/12)).real
        else:
            val+= (cc*np.exp(2j*np.pi*kk*(x+6)/12)).real
    e1=np.linalg.norm(val-F128)/np.linalg.norm(F128)
    # 2D background: F=H(u)H(v); error of product ~ sqrt(2)*e1 roughly; compute directly
    E2=np.linalg.norm(np.outer(val,val)-np.outer(F128,F128))/np.linalg.norm(np.outer(F128,F128))
    print(n, 'rel 1D',e1,'rel 2D',E2,' / ||g0||≈sqrt2 a ->',100*E2/(np.sqrt(2)*a),'%')
