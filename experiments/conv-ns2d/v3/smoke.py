from flow import *
assert jax.default_backend()=='gpu'
n=96
p=draw(55,1)[0]
w=truth(p,n,40)
f=velocity(w)
u=np.tile(np.fft.ifft2(f,norm='forward').real,(1,1,8,1))
s=np.asarray(spectral(n,40)(u[0],p[-1]))
gap=np.max(abs(s-u))
assert gap<1e-11,gap
x=tau*np.arange(n)/n
omega=np.cos(8*x[::1][:n//8,None])*np.cos(x)
t=strip(n,40)(fft(omega),p[-1])
a=cfg['T']/80*p[-1]*tau**2*65
gap2=float(j.max(abs(t[-1]-fft(omega)*((1-a)/(1+a))**40)))
assert gap2<1e-11
print('strip vs square',gap,'Taylor-Green CN',gap2)
