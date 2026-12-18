from trials import *
n=64
x,y=np.meshgrid(tau*np.arange(n//8)*8/n,tau*np.arange(n)/n,indexing='ij')
u=np.cos(x)*np.cos(y)
w=fft(u)
a=np.asarray(arakawa(n,40)(w,.00002))
lam=2*n*n*(2-np.cos(tau*8/n)-np.cos(tau/n))
r=C['T']/80*.00002*lam
e=np.max(abs(a[-1]-((1-r)/(1+r))**40*a[0]))
assert e<1e-12 and jax.default_backend()=='gpu'
print('FD strip CN eigenmode',e)
