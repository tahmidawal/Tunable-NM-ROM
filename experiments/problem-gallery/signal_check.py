"""Independent phase-space synthesis and spectral energy from density. NumPy only."""
import numpy as np
from scipy.special import expit

def factors(w,tag,n,m,r):
    def axis(prefix,x):
        for i in range(3):
            x=x@w[prefix+'w'+str(i)]+w[prefix+'b'+str(i)]
            if i<2:x=x*expit(x)
        return x
    if tag=='beam':
        def features(N):
            z=2*np.pi/N*np.outer(np.arange(N),np.arange(1,N//2+1))
            return np.c_[np.cos(z),np.sin(z[:,:-1])]
        u=axis('x',features(n))
        v=axis('v',features(m))
        X=np.einsum('ia,abc,jb->ijc',u,w['spatial'],u,optimize=True).reshape(n*n,-1)
        return X,v,w['core'][:r]
    v=np.arange(m)*12/m-6
    z=np.outer(v,np.arange(1,15))*np.pi/6
    V=axis('',np.c_[np.cos(z),np.sin(z)])
    waves=np.array([(1,0),(0,1),(2,0),(0,2),(1,1),(1,-1)])
    angles=2*np.pi/n*(np.indices((n,n)).reshape(2,-1).T@waves.T)
    return np.c_[np.ones(n*n),np.sqrt(2)*np.cos(angles),np.sqrt(2)*np.sin(angles)],V,64*w['core'][:r]

def velocity(V,core,c):
    return np.einsum('vi,rij,wj->rvw',V,np.einsum('i,irxy->rxy',c,core),V,
                     optimize=True).reshape(core.shape[1],-1)

def energy(rho,K):
    n=rho.shape[-1]
    j=np.fft.fftfreq(n)*n
    lap=np.add.outer(j*j,j*j)
    lap[0,0]=1.
    j[n//2]=0
    return .5*np.sum(abs(np.fft.fft2(rho,norm='forward'))**2*
                     np.add.outer(j*j,j*j)/(lap*K)**2,axis=(-2,-1))

def one_frame(X,V,core,c,other,prev,sparse_prev,ref,model,bg,sample):
    # Reconstruct in spatial blocks. Record direct sums for the archive, including both controls.
    Y=velocity(V,core,c)
    A=velocity(V,core,other)
    B=velocity(V,core,prev)
    C=velocity(V,core,sparse_prev)
    n,m=len(ref),len(bg)
    sums=[]
    for i in range(0,n,4):
        x=X[i*n:(i+4)*n]
        y=ref[i:i+4].reshape(len(x),-1)-bg.ravel()
        z=model[i:i+4].reshape(len(x),-1)-bg.ravel()
        g=x@Y
        vals=[y,g-y,g-z,x@A-y,x@B-y]
        sums.append([[np.sum(a*a) for a in vals],
           [np.sum(a.reshape(-1,n,m,m)[::sample,::sample,::sample,::sample]**2) for a in vals[:-1]+[x@C-y]]
           if i%sample==0 else [0.]*5])
    return np.asarray(sums)

def rates(blocks):
    q=blocks.sum(axis=1)  # time, lattice, statistic
    return np.sqrt(q[:,:,1:]/q[:,:,:1])
