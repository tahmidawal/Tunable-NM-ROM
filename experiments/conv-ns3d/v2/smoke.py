"""Under local.sh only. Synthetic bank, actual head, two development inputs."""
from study import *
import tempfile

def smoke():
    n,r,k=12,6,2
    rng=np.random.default_rng(87)
    def z(*s):return j.asarray(.1*rng.normal(size=s))
    G=j.linalg.qr(jax.vmap(lambda u:F.project_field(u,F.geometry(n)))(z(r,3,n,n,n)).reshape(r,-1).T)[0]
    op=SR.build_operators_fast(np.asarray(G),n,96,check_modes=4)[0]
    op={key:op[key] for key in ["A","T","lam","Dd"]}
    arm=E.RK.RankArms(n,.2,G,op)
    p=dict(W1=z(k,8),b1=z(8),W2=z(8,8),b2=z(8),W3=z(8,r),b3=z(r),Ws=z(k,r))
    arm.add_head(r,r,dict(p=p,Z=z(32,k)))
    h=dict(rank=r,M=96,steps=20,k=k)
    x=args({r:arm},h)
    gh=S.spectral_basis(G,n)
    for i,par in enumerate(parameters("dev")[1][:2]):
        u=j.asarray(H.initial(n,par,fam)); nu=par[-1]
        ref=solver(40,5)(u,nu,F.geometry(n))
        st=states(u,nu,x,h)
        tight=states(u,nu,x,h,"tight")
        y=query(n,r,k,20,5)(u,nu,*x)
        row,_=inspect_state("demo",i,st,gh,y,ref,negative=True)
        print(i,row["replay"],row.get("negative"),tight[2].shape)
    keys=["cnab2|10|20","rk4|12|20","fd|12|20"]
    calls={a:make_classical(a,5,n,u,nu,False,{}) for a in keys}
    rows={a:dict(scores=[],timed={}) for a in keys}
    timed_group(0,calls,ref,n,rows,True,{},keys[:1])
    assert len(menu(5))==456 and len(menu(20))==261
    assert cg(fd(n,20,5)(u,nu)[1])["ok"]
    OUT.mkdir()
    pack()
    print("PASS",jax.devices(),len(list(OUT.iterdir())))
if __name__=="__main__":
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        smoke()
