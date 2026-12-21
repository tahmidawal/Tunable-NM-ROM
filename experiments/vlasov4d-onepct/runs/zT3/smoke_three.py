from three import *
p=1
y=t.make_data(1,training(p)[:5])
z=dev(1)[0]
X,V=factors(p,y)
ops=operators(p,X,V)
C=global_basis(compress(y,X,V),16)
ref,obs,_=t.reference(1,z,{})
Q,_=pod.learn(y)
for m,o in [('Product',product(p,Q)),('Factor',truncate(ops,16,20)),('Global',truncate(ops,24,40,C))]:
    for bits in (64,32):
        arg=cast(o,bits)
        a=z.astype('d' if bits==64 else 'f')
        f,e=simulate(a,arg,8,m)
        assert f.dtype==e[0].dtype==a.dtype
        print(m,bits,values(np.asarray(score(f,e,z,ref,obs))[None],np.asarray(obs[1])[None]))
print(floor(projection(*exact_span(y,[(ref,obs)],p),floor_info([(ref,obs)],*ops[1:])[-1])))
print(last(z,cast(truncate(ops,16,20),64),21,'Factor').shape)
