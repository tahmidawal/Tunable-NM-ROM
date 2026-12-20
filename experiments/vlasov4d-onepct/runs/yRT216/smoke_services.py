from broad_bench import *
d=1
z=w.cases(d,1)[:2]
train=w.cases(d,0)
data=t.make_data(d,train)
Q,C=pod.learn(data)
ref,obs,_=t.reference(d,z[0],{})
for method in ['Tensor','Affine','FFT','Lin','Rank4','Real','Delta4']:
    bits=64 if method in ('Tensor','Affine') else 32
    spec=(method,12 if method!='Affine' else 24,16 if method!='Affine' else 40,bits)
    args=bundle(d,spec,(Q,40),(t.lookup_data(train),data))
    a=jax.device_put(z.astype('f' if bits==32 else 'd'))
    y,c=batched(a,args,12,spec,'check')
    solo=batched(a,args,48,spec,'state')
    print(method,y.dtype,c[0].dtype,assess(y[0],(c[0][0],c[1][0]),z[0],ref,obs)[0])
