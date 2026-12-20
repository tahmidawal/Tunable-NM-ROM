from broad_times import *
d=1
zs=w.cases(d,1)[:4]
train=w.cases(d,0)
refs=[t.reference(d,z,{})[:2] for z in zs]
data=t.make_data(d,train)
Q,C=pod.learn(data)
for spec in [('Tensor',16,16,64),('Affine',24,40,32),('FFT4',12,20,32),('Lin',0,20,32)]:
    args=jax.device_put(e.bundle(d,spec,(Q,24),memorisers(data,train,d,spec[-1])))
    if spec[0]=='Tensor':print(cpu_clock(zs,args,spec)[0])
    for mode in e.SERVICES:
        a,g=benchmark(zs,refs,args,spec,mode,32 if mode=='state' else 8,4)
        print(mode,spec,a['errors'])
