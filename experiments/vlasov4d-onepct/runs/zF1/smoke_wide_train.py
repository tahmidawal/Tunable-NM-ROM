from wide_train import *
d=1
train=w.cases(d,0)[:5]
dev=w.cases(d,1)[:2]
data=make_data(d,train)
ids,stat=b.learn(data,d)
z=dev[0]
ref,obs,row=reference(d,z,{})
print(row)
print([weights(z,lookup_data(train),method) for method in LOOK])
for name,count in [('Tensor',20),('Sobol',4096)]:
 print(trial(d,dev[:1],[ref],[obs],ids,12,20,name,count,{},'trial'))
