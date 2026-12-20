"""Small open-case cross-check of both dense decodes and the independent march."""
import numpy as np
import race as t
import verify_warm as verify
from audit import Gate
d,n=1,16
bank=dict(np.load('runs/sFit1/output/bank.npz'))
data=[]
for param in ((.87,.36),(.89,.365)):
    z={'param':param}
    ref,row=t.truth(d,n,param,bank,z)
    c=t.inspect(('Tensor',0,0,32),n,d,param,bank,ref,z,1)
    z['score']=c['error']
    data.append(z)
gate=Gate()
key='Tensor_0_0_32'
idx,F,P=verify.sampled(d,n)
for i,z in enumerate(data):
    verify.replay_bank(bank,z,z[key+'_sample'],verify.factors(bank,d,n),z['score'],idx,F,gate,key,data[1-i])
print(gate.finish())
