import warm as w
w.REF[1]=(16,20,16)
d=1
w.TENSOR=(20,)
w.SPARSE=(4096,)
w.WIDTHS=(6,10)
bank,_,info=w.fit(d,True)
params=w.params(d,'dev')[:2]
dev=w.development(bank,d,params)
print(info,w.sweep(bank,d,dev,params,True)[0])
