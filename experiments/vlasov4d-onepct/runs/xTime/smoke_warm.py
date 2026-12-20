import nonlinear as u
for d in (1,2):
    p=(.84,.39)
    y=u.reference(d,12,20,16,p)
    q=u.reference(d,16,24,32,p)
    data={}
    print(d,u.physics(q,d,data),u.check(u.lift(y,16,24),q,d,data,'coarse')[:,0])
