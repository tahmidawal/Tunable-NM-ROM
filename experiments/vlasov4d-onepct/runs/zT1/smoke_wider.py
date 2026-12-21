import wider as w
import numpy as np
for d in [1]:
    z=w.cases(d,1)[0]
    print([a.dtype for a in w.params(z.astype("f"),np)])
    ref=w.solution(z,w.harmonic(d,10),20,8)
    print(w.diagnostic(z,d,ref,{}))
    for method in ['Real','Lin','FFT4','Delta']:
        g=w.solution(z.astype('f'),w.harmonic(d,10).astype('complex64'),20,8,method)
        print(d,method,g.dtype,w.score({},method,g,ref))
