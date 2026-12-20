import revision as r
import framewise
import numpy as np
for label in ('Real','FD8','Delta','FFT'):
    for t in (4,8,16):
        spec=label,16,16,t
        plan=r.s.plan('N')
        args=(spec,'N',16,plan,.032,.5)
        u=framewise.query(*args)()[1]
        if label=='Real':
            z=r.s.seed_field('N',16,16,.032)
            y=r.real.solve(min(t,8),*r.real.init(z,.5/13,.3/t),max(1,t//8))
        else:
            plan.update(frames=min(t,8))
            y=r.g.query(*args)()[1]
        np.testing.assert_allclose(u[1::2] if t==4 else u,y,rtol=1e-10,atol=1e-12)
        if t==4:
            z=r.s.seed_field('N',16,16,.032)
            np.testing.assert_allclose(u[0],(z+y[0])*.5,atol=1e-12)
        print(label,t,'passed')
