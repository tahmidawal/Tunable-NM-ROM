"""Declared startup step cap followed by a gradual increase; no reference input."""
class Schedule:
    def __init__(self,solver,target,startup_factor=.8,startup_until=0.):
        assert target>0 and startup_factor>0 and startup_until>=0
        self.solver=solver;self.target=target;self.startup_until=startup_until
        self.current=min(target,startup_factor) if startup_until>0 else target
        self.events=[[0.,self.current]];solver.dt_factor=self.current
    def update(self,t):
        if t>=self.startup_until-1e-12 and self.current<self.target:
            # Limit per-sample growth so variable-step history is not subjected
            # to a single large ratio. Regrids independently restart history.
            self.current=min(self.target,1.25*self.current)
            self.events.append([float(t),self.current])
        self.solver.dt_factor=self.current
