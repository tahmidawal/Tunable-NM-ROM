"""Adapt conv-complexity's c2common and c3common to return native grids.

The fixed reference mesh enters the weak operators. Only the input map and
dense bank evaluation see the requested mesh.
"""
from pathlib import Path
import sys
import numpy as np
import jax
import jax.numpy as j
import dirichlet

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/p) for p in ('jcp-combined', 'jcp-speed3d')]
import c3common as cube
import t2core as T
import c2common as plane


def points(L, d, first, stop):
    # Flat interior lattice, x slowest. Avoid allocating every 3D coordinate at once.
    return (np.stack(np.unravel_index(np.arange(first,stop), (L-1,)*d),axis=-1)+1)/L


def numpy_bank(p, x):
    h = 2*np.pi*(x@p['B'])
    z = np.concatenate([np.sin(h),np.cos(h)],axis=1)
    for w,b in p['g'][:-1]:
        a = z@w+b
        z = a/(1+np.exp(-a))
    w,b = p['g'][-1]
    mask = float(p['out_scale'])*16*np.prod(x*(1-x),axis=1)
    return mask[:,None]*(z@w+b)


class Panel:
    def __init__(self, tag, cfg):
        self.cfg, self.d = cfg, cfg['d']
        self.methods = ['CC','UB']
        r, s = cfg['width'], cfg['score']
        self.validation = dirichlet.validate(self.d)
        if tag == 'b2':
            bank = plane.Bank(dict(settings=[dict(Rp=r)]),256)
            self.params = plane.Q.e.params_draw(cfg['seed'],cfg['count'])
            self.p = bank.mdl.params
            self.rot = bank.mdl.T[:,:r]
            cold, trust = bank.cold_trust(r)
            self.cold = cold[:4]
            blocks, m = bank.blocks(r,cfg['rule'])
            base = bank.base(r)
            del base['G']
            data = T.form_data(base,blocks,'LSPG')
            nl, jac = plane.Q.tested_value('point',256), plane.Q.tested_jac('point',256)
            tol = plane.tol_of('LSPG','prod')
            feature, check = plane.Q.sc.features, numpy_bank
        else:
            self.tab = cube.C.table(cfg['seed'],cfg['count'])
            self.params = {key:val for key,val in self.tab.items() if key != 'overlap'}
            bk = cube.load_bank('W1024')
            self.p, self.rot = bk['params'],bk['T'][:,:r]
            trust = .05*float(bk['spread'][str(r)])
            # Only the required prefix. Cholesky and DST use the same rows.
            tables = cube.Tables(65,dict(bk,T=self.rot),[r])
            rules, digest = cube.RULE_FILES[0]
            assert cube.sha_file(rules) == digest
            with np.load(rules) as z:
                X, w = z[cfg['rule']+'_X'], z[cfg['rule']+'_w']
            m = len(w)
            base = tables.rule_data(r,X,w)
            self.cold = {key:base.pop(key) for key in ('GTb','L')}
            data = T.form_data(base,{},'LSPG')
            nl, jac = cube.nl3, cube.nlJ3
            tol = cube.tol_of('LSPG','tight')
            feature, check = cube.C.features,cube.C.features_np
        self.meta = dict(rule=cfg['rule'], points=m, tests=len(data['lam']), tolerances=tol, trust=trust)
        self.table = jax.jit(lambda p,x,v:feature(p,x)@v)
        self.evolve = jax.jit(T.make_evolve(nl,jac,'LSPG',r,trust))
        self.ops = data
        self.schedule = T.sched('CN',cfg['T']/cfg['steps'],*tol)
        # Independent host feature evaluation and contraction on the score lattice.
        host = jax.tree.map(np.asarray,self.p)
        count = (s-1)**self.d
        self.audit_rows = np.concatenate([check(host,points(s,self.d,i,min(count,i+4096)))@self.rot
                                          for i in range(0,count,4096)])

    def inputs(self,L,i):
        if self.d == 2:
            par = self.params[i]
            return j.asarray(plane.Q.e.initial(L,par)), j.asarray(par[-1])
        tab = self.tab
        row = cube.C.b3.table_row(tab,i)
        count = (L-1)**3
        vals = [cube.C.b3._blob_sum(points(L,3,k,min(k+2**20,count)),row)
                for k in range(0,count,2**20)]
        u = j.concatenate(vals).reshape((L-1,)*3)*(row['A']/tab['s_star'][i])
        return j.pad(u,1), j.asarray(tab['nu'][i])

    def reference(self,i):
        L,steps = self.cfg['ref']
        if not hasattr(self,'ref_fn'):
            self.ref_fn = dirichlet.build(self.d,L,'CC',steps,1e-10,1e-9)
        ref,diag = self.ref_fn(*self.inputs(L,i))
        assert bool(diag['linear_ok'].all()) and float(diag['residual'].max()) <= 1e-10
        return ref

    def full(self,L,method):
        return dirichlet.build(self.d,L,method,self.cfg['full'])

    def build_rows(self,L):
        """Offline, device-resident decoder table shared by subsequent queries."""
        d = self.d
        count = (L-1)**d
        # Form separate aligned blocks. No concatenation of the entire fine basis.
        rot = j.asarray(self.rot)
        rows = []
        for first in range(0,count,2**19):
            stop = min(count,first+2**19)
            tiles = [self.table(self.p,j.asarray(points(L,d,k,min(k+2**15,stop))),rot)
                     for k in range(first,stop,2**15)]
            rows.append(j.concatenate(tiles).block_until_ready())
            del tiles
        return rows

    def rom(self,L):
        d = self.d
        s = self.cfg['steps']
        rows = self.build_rows(L)

        @jax.jit
        def encode(u, cold):
            if d == 2:
                xy,w,q,r = cold
                y = plane.Q.e.sample_field(u,xy,L)*w
                c = jax.scipy.linalg.solve_triangular(r,q.T@y,lower=False)
                return c, j.linalg.norm(y)*j.sqrt(len(w))
            assert L%64 == 0
            a = L//64
            c, proj = cube.TB.project(u[a:L:a,a:L:a,a:L:a].ravel(),cold)
            return c,j.linalg.norm(proj)

        def march(state, u, nu):
            c, scale = state
            w, st = self.evolve(c,nu,scale,self.ops,self.schedule)
            return dict(w=w), dict(model=st['step_it'][:s], failed=st['nfail'],
                                   reason=st['step_reason'][:s], gradient=st['step_gn'][:s])

        @jax.jit
        def decode(w, rows):
            f = j.concatenate([w@g.T for g in rows],axis=1)
            return j.pad(f.reshape((6,)+(L-1,)*d),[(0,0)]+[(1,1)]*d)
        return lambda u,nu:encode(u,self.cold), march, lambda st:decode(st['w'],rows)

    def replay(self, L, w):
        n = self.cfg['score']
        v = (self.audit_rows@w.T).T.reshape((6,)+(n-1,)*self.d)
        return np.pad(v,[(0,0)]+[(1,1)]*self.d)
