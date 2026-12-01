"""Adaptive stacked patch tree: Galerkin time stepping with refinement during the solve.

Field:  u(x, y, t) = sum over retained quadtree cells p, shapes m of  c[p, m](t) * psi[p, m](x, y)
        psi[p, m] = wall factor * C2 window of cell p * (shape m in the cell's local coordinates)
Split cells keep their own functions (stacked), so a new cell enters with zero coefficients and
leaves the field unchanged. The wall factor 16 x (1-x) y (1-y) makes every function vanish on the
boundary. Shapes are shared by every cell at every level.

Equation: u_t + u (u_x + u_y) = nu Lap u, Galerkin in space, theta-method in time with Newton.
All integrals are evaluated on the leaves only (each leaf carries an 8x8-panel Gauss grid), so
the work per step follows the number of active cells, not a global fine grid.

Refinement uses only the current numerical solution: on each leaf the amplitude of the high
Legendre modes of u is a smoothness sensor. Leaves above `tol` are split (plus a one-leaf buffer
and 2:1 balance); sibling groups far below it are removed and the field is re-projected.
No reference solution enters the solve.
"""
import time
from common import *
import patch_tree as PT

P1 = PT.P1
SUB, GLN = 8, 3
_DER = np.polynomial.legendre.legder(np.eye(P1), axis=0)                 # (P1-1, P1)
SENSOR_DEG = 8
_HI = np.maximum.outer(np.arange(SENSOR_DEG), np.arange(SENSOR_DEG)) >= 4
_cache = {}


def configure(sub=8, gl=3):
    """Leaf quadrature: `sub` panels per axis (8 keeps window edges on panel edges) x `gl` Gauss points."""
    global SUB, GLN, QN, REF_X, REF_W, _SB
    SUB, GLN = sub, gl; QN = sub*gl
    g, gw = np.polynomial.legendre.leggauss(gl)
    REF_X = ((np.arange(sub)[:, None]+(g[None]+1)/2)/sub).ravel()        # nodes on [0, 1]
    REF_W = np.tile(gw/(2*sub), sub)
    _SB = np.polynomial.legendre.legvander(2*REF_X-1, SENSOR_DEG-1)*REF_W[:, None]*(2*np.arange(SENSOR_DEG)+1)[None]
    _cache.clear()


configure()


def basis(x, d, i):
    """1D patch functions and derivatives at points x: (len(x), P1) each, wall factor included."""
    h = 2.**-d; q = (x-(i+.5)*h)/h; s = np.clip(q/.75, -1, 1)
    t = np.clip((np.abs(q)-.5)/.25, 0., 1.)
    w = 1-(10*t**3-15*t**4+6*t**5); dw = -(30*t**2-60*t**3+30*t**4)/.25*np.sign(q)
    L = np.polynomial.legendre.legvander(s, P1-1); dL = np.polynomial.legendre.legvander(s, P1-2)@_DER
    bf = 4*x*(1-x); dbf = 4*(1-2*x)
    a = (bf*w)[:, None]*L
    da = (dbf*w)[:, None]*L+bf[:, None]*(dw[:, None]*L+w[:, None]*dL/.75)/h
    return a, da


def table(d, i, e, a):
    key = (d, i, e, a)
    if key not in _cache: _cache[key] = basis((a+REF_X)*2.**-e, d, i)
    return _cache[key]


def children(c):
    d, i, j = c
    return [(d+1, 2*i+a, 2*j+b) for a in range(2) for b in range(2)]


def parent(c):
    return (c[0]-1, c[1]//2, c[2]//2)


def leaves_of(cells):
    s = set(cells)
    return [c for c in cells if (c[0]+1, 2*c[1], 2*c[2]) not in s]


def balance(cells):
    """Split leaves until neighbouring leaves differ by at most one level (corners included)."""
    cells = list(cells); s = set(cells); changed = True
    while changed:
        changed = False
        for (e, a, b) in leaves_of(cells):
            if e < 2: continue
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    n = (e, a+da, b+db)
                    if not (0 <= n[1] < 2**e and 0 <= n[2] < 2**e): continue
                    while n not in s: n = parent(n)
                    if n[0] < e-1:
                        k = children(n); cells += k; s.update(k); changed = True
    return cells


class State:
    """Everything tied to one tree: leaf grids, local function tables, mass and stiffness matrices."""

    def __init__(self, cells, V, old=None):
        self.cells = list(cells); self.V = np.asarray(V); self.r = r = self.V.shape[-1]
        self.n = n = len(self.cells); self.leaves = leaves_of(self.cells); self.L = Lr = len(self.leaves)
        # Shapes are padded to size buckets so compiled array code is reused when the tree changes.
        self.npad = -(-n//64)*64; self.N = N = self.npad*r; L = max(64, -(-Lr//64)*64)
        pc = np.asarray(self.cells, dtype=np.float64); lc = np.asarray(self.leaves, dtype=np.float64)
        hp = 2.**-pc[:, 0]; hl = 2.**-lc[:, 0]
        def over(k):
            return ((pc[None, :, k]-.25)*hp[None] < (lc[:, None, k]+1)*hl[:, None]-1e-12) & ((pc[None, :, k]+1.25)*hp[None] > lc[:, None, k]*hl[:, None]+1e-12)
        hit = over(1) & over(2); S = int(hit.sum(1).max()); S = 24 if S <= 24 else -(-S//8)*8; self.S = S
        AX = np.zeros((L, S, QN, P1)); DX = np.zeros_like(AX); AY = np.zeros_like(AX); DY = np.zeros_like(AX)
        slot = np.full((L, S), -1, dtype=np.int64)
        for l, (e, a, b) in enumerate(self.leaves):
            for k, p in enumerate(np.nonzero(hit[l])[0]):
                d, i, j = self.cells[p]; slot[l, k] = p
                AX[l, k], DX[l, k] = table(d, i, e, a); AY[l, k], DY[l, k] = table(d, j, e, b)
        V3 = jnp.asarray(self.V); F = S*r; Q = QN*QN
        ax, dx, ay, dy = map(jnp.asarray, (AX, DX, AY, DY))
        self.Psi = jnp.einsum('lsxk,lsyq,kqm->lsmxy', ax, ay, V3, optimize=True).reshape(L, F, Q)
        self.Pxy = (jnp.einsum('lsxk,lsyq,kqm->lsmxy', dx, ay, V3, optimize=True)+jnp.einsum('lsxk,lsyq,kqm->lsmxy', ax, dy, V3, optimize=True)).reshape(L, F, Q)
        W = np.zeros((L, Q)); W[:Lr] = (hl**2)[:, None]*np.outer(REF_W, REF_W).ravel()[None]; self.W = jnp.asarray(W)
        gid = (slot[:, :, None]*r+np.arange(r)[None, None]).reshape(L, F); gid[np.repeat(slot < 0, r, axis=1).reshape(L, F)] = N
        self.gid = jnp.asarray(gid); self.rc = jnp.asarray((gid[:, :, None].astype(np.int64)*(N+1)+gid[:, None, :]).reshape(-1).astype(np.int32))
        self.M = self.scatter((self.Psi*self.W[:, None, :])@self.Psi.transpose(0, 2, 1))
        Px = jnp.einsum('lsxk,lsyq,kqm->lsmxy', dx, ay, V3, optimize=True).reshape(L, F, Q)
        Py = jnp.einsum('lsxk,lsyq,kqm->lsmxy', ax, dy, V3, optimize=True).reshape(L, F, Q)
        self.K = self.scatter((Px*self.W[:, None, :])@Px.transpose(0, 2, 1)+(Py*self.W[:, None, :])@Py.transpose(0, 2, 1))
        del Px, Py
        self.eps = 1e-9*float(jnp.trace(self.M))/(n*r)
        self.hl = hl; self.F = F; self.Lp = L
        xy = np.stack(np.broadcast_arrays(((lc[:, 1, None]+REF_X[None])*hl[:, None])[:, :, None], ((lc[:, 2, None]+REF_X[None])*hl[:, None])[:, None, :]), -1)
        self.xy = xy.reshape(Lr, Q, 2)

    def release(self):
        """Drop the large device arrays so a replacement state can be built without holding both."""
        for k in ('Psi', 'Pxy', 'M', 'K', 'rc', 'gid', 'W'): setattr(self, k, None)

    def scatter(self, local):
        N = self.N
        return jnp.zeros((N+1)*(N+1)).at[self.rc].add(local.reshape(-1)).reshape(N+1, N+1)[:N, :N]

    def vec(self, g):
        return jnp.zeros(self.N+1).at[self.gid].add(jnp.einsum('lfq,lq->lf', self.Psi, g*self.W))[:self.N]

    def fields(self, c):
        cl = jnp.concatenate([c, jnp.zeros(1)])[self.gid]
        return jnp.einsum('lf,lfq->lq', cl, self.Psi), jnp.einsum('lf,lfq->lq', cl, self.Pxy)

    def jacobian(self, u, s):
        return self.scatter(self.Psi@((s*self.W)[:, None, :]*self.Psi+(u*self.W)[:, None, :]*self.Pxy).transpose(0, 2, 1))

    def project(self, values):
        """L2 projection of leaf-grid values (L, Q) onto the space."""
        v = np.zeros((self.Lp, QN*QN)); v[:self.L] = np.asarray(values)
        return jnp.linalg.solve(self.M+self.eps*jnp.eye(self.N), self.vec(jnp.asarray(v)))

    def sensor(self, c):
        u, _ = self.fields(c); U = np.asarray(u)[:self.L].reshape(self.L, QN, QN)
        C = np.einsum('xa,lxy,yb->lab', _SB, U, _SB)
        return np.sqrt((C**2*_HI[None]).sum((1, 2))), float(np.abs(U).max())


def evaluate(cells, V, c, points):
    """Field at tensor leaf grids of another tree: used to carry a solution across a regrid."""
    new_leaves, = points; r = V.shape[-1]; out = np.zeros((len(new_leaves), QN, QN)); C = np.einsum('kqm,pm->pkq', V, np.asarray(c)[:len(cells)*r].reshape(len(cells), r))
    pc = np.asarray(cells, dtype=np.float64); hp = 2.**-pc[:, 0]
    for l, (e, a, b) in enumerate(new_leaves):
        h = 2.**-e
        hitx = ((pc[:, 1]-.25)*hp < (a+1)*h-1e-12) & ((pc[:, 1]+1.25)*hp > a*h+1e-12)
        hity = ((pc[:, 2]-.25)*hp < (b+1)*h-1e-12) & ((pc[:, 2]+1.25)*hp > b*h+1e-12)
        for p in np.nonzero(hitx & hity)[0]:
            d, i, j = cells[p]; out[l] += table(d, i, e, a)[0]@C[p]@table(d, j, e, b)[0].T
    return out.reshape(len(new_leaves), -1)


def uniform_grid(cells, V, c, U=1024):
    x = (np.arange(U)+.5)/U; out = np.zeros((U, U)); r = V.shape[-1]
    C = np.einsum('kqm,pm->pkq', V, np.asarray(c)[:len(cells)*r].reshape(len(cells), r)); memo = {}
    for (d, i, j), Cp in zip(cells, C):
        h = 2.**-d
        def tab(k):
            if (d, k) not in memo:
                lo = max(int(np.ceil((k-.25)*h*U-.5)), 0); hi = min(int(np.floor((k+1.25)*h*U-.5))+1, U)
                memo[d, k] = (lo, hi, basis(x[lo:hi], d, k)[0])
            return memo[d, k]
        (a, b, A), (e, g, B) = tab(i), tab(j); out[a:b, e:g] += A@Cp@B.T
    return out


def regrid(st, c, tol, lmax, coarsen=.1, max_cells=900):
    """One adaptation pass from the current solution only. Returns (new state, coefficients, changed)."""
    amp, umax = st.sensor(c); cells = list(st.cells); s = set(cells); leaf_amp = dict(zip(st.leaves, amp))
    mark = {l for l, a in leaf_amp.items() if a > tol*umax and l[0] < lmax}
    for (e, a, b) in list(mark):                                      # one-leaf buffer for motion between regrids
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                n = (e, a+da, b+db)
                if 0 <= n[1] < 2**e and 0 <= n[2] < 2**e and n in leaf_amp and n[0] < lmax: mark.add(n)
    added = False
    for l in sorted(mark):
        if len(cells)+4 > max_cells: break
        k = children(l); cells += k; s.update(k); added = True
    removed = False
    groups = {}
    for l, a in leaf_amp.items():
        if l[0] >= 1 and l not in mark: groups.setdefault(parent(l), []).append(a)
    for p, vals in groups.items():
        if len(vals) == 4 and max(vals) < coarsen*tol*umax and p not in mark:
            near = any((p[0], p[1]+da, p[2]+db) in mark or any(k in mark for k in children((p[0], p[1]+da, p[2]+db))) for da in (-1, 0, 1) for db in (-1, 0, 1))
            if near: continue
            for k in children(p): s.discard(k)
            removed = True
    if removed: cells = [x for x in cells if x in s]
    n_before = len(cells); cells = balance(cells)
    if not (added or removed) and len(cells) == len(st.cells): return st, c, False
    old_cells, V, r, n_old = list(st.cells), st.V, st.r, st.n; c_np = np.asarray(c)[:n_old*r].copy()
    st.release(); del c                                                # free the old tables before building the new ones
    new = State(cells, V)
    if removed:
        c2 = new.project(evaluate(old_cells, V, c_np, (new.leaves,)))
    else:                                                              # pure refinement: exact carry-over
        index = {x: k for k, x in enumerate(old_cells)}; c_old = c_np.reshape(n_old, r); cn = np.zeros((new.npad, r))
        for k, x in enumerate(new.cells):
            if x in index: cn[k] = c_old[index[x]]
        c2 = jnp.asarray(cn.ravel())
    return new, c2, True


def initialize(u0, V, tol, lmax, max_cells=900, passes=12):
    """Tree and coefficients for an initial field given as a callable on (.., 2) points."""
    st = State([(0, 0, 0)], V)
    for _ in range(passes):
        c = st.project(np.asarray(u0(jnp.asarray(st.xy))))
        st2, _, changed = regrid(st, c, tol, lmax, max_cells=max_cells)
        if not changed: break
        st = st2
    return st, st.project(np.asarray(u0(jnp.asarray(st.xy))))


def step(st, c, dt, nu, theta=.5, newton=2):
    u, s = st.fields(c); r0 = st.vec(u*s)+nu*(st.K@c); cn = c; I = jnp.eye(st.N); g = None
    for _ in range(newton):
        u, s = st.fields(cn)
        g = st.M@(cn-c)+dt*(theta*(st.vec(u*s)+nu*(st.K@cn))+(1-theta)*r0)
        A = st.M+theta*dt*(nu*st.K+st.jacobian(u, s))+st.eps*I
        cn = cn-jnp.linalg.solve(A, g)
    return cn, float(jnp.linalg.norm(g))


def factor(st, c, dt, nu, theta=.5):
    """LU factors of the step matrix linearized at the current state; reused across steps (chord Newton)."""
    u, s = st.fields(c)
    return jax.scipy.linalg.lu_factor(st.M+theta*dt*(nu*st.K+st.jacobian(u, s))+st.eps*jnp.eye(st.N))


def step_chord(st, c, dt, nu, lu, theta=.5, maxit=8, rtol=1e-7):
    """One theta-method step with a frozen Jacobian. Returns (state, residual norm, iterations, converged)."""
    u, s = st.fields(c); r0 = st.vec(u*s)+nu*(st.K@c); cn = c; first = None
    for it in range(maxit):
        u, s = st.fields(cn)
        g = st.M@(cn-c)+dt*(theta*(st.vec(u*s)+nu*(st.K@cn))+(1-theta)*r0); gn = float(jnp.linalg.norm(g))
        if first is None: first = gn
        if not np.isfinite(gn): return cn, gn, it, False
        if gn <= rtol*first: return cn, gn, it, True
        cn = cn-jax.scipy.linalg.lu_solve(lu, g)
    u, s = st.fields(cn); g = st.M@(cn-c)+dt*(theta*(st.vec(u*s)+nu*(st.K@cn))+(1-theta)*r0); gn = float(jnp.linalg.norm(g))
    return cn, gn, maxit, bool(np.isfinite(gn) and gn <= 1e-4*first)


def solve(u0, V, nu, tol, lmax, dt, outputs, regrid_every=5, adapt=True, theta=.5, max_cells=900, log=None, newton=2, chord=True):
    """March to max(outputs). Returns saved (cells, coefficients) at the output times and a step log."""
    t0 = time.perf_counter(); st, c = initialize(u0, V, tol, lmax, max_cells); t_init = time.perf_counter()-t0
    saved = {0.: (list(st.cells), np.asarray(c)[:st.n*st.r])}; hist = []; t = 0.; t_regrid = 0.; t_factor = 0.; steps = int(round(max(outputs)/dt))
    marks = {int(round(x/dt)): x for x in outputs}; lu = None; refactors = 0; iters = 0
    for k in range(1, steps+1):
        if chord:
            if lu is None:
                a = time.perf_counter(); lu = factor(st, c, dt, nu, theta); t_factor += time.perf_counter()-a; refactors += 1
            cn, res, it, ok = step_chord(st, c, dt, nu, lu, theta)
            if not ok:                                              # stale Jacobian: refactor at the current state and retry once
                a = time.perf_counter(); lu = factor(st, c, dt, nu, theta); t_factor += time.perf_counter()-a; refactors += 1
                cn, res, it2, ok = step_chord(st, c, dt, nu, lu, theta); it += it2
            c = cn; iters += it
        else:
            c, res = step(st, c, dt, nu, theta, newton)
        t = k*dt
        if not np.isfinite(res): raise FloatingPointError(f'non-finite residual at step {k}')
        if k % regrid_every == 0 and k < steps:
            if adapt:
                a = time.perf_counter(); st, c, _ = regrid(st, c, tol, lmax, max_cells=max_cells); t_regrid += time.perf_counter()-a
            lu = None
        hist.append((t, st.n, st.n*st.r, st.L, res))
        if k in marks: saved[marks[k]] = (list(st.cells), np.asarray(c)[:st.n*st.r])
        if log and k % 25 == 0: print(log, 'step', k, 't', round(t, 4), 'cells', st.n, 'unknowns', st.n*st.r, 'res', res, round(time.perf_counter()-t0, 1), flush=True)
    wall = time.perf_counter()-t0
    return saved, dict(wall_seconds=wall, init_seconds=t_init, regrid_seconds=t_regrid, factor_seconds=t_factor, refactors=refactors,
                       chord_iterations=iters, steps=steps,
                       mean_unknowns=float(np.mean([h[2] for h in hist])), max_unknowns=int(max(h[2] for h in hist)),
                       mean_cells=float(np.mean([h[1] for h in hist])), final_cells=st.n, history=hist[::max(1, steps//100)])
