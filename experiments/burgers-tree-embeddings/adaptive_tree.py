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
import functools, time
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
    """Everything tied to one tree: leaf grids and local function tables. No global mass or stiffness
    matrix is stored; their action is applied through the leaf tables (matrix-free)."""

    def __init__(self, cells, V):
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
        slot = np.full((L, S), -1, dtype=np.int64); index = {c: k for k, c in enumerate(self.cells)}; own = np.zeros(L, dtype=np.int64)
        for l, (e, a, b) in enumerate(self.leaves):
            me = index[(e, a, b)]
            for k, p in enumerate(np.nonzero(hit[l])[0]):
                d, i, j = self.cells[p]; slot[l, k] = p
                if p == me: own[l] = k
                AX[l, k], DX[l, k] = table(d, i, e, a); AY[l, k], DY[l, k] = table(d, j, e, b)
        V3 = jnp.asarray(self.V); F = S*r; Q = QN*QN; self.own = own
        ax, dx, ay, dy = map(jnp.asarray, (AX, DX, AY, DY))
        self.Psi = jnp.einsum('lsxk,lsyq,kqm->lsmxy', ax, ay, V3, optimize=True).reshape(L, F, Q)
        self.Px = jnp.einsum('lsxk,lsyq,kqm->lsmxy', dx, ay, V3, optimize=True).reshape(L, F, Q)
        self.Py = jnp.einsum('lsxk,lsyq,kqm->lsmxy', ax, dy, V3, optimize=True).reshape(L, F, Q)
        W = np.zeros((L, Q)); W[:Lr] = (hl**2)[:, None]*np.outer(REF_W, REF_W).ravel()[None]; self.W = jnp.asarray(W)
        gid = (slot[:, :, None]*r+np.arange(r)[None, None]).reshape(L, F); gid[np.repeat(slot < 0, r, axis=1).reshape(L, F)] = N
        sp = slot.copy(); sp[sp < 0] = self.npad; self.slotp = jnp.asarray(sp.astype(np.int32))
        self.gid = jnp.asarray(gid); self._gid_np = gid; self.rc = None
        self.eps = 1e-9*float(jnp.sum(self.Psi**2*self.W[:, None, :]))/(n*r)
        self.hl = hl; self.F = F; self.Lp = L
        xy = np.stack(np.broadcast_arrays(((lc[:, 1, None]+REF_X[None])*hl[:, None])[:, :, None], ((lc[:, 2, None]+REF_X[None])*hl[:, None])[:, None, :]), -1)
        self.xy = xy.reshape(Lr, Q, 2)

    def release(self):
        """Drop the large device arrays so a replacement state can be built without holding both."""
        for k in ('Psi', 'Px', 'Py', 'rc', 'gid', 'W', 'slotp'): setattr(self, k, None)

    def scatter(self, local):
        N = self.N
        if self.rc is None:
            g = self._gid_np; self.rc = jnp.asarray((g[:, :, None].astype(np.int64)*(N+1)+g[:, None, :]).reshape(-1).astype(np.int32))
        return jnp.zeros((N+1)*(N+1)).at[self.rc].add(local.reshape(-1)).reshape(N+1, N+1)[:N, :N]

    def local(self, c):
        return jnp.concatenate([c, jnp.zeros(1)])[self.gid]

    def fields(self, c):
        """u, u_x, u_y on the leaf grids (Lp, Q)."""
        cl = self.local(c)
        return jnp.einsum('lf,lfq->lq', cl, self.Psi), jnp.einsum('lf,lfq->lq', cl, self.Px), jnp.einsum('lf,lfq->lq', cl, self.Py)

    def weak(self, a, bx=None, by=None):
        """Vector of  integral psi*a + psi_x*bx + psi_y*by  over the leaves."""
        v = jnp.einsum('lfq,lq->lf', self.Psi, a*self.W)
        if bx is not None: v = v+jnp.einsum('lfq,lq->lf', self.Px, bx*self.W)+jnp.einsum('lfq,lq->lf', self.Py, by*self.W)
        return jnp.zeros(self.N+1).at[self.gid].add(v)[:self.N]

    def mass(self):
        return self.scatter((self.Psi*self.W[:, None, :])@self.Psi.transpose(0, 2, 1))

    def step_matrix(self, u, s, k, nu):
        """Mass + k*(nu*stiffness + Jacobian of the advection term) for a time-step weight k, one scatter."""
        loc = self.Psi@((self.W*(1+k*s))[:, None, :]*self.Psi+(k*u*self.W)[:, None, :]*(self.Px+self.Py)).transpose(0, 2, 1)
        loc = loc+(k*nu)*((self.Px*self.W[:, None, :])@self.Px.transpose(0, 2, 1)+(self.Py*self.W[:, None, :])@self.Py.transpose(0, 2, 1))
        return self.scatter(loc)+self.eps*jnp.eye(self.N)

    def project(self, values):
        """L2 projection of leaf-grid values (L, Q) onto the space."""
        v = np.zeros((self.Lp, QN*QN)); v[:self.L] = np.asarray(values)
        return jnp.linalg.solve(self.mass()+self.eps*jnp.eye(self.N), self.weak(jnp.asarray(v)))

    def sensor(self, c):
        """Per leaf: high-mode amplitude of u, and the amplitude of the leaf cell's own correction."""
        cl = self.local(c); u = jnp.einsum('lf,lfq->lq', cl, self.Psi); U = np.asarray(u)[:self.L].reshape(self.L, QN, QN)
        C = np.einsum('xa,lxy,yb->lab', _SB, U, _SB); r = self.r; F = self.F
        pick = jnp.asarray((self.own[:, None]*r+np.arange(r)[None]).astype(np.int32))
        own = jnp.einsum('lm,lmq->lq', jnp.take_along_axis(cl, pick, 1), jnp.take_along_axis(self.Psi, pick[:, :, None], 1))
        return np.sqrt((C**2*_HI[None]).sum((1, 2))), float(np.abs(U).max()), np.asarray(jnp.max(jnp.abs(own), 1))[:self.L]


def evaluate(cells, V, c, points):
    """Field at tensor leaf grids of another tree."""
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


def regrid(st, c, tol, lmax, coarsen=.1, max_cells=900, reproject=False, sensor='amplitude', buffer=1):
    """One adaptation pass from the current solution only. Returns (new state, coefficients, changed).

    Split: leaves whose high-mode amplitude exceeds tol (plus a one-leaf buffer and 2:1 balance); new cells
    enter with zero coefficients, so the field is unchanged. Remove: sibling groups that are smooth and
    whose own corrections are below coarsen*tol; their coefficients are dropped (no re-projection)."""
    amp, umax, own = st.sensor(c); cells = list(st.cells); s = set(cells)
    if sensor == 'l2':                     # weight by leaf width: an estimate of each leaf's share of the L2 error (level 3 is the pivot)
        w = np.asarray([8.*2.**-l[0] for l in st.leaves]); amp = amp*w; own = own*w
    leaf_amp = dict(zip(st.leaves, amp)); leaf_own = dict(zip(st.leaves, own))
    mark = {l for l, a in leaf_amp.items() if a > tol*umax and l[0] < lmax}
    for (e, a, b) in list(mark):                                      # buffer of leaves for motion between regrids
        for da in range(-buffer, buffer+1):
            for db in range(-buffer, buffer+1):
                n = (e, a+da, b+db)
                if 0 <= n[1] < 2**e and 0 <= n[2] < 2**e and n in leaf_amp and n[0] < lmax: mark.add(n)
    added = False
    for l in sorted(mark):
        if len(cells)+4 > max_cells: break
        k = children(l); cells += k; s.update(k); added = True
    removed = False; groups = {}
    for l, a in leaf_amp.items():
        if l[0] >= 1 and l not in mark: groups.setdefault(parent(l), []).append(a if reproject else max(a, leaf_own[l]))
    for p, vals in groups.items():
        if len(vals) == 4 and max(vals) < coarsen*tol*umax and p not in mark:
            near = any((p[0], p[1]+da, p[2]+db) in mark or any(k in mark for k in children((p[0], p[1]+da, p[2]+db))) for da in (-1, 0, 1) for db in (-1, 0, 1))
            if near: continue
            for k in children(p): s.discard(k)
            removed = True
    if removed: cells = [x for x in cells if x in s]
    cells = balance(cells)
    if not (added or removed) and len(cells) == len(st.cells): return st, c, False
    old_cells, V, r, n_old = list(st.cells), st.V, st.r, st.n; c_old = np.asarray(c)[:n_old*r].reshape(n_old, r).copy()
    st.release(); del c                                                # free the old tables before building the new ones
    new = State(cells, V)
    if removed and reproject:                                          # re-fit the field on the smaller tree (one dense solve)
        return new, new.project(evaluate(old_cells, V, c_old.ravel(), (new.leaves,))), True
    index = {x: k for k, x in enumerate(old_cells)}; cn = np.zeros((new.npad, r))
    for k, x in enumerate(new.cells):
        if x in index: cn[k] = c_old[index[x]]
    return new, jnp.asarray(cn.ravel()), True


def initialize(u0, V, tol, lmax, max_cells=900, passes=12, sensor='amplitude', buffer=1):
    """Tree and coefficients for an initial field given as a callable on (.., 2) points."""
    st = State([(0, 0, 0)], V)
    for _ in range(passes):
        c = st.project(np.asarray(u0(jnp.asarray(st.xy))))
        st2, _, changed = regrid(st, c, tol, lmax, max_cells=max_cells, sensor=sensor, buffer=buffer)
        if not changed: break
        st = st2
    return st, st.project(np.asarray(u0(jnp.asarray(st.xy))))


def factor(st, c, dt, nu, theta=.5):
    """LU factors of the step matrix linearized at the current state; reused across steps (chord Newton)."""
    u, ux, uy = st.fields(c)
    return jax.scipy.linalg.lu_factor(st.step_matrix(u, ux+uy, theta*dt, nu))


def step_chord(st, c, dt, nu, lu, theta=.5, maxit=8, rtol=1e-7):
    """One theta-method step with a frozen Jacobian. Returns (state, residual norm, iterations, converged)."""
    u0, ux0, uy0 = st.fields(c); a0 = u0*(ux0+uy0); k = dt*theta; k1 = dt*(1-theta); cn = c; first = None
    def residual(cn):
        u, ux, uy = st.fields(cn)
        return st.weak((u-u0)+k*u*(ux+uy)+k1*a0, nu*(k*ux+k1*ux0), nu*(k*uy+k1*uy0))
    for it in range(maxit):
        g = residual(cn); gn = float(jnp.linalg.norm(g))
        if first is None: first = gn
        if not np.isfinite(gn): return cn, gn, it, False
        if gn <= rtol*first: return cn, gn, it, True
        cn = cn-jax.scipy.linalg.lu_solve(lu, g)
    gn = float(jnp.linalg.norm(residual(cn)))
    return cn, gn, maxit, bool(np.isfinite(gn) and gn <= 1e-4*first)


# ---------------------------------------------------------------------------------------------- Krylov path --
# EXPERIMENTAL, NOT USED FOR RESULTS: with this preconditioner GMRES stalls near 1e-4 relative residual (B12 lab log).
# No global matrix. The Jacobian acts through the leaf tables; the preconditioner is the exact inverse of every
# patch's own r x r block, over all levels at once (an additive multilevel Schwarz preconditioner).

@functools.partial(jax.jit, static_argnames=('npad',))
def _blocks(Psi, Px, Py, W, slotp, u, s, k, nu, eps, npad):
    L, F, Q = Psi.shape; S = slotp.shape[1]; r = F//S
    P = Psi.reshape(L, S, r, Q); X = Px.reshape(L, S, r, Q); Y = Py.reshape(L, S, r, Q)
    D = jnp.einsum('lsmq,lq,lsnq->lsmn', P, W*(1+k*s), P)+k*jnp.einsum('lsmq,lq,lsnq->lsmn', P, W*u, X+Y)
    D = D+(k*nu)*(jnp.einsum('lsmq,lq,lsnq->lsmn', X, W, X)+jnp.einsum('lsmq,lq,lsnq->lsmn', Y, W, Y))
    B = jnp.zeros((npad+1, r, r)).at[slotp.reshape(-1)].add(D.reshape(L*S, r, r))[:npad]
    empty = (jnp.abs(jnp.trace(B, axis1=1, axis2=2)) < 1e-300)[:, None, None]
    return jnp.linalg.inv(jnp.where(empty, jnp.eye(r)[None], B+eps*jnp.eye(r)[None]))


@functools.partial(jax.jit, static_argnames=('maxiter',))
def _linsolve(Psi, Px, Py, W, gid, Dinv, u, s, g, k, nu, eps, tol, maxiter):
    N = g.shape[0]; n, r, _ = Dinv.shape
    def mv(v):
        vl = jnp.concatenate([v, jnp.zeros(1)])[gid]
        a = jnp.einsum('lf,lfq->lq', vl, Psi); ax = jnp.einsum('lf,lfq->lq', vl, Px); ay = jnp.einsum('lf,lfq->lq', vl, Py)
        w = jnp.einsum('lfq,lq->lf', Psi, ((1+k*s)*a+k*u*(ax+ay))*W)+(k*nu)*(jnp.einsum('lfq,lq->lf', Px, ax*W)+jnp.einsum('lfq,lq->lf', Py, ay*W))
        return jnp.zeros(N+1).at[gid].add(w)[:N]+eps*v
    pre = lambda v: jnp.einsum('pmn,pn->pm', Dinv, v.reshape(n, r)).reshape(-1)
    x, _ = jax.scipy.sparse.linalg.gmres(mv, g, tol=tol, atol=0., restart=40, maxiter=maxiter, M=pre, solve_method='incremental')
    return x, jnp.linalg.norm(mv(x)-g)/jnp.linalg.norm(g)


def step_krylov(st, c, dt, nu, theta=.5, maxit=6, rtol=1e-7, lin_tol=1e-3, lin_maxiter=6, stats=None):
    """One theta-method step by inexact Newton with preconditioned GMRES. No assembled matrix."""
    u0, ux0, uy0 = st.fields(c); a0 = u0*(ux0+uy0); k = dt*theta; k1 = dt*(1-theta); cn = c; first = None; gn = np.inf
    Dinv = _blocks(st.Psi, st.Px, st.Py, st.W, st.slotp, u0, ux0+uy0, k, nu, st.eps, st.npad)
    for it in range(maxit+1):
        u, ux, uy = st.fields(cn)
        g = st.weak((u-u0)+k*u*(ux+uy)+k1*a0, nu*(k*ux+k1*ux0), nu*(k*uy+k1*uy0)); gn = float(jnp.linalg.norm(g))
        if first is None: first = gn
        if not np.isfinite(gn): return cn, gn, it, False
        if gn <= rtol*first or it == maxit: return cn, gn, it, bool(gn <= 1e-4*first)
        d, lin = _linsolve(st.Psi, st.Px, st.Py, st.W, st.gid, Dinv, u, ux+uy, g, k, nu, st.eps, lin_tol, lin_maxiter)
        if stats is not None: stats.append(float(lin))
        cn = cn-d
    return cn, gn, maxit, False


def solve(u0, V, nu, tol, lmax, dt, outputs, regrid_every=5, adapt=True, theta=.5, max_cells=900, log=None, newton=2, chord=True, reproject=False, krylov=False, sensor='amplitude', buffer=1):
    """March to max(outputs). Returns saved (cells, coefficients) at the output times and a step log.
    The Jacobian is refactored only when the tree changes or the frozen one stops converging."""
    t0 = time.perf_counter(); st, c = initialize(u0, V, tol, lmax, max_cells, sensor=sensor, buffer=buffer); t_init = time.perf_counter()-t0
    saved = {0.: (list(st.cells), np.asarray(c)[:st.n*st.r])}; hist = []; t = 0.; t_regrid = 0.; t_factor = 0.; steps = int(round(max(outputs)/dt))
    marks = {int(round(x/dt)): x for x in outputs}; lu = None; refactors = 0; iters = 0; regrids = 0
    lin = []
    for k in range(1, steps+1):
        if krylov:
            c, res, it, ok = step_krylov(st, c, dt, nu, theta, stats=lin); iters += it; t = k*dt
            if not np.isfinite(res): raise FloatingPointError(f'non-finite residual at step {k}')
            if adapt and k % regrid_every == 0 and k < steps:
                a = time.perf_counter(); st, c, changed = regrid(st, c, tol, lmax, max_cells=max_cells, reproject=reproject, sensor=sensor, buffer=buffer); t_regrid += time.perf_counter()-a
                regrids += int(changed)
            hist.append((t, st.n, st.n*st.r, st.L, res))
            if k in marks: saved[marks[k]] = (list(st.cells), np.asarray(c)[:st.n*st.r])
            if log and k % 50 == 0: print(log, 'step', k, 't', round(t, 4), 'cells', st.n, 'unknowns', st.n*st.r, 'res', res, 'newton', iters, round(time.perf_counter()-t0, 1), flush=True)
            continue
        if lu is None:
            a = time.perf_counter(); lu = factor(st, c, dt, nu, theta); t_factor += time.perf_counter()-a; refactors += 1
        cn, res, it, ok = step_chord(st, c, dt, nu, lu, theta)
        if not ok or it >= 7:                                       # stale Jacobian: refactor at the current state (and retry if it failed)
            a = time.perf_counter(); lu = factor(st, c, dt, nu, theta); t_factor += time.perf_counter()-a; refactors += 1
            if not ok:
                cn, res, it2, ok = step_chord(st, c, dt, nu, lu, theta); it += it2
        c = cn; iters += it; t = k*dt
        if not np.isfinite(res): raise FloatingPointError(f'non-finite residual at step {k}')
        if adapt and k % regrid_every == 0 and k < steps:
            a = time.perf_counter(); st, c, changed = regrid(st, c, tol, lmax, max_cells=max_cells, reproject=reproject, sensor=sensor, buffer=buffer); t_regrid += time.perf_counter()-a
            if changed: lu = None; regrids += 1
        hist.append((t, st.n, st.n*st.r, st.L, res))
        if k in marks: saved[marks[k]] = (list(st.cells), np.asarray(c)[:st.n*st.r])
        if log and k % 50 == 0: print(log, 'step', k, 't', round(t, 4), 'cells', st.n, 'unknowns', st.n*st.r, 'res', res, round(time.perf_counter()-t0, 1), flush=True)
    wall = time.perf_counter()-t0
    return saved, dict(wall_seconds=wall, init_seconds=t_init, regrid_seconds=t_regrid, factor_seconds=t_factor, refactors=refactors,
                       tree_changes=regrids, chord_iterations=iters, steps=steps, linear_residual_max=max(lin) if lin else None, krylov=krylov,
                       mean_unknowns=float(np.mean([h[2] for h in hist])), max_unknowns=int(max(h[2] for h in hist)),
                       mean_cells=float(np.mean([h[1] for h in hist])), final_cells=st.n, history=hist[::max(1, steps//100)])
