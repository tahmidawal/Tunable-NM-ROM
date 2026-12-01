"""Stacked patch tree, offline best fit to reference snapshots (proof 2; no time stepping).

Representation of one 2D field:
    u = (first K0 x K0 sine modes of u)  +  sum over retained cells of  window * (shape mix)
A retained cell at level d is a square of width 2^-d. Its window is 1 inside the square and
fades to 0 a quarter-cell outside (C2 quintic), exactly as in the neural tree. Split cells stay
(stacked). Inside a cell the correction is a linear mix of r local shapes; the same shapes are
used by every cell at every level. Shapes live in the tensor Legendre space of degree P1-1 per
axis on the window's support, so every integral below is exact up to Gauss quadrature:

    shapes 'poly'    : the r lowest total-degree tensor Legendre modes (no training)
    shapes 'learned' : the r leading POD directions of local windows of training residuals
    shapes 'full'    : all P1*P1 modes (ceiling for any shape set drawn from this space)

The fit is a joint least-squares solve over all retained cells against the reference minus its
root part. Refinement here is an offline oracle: it uses the true residual energy per leaf.
It measures representation only, not a PDE solve and not a deployable refinement rule.
"""
from common import *

P1 = 12
HALO = .25


def taper(q):
    t = np.clip((np.abs(q)-.5)/HALO, 0., 1.)
    return 1-(10*t**3-15*t**4+6*t**5)


def basis1d(x, d, i):
    h = 2.**-d; q = (x-(i+.5)*h)/h
    return taper(q)[:, None]*np.polynomial.legendre.legvander(np.clip(q/(.5+HALO), -1, 1), P1-1)


class Tables:
    """All 1D ingredients: Gauss tables per (level, index), sine projections, uniform-grid tables."""

    def __init__(self, lmax, K, gl=17, ugrid=1024):
        self.lmax, self.K, self.gl, self.U = lmax, K, gl, ugrid
        self.panels = 4*2**lmax
        g, gw = np.polynomial.legendre.leggauss(gl)
        edges = np.arange(self.panels)/self.panels
        self.x = (edges[:, None]+(g[None]+1)/(2*self.panels)).ravel(); self.w = np.tile(gw/(2*self.panels), self.panels)
        k = np.arange(1, K+1); S = np.sin(np.pi*np.outer(self.x, k))
        self.xu = (np.arange(ugrid)+.5)/ugrid; self.Su = np.sin(np.pi*np.outer(self.xu, k))
        self.span, self.A, self.AW, self.T, self.uspan, self.Au = {}, {}, {}, {}, {}, {}
        for d in range(1, lmax+1):
            m = 4*2**(lmax-d)
            for i in range(2**d):
                a, b = max(0, i*m-m//4)*gl, min(self.panels, (i+1)*m+m//4)*gl
                A = basis1d(self.x[a:b], d, i)
                self.span[d, i] = (a, b); self.A[d, i] = A; self.AW[d, i] = A*self.w[a:b, None]
                self.T[d, i] = self.AW[d, i].T@S[a:b]
                h = 2.**-d; lo = int(np.ceil(((i-.25)*h)*ugrid-.5)); hi = int(np.floor(((i+1.25)*h)*ugrid-.5))+1
                lo, hi = max(lo, 0), min(hi, ugrid)
                self.uspan[d, i] = (lo, hi); self.Au[d, i] = basis1d(self.xu[lo:hi], d, i)
        self._g = {}

    def gram(self, p, q):
        key = (p, q)
        if key not in self._g:
            (a, b), (c, e) = self.span[p], self.span[q]; lo, hi = max(a, c), min(b, e)
            self._g[key] = None if hi <= lo else self.AW[p][lo-a:hi-a].T@self.A[q][lo-c:hi-c]
        return self._g[key]

    def reference_gram(self):
        """Local Gram of an interior 1D patch divided by its width: identical at every level."""
        d = self.lmax if self.lmax < 3 else 3; i = 2**d//2
        return self.gram((d, i), (d, i))*2.**d


def poly_shapes(r):
    order = sorted(((a+b, max(a, b), a, b) for a in range(P1) for b in range(P1)))[:r]
    V = np.zeros((P1, P1, r))
    for n, (_, _, a, b) in enumerate(order): V[a, b, n] = 1.
    return V


def full_shapes():
    return np.eye(P1*P1).reshape(P1, P1, P1*P1)


def children(c):
    d, i, j = c
    return [(d+1, 2*i+a, 2*j+b) for a in range(2) for b in range(2)]


def assemble(tab, cells, V):
    """Exact Gram of all patch functions: G[(p,m),(q,n)] = <psi_pm, psi_qn>."""
    n = len(cells); r = V.shape[-1]; V3 = jnp.asarray(V)
    pairs, gx, gy = [], [], []
    for p in range(n):
        dp, ip, jp = cells[p]
        for q in range(p, n):
            dq, iq, jq = cells[q]
            a = tab.gram((dp, ip), (dq, iq))
            if a is None: continue
            b = tab.gram((dp, jp), (dq, jq))
            if b is None: continue
            pairs.append((p, q)); gx.append(a); gy.append(b)
    G4 = np.zeros((n, n, r, r))
    @jax.jit
    def block(a, b):
        return jnp.einsum('klm,pka,plb,abn->pmn', V3, a, b, V3, optimize=True)
    for s in range(0, len(pairs), 2048):
        blk = np.asarray(block(jnp.asarray(np.stack(gx[s:s+2048])), jnp.asarray(np.stack(gy[s:s+2048]))))
        idx = np.asarray(pairs[s:s+2048])
        G4[idx[:, 0], idx[:, 1]] = blk; G4[idx[:, 1], idx[:, 0]] = blk.transpose(0, 2, 1)
    return G4.transpose(0, 2, 1, 3).reshape(n*r, n*r)


def loads(tab, cells, V, bhi):
    Tx = jnp.asarray(np.stack([tab.T[d, i] for d, i, j in cells])); Ty = jnp.asarray(np.stack([tab.T[d, j] for d, i, j in cells]))
    F = jnp.einsum('pka,ab,plb->pkl', Tx, jnp.asarray(bhi), Ty, optimize=True)
    return np.asarray(jnp.einsum('klm,pkl->pm', jnp.asarray(V), F)).ravel()


def fit(tab, cells, V, bhi, rr, ridge=1e-10):
    """Joint least squares. Returns coefficients (cells, r) and the closed-form squared error."""
    G = assemble(tab, cells, V); f = loads(tab, cells, V, bhi)
    eps = ridge*np.trace(G)/len(G)
    c = np.asarray(jax.scipy.linalg.solve(jnp.asarray(G+eps*np.eye(len(G))), jnp.asarray(f), assume_a='pos'))
    e2 = float(rr-2*c@f+c@(G@c))
    return c.reshape(len(cells), -1), max(e2, 0.)


def grid_field(tab, cells, V, c):
    out = np.zeros((tab.U, tab.U)); Vn = np.asarray(V)
    for (d, i, j), cp in zip(cells, c):
        (a, b), (e, g) = tab.uspan[d, i], tab.uspan[d, j]
        out[a:b, e:g] += tab.Au[d, i]@(Vn@cp)@tab.Au[d, j].T
    return out


def leaves(cells):
    s = set(cells)
    return [c for c in cells if not any(k in s for k in children(c))]


def greedy(tab, V, b, K0, target=.01, theta=.5, max_unknowns=12000, log=None):
    """Oracle refinement until the relative error meets `target`. Records the whole path."""
    b = np.asarray(b)[:tab.K, :tab.K]; bhi = b.copy(); bhi[:K0, :K0] = 0.
    norm2 = float((b**2).sum()/4); rr = float((bhi**2).sum()/4)
    target_grid = tab.Su@bhi@tab.Su.T; r = V.shape[-1]
    cells = [(1, i, j) for i in range(2) for j in range(2)]
    path = [dict(patches=0, unknowns=K0*K0, error=float(np.sqrt(rr/norm2)), levels={})]
    while True:
        c, e2 = fit(tab, cells, V, bhi, rr)
        resid = target_grid-grid_field(tab, cells, V, c)
        witness = float(np.sqrt((resid**2).mean()/norm2))
        lv = {}
        for d, _, _ in cells: lv[d] = lv.get(d, 0)+1
        path.append(dict(patches=len(cells), unknowns=K0*K0+r*len(cells), error=float(np.sqrt(e2/norm2)),
                         grid_witness=witness, levels={str(k): v for k, v in sorted(lv.items())}))
        if log: print(log, path[-1], flush=True)
        if path[-1]['error'] <= target or K0*K0+r*(len(cells)+4) > max_unknowns: break
        I = np.cumsum(np.cumsum(resid**2, 0), 1); I = np.pad(I, ((1, 0), (1, 0)))
        cand = []
        for (d, i, j) in leaves(cells):
            if d >= tab.lmax: continue
            n = tab.U >> d; a, e = i*n, j*n
            cand.append((I[a+n, e+n]-I[a, e+n]-I[a+n, e]+I[a, e], (d, i, j)))
        if not cand: break
        cand.sort(reverse=True); total = sum(x for x, _ in cand); acc = 0.
        for x, cell in cand:
            cells += children(cell); acc += x
            if acc >= theta*total or K0*K0+r*(len(cells)+4) > max_unknowns: break
    return path, cells


def learn_shapes(tab, snapshots, K0, levels, rmax, keep=.999):
    """POD of local windows of training residuals, in the local L2 metric. Interior cells only."""
    g1 = tab.reference_gram(); L = np.linalg.cholesky(np.kron(g1, g1)); C = np.zeros((P1*P1, P1*P1)); count = 0
    for b in snapshots:
        bhi = np.asarray(b)[:tab.K, :tab.K].copy(); bhi[:K0, :K0] = 0.; bj = jnp.asarray(bhi)
        for d in levels:
            idx = [(i, j) for i in range(1, 2**d-1) for j in range(1, 2**d-1)]
            if not idx: continue
            Tx = jnp.asarray(np.stack([tab.T[d, i] for i, j in idx])); Ty = jnp.asarray(np.stack([tab.T[d, j] for i, j in idx]))
            F = np.asarray(jnp.einsum('pka,ab,plb->pkl', Tx, bj, Ty, optimize=True)).reshape(len(idx), -1)*4.**d
            Y = np.linalg.solve(L, F.T).T                         # L^T c: Euclidean norm = local L2 norm
            e = (Y**2).sum(1); order = np.argsort(e)[::-1]; cum = np.cumsum(e[order])
            sel = order[:int(np.searchsorted(cum, keep*cum[-1]))+1]
            Z = Y[sel]/np.sqrt(e[sel])[:, None]; C += Z.T@Z; count += len(sel)
    w, U = np.linalg.eigh(C/count); w, U = w[::-1], U[:, ::-1]
    V = np.linalg.solve(L.T, U[:, :rmax])                        # back to Legendre coefficients
    return V.reshape(P1, P1, rmax), w/w.sum(), count
