"""Latent trust region for the adaptive mixed tree (nonlinear/adaptive/atsolve.py, otherwise unchanged).

A decoder leaf whose largest latent component leaves the range the decoder met in training (`zlim` per level: the 99.9% quantile of
max_i |z_i| over 20,000 training leaves of that level, out/range/<model>_range.json) is switched back to a degree-3 polynomial leaf of
the same size with the existing decoder -> polynomial transfer, and that leaf (its place in the tree) may not become a decoder leaf
again in this run: if its polynomial sensor fires it is split like any polynomial leaf outside the decoder's level range. Children
are new leaves and may become decoder leaves. Nothing about the decoder is hand-designed; the bound comes from the training data.

With `tangent = True` a second trigger is added (out-of-tangent bound): a decoder leaf whose existing out-of-tangent sensor `eta`
asks for a split (eta above the solver's own split threshold, after the dwell time) but may not split because it is already at the
deepest decoder level (`dsplit_max` / `lmax`) is switched back and barred in the same way. Without it such a leaf simply stays a
decoder leaf with an unresolved out-of-tangent rate. The bound is the existing `tol_split` threshold; no new parameter.

`adapt` below is atsolve.Adaptive.adapt with three changes, marked TRUST.
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'adaptive'))
import atsolve as A
T = A.T


class Trust(A.Adaptive):
    zlim = None                                       # {trained level (3..6): bound}; None = no trust region (identical to Adaptive)
    tangent = False                                   # also switch back decoder leaves whose eta asks for a split that is not allowed

    def reset_stats(self):
        super().reset_stats(); self.barred = set(); self.n_trust = 0; self.n_trust_t = 0

    def run(self, *a, **k):
        saved, info = super().run(*a, **k); info['trust_switches'] = int(self.n_trust); info['trust_tangent_switches'] = int(self.n_trust_t); info['trust_barred_leaves'] = len(self.barred); return saved, info

    def adapt(self, st, nchk, S=None):
        if self.zlim is None: return super().adapt(st, nchk, S)
        t0 = time.perf_counter(); S = self.measure(st) if S is None else S; self.t_sense += time.perf_counter()-t0
        lev, idx, isd = st['lev'], st['idx'], st['isd']; L = len(lev); umax = S['umax']; age = nchk-st['born']; inr = (lev >= self.dlo) & (lev <= self.dhi)
        # TRUST 1: decoder leaves whose latent has left the training range; their places are barred from now on
        kk = T.key(lev, idx); zl = np.asarray([self.zlim.get(int(l)-self.shift, np.inf) for l in lev]); viol = isd & (np.abs(st['th'][:, :self.K]).max(1) > zl)
        thr = self.tol_split*self.split_growth**(lev-self.dlo)
        if self.tangent:                                                                                                                # TRUST 1b: out-of-tangent bound
            vt = isd & ~viol & (S['eta'] > thr) & (age >= self.dwell) & (lev >= min(self.lmax, self.dsplit_max)); self.n_trust_t += int(vt.sum()); viol = viol | vt
        if viol.any(): self.barred.update(int(k_) for k_ in kk[viol]); self.n_trust += int(viol.sum())
        bar = np.isin(kk, np.fromiter(self.barred, np.int64, len(self.barred))) if self.barred else np.zeros(L, bool)
        fire = ~isd & (S['ind'] > self.tol_up); up = fire & inr & ~bar                                                                  # TRUST 2: barred places do not switch up, they split
        split = (fire & (~inr | bar) & (lev < self.lmax)) | (isd & ~viol & (S['eta'] > self.tol_split*self.split_growth**(lev-self.dlo)) & (age >= self.dwell) & (lev < min(self.lmax, self.dsplit_max))) | (lev < self.lmin)
        dn = (isd & (S['hi'] < self.tol_dn) & (age >= self.dwell) & ~split) | viol                                                      # TRUST 3: violating leaves go back to a polynomial now
        t1 = time.perf_counter()
        split, protect = self._front_buffer(lev, idx, isd | fire, split, np.zeros(L, bool))
        coarsen = ~isd & (S['ind'] < self.coarsen*self.tol_up) & (lev > self.lmin) & ~protect & ~split & ~up
        self.t_regrid += time.perf_counter()-t1
        prefit = {}
        if self.tol_merge > 0 and isd.any():
            calm = np.where(isd, (S['eta'] < self.merge_screen*self.tol_split) & ~dn, S['ind'] < self.tol_up) & (age >= self.dwell) & ~split & ~up & (lev-1 >= self.dlo)
            pk = T.key(lev-1, idx >> 1); uk, inv, cnt = np.unique(pk, return_inverse=True, return_counts=True)
            good = (cnt == 4) & (np.bincount(inv, weights=calm) == 4) & (np.bincount(inv, weights=isd) >= 1)
            good &= np.asarray([nchk-self.rejected.get(int(k), -10**6) >= self.cooldown*(2**(self.nrej.get(int(k), 1)-1) if self.cooldown_double else 1) for k in uk]); cand = np.flatnonzero(good)[:self.max_merge_fits]
            if len(cand):
                tf = time.perf_counter(); means = S['low'][:, 0, 0].copy(); means[~isd] = st['Cp'][~isd, 0, 0]; d_ = np.flatnonzero(isd & np.isin(inv, cand)); means[d_] = self.qmean(st['th'][d_], lev[d_])
                groups = [np.flatnonzero(inv == c) for c in cand]; pix = []; tm = []
                for g in groups:
                    P4 = self.leaf_pixels(st, g); h = P4[0].shape[0]; P = np.zeros((2*h, 2*h))
                    for r_, Pc in zip(g, P4): a, b = int(idx[r_, 0] & 1), int(idx[r_, 1] & 1); P[a*h:(a+1)*h, b*h:(b+1)*h] = Pc
                    pix.append(P); tm.append(means[g].mean())
                pl = np.asarray([lev[g[0]]-1 for g in groups]); wl = 2.**(-(pl-self.pivot)*self.wexp); th = np.zeros((len(pl), self.K+2)); ok = np.zeros(len(pl), bool); go = np.ones(len(pl), bool)
                if self.merge_pred > 0:
                    _, e0 = self.fit(pix, pl, np.asarray(tm), 'enc'); go = e0/umax*wl < self.merge_pred*self.tol_merge; self.n_merge_skip += int((~go).sum())
                if go.any():
                    gi = np.flatnonzero(go); tg, err = self.fit([pix[i_] for i_ in gi], pl[gi], np.asarray(tm)[gi]); th[gi] = tg; ok[gi] = err/umax*wl[gi] < self.tol_merge
                for c, g, t_, o in zip(cand, groups, th, ok):
                    if o: prefit[int(uk[c])] = t_; coarsen[g] = True
                    else: self.rejected[int(uk[c])] = nchk; self.nrej[int(uk[c])] = self.nrej.get(int(uk[c]), 0)+1
                self.t_fit += time.perf_counter()-tf; self.n_fit += int(go.sum()); self.n_merge_try += int(go.sum())
        if dn.any():
            st['Cp'][dn] = S['low'][dn]; st['Cp'][dn, 0, 0] = self.qmean(st['th'][dn], lev[dn]); st['isd'] = isd & ~dn; self.n_dn += int(dn.sum()); isd = st['isd']
        t1 = time.perf_counter(); changed = False
        if split.any() or coarsen.any():
            nsplit_d = int((split & isd).sum()); st2, changed = self.regrid(st, split, coarsen, S, prefit, nchk, umax)
            if changed:
                kk2 = T.key(st2['lev'], st2['idx']); keep = T.Index(st2['lev'], st2['idx']).find(lev[up], idx[up]); up_rows = keep[keep >= 0]
                self.n_split_d += nsplit_d; self.n_merge_d += int(sum(int(k) in prefit for k in kk2[st2['isd']])) if prefit else 0; self.n_regrid += 1; st = st2
        if not changed: up_rows = np.flatnonzero(up)
        self.t_regrid += time.perf_counter()-t1
        if len(up_rows): st, _ = self.to_decoder(st, up_rows); st['born'][up_rows] = nchk; self.n_up += len(up_rows)
        return st, S
