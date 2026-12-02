# Amendment 1 — 2026-12-01, before any cluster Burgers run (local smoke only)

**What failed.** In the one-case local Burgers smoke, the limit control failed: variant A at
$\mu=10^8$ should reproduce the head but took **zero** LM iterations at every step and ended at
51% error. Cause: the parent Burgers solver's stationarity test,
$\|J^Tr\|/(\|J\|_F\|r\|)$, divides by the Frobenius norm of the *whole* Jacobian; a penalty block
of size $\mu\hat\sigma$ makes the denominator huge and the test passes at the start.

**Change.** Every arm of this lane's Burgers driver (head, span and all unified arms) uses the
column-normalised test of the NS lane, $\max_j|J_j^Tr|/(\|J_j\|\,\|r\|)$, with the same thresholds
($10^{-7}$ tight, $10^{-8}$ tighter). It is invariant to column scaling. The parent
`core.make_solver` (Frobenius test) still runs in the same job as the reproduction control; the
in-job identity gate between it and this lane's span arm is unchanged.

**Also.** The Burgers head initial fit at gtol $10^{-10}$ ended on the tiny-step rule at
stationarity $7.9\cdot10^{-10}$ with all 8 starts at the same cost to 15 digits (a roundoff
floor); the fit tolerances become $(10^{-7},10^{-9})$. Variant B's per-step singular vectors on
Burgers are computed from the $512\times512$ Gram matrix (eigh) instead of an SVD of the
$8192\times512$ Jacobian, for speed; singular values below $10^{-8}\sigma_1$ are not resolved,
which is far below the smallest $\tau$ ($10^{-4}$).

No threshold of the success bar, no knob grid and no cohort changes.
