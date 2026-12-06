# Amendment 3 — 2026-12-01, Burgers head-fit qualification at the round-off floor (development only seen)

On the six Burgers development cases the head initial fit (8 multistart LM runs, gtol $10^{-9}$
under the column-normalised stationarity of Amendment 1) ends in 4 cases on the tiny-step rule
at stationarity $1.1$–$4.2\cdot10^{-9}$. In every case all 8 starts reach the same cost to
$\le3\cdot10^{-16}$ absolute, and the field difference between the $10^{-7}$ and $10^{-9}$ fits is
$\le3.6\cdot10^{-8}\|u_0\|$ (bound $10^{-6}$). These are converged fits at the arithmetic floor of
the stricter column test, not failed fits.

**Rule (dev and held-out alike).** A Burgers head fit is qualified if it ends on stationarity
$\le10^{-9}$, **or** on the tiny-step rule with stationarity $\le10^{-8}$, all starts within
$10^{-12}$ relative cost of the best, and the tolerance gap $\le10^{-6}\|u_0\|$. Both the raw
reason and this rule are reported. Effect on errors: none (the gap is four orders below the
smallest Burgers error). No other gate changes.
