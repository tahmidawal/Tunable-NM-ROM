# Weak Landau damping in 4D phase space

Hari, this example tests whether the cost of advancing a reduced state stays flat as the requested grid grows. The full solver validation below is final for this setup. The reduced study is separate.

## Physical setup

Electrons move against a uniform fixed ion background. In dimensionless variables,

$$
\partial_t f+v\cdot\nabla_x f-E\cdot\nabla_v f=0,\qquad
E=-\nabla_x\phi,\qquad -\Delta_x\phi=1-\int f\,dv .
$$

Both spatial directions are periodic with period $2\pi/k$. Velocity is truncated to $[-6,6)^2$. The initial distribution is

$$
f_0(x,v)=(1+a\cos(k x_1)+a\cos(k x_2))\frac{e^{-|v|^2/2}}{2\pi} .
$$

Draw $a$ uniformly on $[0.025,0.075)$ and $k$ independently on $[0.45,0.55)$. Training and held-out groups each contain 8 cases with PCG64 seeds 2026121701 and 2026121702 respectively. Varying the period keeps each wave periodic. At $T=3.2$, even the highest primary wave satisfies $k T\Delta v\le 1.32<\pi/2$ on the coarsest grid. This argument concerns the primary wave only.

## Discretisation and checks

Use uniform left endpoints and Strang splitting. Drift in space for half a step, solve Poisson using the drifted density, translate in velocity by the electron acceleration for one step, then drift again for half a step. Translations use Fourier phases with periodic velocity extension and zero derivative at the unpaired Nyquist frequency. The potential has zero mean. Removing mean charge absorbs the small Maxwellian truncation mismatch.

For the separate linear check, $a=0.0001$ and $k=0.5$. Fit the signed cosine density amplitude divided by its initial value to $e^{\gamma t}(A\cos\omega t+B\sin\omega t)$ over $[4,16]$ on $48^4$. Both relative differences meet the 1% requirement.

| Quantity | Fit | Target from brief | Relative difference |
|---|---|---|---|
| Damping rate | -0.1535640 | -0.1533 | 0.1722% |
| Angular frequency | 1.4153872 | 1.4156 | 0.0150% |

![Signed density wave and fitted oscillation](landau.svg)

Peak absolute relative drifts across all steps follow. Total energy includes kinetic and electric field energy.

| $N$ | Steps | $\Delta t$ | Mass | Energy | $L^2$ norm |
|---|---|---|---|---|---|
| 16 | 32 | 0.1 | 2.220e-16 | 2.010e-10 | 2.220e-16 |
| 32 | 32 | 0.1 | 1.110e-16 | 5.249e-11 | 1.776e-15 |
| 48 | 640 | 0.025 | 8.260e-14 | 3.311e-12 | 1.666e-13 |
| 64 | 32 | 0.1 | 2.220e-16 | 5.246e-11 | 3.997e-15 |

At $N=32$, the successive halving orders were 2.0130, 2.0032 over 16, 32, 64, 128 steps. Each distance takes the maximum over 4 output times. Job 8408646 ran on NVIDIA A100-PCIE-40GB in double precision. Independent checks reproduced 2984 quantities with worst absolute difference 1.423e-15.

## Glossary

- $N$ counts nodes along each spatial and velocity direction. $\Delta t$ is the time step and $\Delta v$ the velocity spacing.
- $a$ sets the perturbation strength, $k$ its wave number and $T$ the study end time.
- $\gamma$ measures exponential decay and $\omega$ the oscillation speed in radians per unit time.
- $L^2$ measures the square root of integrated squared density in phase space. Drift measures change from the initial value.
- A halving order is the base-two logarithm of the ratio of successive solution differences. PCG64 is the generator used to reproduce the parameter draws.
