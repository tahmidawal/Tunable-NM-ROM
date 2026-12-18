# Damping and counterstreaming in 4D Vlasov–Poisson

Hari, this is the long-horizon setup for the [trained-bank study](REPORT.md). Reference checks are final for the [registered cases](DESIGN-v2.md).

## Problem and discretisation

We evolve electrons against a fixed neutralising background,

$$
\partial_t f+v\cdot\nabla_x f-E\cdot\nabla_v f=0,\qquad
E=-\nabla_x\phi,\qquad -\Delta_x\phi=1-\int f\,dv.
$$

Both spatial periods are $2\pi/k$. Both velocity intervals are $[-6,6)$. Set
$$
F=H(v_1)H(v_2),\qquad f_0=F(1+a\cos(kx_1)+a\cos(kx_2)).
$$

With $G_\sigma$ a centred Gaussian density of standard deviation $\sigma$, Landau uses $H=G_1$. Two-stream uses $H(v)=[G_{0.65}(v-1.9)+G_{0.65}(v+1.9)]/2$. The product gives counterpropagating beams in each direction. This tests the growing stage of the instability. We make no claim of nonlinear saturation.

Draw $a$ and $k$ independently and uniformly by PCG64, 10 training cases and 6 disjoint held-out cases per family.

| Family | $a$ | $k$ | Train seed | Test seed |
|---|---|---|---|---|
| Landau | $[0.0008,0.0012)$ | $[0.48,0.52)$ | 2026121801 | 2026121802 |
| Two-stream | $[0.0003,0.0006)$ | $[0.3,0.33)$ | 2026121811 | 2026121812 |

The horizon $T=16$ spans 3.60 periods at the pilot's measured frequency for $k=0.5$. The primary wave satisfies $kT\Delta v\le 1.56<\pi/2$ radians between adjacent velocities on the reference grid. Coarse controls can violate this filamentation criterion. We check higher harmonics and velocity refinement separately.

Use uniform left endpoints, periodic Fourier translations and a symmetric Strang step. The split flows are explicit, so there is no iterative full-order solve. Drift in space for half a step, solve Poisson with the mean charge removed, accelerate at fixed position for a full step, then drift another half step. The derivative symbol vanishes at the unpaired Nyquist mode. The centred alternative uses the second-order centred symbol in both transport substeps and retains the Fourier Poisson solve.

## Reference checks

Divide refinement differences by the reference perturbation norm at the same time, then take the peak over the sampled times. The table shows ratios of the final wave norm and electric energy to their initial values.

The spectral reference uses $64^4$ and 1024 steps. The velocity check compares every common node with $32^2\times128^2$ at the same step. This changes spatial resolution too. The spatial tail measures the relative perturbation norm in modes with index magnitude at least 16 along either axis, taking the larger of the two checks. The conditional remaining time error is one third of the gap to 512 steps, assuming second order.

All cases passed. Refinement gaps and estimated time errors are below 0.2%, and spatial tails are below 0.1%. These diagnostics cover the sampled horizon. They do not bound velocity truncation or establish exact continuum error. The first four diagnostic columns below are maxima across held-out cases and output times. Final ratios divide by each case's initial value and then take the case median.

| Family | Velocity gap | Time estimate | Spatial tail | Mass drift | Final wave ratio | Final field energy ratio | Energy ratio min, max |
|---|---|---|---|---|---|---|---|
| Landau | 9.4225e-05% | 0.0027668% | 7.33e-12 | 2.22e-16 | 1.2891 | 0.0044072 | 0.001836, 0.006016 |
| Two-stream | 1.1463e-06% | 0.0054023% | 4.97e-12 | 3.33e-16 | 55.934 | 79.645 | 72.851, 87.81 |

The perturbation $g=f-F$ can retain fine velocity structure even as the electric field damps. The reference records the following median histories of $\|g(t)\|_2/\|g(0)\|_2$ and $\langle |E(t)|^2\rangle/\langle |E(0)|^2\rangle$.

| Time | Landau wave | Landau field energy | Two-stream wave | Two-stream field energy |
|---|---|---|---|---|
| 0 | 1 | 1 | 1 | 1 |
| 4 | 1.3604 | 0.025412 | 2.2243 | 0.66895 |
| 8 | 1.3179 | 0.0029402 | 5.0495 | 1.6263 |
| 12 | 1.2928 | 0.0088675 | 17.761 | 9.1198 |
| 16 | 1.2891 | 0.0044072 | 55.934 | 79.645 |

## Independent linear benchmark from the pilot

At $a=0.0001$ and $k=0.5$ the fitted damping rate and angular frequency were -0.1535640 and 1.4153872, versus -0.1533, 1.4156. The peak relative drifts in mass, total energy and distribution norm were 8.26e-14, 3.31e-12, 1.67e-13. The measured step-halving orders were 2.0130, 2.0032. [Fit window, mesh ladder and conservation checks](pilot/SETUP-FOR-HARI.md).

![Signed mode of the density and damped fit from the pilot](landau.svg)

## Reduced experiment

We train separate coordinate networks on 33 snapshots per training case on $16^2\times64^2$ with 512 steps. The trained velocity features interact with spatial Fourier modes. A weak projection advances coefficients using off-mesh integrals. Primary errors divide by the instantaneous perturbation norm. The timing comparison includes final evaluation on every $64^4$ point for both the reduced and interpolated coarse solvers.

## Glossary

- $a,k,T$ set initial amplitude, wave number and elapsed time. PCG64 generates the reproducible draws. A held-out case contributes no training data.
- Filamentation means progressively finer velocity oscillations. The Nyquist frequency is the highest representable frequency. The tail measures the fine-scale portion of a field.
- A wave ratio tracks the size of the departure from equilibrium. Field energy measures the strength of the collective electric oscillation. Mass drift measures relative change in the spatially averaged particle count.
- A snapshot is one complete field at a selected time. A weak projection enforces averages of the equation against smooth functions. Off-mesh integrals use nodes chosen independently of the requested output grid.
