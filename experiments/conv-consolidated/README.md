# conv-consolidated

Merge of the convergence/complexity lanes, created 2026-12-18 as the common base for the follow-up lanes
that finish Hari's asks (cost split with strong comparators, joint refinement, NS 2D width, larger Vlasov 4D):

| Lane | Branch head merged | Directory |
|---|---|---|
| Burgers 2D/3D (2026-12-11) | `a009d85c10` | `experiments/conv-complexity/` |
| Navier–Stokes 2D (v1–v3) | `06d788c91d` | `experiments/conv-ns2d/` |
| Navier–Stokes 3D (v1–v2) | `937e073df0` | `experiments/conv-ns3d/` |
| Vlasov–Poisson 4D (v1–v2) | `40c3f6d94f` | `experiments/vlasov4d/` |

All four fork from `4dd136b97`; the lane directories are disjoint, so the octopus merge had no conflicts. The
original lane branches are unchanged. Mirror: `origin/codeonly/exp/2026-12-18-conv-consolidated` via
`sync_github.sh` (LOCAL_BASE `4dd136b97`, REMOTE_BASE `0ca3cf64`).
