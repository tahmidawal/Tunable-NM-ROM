## Classical pilot evidence

Job 8471467 at `36f86261b485c4b092b9ec2bab4685f70e20a5c7` on NVIDIA A100 80GB PCIe. Qualification **passed**. Values below are percentages of the perturbation norm.

| Diagnostic | Pilot A | Pilot B |
|---|---:|---:|
| spatial band | 50.06865% | 50.07103% |
| velocity band | 64.89587% | 63.1612% |
| time estimate | 0.012744% | 0.01281924% |
| fine | 0.007151026% | 0.008426084% |
| half | 0.03823201% | 0.03845772% |
| g48v64 | 187.0132% | 188.4883% |
| g64v64 | 138.7254% | 138.203% |
| g64v72 | 43.55938% | 37.8645% |
| g64v80 | 0.3702871% | 0.2618079% |
| g64v88 | 0.007607374% | 0.009115183% |
| g64v96 | 0.007135165% | 0.00885014% |
| g72v96 | 0.007796516% | 0.009707431% |

Grids passing on both cases include g64v80, g64v88, g64v96, g72v96.
Grid labels give spatial side after g and velocity side after v. Fine and half are the full spatial and time refinement gaps. See [the independent checks](checks/pilot.json).
