## Classical pilot evidence

Job 8475129 at `31524c599aaa3bc7e1b4e9b13a5f60038d048d1b` on NVIDIA A100 80GB PCIe. Qualification **passed**. Values below are percentages of the perturbation norm.

| Diagnostic | Pilot A | Pilot B |
|---|---:|---:|
| spatial band | 5.792346% | 5.487864% |
| velocity band | 2.005649% | 2.009685% |
| time estimate | 0.001248052% | 0.001244128% |
| fine | 0.1046435% | 0.1107621% |
| half | 0.003744157% | 0.003732385% |
| g40v96 | 11.81556% | 11.24597% |
| g48v80 | 38.91636% | 41.19901% |
| g48v96 | 10.87137% | 10.35732% |
| g64v64 | 164.6544% | 174.3504% |
| g64v96 | 7.084998% | 7.501279% |
| g80v112 | 1.011842% | 1.071187% |
| g96v120 | 0.3635199% | 0.3848192% |
| g112v120 | 0.3635199% | 0.3848191% |
| linear8 | 16.96803% | 16.06575% |
| linear16 | 16.96432% | 16.06224% |
| linear32 | 16.9634% | 16.06138% |
| linear48 | 16.96324% | 16.06122% |
| fourth8 | 16.96309% | 16.06109% |
| fourth16 | 16.9631% | 16.06109% |
| fourth32 | 16.9631% | 16.06109% |
| fourth48 | 16.9631% | 16.06109% |
| best output linear | 16.96309% | 16.06109% |

Grids passing on both cases include g96v120, g112v120.
Grid labels give spatial side after g and velocity side after v. Fine and half are the full spatial and time refinement gaps. See [the independent checks](v2/checks/pilot.json).
