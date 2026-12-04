"""Reference for one extra development-style check case: an OBLIQUE sheet (cluster driver): python oblref.py --out DIR.

Drawn by the training generator (cases3.definition) with a DIFFERENT seed, restricted to sheets whose normal is more than 30 degrees
from every coordinate axis. It is not a training case and not part of the sealed test cohort. Solved like the development references:
256 modes, 127 stored, allowance = difference to 128 modes + truncation tail.
"""
import argparse, json, os
import numpy as np
import common3 as C, cases3 as K3

SEED = 2026120477
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=256); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for i in range(1, 400):
        d = K3.definition(i, SEED)
        if d['family'] != 'sheet': continue
        nrm = np.asarray(d['gaussians'][0]['rotation'])[:, 0]; ang = np.degrees(np.arccos(np.abs(nrm).max()))
        if ang > 30: break
    d['case'] = 'obl3_sheet'; hi = np.asarray(C.solve_case(d, a.n, blocks=5)); lo = np.asarray(C.solve_case(d, a.n//2, blocks=5)); K = lo.shape[-1]; kept = hi[:, :K, :K, :K]
    gap = np.linalg.norm((lo-kept).reshape(6, -1), axis=1)/np.linalg.norm(hi.reshape(6, -1), axis=1); tail = np.sqrt(np.maximum(0, (hi**2).sum((1, 2, 3))-(kept**2).sum((1, 2, 3)))/(hi**2).sum((1, 2, 3)))
    np.savez_compressed(f'{a.out}/obl3_sheet_nu0.002.npz', coefficients=kept, times=np.arange(6)*.05, nu=C.NU, case='obl3_sheet', definition_json=json.dumps(d, sort_keys=True))
    json.dump(dict(case='obl3_sheet', seed=SEED, index=i, definition=d, normal=nrm.tolist(), angle_to_nearest_axis_degrees=float(ang), reference_modes=a.n, stored_modes=K+1, gap_to_half_resolution=gap.tolist(), truncation_tail=tail.tolist(),
                   allowance=float(gap[1:].max()+tail.max())), open(f'{a.out}/obl3_sheet.json', 'w'), indent=1); print('oblique sheet', i, nrm, ang, 'allowance', gap[1:].max()+tail.max(), flush=True)
