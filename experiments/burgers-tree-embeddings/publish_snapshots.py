"""Figures from retained field snapshots: every method across time, error maps, and the tree's evolution."""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent; R = H/'results'
NAMES = [('ref', 'Reference (true solution)'), ('ours', 'Ours, adaptive tree'), ('pod1024', 'POD, 1,024 modes'), ('coord64', 'CROM-style, latent 64'), ('ae64', 'Autoencoder, latent 64')]
KEY = dict(ref='ref256', ours='ours512', pod1024='pod256', coord64='coord256', ae64='ae256')
SHORT = dict(devB_pulse='Pulse', devC_ridge='Ridge', devD_two_pulses='Two pulses')
plt.rcParams.update({'font.size': 12, 'figure.dpi': 130})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--job', default='b13snapshots'); ap.add_argument('--assets', required=True); a = ap.parse_args()
    src = R/a.job/'output'; meta = json.loads((src/'result.json').read_text()); assets = Path(a.assets); assets.mkdir(parents=True, exist_ok=True)
    for c in meta['cases']:
        z = np.load(src/c['file']); t = z['times']; name = SHORT.get(c['case'], c['case']); vmax = float(z['ref256'].max())
        ref = dict(ours=z['ref512'], pod1024=z['ref256'], coord64=z['ref256'], ae64=z['ref256'])
        # fields
        fig, axes = plt.subplots(5, 6, figsize=(19.2, 16.2))
        for i, (k, lab) in enumerate(NAMES):
            f = z[KEY[k]]
            for j in range(6):
                ax = axes[i, j]; ax.imshow(f[j].T, origin='lower', extent=[0, 1, 0, 1], cmap='viridis', vmin=0, vmax=vmax); ax.set_xticks([]); ax.set_yticks([])
                if i == 0: ax.set_title(f't = {t[j]:.2f}', fontsize=15)
                if j == 0: ax.set_ylabel(lab, fontsize=14)
                if k != 'ref': ax.text(.03, .94, f"error {100*c['errors'][k][j]:.1f}%", transform=ax.transAxes, color='white', fontsize=13, va='top', fontweight='bold')
        fig.tight_layout(); fig.savefig(assets/f"{c['case']}_fields.png"); plt.close(fig)
        # error maps
        cap = .12*vmax; fig, axes = plt.subplots(4, 6, figsize=(19.2, 13))
        for i, (k, lab) in enumerate(NAMES[1:]):
            for j in range(6):
                ax = axes[i, j]; e = z[KEY[k]][j]-ref[k][j]; im = ax.imshow(e.T, origin='lower', extent=[0, 1, 0, 1], cmap='RdBu_r', vmin=-cap, vmax=cap); ax.set_xticks([]); ax.set_yticks([])
                if i == 0: ax.set_title(f't = {t[j]:.2f}', fontsize=15)
                if j == 0: ax.set_ylabel(lab, fontsize=14)
                ax.text(.03, .94, f"{100*c['errors'][k][j]:.1f}%", transform=ax.transAxes, color='#111', fontsize=13, va='top', fontweight='bold')
        fig.tight_layout(); fig.savefig(assets/f"{c['case']}_errors.png"); plt.close(fig)
        # tree evolution
        fig, axes = plt.subplots(2, 3, figsize=(19.2, 13.2))
        for j, ax in enumerate(axes.ravel()):
            ax.imshow(z['ours512'][j].T, origin='lower', extent=[0, 1, 0, 1], cmap='Oranges', vmin=0, vmax=vmax); ax.set_xticks([]); ax.set_yticks([])
            cells = c['trees'][j]; lv = {}
            for d, i, k in sorted(cells):
                h = 2.**-d; ax.add_patch(plt.Rectangle((i*h, k*h), h, h, fill=False, ec=plt.cm.Blues(.35+.65*d/7), lw=max(.5, 2.4-.3*d))); lv[d] = lv.get(d, 0)+1
            ax.set_title(f"t = {t[j]:.2f}  ·  {len(cells)} patches  ·  deepest level {max(lv)}", fontsize=16, loc='left')
        fig.tight_layout(); fig.savefig(assets/f"{c['case']}_tree.png"); plt.close(fig)
        print(c['case'], 'final errors', {k: round(100*v[-1], 2) for k, v in c['errors'].items()}, 'cells', c['cells'])


if __name__ == '__main__':
    main()
