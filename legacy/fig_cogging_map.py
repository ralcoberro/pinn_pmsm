"""
Figure: FEA cogging torque vs magnet pitch and slot opening (PMSMSegmented).
 (a) peak-to-peak cogging (% of T0) on the alpha_p x kso grid, R_o = 60 mm
 (b) cogging T6 vs alpha_p at kso = 0.25 for R_o = 40, 60, 100 mm

    python fig_cogging_map.py
"""
import glob
import os
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import paper_figures as pf

SW = os.path.join('results', 'sweeps_v3')


def main():
    g = pd.read_csv(os.path.join(SW, 'sweep2d_b0.66_l0.50_R60.csv'))
    piv = g.pivot(index='alpha_p', columns='kso', values='cog_pct')
    fig, axs = plt.subplots(1, 2, figsize=(2 * pf.COL_W, 2.3))
    ax = axs[0]
    im = ax.imshow(piv.values, origin='lower', cmap='Blues', aspect='auto',
                   extent=[piv.columns.min() - 0.03125, piv.columns.max() + 0.03125,
                           piv.index.min() - 0.01875, piv.index.max() + 0.01875])
    for (i, a), (j, k) in [((i, a), (j, k)) for i, a in enumerate(piv.index) for j, k in enumerate(piv.columns)]:
        v = piv.values[i, j]
        ax.text(k, a, f'{v:.0f}', ha='center', va='center', fontsize=6.5,
                color='white' if v > 20 else pf.INK)
    ax.plot(0.25, 0.6867, marker='x', color='#eb6834', ms=7, mew=1.5, ls='none')
    fig.colorbar(im, ax=ax).set_label('Cogging p-p (% of $T_0$)')
    ax.set_xlabel('Slot opening $k_{so}$')
    ax.set_ylabel('Magnet pitch $\\alpha_p$')
    ax.set_title('(a) $R_o$ = 60 mm', loc='left')
    ax.grid(False)

    ax = axs[1]
    styles = {'40': ('#2a78d6', 'o', '-'), '60': ('#eb6834', 's', '--'), '100': ('#1baf7a', '^', '-.')}
    files = glob.glob(os.path.join(SW, 'alpha_b*.csv'))
    for f in sorted(files, key=lambda f: int(re.findall(r'_R(\d+)\.csv', f)[0])):
        r = re.findall(r'_R(\d+)\.csv', f)[0]
        d = pd.read_csv(f)
        c, mk, ls = styles[r]
        ax.plot(d.alpha_p, d.cog_T6 / d.T_an * 100, color=c, marker=mk, ls=ls, ms=3.5,
                label=f'$R_o$ = {r} mm')
    ax.axvline(0.6867, color=pf.MUTED, lw=0.8, ls=':')
    ax.text(0.69, ax.get_ylim()[1] * 0.92, 'classical', color=pf.MUTED, fontsize=6.5)
    ax.set_xlabel('Magnet pitch $\\alpha_p$')
    ax.set_ylabel('Cogging $T_6$ (% of $T_{an}$)')
    ax.set_title('(b) $k_{so}$ = 0.25', loc='left')
    ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout(w_pad=1.5)
    pf.save(fig, 'cogging_map.pdf')


if __name__ == '__main__':
    main()
