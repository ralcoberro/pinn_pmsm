"""
Section VIII figure: FEA torque waveforms of the selected designs vs. the
surrogate reconstruction (ICECET design at R_o = 60 mm, 3-objective
selection and minimum-ripple design in the (l, b, R_o) space).

    python validation_figure.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import pareto_surrogate as PS
import paper_figures as pf
from surrogate import reconstruct_waveform

VAL = os.path.join('dataset_v2', 'validation')
DESIGNS = [('sel2', 'ICECET design, $R_o$ = 60 mm', 'design_plane_grid.csv', 'selected_designs.csv', 0),
           ('sel3d_eq', '3-obj. selection, $R_o$ = 100 mm', 'design_space_3d.csv', 'selected_designs_3d.csv', 1),
           ('sel3d_minrip', 'Min. ripple, $R_o$ = 80 mm', 'design_space_3d.csv', 'selected_designs_3d.csv', 2)]


def main():
    model = PS.load_final()
    fig, axs = plt.subplots(1, 3, figsize=(2 * pf.COL_W, 1.85))
    for ax, (tag, title, grid_csv, sel_csv, k) in zip(axs, DESIGNS):
        g = pd.read_csv(os.path.join('results', grid_csv))
        s = pd.read_csv(os.path.join('results', sel_csv)).iloc[k]
        r_o = s.get('outer_radius', 0.06)
        row = g[np.isclose(g.b, s.b) & np.isclose(g.x, s.x) &
                np.isclose(g.get('outer_radius', 0.06), r_o)].iloc[[0]]
        p = model.predict(row)
        th, tp = reconstruct_waveform([p[h][0][0] for h in (0, 2, 6)],
                                      [p[h][1][0] for h in (0, 2, 6)], [0, 2, 6])
        wf = pd.read_csv(os.path.join(VAL, f'{tag}.csv'))
        rip = 100 * (wf.torque.max() - wf.torque.min()) / wf.torque.mean()
        ax.plot(wf.theta_e_deg, wf.torque, ls='none', marker='o', ms=3, color='#2a78d6', label='FEA')
        ax.plot(th, tp, color='#1baf7a', lw=1.4, label='Surrogate')
        ax.set_title(f'{title}\n$\\Delta T_{{FEA}}$ = {rip:.1f}%', fontsize=7)
        ax.set_xlabel('$\\theta_e$ (deg)')
        ax.set_xticks([0, 120, 240, 360])
    axs[0].set_ylabel('Torque (Nm)')
    fig.tight_layout(w_pad=1.0)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc='lower center',
               bbox_to_anchor=(0.5, 0.98), ncol=2)
    pf.save(fig, 'validation_waveforms.pdf')


if __name__ == '__main__':
    main()
