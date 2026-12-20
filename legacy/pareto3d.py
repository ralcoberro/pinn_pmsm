"""
Section VII (extended): three-parameter design space (l, b, R_o) with the
PANN surrogate and a three-objective Pareto front (T_spec, eta, ripple).

    python pareto3d.py [n_lb] [n_r] [--reuse]

Uses the ensemble trained by pareto_surrogate.py (model/surrogate_pann_res_v2.pt).
Outputs: results/design_space_3d.csv, results/selected_designs_3d.csv,
results/pareto3d_numbers.txt and figures in congresos/Next/figs.
"""
import io
import os
import sys
from contextlib import redirect_stdout
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import pareto_surrogate as PS
from surrogate import ripple_from_harmonics
import paper_figures as pf

RES = 'results'
R_RANGE = (0.04, 0.10)


def evaluate_space(model, n_lb, n_r):
    from generate_pinn_dataset import calculate_b_bounds
    b_lo, b_hi = calculate_b_bounds()
    bs, xs = np.linspace(b_lo, b_hi, n_lb), np.linspace(0.35, 0.70, n_lb)
    rs = np.linspace(*R_RANGE, n_r)
    with Pool(12) as p:
        rows = p.map(PS._analytical, [(b, x, r) for r in rs for b in bs for x in xs], chunksize=64)
    g = pd.DataFrame(rows)
    g = g[g.error_code == 0].reset_index(drop=True)
    pred = model.predict(g)
    g['T0_s'], g['T2_s'], g['T6_s'] = pred[0][0], pred[2][0], pred[6][0]
    g['ripple_s'] = ripple_from_harmonics(pred)
    w = g.rotation_speed * 2 * np.pi / 60
    P = g.T0_s * w
    g['Tspec_an'], g['eta_an'] = g.torque / g.total_mass, g.efficiency
    g['Tspec_s'], g['eta_s'] = g.T0_s / g.total_mass, P / (P + g.total_losses)
    return g


def slice_optima(g):
    """Per R_o: 2-objective (analytical) selection and its surrogate ripple,
    and the 3-objective selection within the slice."""
    rows = []
    for r, s in g.groupby('outer_radius'):
        s = s.reset_index(drop=True)
        _, i2, _ = PS.select(s, ['Tspec_an', 'eta_an'], [True, True])
        _, i3, _ = PS.select(s, ['Tspec_s', 'eta_s', 'ripple_s'], [True, True, False], norm='front')
        for tag, i in (('2obj', i2), ('3obj', i3)):
            rows.append({'R_o': r, 'sel': tag, **s.loc[i, ['b', 'x', 'T0_s', 'Tspec_s', 'eta_s',
                                                         'ripple_s', 'total_mass']].to_dict()})
    return pd.DataFrame(rows)


def fig_slices(sl, sel3):
    fig, axs = plt.subplots(1, 3, figsize=(2 * pf.COL_W, 1.85))
    fig.subplots_adjust(wspace=0.45)
    st = {'2obj': dict(color='#2a78d6', marker='s', ls='-', label='2-obj. optimum per $R_o$ (analytical)'),
          '3obj': dict(color='#1baf7a', marker='^', ls='-.', label='3-obj. optimum per $R_o$ (surrogate)')}
    for ax, (c, lab, k) in zip(axs, (('Tspec_s', '$T_{spec}$ (Nm/kg)', 1),
                                     ('eta_s', '$\\eta$ (%)', 100),
                                     ('ripple_s', 'Ripple $\\Delta T$ (%)', 100))):
        for tag, s in st.items():
            d = sl[sl.sel == tag]
            ax.plot(1000 * d.R_o, k * d[c], ms=3.5, lw=1.2, **s)
        ax.axvline(1000 * sel3.outer_radius, color=pf.MUTED, lw=0.8, ls=':')
        ax.set_xlabel('$R_o$ (mm)')
        ax.set_ylabel(lab)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc='lower center',
               bbox_to_anchor=(0.5, 0.98), ncol=2)
    pf.save(fig, 'pareto3d_slices.pdf')


def fig_front(g, front, isel, i_icecet, i_minrip):
    f = g[front]
    fig, axs = plt.subplots(1, 2, figsize=(2 * pf.COL_W, 2.4))
    ax = axs[0]
    ax.scatter(g.Tspec_s, 100 * g.eta_s, s=1, color='#e4e3df', lw=0, rasterized=True)
    sc = ax.scatter(f.Tspec_s, 100 * f.eta_s, c=100 * f.ripple_s, cmap='viridis_r', s=6, lw=0)
    fig.colorbar(sc, ax=ax).set_label('Ripple $\\Delta T$ (%)')
    ax.set_xlabel('$T_{spec}$ (Nm/kg)')
    ax.set_ylabel('$\\eta$ (%)')
    ax.set_title('(a)', loc='left')
    ax = axs[1]
    ax.scatter(g.Tspec_s, 100 * g.ripple_s, s=1, color='#e4e3df', lw=0, rasterized=True)
    sc = ax.scatter(f.Tspec_s, 100 * f.ripple_s, c=1000 * f.outer_radius, cmap='Blues', s=6, lw=0,
                    vmin=20)
    fig.colorbar(sc, ax=ax).set_label('$R_o$ (mm)')
    ax.set_xlabel('$T_{spec}$ (Nm/kg)')
    ax.set_ylabel('Ripple $\\Delta T$ (%)')
    ax.set_title('(b)', loc='left')
    for ax, ycol, k in ((axs[0], 'eta_s', 100), (axs[1], 'ripple_s', 100)):
        ax.plot(g.Tspec_s[i_icecet], k * g[ycol][i_icecet], marker='s', ms=6, color='white',
                mec=pf.INK, ls='none', label='ICECET design ($R_o$ = 60 mm)')
        ax.plot(g.Tspec_s[isel], k * g[ycol][isel], marker='*', ms=10, color=pf.INK, ls='none',
                label='3-obj. selection (equal weights)')
        ax.plot(g.Tspec_s[i_minrip], k * g[ycol][i_minrip], marker='D', ms=5, color='white',
                mec=pf.INK, ls='none', label='Min. ripple in Pareto set')
    axs[1].legend(frameon=False, fontsize=6.5, loc='upper left')
    fig.tight_layout(w_pad=1.0)
    pf.save(fig, 'pareto3d_front.pdf')


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    n_lb = int(args[0]) if args else 41
    n_r = int(args[1]) if len(args) > 1 else 13
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, 'design_space_3d.csv')
    if '--reuse' in sys.argv and os.path.isfile(path):
        g = pd.read_csv(path)
    else:
        g = evaluate_space(PS.load_final(), n_lb, n_r)
        g.to_csv(path, index=False)

    front, isel, _ = PS.select(g, ['Tspec_s', 'eta_s', 'ripple_s'], [True, True, False], norm='front')
    # ICECET design: 2-objective analytical optimum in the R_o = 60 mm slice
    s60 = g[np.isclose(g.outer_radius, 0.06)]
    _, j, _ = PS.select(s60.reset_index(drop=True), ['Tspec_an', 'eta_an'], [True, True])
    i_icecet = s60.index[j]
    sl = slice_optima(g)

    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f'Design space {n_lb}x{n_lb}x{n_r}: {len(g)} feasible designs; '
              f'3-objective Pareto set: {front.sum()} designs')
        f = g[front]
        print(f'Pareto set ranges: R_o {1000 * f.outer_radius.min():.0f}-{1000 * f.outer_radius.max():.0f} mm, '
              f'T_spec {f.Tspec_s.min():.2f}-{f.Tspec_s.max():.2f} Nm/kg, '
              f'eta {100 * f.eta_s.min():.2f}-{100 * f.eta_s.max():.2f}%, '
              f'ripple {100 * f.ripple_s.min():.1f}-{100 * f.ripple_s.max():.1f}%')
        cols = ['outer_radius', 'b', 'x', 'torque', 'T0_s', 'Tspec_an', 'Tspec_s', 'eta_an', 'eta_s',
                'T6_s', 'T2_s', 'ripple_s', 'total_mass', 'phase_current']
        i_minrip = g[front].ripple_s.idxmin()
        sel = g.loc[[i_icecet, isel, i_minrip], cols].copy()
        sel.insert(0, 'selection', ['ICECET (2-obj, R_o=60mm)', '3-obj (l,b,R_o)',
                                    'min ripple (Pareto set)'])
        print(sel.T.to_string())
        sel.to_csv(os.path.join(RES, 'selected_designs_3d.csv'), index=False)
        print('\nOptimum per R_o slice:')
        print(sl.assign(R_mm=1000 * sl.R_o, eta=100 * sl.eta_s, ripple=100 * sl.ripple_s)
                [['R_mm', 'sel', 'b', 'x', 'Tspec_s', 'eta', 'ripple', 'total_mass']]
                .round(3).to_string(index=False))
        fig_front(g, front, isel, i_icecet, i_minrip)
        fig_slices(sl, g.loc[isel])
    print(buf.getvalue())
    with open(os.path.join(RES, 'pareto3d_numbers.txt'), 'w') as fh:
        fh.write(buf.getvalue())


if __name__ == '__main__':
    main()
