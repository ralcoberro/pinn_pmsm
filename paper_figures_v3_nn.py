"""
Figures of the NN-only version of the paper (branch journal-pann of the congresos repo), as they
were before the GP was added: harmonics up to order 9, learning curves of NN / PANN-in / PANN-res
(res-Tan), out-of-fold predictions and waveforms of res-Tan, Pareto set and validation of the NN
ensemble (pareto5d.py, results/v3/selected_designs_v3.csv). The figures that do not depend on the
surrogate (analytical vs FEA, cogging) are shared with paper_figures_v3.py.

    python paper_figures_v3_nn.py [out_dir]
Default out_dir: congresos/Journal/figs (overwrites the figures of the checked-out branch: use it
with journal-pann checked out, or give another directory). Numbers -> results/v3/paper_numbers_v3_nn.txt
Selected-design figures: python fig_selected_design.py v3g_R60_3obj
"""
import io
import os
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import paper_figures_v3 as F
from surrogate import reconstruct_waveform

pf, E, RES = F.pf, F.E, F.RES
FINAL = 'res-Tan'
STYLE = {
    'NN':      dict(color='#2a78d6', marker='o', ls='-',  label='NN (design variables)'),
    'PANN-in': dict(color='#eb6834', marker='s', ls='--', label='PANN, physics as inputs'),
    'res-Tan': dict(color='#1baf7a', marker='^', ls='-.', label='PANN, residual (proposed)'),
}


def fig_harmonics(df):
    ks = np.arange(1, 10)
    load = [100 * (df[f'h{k}_amp'] / df.h0_amp).mean() for k in ks]
    nl = [100 * (df[f'c{k}_amp'] / df.h0_amp).mean() for k in ks]
    print('Harmonic table (mean [Nm], max [Nm], mean of T_k/T0 [%]):')
    for k in range(10):
        c = df[f'h{k}_amp']
        print(f'  T{k}: {c.mean():.4f} {c.max():.4f} {100 * (c / df.h0_amp).mean():.3f}%  '
              f'max {100 * (c / df.h0_amp).max():.2f}%')
    print(f'  ripple p-p/T0: median {100 * df.ripple_pp.median():.1f}%  '
          f'range {100 * df.ripple_pp.min():.1f}-{100 * df.ripple_pp.max():.1f}%')
    fig, ax = plt.subplots(figsize=(pf.COL_W, 2.0))
    w = 0.38
    ax.bar(ks - w / 2 - 0.01, load, w, color='#2a78d6', label='Load ($T_k$)')
    ax.bar(ks + w / 2 + 0.01, nl, w, color='#eb6834', hatch='////', edgecolor='white', linewidth=0,
           label='No load (cogging)')
    ax.axhline(1.0, color=pf.MUTED, lw=0.8, ls='--')
    ax.text(9.45, 1.15, '1%', color=pf.MUTED, fontsize=7, ha='right')
    ax.set_yscale('log')
    ax.set_ylim(1e-3, 30)
    ax.set_xticks(ks)
    ax.set_xlabel('Harmonic order $k$ (electrical)')
    ax.set_ylabel('Mean $T_k/T_0$ (%)')
    ax.legend(frameon=False, loc='upper left')
    pf.save(fig, 'harmonics_v3.pdf')


def fig_learning(lc, df):
    an = (np.abs(df.torque - df.h0_amp) / df.h0_amp).mean() * 100
    agg = lc.groupby(['variant', 'size'])[['n_train', 'T0_mape', 'T6_r2', 'ripple_mae_pts',
                                           'ripple_mae_full_pts']].agg(['mean', 'std'])
    print('Learning curves (mean, std):')
    print(agg.round(3).to_string())
    panels = [('T0_mape', '$T_0$ MAPE (%)'), ('T6_r2', '$T_6$ $R^2$'),
              ('ripple_mae_pts', 'Ripple MAE (p.p.)')]
    fig, axs = plt.subplots(1, 3, figsize=(2 * pf.COL_W, 1.9))
    fig.subplots_adjust(wspace=0.45)
    for ax, (m, lab) in zip(axs, panels):
        for v, st in STYLE.items():
            d = lc[lc.variant == v].groupby('size').agg(n=('n_train', 'mean'), mu=(m, 'median'),
                                                        lo=(m, lambda x: x.quantile(0.25)),
                                                        hi=(m, lambda x: x.quantile(0.75)))
            d = d.sort_values('n')
            ax.errorbar(d.n, d.mu, yerr=[d.mu - d.lo, d.hi - d.mu], color=st['color'],
                        marker=st['marker'], ls=st['ls'], capsize=2, lw=1.2, ms=4, label=st['label'])
        if m == 'T0_mape':
            ax.axhline(an, color=pf.MUTED, lw=0.9, ls=':')
            ax.text(490, an * 1.12, 'analytical model', color=pf.MUTED, fontsize=6.5, ha='right')
            ax.set_yscale('log')
        if m == 'T6_r2':
            ax.set_ylim(0.3, 1.0)
        if m == 'ripple_mae_pts':
            ax.set_ylim(0, 12)
        ax.set_xlabel('Training samples (FEA)')
        ax.set_ylabel(lab)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc='lower center',
               bbox_to_anchor=(0.5, 0.98), ncol=3)
    pf.save(fig, 'learning_curves_v3.pdf')


def fig_pred(oof, df):
    o = oof[(oof.variant == FINAL) & (oof.rep == 0)].merge(df, on='sample_id')
    items = [('h0_amp', 'T0_pred', '$T_0$ (Nm)', 1), ('h6_amp', 'T6_pred', '$T_6$ (Nm)', 1),
             ('ripple_pp', 'ripple_pred', 'Ripple $\\Delta T$ (%)', 100)]
    fig, axs = plt.subplots(1, 3, figsize=(2 * pf.COL_W, 2.05))
    for ax, (t, p, lab, k) in zip(axs, items):
        y, yh = k * o[t].values, k * o[p].values
        r2 = 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)
        ax.scatter(y, yh, s=6, color='#1baf7a', marker='^', edgecolors='white', linewidths=0.2)
        pf.identity(ax, y, yh)
        ax.set_xlabel(f'FEA {lab}')
        ax.set_ylabel(f'Surrogate {lab}')
        ax.text(0.04, 0.92, f'$R^2$ = {r2:.3f}', transform=ax.transAxes, fontsize=7)
        print(f'OOF res-Tan (rep 0): {t} R2 = {r2:.4f}' +
              (f'  MAE {np.mean(np.abs(y - yh)):.2f} p.p.' if t == 'ripple_pp' else ''))
    fig.tight_layout(w_pad=1.5)
    pf.save(fig, 'pred_vs_fea_v3.pdf')


def fig_waveforms(oof, df):
    o = oof[(oof.variant == FINAL) & (oof.rep == 0)].merge(df, on='sample_id')
    o = o.sort_values('ripple_pp').reset_index(drop=True)
    picks = [o.iloc[int(q * (len(o) - 1))] for q in (0.1, 0.5, 0.9)]
    fig, axs = plt.subplots(1, 3, figsize=(2 * pf.COL_W, 1.8))
    for ax, r in zip(axs, picks):
        wf = pd.read_csv(os.path.join('dataset_v3', 'waveforms', r.fem_file.replace('.fem', '.csv')))
        th, tp = reconstruct_waveform([r.T0_pred, r.T6_pred], [0, r.phi6_pred], [0, 6])
        ax.plot(wf.theta_e_deg, wf.torque, ls='none', marker='o', ms=3, color='#2a78d6', label='FEA')
        ax.plot(th, tp, color='#1baf7a', lw=1.4, label='Surrogate')
        ax.set_title(f'$\\Delta T$ = {100 * r.ripple_pp:.1f}%', fontsize=7.5)
        ax.set_xlabel('$\\theta_e$ (deg)')
        ax.set_xticks([0, 120, 240, 360])
    axs[0].set_ylabel('Torque (Nm)')
    fig.tight_layout(w_pad=1.0)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc='lower center',
               bbox_to_anchor=(0.5, 0.98), ncol=2)
    pf.save(fig, 'waveforms_v3.pdf')


def fig_validation(sel):
    model = __import__('pareto5d').load_final()
    tags = {'R_o=60mm: 2-obj analytical': ('R60_2obj', '2-obj (analytical), $R_o$ = 60 mm'),
            'R_o=60mm: 3-obj': ('R60_3obj', '3-obj, $R_o$ = 60 mm'),
            'free R_o: 3-obj': ('free_3obj', '3-obj, $R_o$ free')}
    fig, axs = plt.subplots(1, 3, figsize=(2 * pf.COL_W, 1.85))
    for ax, (key, (tag, title)) in zip(axs, tags.items()):
        r = sel[sel.selection == key].iloc[0]
        cand = pd.read_csv(os.path.join(RES, 'candidates_R60.csv' if 'R_o=60' in key else
                                        'candidates_all.csv'))
        row = cand[np.isclose(cand.b, r.b) & np.isclose(cand.x, r.x) & np.isclose(cand.kso, r.kso)
                   & np.isclose(cand.alpha_p, r.alpha_p)].iloc[[0]]
        p = model.predict(row)
        th, tp = reconstruct_waveform([p[0][0][0], p[6][0][0]], [0, p[6][1][0]], [0, 6])
        src = 'v3g' if tag in ('R60_2obj', 'R60_3obj', 'free_2obj') else 'v3f'
        wf = pd.read_csv(os.path.join('dataset_v2', 'new_model_test', f'{src}_{tag}', 'model.csv'))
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
    pf.save(fig, 'validation_waveforms_v3.pdf')


def main():
    if len(sys.argv) > 1:
        pf.OUT = sys.argv[1]
        os.makedirs(pf.OUT, exist_ok=True)
    df = E.load_v3()
    lc = pd.read_csv(os.path.join(RES, 'learning_curves.csv'))
    oof = pd.read_csv(os.path.join(RES, 'oof_predictions.csv'))
    sel = pd.read_csv(os.path.join(RES, 'selected_designs_v3.csv'))
    buf = io.StringIO()
    with redirect_stdout(buf):
        fig_harmonics(df)
        F.fig_analytical(df)
        F.fig_cogging(df)
        fig_learning(lc[lc.variant.isin(STYLE)], df)
        fig_pred(oof, df)
        fig_waveforms(oof, df)
        F.fig_pareto3d(sel, cand_dir=RES, RL=(0.0, 20.0))
        fig_validation(sel)
    print(buf.getvalue())
    open(os.path.join(RES, 'paper_numbers_v3_nn.txt'), 'w').write(buf.getvalue())


if __name__ == '__main__':
    main()
