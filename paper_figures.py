"""
Figures and numeric tables for the paper (dataset_v2 + paper_experiments.py results).

    python paper_figures.py [out_dir]     (default: ../congresos/Journal/figs)

Writes vector PDFs sized for one IEEE column and prints the numbers used in
the text and tables (also saved to results/paper_numbers.txt).
"""
import io
import os
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from surrogate import load_dataframe, reconstruct_waveform, DATASET_V2_DIR

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'congresos', 'Journal', 'figs')
RES = 'results'
COL_W = 3.5                     # IEEE column width [in]

# Reference categorical palette (slots 1-3), plus distinct markers/lines for print
VARIANT_STYLE = {
    'NN':       dict(color='#2a78d6', marker='o', ls='-',  label='NN $(b,l,R_o)$'),
    'PANN-in':  dict(color='#eb6834', marker='s', ls='--', label='PANN, physics as inputs'),
    'PANN-res': dict(color='#1baf7a', marker='^', ls='-.', label='PANN, residual (proposed)'),
}
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False,
    'lines.linewidth': 1.4, 'lines.markersize': 4, 'savefig.bbox': 'tight', 'pdf.fonttype': 42,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print(f'  -> {name}')


def identity(ax, x, y):
    lo, hi = min(np.min(x), np.min(y)), max(np.max(x), np.max(y))
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls=':', zorder=0)
    ax.set_aspect('equal', adjustable='box')


# ---------------------------------------------------------------------------
def fig_analytical(df):
    err = (df.torque - df.h0_amp) / df.h0_amp * 100
    print(f'Analytical vs FEA T0: MAPE {err.abs().mean():.2f}%  bias {err.mean():+.2f}%  '
          f'max {err.abs().max():.1f}%  N={len(df)}')
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    blues = LinearSegmentedColormap.from_list('blues_trunc', plt.cm.Blues(np.linspace(0.3, 1.0, 256)))
    sc = ax.scatter(df.h0_amp, df.torque, c=df.phase_current, cmap=blues, vmin=0,
                    s=12, edgecolors='white', linewidths=0.4)
    identity(ax, df.h0_amp, df.torque)
    cb = fig.colorbar(sc, ax=ax, shrink=0.85)
    cb.set_label('Peak phase current $\\hat{I}_{ph}$ (A)')
    ax.set_xlabel('FEA mean torque $T_0$ (Nm)')
    ax.set_ylabel('Analytical torque $T_{an}$ (Nm)')
    save(fig, 'analytical_vs_fea.pdf')


def fig_harmonics(df):
    ks = np.arange(1, 10)
    load = [100 * (df[f'h{k}_amp'] / df.h0_amp).mean() for k in ks]
    nl = [100 * (df[f'c{k}_amp'] / df.h0_amp).mean() for k in ks]
    print('Harmonic table (mean, max [Nm], mean of T_k/T0 [%]):')
    for k in range(10):
        c = df[f'h{k}_amp']
        print(f'  T{k}: {c.mean():.4f} {c.max():.4f} {100 * (c / df.h0_amp).mean():.2f}%')
    print(f'  ripple p-p/T0: mean {100 * df.ripple_pp.mean():.1f}%  max {100 * df.ripple_pp.max():.1f}%')
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    w = 0.38
    ax.bar(ks - w / 2 - 0.01, load, w, color='#2a78d6', label='Load ($T_k$)')
    ax.bar(ks + w / 2 + 0.01, nl, w, color='#eb6834', hatch='////', edgecolor='white',
           linewidth=0, label='No load (cogging)')
    ax.axhline(1.0, color=MUTED, lw=0.8, ls='--')
    ax.text(9.45, 1.15, '1%', color=MUTED, fontsize=7, ha='right')
    ax.set_yscale('log')
    ax.set_ylim(1e-3, 30)
    ax.set_xticks(ks)
    ax.set_xlabel('Harmonic order $k$ (electrical)')
    ax.set_ylabel('Mean $T_k/T_0$ (%)')
    ax.legend(frameon=False, loc='upper left')
    save(fig, 'harmonics.pdf')


def fig_cogging(df):
    p_load = df.h6_amp * np.exp(1j * np.deg2rad(df.h6_phase))
    p_cog = df.c6_amp * np.exp(1j * np.deg2rad(df.c6_phase))
    share = np.abs(p_cog) / np.abs(p_load)
    rest = np.abs(p_load - p_cog) / np.abs(p_load)
    r = np.corrcoef(df.c6_amp, df.h6_amp)[0, 1]
    print(f'Cogging share of T6: median |T6cog|/|T6| {np.median(share):.2f}, '
          f'median |T6-T6cog|/|T6| {np.median(rest):.2f}, Pearson {r:.2f}')
    rc = np.corrcoef(df.cogging_conf, df.c6_amp)[0, 1]
    rz = np.corrcoef(df.cogging_zhu, df.c6_amp)[0, 1]
    print(f'Analytical cogging vs FEA c6: conformal Pearson {rc:.2f} '
          f'(median ratio {np.median(df.cogging_conf / df.c6_amp):.3f}); '
          f'rectangular-dip Pearson {rz:.2f} (median ratio {np.median(df.cogging_zhu / df.c6_amp):.3f})')
    fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.85))
    ax = axs[0]
    ax.scatter(df.c6_amp, df.h6_amp, s=8, color='#2a78d6', edgecolors='white', linewidths=0.3)
    identity(ax, df.c6_amp, df.h6_amp)
    ax.set_xlabel('No-load $T_6$, FEA (Nm)')
    ax.set_ylabel('Load $T_6$, FEA (Nm)')
    ax.set_title('(a)', loc='left')
    ax = axs[1]
    ax.scatter(df.c6_amp, df.cogging_conf, s=8, color='#1baf7a', marker='^',
               edgecolors='white', linewidths=0.3, label='Conformal')
    ax.scatter(df.c6_amp, df.cogging_zhu, s=8, color='#eb6834', marker='s',
               edgecolors='white', linewidths=0.3, label='Rect. dip')
    ax.set_yscale('log')
    ax.set_xlabel('No-load $T_6$, FEA (Nm)')
    ax.set_ylabel('$\\hat{T}_{cog,an}$ (Nm)')
    ax.set_title('(b)', loc='left')
    ax.set_ylim(1e-3, 0.5)
    ax.legend(frameon=False, loc='lower right', ncol=2, handletextpad=0.1, columnspacing=0.6)
    fig.tight_layout(w_pad=1.0)
    save(fig, 'cogging_t6.pdf')


def fig_learning_curves(lc, df):
    an_mape = (np.abs(df.torque - df.h0_amp) / df.h0_amp).mean() * 100
    g = lc.groupby(['variant', 'size'])
    agg = g[['n_train', 'T0_mape', 'T6_r2', 'ripple_mae_pts']].agg(['mean', 'std'])
    print('Learning curves (mean +- std over folds x reps):')
    print(agg.round(3).to_string())
    panels = [('T0_mape', '$T_0$ MAPE (%)'), ('T6_r2', '$T_6$ $R^2$'),
              ('ripple_mae_pts', 'Ripple MAE (p.p.)')]
    fig, axs = plt.subplots(1, 3, figsize=(2 * COL_W, 1.9))
    fig.subplots_adjust(wspace=0.45)
    for ax, (m, lab) in zip(axs, panels):
        for v, st in VARIANT_STYLE.items():
            d = lc[lc.variant == v].groupby('size').agg(n=('n_train', 'mean'),
                                                       mu=(m, 'mean'), sd=(m, 'std'))
            d = d.sort_values('n')
            ax.errorbar(d.n, d.mu, yerr=d.sd, color=st['color'], marker=st['marker'],
                        ls=st['ls'], capsize=2, lw=1.2, label=st['label'])
        if m == 'T0_mape':
            ax.axhline(an_mape, color=MUTED, lw=0.9, ls=':')
            ax.text(235, an_mape * 1.12, 'analytical model',
                    color=MUTED, fontsize=6.5, ha='right')
            ax.set_yscale('log')
        if m == 'T6_r2':
            ax.set_ylim(-0.2, 1.0)
        if m == 'ripple_mae_pts':
            ax.set_ylim(0, 15)
        ax.set_xlabel('Training samples (FEA)')
        ax.set_ylabel(lab)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc='lower center',
               bbox_to_anchor=(0.5, 0.98), ncol=3)
    save(fig, 'learning_curves.pdf')


def fig_pred_vs_fea(oof, df):
    o = oof[(oof.variant == 'PANN-res') & (oof.rep == 0)].merge(df, on='sample_id')
    fig, axs = plt.subplots(1, 3, figsize=(2 * COL_W, 2.05))
    items = [('h0_amp', 'T0_pred', '$T_0$ (Nm)'), ('h6_amp', 'T6_pred', '$T_6$ (Nm)'),
             ('ripple_pp', 'ripple_pred', 'Ripple $\\Delta T$ (%)')]
    for ax, (t, p, lab) in zip(axs, items):
        y, yh = o[t].values, o[p].values
        if t == 'ripple_pp':
            y, yh = 100 * y, 100 * yh
        r2 = 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)
        ax.scatter(y, yh, s=8, color='#1baf7a', marker='^', edgecolors='white', linewidths=0.3)
        identity(ax, y, yh)
        ax.set_xlabel(f'FEA {lab}')
        ax.set_ylabel(f'Surrogate {lab}')
        ax.text(0.04, 0.92, f'$R^2$ = {r2:.3f}', transform=ax.transAxes, fontsize=7, color=INK)
        print(f'OOF PANN-res (rep 0): {t} R2 = {r2:.4f}')
    fig.tight_layout(w_pad=1.5)
    save(fig, 'pred_vs_fea.pdf')


def fig_waveforms(oof, df):
    o = oof[(oof.variant == 'PANN-res') & (oof.rep == 0)].merge(df, on='sample_id')
    # representative designs: low, median and high ripple
    o = o.sort_values('ripple_pp').reset_index(drop=True)
    picks = [o.iloc[int(q * (len(o) - 1))] for q in (0.1, 0.5, 0.9)]
    fig, axs = plt.subplots(1, 3, figsize=(2 * COL_W, 1.8), sharex=True)
    for ax, r in zip(axs, picks):
        wf = pd.read_csv(os.path.join(DATASET_V2_DIR, 'waveforms', r.fem_file.replace('.fem', '.csv')))
        th, tp = reconstruct_waveform([r.T0_pred, r.T2_pred, r.T6_pred],
                                      [0, r.phi2_pred, r.phi6_pred], [0, 2, 6])
        ax.plot(wf.theta_e_deg, wf.torque, ls='none', marker='o', ms=3, color='#2a78d6',
                label='FEA')
        ax.plot(th, tp, color='#1baf7a', lw=1.4, label='Surrogate')
        ax.set_title(f'Design {int(r.sample_id)}: $\\Delta T$ = {100 * r.ripple_pp:.1f}%',
                     fontsize=7.5)
        ax.set_xlabel('$\\theta_e$ (deg)')
        ax.set_xticks([0, 120, 240, 360])
    axs[0].set_ylabel('Torque (Nm)')
    fig.tight_layout(w_pad=1.0)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc='lower center',
               bbox_to_anchor=(0.5, 0.98), ncol=2)
    save(fig, 'waveforms.pdf')


def cost_numbers(df, lc):
    fea = pd.read_csv(os.path.join(DATASET_V2_DIR, 'torque_results.csv'))['fea_seconds']
    t_inf = lc[lc.variant == 'PANN-res']['t_inf_s'].mean()
    epochs = lc[(lc.variant == 'PANN-res') & (lc['size'] == 'all')]['epochs'].mean()
    print(f'FEA per design (wall, 8 parallel workers): mean {fea.mean():.0f} s; '
          f'96 solutions -> {fea.mean() / 96:.1f} s/solution')
    print(f'Surrogate inference per design: {t_inf * 1e6:.1f} us (batch, CPU); '
          f'speed-up vs one design of FEA: {fea.mean() / t_inf:.2e}')
    print(f'Mean training epochs (PANN-res, all data): {epochs:.0f}')


def main():
    global OUT
    if len(sys.argv) > 1:
        OUT = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    df = load_dataframe(DATASET_V2_DIR)
    lc = pd.read_csv(os.path.join(RES, 'learning_curves.csv'))
    oof = pd.read_csv(os.path.join(RES, 'oof_predictions.csv'))
    buf = io.StringIO()
    with redirect_stdout(buf):
        fig_analytical(df)
        fig_harmonics(df)
        fig_cogging(df)
        fig_learning_curves(lc, df)
        fig_pred_vs_fea(oof, df)
        fig_waveforms(oof, df)
        cost_numbers(df, lc)
    print(buf.getvalue())
    with open(os.path.join(RES, 'paper_numbers.txt'), 'w') as f:
        f.write(buf.getvalue())


if __name__ == '__main__':
    main()
