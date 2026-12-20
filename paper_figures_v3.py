"""
Figures and numbers for the paper from dataset_v3 and the v3 experiments.

    python paper_figures_v3.py
Figures -> congresos/Journal/figs/*_v3.pdf ; numbers -> results/v3/paper_numbers_v3.txt
This is the GP version of the paper (branch journal-added-gp-to-pann); the NN-only version
(branch journal-pann) is produced by paper_figures_v3_nn.py.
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

import paper_figures as pf
import paper_experiments_v3 as E
import pareto_gp_v3 as PG
from surrogate import reconstruct_waveform

RES = os.path.join('results', 'v3')
RES_GP = PG.RES
FINAL = 'GP-res-in-h12'               # surrogate of the Pareto study and the validation (GP-in-res + T12)
# internal variant names -> names in the paper: regressor + use of the physics
NAMES = {'NN': 'NN', 'PANN-in': 'NN-in', 'res-geom': 'NN-res', 'res-Tan': 'NN-in-res',
         'GP': 'GP', 'GP-in': 'GP-in', 'GP-res': 'GP-res', 'GP-res-in': 'GP-in-res'}
# the factorial study is shown with the outputs of the final surrogate (T0, T6, T12);
# --t6-only: previous version, with T0 and T6 only
T6_ONLY = '--t6-only' in sys.argv
if not T6_ONLY:
    NAMES = {f'{v}-h12': n for v, n in NAMES.items()}     # GP-res-in-h12 is the final surrogate
PHYS_STYLE = {                        # color and marker encode the use of the physics
    '':        dict(color='#2a78d6', marker='o', ls='-',  label='design variables only'),
    '-in':     dict(color='#eb6834', marker='s', ls='--', label='physics as inputs (-in)'),
    '-res':    dict(color='#8e5bd0', marker='D', ls=':',  label='physics as output reference (-res)'),
    '-in-res': dict(color='#1baf7a', marker='^', ls='-.', label='both (-in-res)'),
}


def fig_harmonics(df):
    ks = np.arange(1, 19)
    load = [100 * (df[f'h{k}_amp'] / df.h0_amp).mean() for k in ks]
    nl = [100 * (df[f'c{k}_amp'] / df.h0_amp).mean() for k in ks]
    print('Harmonic table (mean [Nm], max [Nm], mean of T_k/T0 [%]):')
    for k in range(19):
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
    ax.text(18.45, 1.15, '1%', color=pf.MUTED, fontsize=7, ha='right')
    ax.set_yscale('log')
    ax.set_ylim(1e-3, 80)
    ax.set_xticks(np.arange(0, 19, 3))
    ax.set_xlim(0.3, 18.7)
    ax.set_xlabel('Harmonic order $k$ (electrical)')
    ax.set_ylabel('Mean $T_k/T_0$ (%)')
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.55, 1.02), ncol=2)
    pf.save(fig, 'harmonics_v3.pdf')


def fig_analytical(df):
    err = (df.torque - df.h0_amp) / df.h0_amp * 100
    print(f'Analytical vs FEA T0: MAPE {err.abs().mean():.2f}%  bias {err.mean():+.2f}%  '
          f'max {err.abs().max():.1f}%  N={len(df)}')
    print(f'  Spearman(err, phase current) = {pd.Series(err).corr(df.phase_current, method="spearman"):+.2f}')
    blues = LinearSegmentedColormap.from_list('b', plt.cm.Blues(np.linspace(0.3, 1.0, 256)))
    fig, ax = plt.subplots(figsize=(pf.COL_W, 2.6))
    sc = ax.scatter(df.h0_amp, df.torque, c=df.phase_current, cmap=blues, vmin=0, s=10,
                    edgecolors='white', linewidths=0.3)
    pf.identity(ax, df.h0_amp, df.torque)
    fig.colorbar(sc, ax=ax, shrink=0.85).set_label('Peak phase current (A)')
    ax.set_xlabel('FEA mean torque $T_0$ (Nm)')
    ax.set_ylabel('Analytical torque $T_{an}$ (Nm)')
    pf.save(fig, 'analytical_vs_fea_v3.pdf')


def fig_cogging(df):
    p6 = df.h6_amp * np.exp(1j * np.deg2rad(df.h6_phase))
    c6 = df.c6_amp * np.exp(1j * np.deg2rad(df.c6_phase))
    print(f'Cogging share of T6: median |T6cog|/|T6| {np.median(np.abs(c6) / np.abs(p6)):.2f}, '
          f'Pearson(c6, T6) {np.corrcoef(df.c6_amp, df.h6_amp)[0, 1]:.3f}')
    print(f'Analytical cogging vs FEA c6: Pearson {np.corrcoef(df.cogging_seg, df.c6_amp)[0, 1]:.3f}, '
          f'Spearman {df.cogging_seg.corr(df.c6_amp, method="spearman"):.3f}, '
          f'median ratio {np.median(df.cogging_seg / df.c6_amp):.2f}')
    fig, axs = plt.subplots(1, 2, figsize=(pf.COL_W, 1.85))
    ax = axs[0]
    ax.scatter(df.c6_amp, df.h6_amp, s=6, color='#2a78d6', edgecolors='white', linewidths=0.2)
    pf.identity(ax, df.c6_amp, df.h6_amp)
    ax.set_xlabel('No-load $T_6$ (Nm)')
    ax.set_ylabel('Load $T_6$ (Nm)')
    ax.set_title('(a)', loc='left')
    ax = axs[1]
    ax.scatter(df.c6_amp, df.cogging_seg, s=6, color='#1baf7a', marker='^', edgecolors='white',
               linewidths=0.2)
    pf.identity(ax, df.c6_amp, df.cogging_seg)
    ax.set_xlabel('No-load $T_6$, FEA (Nm)')
    ax.set_ylabel('$\\hat{T}_{cog,an}$ (Nm)')
    ax.set_title('(b)', loc='left')
    fig.tight_layout(w_pad=1.0)
    pf.save(fig, 'cogging_t6_v3.pdf')


def fig_learning(lc, df):
    """Factorial study: rows = regressor (NN, GP), color = use of the physics."""
    an = (np.abs(df.torque - df.h0_amp) / df.h0_amp).mean() * 100
    lc = lc.assign(name=lc.variant.map(NAMES)).dropna(subset=['name'])
    agg = lc.groupby(['name', 'size'])[['n_train', 'T0_mape', 'T6_r2', 'ripple_mae_pts',
                                        'ripple_mae_full_pts']].agg(['mean', 'std'])
    print('Learning curves (mean, std):')
    print(agg.round(3).to_string())
    panels = [('T0_mape', '$T_0$ MAPE (%)'), ('T6_r2', '$T_6$ $R^2$'),
              ('ripple_mae_pts', 'Ripple MAE (p.p.)')]
    fig, axs = plt.subplots(2, 3, figsize=(2 * pf.COL_W, 2.95), sharex=True, sharey='col')
    fig.subplots_adjust(wspace=0.38, hspace=0.12)
    for i, reg in enumerate(('NN', 'GP')):
        for j, (m, lab) in enumerate(panels):
            ax = axs[i, j]
            for suf, st in PHYS_STYLE.items():
                d = lc[lc.name == reg + suf].groupby('size').agg(
                    n=('n_train', 'mean'), mu=(m, 'median'), lo=(m, lambda x: x.quantile(0.25)),
                    hi=(m, lambda x: x.quantile(0.75))).sort_values('n')
                ax.errorbar(d.n, d.mu, yerr=[d.mu - d.lo, d.hi - d.mu], color=st['color'],
                            marker=st['marker'], ls=st['ls'], capsize=2, lw=1.2, ms=3.5,
                            label=st['label'])
            if m == 'T0_mape':
                ax.axhline(an, color=pf.MUTED, lw=0.9, ls=':')
                ax.text(55, an / 1.25, 'analytical model', color=pf.MUTED, fontsize=6.5, ha='left',
                        va='top')
                ax.set_yscale('log')
                ax.set_ylim(0.05, 40)
            if m == 'T6_r2':
                ax.set_ylim(0.3, 1.0)
            if m == 'ripple_mae_pts':
                ax.set_ylim(0, 12)
            if i == 1:
                ax.set_xlabel('Training samples (FEA)')
            ax.set_ylabel(lab)
            if j == 0:
                ax.text(-0.42, 0.5, reg, transform=ax.transAxes, rotation=90, va='center',
                        ha='center', fontsize=8, fontweight='bold')
    fig.legend(*axs[0, 0].get_legend_handles_labels(), frameon=False, loc='lower center',
               bbox_to_anchor=(0.5, 0.97), ncol=4, fontsize=6.5, columnspacing=1.0)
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
        ax.text(0.04, 0.92, f'$R^2$ = {r2:.5f}' if r2 > 0.9995 else f'$R^2$ = {r2:.3f}', transform=ax.transAxes, fontsize=7)
        print(f'OOF {FINAL} (rep 0): {t} R2 = {r2:.5f}' +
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
        th, tp = reconstruct_waveform([r.T0_pred, r.T6_pred, r.T12_pred], [0, r.phi6_pred, r.phi12_pred],
                                      [0, 6, 12])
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


def fig_pareto(sel):
    """Pareto set at R_o = 60 mm, zoomed on the region of interest."""
    c = pd.read_csv(os.path.join(RES, 'candidates_R60.csv'))
    T_MIN, RIP_MAX = 4.0, 30.0
    w = c[(c.Tspec_s >= T_MIN) & (100 * c.ripple_s <= RIP_MAX)]
    print(f'Pareto figure: {len(w)} of {len(c)} candidates in the window '
          f'T_spec >= {T_MIN}, ripple <= {RIP_MAX}%')
    fig, ax = plt.subplots(figsize=(pf.COL_W, 2.5))
    ax.scatter(w.Tspec_s, 100 * w.ripple_s, s=3, color='#d9d8d4', lw=0, rasterized=True,
               label='Dominated designs')
    f = c[c.pareto]
    sc = ax.scatter(f.Tspec_s, 100 * f.ripple_s, c=100 * f.eta_s, cmap='viridis', s=14, lw=0,
                    label='Pareto set')
    fig.colorbar(sc, ax=ax).set_label('$\\eta$ (%)')
    marks = {'2-obj analytical': ('s', 'white', 7, '2-obj. (analytical)'),
             '3-obj': ('*', pf.INK, 11, '3-obj. selection'),
             'min ripple': ('D', 'white', 5, 'Min. ripple')}
    for _, r in sel[sel.selection.str.startswith('R_o=60mm')].iterrows():
        mk, fc, ms, lab = marks[r.selection.split(': ')[1]]
        ax.plot(r.Tspec_s, 100 * r.ripple_s, marker=mk, ms=ms, color=fc, mec=pf.INK, ls='none',
                label=lab)
    ax.set_xlim(T_MIN, c.Tspec_s.max() + 0.02)
    ax.set_ylim(-0.5, RIP_MAX)
    ax.set_xlabel('$T_{spec}$ (Nm/kg)')
    ax.set_ylabel('Ripple $\\Delta T$ (%)')
    leg = ax.legend(frameon=True, fontsize=6.5, loc='upper left', framealpha=0.9, edgecolor='none')
    leg.get_frame().set_facecolor('white')
    pf.save(fig, 'pareto_v3.pdf')


def fig_pareto3d(sel, cand_dir=RES_GP, RL=(0.0, 22.0)):
    """Three-objective Pareto set at R_o = 60 mm: ripple and T_spec on the horizontal axes,
    efficiency on the vertical axis, with the projection of the set on the floor."""
    import matplotlib.tri as mtri
    c = pd.read_csv(os.path.join(cand_dir, 'candidates_R60.csv'))
    TL, EL = (3.9, 4.5), (93.0, 93.9)
    f = c[c.pareto]
    w = c[~c.pareto & c.Tspec_s.between(*TL) & (100 * c.eta_s).between(*EL) & (100 * c.ripple_s <= RL[1])]
    print(f'Pareto 3D figure: {len(f)} Pareto designs, {len(w)} dominated designs in the box '
          f'ripple <= {RL[1]}%, T_spec {TL}, eta {EL}%')
    x, y, z = 100 * f.ripple_s.values, f.Tspec_s.values, 100 * f.eta_s.values
    # surface through the Pareto designs: Delaunay in the normalized (ripple, T_spec) plane,
    # without the long triangles that bridge gaps of the set
    tri = mtri.Triangulation((x - RL[0]) / np.ptp(RL), (y - TL[0]) / np.ptp(TL))
    P = np.c_[tri.x, tri.y]
    edge = np.max([np.linalg.norm(P[tri.triangles[:, i]] - P[tri.triangles[:, (i + 1) % 3]], axis=1)
                   for i in range(3)], axis=0)
    tri.set_mask(edge > 0.35)
    tri = mtri.Triangulation(x, y, tri.get_masked_triangles())

    fig = plt.figure(figsize=(pf.COL_W, 3.0))
    ax = fig.add_subplot(projection='3d', computed_zorder=False)
    ax.scatter(100 * w.ripple_s, w.Tspec_s, 100 * w.eta_s, s=1.5, color='#b5b5b5', alpha=0.35, lw=0,
               depthshade=False, rasterized=True, label='Dominated designs')
    ax.scatter(x, y, np.full_like(z, EL[0]), s=5, color='#7fb3d5', lw=0, depthshade=False,
               label='Projection of the Pareto set')
    ax.plot_trisurf(tri, z, color='#7fb3d5', alpha=0.45, lw=0.25, edgecolor='#33658a')
    ax.scatter(x, y, z, s=7, color='#1f4e79', lw=0, depthshade=False, label='Pareto set')
    marks = {'2-obj analytical': ('s', 'white', 22, '2-obj. (analytical)'),
             '3-obj': ('*', '#eb6834', 70, '3-obj. selection'),
             'min ripple': ('D', 'white', 16, 'Min. ripple')}
    for _, r in sel[sel.selection.str.startswith('R_o=60mm')].iterrows():
        mk, fc, ms, lab = marks[r.selection.split(': ')[1]]
        p = (100 * r.ripple_s, r.Tspec_s, 100 * r.eta_s)
        ax.plot([p[0]] * 2, [p[1]] * 2, [EL[0], p[2]], color=pf.INK, lw=0.6, ls=':')
        ax.scatter(p[0], p[1], EL[0], marker=mk, s=0.5 * ms, color=fc, edgecolor=pf.INK, lw=0.4,
                   depthshade=False)
        ax.scatter(*p, marker=mk, s=ms, color=fc, edgecolor=pf.INK, lw=0.6, depthshade=False, label=lab)
    ax.set_xlim(*RL)
    ax.set_ylim(TL[1], TL[0])              # T_spec grows towards the viewer
    ax.set_zlim(*EL)
    ax.view_init(elev=24, azim=-140)
    ax.set_xlabel('Ripple $\\Delta T$ (%)', labelpad=-3)
    ax.set_ylabel('$T_{spec}$ (Nm/kg)', labelpad=-3)
    fig.text(0.035, 0.5, '$\\eta$ (%)', rotation=90, va='center', ha='center')
    ax.tick_params(axis='both', pad=-2, labelsize=6)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks([3.9, 4.1, 4.3, 4.5])
    ax.set_zticks([93.0, 93.3, 93.6, 93.9])
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor('white')
        a._axinfo['grid'].update(color='#e2e2e2', linewidth=0.4)
    ax.set_box_aspect(None, zoom=0.88)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc='lower center',
               bbox_to_anchor=(0.5, 0.88), ncol=2, fontsize=6, markerscale=1.3,
               handletextpad=0.2, columnspacing=0.8)
    fig.subplots_adjust(left=0.04, right=0.99, bottom=0.02, top=0.95)
    pf.save(fig, 'pareto_v3.pdf')


def fig_validation(sel):
    model = PG.load_final()
    dirs = PG.fea_dirs(sel)
    tags = {'R_o=60mm: 2-obj analytical': ('R60_2obj', '2-obj (analytical), $R_o$ = 60 mm'),
            'R_o=60mm: 3-obj': ('R60_3obj', '3-obj, $R_o$ = 60 mm'),
            'R_o=60mm: min ripple': ('R60_minrip', 'Min. ripple, $R_o$ = 60 mm')}
    fig, axs = plt.subplots(1, 3, figsize=(2 * pf.COL_W, 1.85))
    for ax, (key, (tag, title)) in zip(axs, tags.items()):
        r = sel[sel.selection == key].iloc[0]
        cand = pd.read_csv(os.path.join(RES_GP, 'candidates_R60.csv' if 'R_o=60' in key else
                                        'candidates_all.csv'))
        row = cand[np.isclose(cand.b, r.b) & np.isclose(cand.x, r.x) & np.isclose(cand.kso, r.kso)
                   & np.isclose(cand.alpha_p, r.alpha_p)].iloc[[0]]
        p = model.predict(row)
        ks = sorted(p)
        th, tp = reconstruct_waveform([p[k][0][0] for k in ks], [p[k][1][0] for k in ks], ks)
        wf = pd.read_csv(os.path.join(PG.FEA_DIR, dirs[tag], 'model.csv'))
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
    df = E.load_v3()
    lc = pd.concat([pd.read_csv(os.path.join(RES, 'learning_curves.csv')),
                    pd.read_csv(os.path.join(RES, 'gp_baseline.csv'))])
    oof = pd.concat([pd.read_csv(os.path.join(RES, 'oof_predictions.csv')),
                     pd.read_csv(os.path.join(RES, 'gp_oof_predictions.csv'))])
    sel = pd.read_csv(os.path.join(RES_GP, 'selected_designs.csv'))
    buf = io.StringIO()
    with redirect_stdout(buf):
        fig_harmonics(df)
        fig_analytical(df)
        fig_cogging(df)
        fig_learning(lc, df)
        fig_pred(oof, df)
        fig_waveforms(oof, df)
        fig_pareto3d(sel)
        fig_validation(sel)
    print(buf.getvalue())
    open(os.path.join(RES, 'paper_numbers_v3.txt'), 'w').write(buf.getvalue())


if __name__ == '__main__':
    main()
