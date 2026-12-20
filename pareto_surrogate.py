"""
Section VII: multi-objective design on the (l, b) plane with the PANN surrogate.

  1. Train the final surrogate (PANN-res, all 287 designs, ensemble of seeds)
  2. Evaluate a grid on the (l, b) plane at R_o = 0.06 m (as in ICECET):
     analytical model + cogging estimate + surrogate -> T0, T6, ripple
  3. Objectives: specific torque T0/m and efficiency (surrogate T0 with the
     analytical losses), torque ripple (surrogate)
  4. Pareto fronts: 2 objectives with the analytical model only (as in
     ICECET) and 3 objectives with the surrogate; selection by distance
     to the ideal point in the normalized objective space
  5. Figures for the paper and results/selected_designs.csv

    python pareto_surrogate.py [n_grid] [--reuse]   (--reuse: load the saved grid)
"""
import io
import os
import sys
from contextlib import redirect_stdout
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/home/adari/arfemm/lib/python')
sys.path.insert(0, '/home/adari/arfemm/lib/examples')
sys.path.insert(0, '/home/adari/dolomites-python')

from surrogate import (load_dataframe, encode_targets, decode_targets, Normalizer,
                       train_surrogate, predict, ripple_from_harmonics, DATASET_V2_DIR)
from femm_utils import cogging_conformal_from_row
from paper_experiments import PHYS, HARM, ENCODING, TRAIN_KW, scaled, bases
import paper_figures as pf

R_O = 0.06
N_SEEDS = 5
RES = 'results'
MODEL_DIR = 'model'
FIG_DIR = pf.OUT


# ---------------------------------------------------------------------------
# 1) final surrogate
# ---------------------------------------------------------------------------
def _train_seed(args):
    torch.set_num_threads(1)
    df, seed = args
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n_val = int(round(0.15 * len(df)))
    d_val, d_fit = scaled(df.iloc[idx[:n_val]], True), scaled(df.iloc[idx[n_val:]], True)
    X_fit, X_val = d_fit[PHYS].values.astype(np.float32), d_val[PHYS].values.astype(np.float32)
    Y_fit = encode_targets(d_fit, HARM, ENCODING)[0]
    Y_val = encode_targets(d_val, HARM, ENCODING)[0]
    nX, nY = Normalizer.from_data(X_fit), Normalizer.from_data(Y_fit)
    model, _ = train_surrogate(nX.encode(X_fit), nY.encode(Y_fit),
                               nX.encode(X_val), nY.encode(Y_val), seed=seed, **TRAIN_KW)
    return model.state_dict(), (nX.lo, nX.hi), (nY.lo, nY.hi)


class Ensemble:
    def __init__(self, members):
        from surrogate import MLP
        self.members = []
        for state, (xlo, xhi), (ylo, yhi) in members:
            out_dim = len(ylo)
            m = MLP(len(PHYS), out_dim, width=TRAIN_KW['width'], depth=TRAIN_KW['depth'])
            m.load_state_dict(state)
            m.eval()
            self.members.append((m, Normalizer(xlo, xhi), Normalizer(ylo, yhi)))

    def predict(self, d):
        """Harmonic dict in physical units for the rows of d (needs PHYS columns)."""
        X = d[PHYS].values.astype(np.float32)
        Y = np.mean([predict(m, nX, nY, X) for m, nX, nY in self.members], axis=0)
        pred = decode_targets(Y, HARM, ENCODING)
        b = bases(d, True)
        return {h: (pred[h][0] * b[h], pred[h][1]) for h in HARM}


def load_final(path=os.path.join(MODEL_DIR, 'surrogate_pann_res_v2.pt')):
    ck = torch.load(path, weights_only=False)
    return Ensemble(ck['members'])


def train_final(df):
    with Pool(N_SEEDS) as p:
        members = p.map(_train_seed, [(df, s) for s in range(N_SEEDS)])
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save({'members': members, 'inputs': PHYS, 'harmonics': HARM, 'encoding': ENCODING,
                'train_kw': TRAIN_KW, 'residual_bases': {'h0': 'torque', 'h2': 'torque',
                                                         'h6': 'cogging_conf'}},
               os.path.join(MODEL_DIR, 'surrogate_pann_res_v2.pt'))
    return Ensemble(members)


# ---------------------------------------------------------------------------
# 2) design-plane grid
# ---------------------------------------------------------------------------
def _analytical(args):
    from generate_pinn_dataset import (create_motor_from_params, extract_results,
                                       DEFAULT_FIXED_PARAMS)
    b, x = args[:2]
    r_o = args[2] if len(args) > 2 else R_O
    params = {'b': b, 'x': x, 'outer_radius': r_o}
    m = create_motor_from_params(params, DEFAULT_FIXED_PARAMS.copy())
    m.build()
    r = extract_results(m, 0, params)
    if m.error == 0:
        r['cogging_conf'] = cogging_conformal_from_row(pd.Series(r))
    return r


def evaluate_grid(model, n):
    from generate_pinn_dataset import calculate_b_bounds
    b_lo, b_hi = calculate_b_bounds()
    bs, xs = np.linspace(b_lo, b_hi, n), np.linspace(0.35, 0.70, n)
    with Pool(12) as p:
        rows = p.map(_analytical, [(b, x) for b in bs for x in xs])
    g = pd.DataFrame(rows)
    g = g[g.error_code == 0].reset_index(drop=True)
    pred = model.predict(g)
    g['T0_s'], g['T6_s'] = pred[0][0], pred[6][0]
    g['T2_s'] = pred[2][0]
    g['ripple_s'] = ripple_from_harmonics(pred)
    w = g.rotation_speed * 2 * np.pi / 60
    g['Tspec_an'] = g.torque / g.total_mass
    g['eta_an'] = g.efficiency
    g['Tspec_s'] = g.T0_s / g.total_mass
    P = g.T0_s * w
    g['eta_s'] = P / (P + g.total_losses)
    return g


# ---------------------------------------------------------------------------
# 3) Pareto
# ---------------------------------------------------------------------------
def pareto_mask(F):
    """F: (n, k) objectives to MINIMIZE. Returns boolean mask of non-dominated rows."""
    n = len(F)
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        if not mask[i]:
            continue
        dominated = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        if dominated.any():
            mask[i] = False
    return mask


def normalize(v, maximize):
    z = (v - v.min()) / (v.max() - v.min())
    return z if maximize else 1 - z     # 1 = best


def select(g, cols, maximize, weights=None, norm='global'):
    """
    Pareto set and selection by (weighted) distance to the ideal point.
    norm='global': objectives scaled by min/max over all designs (as in ICECET);
    norm='front' : scaled between the ideal and nadir points of the Pareto set,
                   the usual practice when the ranges of the objectives over the
                   whole space would compress the trade-offs within the front.
    """
    Z = np.column_stack([normalize(g[c].values, mx) for c, mx in zip(cols, maximize)])
    front = pareto_mask(-Z)
    if norm == 'front':
        lo, hi = Z[front].min(axis=0), Z[front].max(axis=0)
        Z = (Z - lo) / np.where(hi > lo, hi - lo, 1.0)
    w = np.ones(len(cols)) if weights is None else np.asarray(weights)
    d = np.sqrt(((1 - Z) ** 2 * w).sum(axis=1))
    d[~front] = np.inf
    return front, int(np.argmin(d)), Z


# ---------------------------------------------------------------------------
# 4) figures
# ---------------------------------------------------------------------------
def fig_plane(g, sel2, sel3, front3, n):
    piv = lambda c: g.pivot_table(index='b', columns='x', values=c)
    fig, ax = plt.subplots(figsize=(pf.COL_W, 3.0))
    for c, color, fmt, lab, ls in (('Tspec_s', '#2a78d6', '%.1f', '$T_{spec}$ (Nm/kg)', '-'),
                                   ('eta_s', '#eb6834', '%.3f', '$\\eta$', '--'),
                                   ('ripple_s', '#1baf7a', None, '$\\Delta T$ (%)', '-.')):
        P = piv(c)
        Z = P.values * (100 if c == 'ripple_s' else 1)
        cs = ax.contour(P.columns, P.index, Z, levels=7, colors=color, linewidths=0.9,
                        linestyles=ls)
        ax.clabel(cs, fmt=(fmt or '%.0f'), fontsize=6)
        ax.plot([], [], color=color, ls=ls, label=lab)
    f = g[front3]
    ax.scatter(f.x, f.b, s=3, color=pf.MUTED, alpha=0.35, lw=0, label='3-obj. Pareto set')
    ax.plot(g.x[sel2], g.b[sel2], marker='s', ms=6, color='white', mec=pf.INK, ls='none',
            label='2-obj. selection (analytical)')
    ax.plot(g.x[sel3], g.b[sel3], marker='*', ms=10, color=pf.INK, ls='none',
            label='3-obj. selection (surrogate)')
    ax.set_xlabel('$l$')
    ax.set_ylabel('$b$')
    ax.grid(False)
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.5)
    pf.save(fig, 'design_plane_ripple.pdf')


def fig_front(g, front3, sel2, sel3):
    f = g[front3]
    fig, ax = plt.subplots(figsize=(pf.COL_W, 2.5))
    ax.scatter(g.Tspec_s, 100 * g.eta_s, s=3, color='#d9d8d4', lw=0, label='All designs')
    sc = ax.scatter(f.Tspec_s, 100 * f.eta_s, c=100 * f.ripple_s, cmap='viridis_r', s=10, lw=0,
                    label='3-obj. Pareto set')
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label('Torque ripple $\\Delta T$ (%)')
    ax.plot(g.Tspec_s[sel2], 100 * g.eta_s[sel2], marker='s', ms=6, color='white',
            mec=pf.INK, ls='none', label='2-obj. selection')
    ax.plot(g.Tspec_s[sel3], 100 * g.eta_s[sel3], marker='*', ms=10, color=pf.INK, ls='none',
            label='3-obj. selection')
    ax.set_xlabel('Specific torque $T_{spec}$ (Nm/kg)')
    ax.set_ylabel('Efficiency $\\eta$ (%)')
    ax.legend(frameon=False, fontsize=6.5, loc='lower left')
    pf.save(fig, 'pareto_3obj.pdf')


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 61
    os.makedirs(RES, exist_ok=True)
    grid_csv = os.path.join(RES, 'design_plane_grid.csv')
    if '--reuse' in sys.argv and os.path.isfile(grid_csv):
        g = pd.read_csv(grid_csv)
    else:
        df = load_dataframe(DATASET_V2_DIR).reset_index(drop=True)
        model = train_final(df)
        g = evaluate_grid(model, n)
        g.to_csv(grid_csv, index=False)

    front2, sel2, _ = select(g, ['Tspec_an', 'eta_an'], [True, True])
    front3, sel3, _ = select(g, ['Tspec_s', 'eta_s', 'ripple_s'], [True, True, False])

    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f'Grid {n}x{n} at R_o = {R_O} m: {len(g)} feasible designs')
        print(f'2-objective Pareto set (analytical): {front2.sum()} designs; '
              f'3-objective Pareto set (surrogate): {front3.sum()} designs')
        print(f'ripple over the plane: {100 * g.ripple_s.min():.1f}% .. {100 * g.ripple_s.max():.1f}%')
        cols = ['b', 'x', 'torque', 'T0_s', 'Tspec_an', 'Tspec_s', 'eta_an', 'eta_s',
                'T6_s', 'T2_s', 'ripple_s', 'cogging_conf', 'total_mass', 'phase_current']
        sel = g.loc[[sel2, sel3], cols].copy()
        sel.insert(0, 'selection', ['2-obj (analytical)', '3-obj (surrogate)'])
        print(sel.T.to_string())
        sel.to_csv(os.path.join(RES, 'selected_designs.csv'), index=False)
        fig_plane(g, sel2, sel3, front3, n)
        fig_front(g, front3, sel2, sel3)
    print(buf.getvalue())
    with open(os.path.join(RES, 'pareto_numbers.txt'), 'w') as f:
        f.write(buf.getvalue())


if __name__ == '__main__':
    main()
