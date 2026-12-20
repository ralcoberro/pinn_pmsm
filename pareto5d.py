"""
Multi-objective design with the v3 surrogate over (b, l, R_o, alpha_p, kso).

  1. Train the final surrogate (res-Tan variant, all dataset_v3 designs,
     ensemble of N_SEEDS networks) -> model/surrogate_v3.pt
  2. Sobol candidates over the five variables (and a fixed-R_o set at 60 mm);
     analytical model (PMSMSegmented), PC filter, cogging estimate, surrogate.
  3. Objectives: T_spec = T0/m, eta (surrogate T0, analytical losses), ripple.
     Three-objective Pareto sets; selection by distance to the ideal point
     normalized between ideal and nadir of the Pareto set.

    python pareto5d.py [n_sobol_log2] [--reuse]
Outputs in results/v3/: candidates_*.csv, pareto5d_numbers.txt, selected_designs_v3.csv
"""
import io
import os
import sys
from contextlib import redirect_stdout
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

import paper_experiments_v3 as E
from surrogate import (MLP, Normalizer, encode_targets, decode_targets, train_surrogate, predict,
                       ripple_from_harmonics)
from pareto_surrogate import pareto_mask, select
from regen_fea_v3 import BOUNDS, PC_MIN, PC_MAX

RES = os.path.join('results', 'v3')
MODEL = os.path.join('model', 'surrogate_v3.pt')
N_SEEDS = 5
VARIANT = 'res-Tan'


# ---------------------------------------------------------------------------
def _train(args):
    torch.set_num_threads(1)
    df, seed = args
    cols = E.VARIANTS[VARIANT][0]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n_val = int(round(0.15 * len(df)))
    parts = []
    for p in (df.iloc[idx[n_val:]], df.iloc[idx[:n_val]]):
        s, b = p.copy(), E.bases(p, VARIANT)
        for h in E.HARM:
            s[f'h{h}_amp'] = s[f'h{h}_amp'] / b[h]
        parts.append(s)
    X = [s[cols].values.astype(np.float32) for s in parts]
    Y = [encode_targets(s, E.HARM, E.ENCODING)[0] for s in parts]
    nX, nY = Normalizer.from_data(X[0]), Normalizer.from_data(Y[0])
    model, _ = train_surrogate(nX.encode(X[0]), nY.encode(Y[0]), nX.encode(X[1]), nY.encode(Y[1]),
                               seed=seed, **E.TRAIN_KW)
    return model.state_dict(), (nX.lo, nX.hi), (nY.lo, nY.hi)


class Ensemble:
    def __init__(self, members):
        self.cols = E.VARIANTS[VARIANT][0]
        self.members = []
        for state, (xlo, xhi), (ylo, yhi) in members:
            m = MLP(len(self.cols), len(ylo), width=E.TRAIN_KW['width'], depth=E.TRAIN_KW['depth'])
            m.load_state_dict(state)
            m.eval()
            self.members.append((m, Normalizer(xlo, xhi), Normalizer(ylo, yhi)))

    def predict(self, d):
        X = d[self.cols].values.astype(np.float32)
        Y = np.mean([predict(m, a, b, X) for m, a, b in self.members], axis=0)
        pred = decode_targets(Y, E.HARM, E.ENCODING)
        b = E.bases(d, VARIANT)
        return {h: (pred[h][0] * b[h], pred[h][1]) for h in E.HARM}


def train_final():
    df = E.load_v3()
    with Pool(N_SEEDS) as p:
        members = p.map(_train, [(df, s) for s in range(N_SEEDS)])
    os.makedirs('model', exist_ok=True)
    torch.save({'members': members, 'variant': VARIANT, 'inputs': E.VARIANTS[VARIANT][0],
                'harmonics': E.HARM, 'train_kw': E.TRAIN_KW}, MODEL)
    return Ensemble(members)


def load_final():
    return Ensemble(torch.load(MODEL, weights_only=False)['members'])


# ---------------------------------------------------------------------------
def _analytical(v):
    from analytical_v3 import motor_from_row, cogging_segmented
    row = dict(zip(['b', 'x', 'outer_radius', 'alpha_p', 'kso'], v))
    m = motor_from_row(row)
    if m.error:
        return None
    pc = m.spec.magnet.thickness / m.spec.airgap.thickness
    if not PC_MIN <= pc <= PC_MAX:
        return None
    row.update({'phase_current': m.perf.iabc, 'torque': m.req.torque, 'mass': m.spec.totalMass,
                'losses': m.perf.totalLosses, 'eta_an': m.perf.efficiency, 'pc': pc,
                'wm': m.req.wm, 'cogging_seg': cogging_segmented(m)})
    return row


def candidates(n_log2, fixed_r=None, seed=0):
    from scipy.stats import qmc
    names = list(BOUNDS)
    lo, hi = np.array([BOUNDS[k][0] for k in names]), np.array([BOUNDS[k][1] for k in names])
    X = qmc.scale(qmc.Sobol(d=5, scramble=True, seed=seed).random_base2(n_log2), lo, hi)
    if fixed_r is not None:
        X[:, names.index('outer_radius')] = fixed_r
    with Pool(12) as p:
        rows = [r for r in p.map(_analytical, X, chunksize=64) if r is not None]
    return pd.DataFrame(rows)


def evaluate(model, c):
    pred = model.predict(c)
    c = c.copy()
    c['T0_s'], c['T6_s'] = pred[0][0], pred[6][0]
    c['ripple_s'] = ripple_from_harmonics(pred)
    P = c.T0_s * c.wm
    c['Tspec_s'] = c.T0_s / c.mass
    c['eta_s'] = P / (P + c.losses)
    c['Tspec_an'] = c.torque / c.mass
    return c


def report(c, tag, out):
    objs = ['Tspec_s', 'eta_s', 'ripple_s']
    front, isel, _ = select(c, objs, [True, True, False], norm='front')
    f = c[front]
    print(f'\n=== {tag}: {len(c)} feasible designs, Pareto set {front.sum()} ===')
    print(f'Pareto ranges: Tspec {f.Tspec_s.min():.2f}-{f.Tspec_s.max():.2f} Nm/kg, '
          f'eta {100 * f.eta_s.min():.2f}-{100 * f.eta_s.max():.2f}%, '
          f'ripple {100 * f.ripple_s.min():.1f}-{100 * f.ripple_s.max():.1f}%')
    for k in ('alpha_p', 'kso', 'b', 'x', 'outer_radius'):
        print(f'   {k}: Pareto {f[k].min():.3f}-{f[k].max():.3f}  (median {f[k].median():.3f})')
    # reference: best 2-objective (analytical) design, as in ICECET
    _, i2, _ = select(c, ['Tspec_an', 'eta_an'], [True, True])
    i_min = f.ripple_s.idxmin()
    cols = ['outer_radius', 'b', 'x', 'alpha_p', 'kso', 'torque', 'T0_s', 'Tspec_an', 'Tspec_s',
            'eta_an', 'eta_s', 'T6_s', 'ripple_s', 'mass', 'phase_current', 'pc']
    sel = c.loc[[i2, isel, i_min], cols].copy()
    sel.insert(0, 'selection', [f'{tag}: 2-obj analytical', f'{tag}: 3-obj', f'{tag}: min ripple'])
    print(sel.set_index('selection').T.round(4).to_string())
    out.append(sel)
    c['pareto'] = front
    return c


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    n_log2 = int(args[0]) if args else 16
    os.makedirs(RES, exist_ok=True)
    f_all, f_60 = os.path.join(RES, 'candidates_all.csv'), os.path.join(RES, 'candidates_R60.csv')
    if '--reuse' in sys.argv and os.path.isfile(f_all):
        model = load_final()
        c_all, c_60 = pd.read_csv(f_all), pd.read_csv(f_60)
    else:
        model = train_final()
        c_all = evaluate(model, candidates(n_log2))
        c_60 = evaluate(model, candidates(n_log2 - 2, fixed_r=0.06, seed=1))
    buf, out = io.StringIO(), []
    with redirect_stdout(buf):
        c_60 = report(c_60, 'R_o=60mm', out)
        c_all = report(c_all, 'free R_o', out)
    c_all.to_csv(f_all, index=False)
    c_60.to_csv(f_60, index=False)
    pd.concat(out).to_csv(os.path.join(RES, 'selected_designs_v3.csv'), index=False)
    print(buf.getvalue())
    open(os.path.join(RES, 'pareto5d_numbers.txt'), 'w').write(buf.getvalue())


if __name__ == '__main__':
    main()
