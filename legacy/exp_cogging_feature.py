"""
Does an analytical cogging estimate help the surrogate predict T6?

Compares, on dataset_v2 with 5-fold CV and residual targets for T0/T2 (/T_an):
  base        : b, x, R, I_ph, T_an
  +zhu        : + original Zhu-Howe estimate (dataset pole arc)
  +cog        : + improved estimate (conformal permeance) as input
  +cog resid  : + improved estimate as input AND T6 predicted as T6 / estimate

The improved estimate is femm_utils.cogging_conformal_from_row (column
cogging_conf of surrogate.load_dataframe).
"""
import itertools
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

from surrogate import (load_dataframe, fit_and_eval, ripple_from_harmonics,
                       phase_error_deg, DATASET_V2_DIR)

BASE = ['b', 'x', 'outer_radius', 'phase_current', 'torque']
VARIANTS = {
    'base':       (BASE, None),
    '+zhu':       (BASE + ['cogging_zhu'], None),
    '+cog':       (BASE + ['cog_est'], None),
    '+cog resid': (BASE + ['cog_est'], 'cog_est'),
}


def scale(d, t6_base):
    d = d.copy()
    for h in (0, 2):
        d[f'h{h}_amp'] = d[f'h{h}_amp'] / d['torque']
    d['h6_amp'] = d['h6_amp'] / (d[t6_base] if t6_base else d['torque'])
    return d


def job(args):
    torch.set_num_threads(1)
    df, name, n_train, rep, fold, tr, te = args
    cols, t6_base = VARIANTS[name]
    rng = np.random.default_rng(100 * rep + fold)
    tr = rng.choice(tr, size=min(n_train, len(tr)), replace=False)
    dtr, dte = scale(df.iloc[tr], t6_base), scale(df.iloc[te], t6_base)
    pred, true = fit_and_eval(dtr, dte, cols, encoding='sincos', seed=rep, width=32, depth=3,
                              dropout=0.1, weight_decay=1e-4, batch_size=16, epochs=6000,
                              es_patience=400)
    d = df.iloc[te]
    s = {0: d['torque'].values, 2: d['torque'].values,
         6: (d[t6_base] if t6_base else d['torque']).values}
    for h in (0, 2, 6):
        pred[h] = (pred[h][0] * s[h], pred[h][1])
        true[h] = (true[h][0] * s[h], true[h][1])
    r2 = lambda y, yh: 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)
    rp, rt = ripple_from_harmonics(pred), ripple_from_harmonics(true)
    return dict(variant=name, n_train=len(tr), rep=rep, fold=fold,
                T0_mape=np.mean(np.abs(pred[0][0] - true[0][0]) / true[0][0]) * 100,
                T6_r2=r2(true[6][0], pred[6][0]),
                T6_mape=np.mean(np.abs(pred[6][0] - true[6][0]) / true[6][0]) * 100,
                phi6_mae=np.mean(phase_error_deg(pred[6][1], true[6][1])),
                ripple_r2=r2(rt, rp), ripple_mae_pts=np.mean(np.abs(rp - rt)) * 100)


def main():
    df = load_dataframe(DATASET_V2_DIR)
    df['cog_est'] = df['cogging_conf']
    print(f'{len(df)} samples')
    jobs = []
    for rep in range(2):
        for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=rep).split(df)):
            for name, n in itertools.product(VARIANTS, (50, 100, len(tr))):
                jobs.append((df, name, n, rep, fold, tr, te))
    with Pool(12) as p:
        res = pd.DataFrame(p.map(job, jobs, chunksize=1))
    res.to_csv('results/exp_cogging_feature.csv', index=False)
    pd.set_option('display.width', 200)
    print(res.groupby(['n_train', 'variant']).mean(numeric_only=True)
             .drop(columns=['rep', 'fold']).round(3).to_string())


if __name__ == '__main__':
    main()
