"""
Pilot learning curve / ablation on the current dataset.

Only designs whose FEA commutation angle is correct are used (see
find_iq_angle in run_sweep.py: the old hill-climb stopped at cogging local
maxima for the designs with iq_angle_optimo < 1 deg).

Output: results/pilot_learning_curve.csv (one row per fold/run) and a summary.
"""
import os
import itertools
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

from surrogate import (load_dataframe, fit_and_eval, ripple_from_harmonics,
                       phase_error_deg, INPUT_SETS, PHASE_ENCODINGS)

RESULTS_DIR = 'results'


def _r2(y, yhat):
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)


def run_one(args):
    torch.set_num_threads(1)
    df, variant, encoding, n_train, rep, fold, tr_idx, te_idx = args
    rng = np.random.default_rng(1000 * rep + fold)
    sub = rng.choice(tr_idx, size=min(n_train, len(tr_idx)), replace=False)
    d_tr, d_te = df.iloc[sub], df.iloc[te_idx]
    pred, true = fit_and_eval(d_tr, d_te, INPUT_SETS[variant], encoding=encoding,
                              seed=rep, width=32, depth=3, dropout=0.1,
                              weight_decay=1e-4, batch_size=16, epochs=6000,
                              es_patience=400)
    rip_p, rip_t = ripple_from_harmonics(pred), ripple_from_harmonics(true)
    row = dict(variant=variant, encoding=encoding, n_train=len(sub), rep=rep, fold=fold)
    for h in (0, 2, 6):
        a_p, a_t = pred[h][0], true[h][0]
        row[f'T{h}_mape'] = np.mean(np.abs(a_p - a_t) / a_t) * 100
        row[f'T{h}_r2'] = _r2(a_t, a_p)
        if h:
            row[f'phi{h}_mae'] = np.mean(phase_error_deg(pred[h][1], true[h][1]))
    row['ripple_mae_pts'] = np.mean(np.abs(rip_p - rip_t)) * 100
    row['ripple_r2'] = _r2(rip_t, rip_p)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=2)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--all', action='store_true', help='use all samples (incl. wrong angle)')
    args = ap.parse_args()

    df = load_dataframe()
    if not args.all:
        df = df[df['iq_angle_optimo'] > 1.0].reset_index(drop=True)
    print(f'{len(df)} samples')

    n_max = int(len(df) * 0.8)
    sizes = sorted({s for s in (10, 20, 30, n_max) if s <= n_max})
    jobs = []
    for rep in range(args.reps):
        kf = KFold(n_splits=5, shuffle=True, random_state=rep)
        for fold, (tr, te) in enumerate(kf.split(df)):
            for variant, enc, n in itertools.product(INPUT_SETS, PHASE_ENCODINGS, sizes):
                jobs.append((df, variant, enc, n, rep, fold, tr, te))
    print(f'{len(jobs)} trainings')

    with Pool(args.workers) as pool:
        rows = pool.map(run_one, jobs, chunksize=1)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    tag = 'all' if args.all else 'clean'
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(RESULTS_DIR, f'pilot_learning_curve_{tag}.csv'), index=False)

    metrics = ['T0_mape', 'T2_r2', 'T6_r2', 'phi2_mae', 'phi6_mae', 'ripple_mae_pts', 'ripple_r2']
    summary = res.groupby(['encoding', 'variant', 'n_train'])[metrics].mean().round(3)
    pd.set_option('display.width', 200)
    print(summary.to_string())


if __name__ == '__main__':
    main()
