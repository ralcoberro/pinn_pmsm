"""
Surrogate experiments for Section VI of the paper (dataset_v2).

Model variants (ablation):
  NN        inputs (b, x, R_o); targets T_k directly
  PANN-in   inputs + I_ph, T_an, T_cog,an; targets T_k directly
            (physics as additional inputs, as in Song et al.)
  PANN-res  same inputs; residual targets T0/T_an, T2/T_an, T6/T_cog,an

    python paper_experiments.py hp      small hyperparameter grid (PANN-res, full data)
    python paper_experiments.py lc      learning curves + out-of-fold predictions

Outputs in results/: hp_grid.csv, learning_curves.csv, oof_predictions.csv
"""
import os
import sys
import time
import itertools
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

from surrogate import (load_dataframe, encode_targets, decode_targets, Normalizer,
                       train_surrogate, predict, ripple_from_harmonics,
                       phase_error_deg, DATASET_V2_DIR)

RESULTS = 'results'
GEOM = ['b', 'x', 'outer_radius']
PHYS = GEOM + ['phase_current', 'torque', 'cogging_conf']
VARIANTS = {
    'NN':       (GEOM, False),
    'PANN-in':  (PHYS, False),
    'PANN-res': (PHYS, True),
}
HARM = (0, 2, 6)
ENCODING = 'sincos'
TRAIN_KW = dict(width=32, depth=3, dropout=0.0, weight_decay=1e-4, batch_size=16,   # from hp grid
                epochs=6000, es_patience=400)
SIZES = (25, 50, 100, 150, None)      # None = all training samples of the fold
REPS = 3


def bases(d, residual):
    """Per-sample scale of each harmonic amplitude (1 for direct targets)."""
    one = np.ones(len(d))
    if not residual:
        return {0: one, 2: one, 6: one}
    t = d['torque'].values
    return {0: t, 2: t, 6: d['cogging_conf'].values}


def scaled(d, residual):
    d = d.copy()
    b = bases(d, residual)
    for h in HARM:
        d[f'h{h}_amp'] = d[f'h{h}_amp'] / b[h]
    return d


def fit_predict(d_train, d_test, cols, residual, seed, train_kw, val_frac=0.15):
    """Train with an inner validation split for early stopping; return
    (pred, true) harmonic dicts in physical units for d_test."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(d_train))
    n_val = max(3, int(round(val_frac * len(d_train))))
    d_val, d_fit = d_train.iloc[idx[:n_val]], d_train.iloc[idx[n_val:]]
    s_fit, s_val, s_test = (scaled(x, residual) for x in (d_fit, d_val, d_test))

    X = [x[cols].values.astype(np.float32) for x in (s_fit, s_val, s_test)]
    Y = [encode_targets(x, HARM, ENCODING)[0] for x in (s_fit, s_val, s_test)]
    nX, nY = Normalizer.from_data(X[0]), Normalizer.from_data(Y[0])
    model, hist = train_surrogate(nX.encode(X[0]), nY.encode(Y[0]),
                                  nX.encode(X[1]), nY.encode(Y[1]), seed=seed, **train_kw)
    t0 = time.perf_counter()
    Yp = predict(model, nX, nY, X[2])
    t_inf = (time.perf_counter() - t0) / len(X[2])

    pred, true = decode_targets(Yp, HARM, ENCODING), decode_targets(Y[2], HARM, ENCODING)
    b = bases(d_test, residual)
    for h in HARM:
        pred[h] = (pred[h][0] * b[h], pred[h][1])
        true[h] = (true[h][0] * b[h], true[h][1])
    return pred, true, t_inf, int(hist['epoch'].max())


def r2(y, yh):
    return 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)


def metrics(pred, true):
    rp, rt = ripple_from_harmonics(pred), ripple_from_harmonics(true)
    m = {'T0_mape': np.mean(np.abs(pred[0][0] - true[0][0]) / true[0][0]) * 100,
         'T0_r2': r2(true[0][0], pred[0][0])}
    for h in (2, 6):
        m[f'T{h}_r2'] = r2(true[h][0], pred[h][0])
        m[f'T{h}_mae'] = np.mean(np.abs(pred[h][0] - true[h][0]))
        m[f'phi{h}_mae'] = np.mean(phase_error_deg(pred[h][1], true[h][1]))
    m['ripple_r2'] = r2(rt, rp)
    m['ripple_mae_pts'] = np.mean(np.abs(rp - rt)) * 100
    return m, rp, rt


# ---------------------------------------------------------------------------
def _job(args):
    torch.set_num_threads(1)
    df, variant, n, rep, fold, tr, te, train_kw, keep = args
    cols, residual = VARIANTS[variant]
    rng = np.random.default_rng(1000 * rep + fold)
    tr = tr if n is None else rng.choice(tr, size=min(n, len(tr)), replace=False)
    pred, true, t_inf, epochs = fit_predict(df.iloc[tr], df.iloc[te], cols, residual,
                                            seed=rep, train_kw=train_kw)
    m, rp, rt = metrics(pred, true)
    row = dict(variant=variant, n_train=len(tr), size=('all' if n is None else n),
               rep=rep, fold=fold, t_inf_s=t_inf, epochs=epochs, **m,
               **{k: v for k, v in train_kw.items() if k in ('width', 'depth', 'dropout', 'weight_decay')})
    oof = None
    if keep:
        oof = pd.DataFrame({'sample_id': df.iloc[te]['sample_id'].values, 'variant': variant, 'rep': rep,
                            **{f'T{h}_pred': pred[h][0] for h in HARM},
                            **{f'phi{h}_pred': pred[h][1] for h in HARM if h},
                            'ripple_pred': rp, 'ripple_true3': rt})
    return row, oof


def _folds(df, reps):
    for rep in range(reps):
        for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=rep).split(df)):
            yield rep, fold, tr, te


def run_hp(df, workers):
    grid = [dict(TRAIN_KW, width=w, depth=d, dropout=p, weight_decay=wd)
            for w, d, p, wd in itertools.product((32, 64), (2, 3, 4), (0.0, 0.1), (1e-4, 1e-3))]
    jobs = [(df, 'PANN-res', None, rep, fold, tr, te, kw, False)
            for kw in grid for rep, fold, tr, te in _folds(df, 1)]
    with Pool(workers) as p:
        rows = [r for r, _ in p.map(_job, jobs, chunksize=1)]
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(RESULTS, 'hp_grid.csv'), index=False)
    cols = ['T0_mape', 'T6_r2', 'ripple_mae_pts', 'ripple_r2']
    print(res.groupby(['width', 'depth', 'dropout', 'weight_decay'])[cols].mean()
             .sort_values('ripple_mae_pts').round(3).to_string())


def run_lc(df, workers):
    jobs = [(df, v, n, rep, fold, tr, te, TRAIN_KW, n is None)
            for rep, fold, tr, te in _folds(df, REPS) for v in VARIANTS for n in SIZES]
    with Pool(workers) as p:
        out = p.map(_job, jobs, chunksize=1)
    res = pd.DataFrame([r for r, _ in out])
    res.to_csv(os.path.join(RESULTS, 'learning_curves.csv'), index=False)
    oof = pd.concat([o for _, o in out if o is not None])
    oof.to_csv(os.path.join(RESULTS, 'oof_predictions.csv'), index=False)
    cols = ['T0_mape', 'T2_r2', 'T6_r2', 'phi6_mae', 'ripple_r2', 'ripple_mae_pts', 't_inf_s']
    pd.set_option('display.width', 200)
    print(res.groupby(['size', 'variant'], sort=False)[cols].agg(['mean', 'std']).round(3).to_string())


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'lc'
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    os.makedirs(RESULTS, exist_ok=True)
    df = load_dataframe(DATASET_V2_DIR).reset_index(drop=True)
    print(f'{len(df)} samples, mode {mode}', flush=True)
    if mode == 'hp':
        run_hp(df, workers)
    else:
        run_lc(df, workers)


if __name__ == '__main__':
    main()
