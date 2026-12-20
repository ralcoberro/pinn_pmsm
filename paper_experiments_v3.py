"""
Surrogate experiments on dataset_v3 (PMSMSegmented, 5 design variables).
Outputs: T0, T6 (amplitude and phase); T2 vanished with the side-by-side winding.

Variants:
  NN          inputs b, x, R_o, alpha_p, kso; direct targets
  PANN-in     + I_ph, T_an, T_cog,an as inputs; direct targets
  res-Tan     PANN-in inputs; T0/T_an and T6/T_an
  res-cog     PANN-in inputs; T0/T_an and T6/T_cog,an
  res-T0      PANN-in inputs; T0/T_an, T6 direct
  res-geom    design variables only; T0/T_an and T6/T_an (physics on the output side only)
  raw, raw-res  12 raw geometric dimensions of the same designs as inputs (compression study)
  <variant>-h12 the same variant with the 12th-order harmonic as an additional output (T12 with the
                reference of T6): factorial study with the outputs of the final surrogate

    python paper_experiments_v3.py lc [workers] [variant ...]
Outputs: results/v3/learning_curves.csv, results/v3/oof_predictions.csv
With a list of variants, only those are run and their rows are replaced in both files.

    python paper_experiments_v3.py hp [workers] [variant]
Hyperparameter selection (HP_GRID) by 5-fold CV with the complete folds (KFold random_state=HP_SEED,
different from the test folds of lc) for one variant (default res-Tan-h12).
Output: results/v3/hp_grid_<variant>.csv. The -h12 variants are trained with TRAIN_KW_H12.
"""
import os
import sys
import itertools
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

from surrogate import (encode_targets, decode_targets, Normalizer, train_surrogate, predict,
                       ripple_from_harmonics, phase_error_deg)

DATA = 'dataset_v3'
RES = os.path.join('results', 'v3')
HARM = (0, 6)
ENCODING = 'sincos'
TRAIN_KW = dict(width=64, depth=4, dropout=0.0, weight_decay=1e-5, batch_size=16,   # hp check on res-Tan
                epochs=6000, es_patience=400)
GEOM = ['b', 'x', 'outer_radius', 'alpha_p', 'kso']
PHYS = GEOM + ['phase_current', 'torque', 'cogging_seg']
# raw geometric variables of Table compression (absolute dimensions of the same designs)
GEOM_RAW = ['outer_radius', 'inner_radius', 'magnet_thickness', 'backiron_thickness', 'airgap_radius',
            'magnet_width', 'slot_opening', 'tooth_width', 't_hh_root', 'yoke_thickness', 'slot_length',
            'alpha_p']
VARIANTS = {             # inputs, base of T0, base of T6 (None = direct)
    'NN':      (GEOM, None, None),
    'PANN-in': (PHYS, None, None),
    'res-T0':  (PHYS, 'torque', None),
    'res-Tan': (PHYS, 'torque', 'torque'),
    'res-cog': (PHYS, 'torque', 'cogging_seg'),   # analytical cogging too noisy as a base (kept as negative result)
    'res-geom': (GEOM, 'torque', 'torque'),       # output reference without physics inputs (2x factorial with GP)
    'raw':      (GEOM_RAW, None, None),           # compression study: 12 raw geometric inputs
    'raw-res':  (GEOM_RAW, 'torque', 'torque'),
}
H12 = ('NN', 'PANN-in', 'res-geom', 'res-Tan', 'res-T0')   # factorial variants (and res-T0) also run with T12
VARIANTS.update({f'{v}-h12': VARIANTS[v] for v in H12})
# selected by `hp` on res-Tan-h12 (outputs T0, T6, T12); see results/v3/hp_grid_res-Tan-h12.csv
TRAIN_KW_H12 = dict(TRAIN_KW, width=128, depth=3, weight_decay=1e-4)
HP_GRID = dict(width=(32, 64, 128, 256), depth=(2, 3, 4, 5), weight_decay=(1e-3, 1e-4, 1e-5, 1e-6))
HP_SEED = 100
SIZES = (50, 100, 200, 300, None)
REPS = 3


def load_v3():
    d = pd.read_csv(os.path.join(DATA, 'designs.csv'))
    r = pd.read_csv(os.path.join(DATA, 'torque_results.csv'))
    a = pd.read_csv(os.path.join(DATA, 'analytical_cogging.csv'))
    df = d.merge(r, on='sample_id').merge(a, on='sample_id').sort_values('sample_id')
    f = os.path.join(DATA, 'harmonics_fft.csv')          # orders 10-18 (fft_harmonics_v3.py)
    if os.path.isfile(f):
        h = pd.read_csv(f)
        df = df.merge(h[['sample_id'] + [c for c in h.columns if c not in df.columns]], on='sample_id')
    df['inner_radius'] = (1 - df.x) * df.outer_radius
    df['yoke_thickness'] = df.tooth_width / 2                # stator yoke sized as w_t / 2
    return df.reset_index(drop=True)


def harmonics(variant):
    """Output harmonics of a variant: HARM, plus the 12th order for the -h12 variants."""
    return HARM + (12,) if variant.endswith('-h12') else HARM


def bases(d, variant):
    _, b0, b6 = VARIANTS[variant]
    one = np.ones(len(d))
    b = {0: d[b0].values if b0 else one, 6: d[b6].values if b6 else one}
    b[12] = b[6]                                        # T12 takes the reference of T6
    return b


def fit_predict(d_train, d_test, variant, seed, val_frac=0.15, train_kw=None):
    cols, harm = VARIANTS[variant][0], harmonics(variant)
    if train_kw is None:
        train_kw = TRAIN_KW_H12 if variant.endswith('-h12') else TRAIN_KW
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(d_train))
    n_val = max(3, int(round(val_frac * len(d_train))))
    parts = (d_train.iloc[idx[n_val:]], d_train.iloc[idx[:n_val]], d_test)
    scaled = []
    for p in parts:
        s, b = p.copy(), bases(p, variant)
        for h in harm:
            s[f'h{h}_amp'] = s[f'h{h}_amp'] / b[h]
        scaled.append(s)
    X = [s[cols].values.astype(np.float32) for s in scaled]
    Y = [encode_targets(s, harm, ENCODING)[0] for s in scaled]
    nX, nY = Normalizer.from_data(X[0]), Normalizer.from_data(Y[0])
    model, _ = train_surrogate(nX.encode(X[0]), nY.encode(Y[0]), nX.encode(X[1]), nY.encode(Y[1]),
                               seed=seed, **train_kw)
    pred = decode_targets(predict(model, nX, nY, X[2]), harm, ENCODING)
    true = decode_targets(Y[2], harm, ENCODING)
    b = bases(d_test, variant)
    for h in harm:
        pred[h] = (pred[h][0] * b[h], pred[h][1])
        true[h] = (true[h][0] * b[h], true[h][1])
    return pred, true


def r2(y, yh):
    return 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)


def _job(args):
    torch.set_num_threads(1)
    df, variant, n, rep, fold, tr, te = args
    rng = np.random.default_rng(1000 * rep + fold)
    tr = tr if n is None else rng.choice(tr, size=min(n, len(tr)), replace=False)
    pred, true = fit_predict(df.iloc[tr], df.iloc[te], variant, seed=rep)
    rp, rt = ripple_from_harmonics(pred), ripple_from_harmonics(true)
    rf = df.iloc[te]['ripple_pp'].values                      # full FEA waveform ripple
    row = dict(variant=variant, size='all' if n is None else n, n_train=len(tr), rep=rep, fold=fold,
               T0_mape=np.mean(np.abs(pred[0][0] - true[0][0]) / true[0][0]) * 100,
               T6_r2=r2(true[6][0], pred[6][0]),
               phi6_mae=np.mean(phase_error_deg(pred[6][1], true[6][1])),
               ripple_r2=r2(rt, rp), ripple_mae_pts=np.mean(np.abs(rp - rt)) * 100,
               ripple_mae_full_pts=np.mean(np.abs(rp - rf)) * 100)
    if 12 in pred:
        row['T12_r2'] = r2(true[12][0], pred[12][0])
    oof = None
    if n is None:
        oof = pd.DataFrame({'sample_id': df.iloc[te]['sample_id'].values, 'variant': variant,
                            'rep': rep, 'T0_pred': pred[0][0], 'T6_pred': pred[6][0],
                            'phi6_pred': pred[6][1], 'ripple_pred': rp})
        if 12 in pred:
            oof['T12_pred'], oof['phi12_pred'] = pred[12][0], pred[12][1]
    return row, oof


def _hp_job(args):
    torch.set_num_threads(1)
    df, variant, kw, fold, tr, te = args
    pred, true = fit_predict(df.iloc[tr], df.iloc[te], variant, seed=0, train_kw={**TRAIN_KW, **kw})
    rp, rt = ripple_from_harmonics(pred), ripple_from_harmonics(true)
    row = dict(kw, fold=fold, T0_mape=np.mean(np.abs(pred[0][0] - true[0][0]) / true[0][0]) * 100,
               T6_r2=r2(true[6][0], pred[6][0]), ripple_mae_pts=np.mean(np.abs(rp - rt)) * 100)
    if 12 in pred:
        row['T12_r2'] = r2(true[12][0], pred[12][0])
    return row


def hp_search(workers, variant):
    """CV of every configuration of HP_GRID; ranked by the mean rank of T0 MAPE and ripple MAE."""
    df = load_v3()
    keys = list(HP_GRID)
    folds = list(KFold(5, shuffle=True, random_state=HP_SEED).split(df))
    jobs = [(df, variant, dict(zip(keys, vals)), f, tr, te)
            for vals in itertools.product(*HP_GRID.values()) for f, (tr, te) in enumerate(folds)]
    jobs.sort(key=lambda j: -j[2]['width'] * j[2]['depth'])          # largest networks first
    with Pool(workers) as p:
        res = pd.DataFrame(p.map(_hp_job, jobs, chunksize=1))
    out = os.path.join(RES, f'hp_grid_{variant}.csv')
    res.to_csv(out, index=False)
    m = res.groupby(keys).mean(numeric_only=True).drop(columns='fold')
    m['rank'] = (m.T0_mape.rank() + m.ripple_mae_pts.rank()) / 2
    pd.set_option('display.width', 220)
    print(m.sort_values('rank').round(3).to_string())
    print(f'-> {out}')


def main():
    if sys.argv[1:2] == ['hp']:
        hp_search(int(sys.argv[2]) if len(sys.argv) > 2 else 12,
                  sys.argv[3] if len(sys.argv) > 3 else 'res-Tan-h12')
        return
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    only = sys.argv[3:] or list(VARIANTS)
    os.makedirs(RES, exist_ok=True)
    df = load_v3()
    print(f'{len(df)} samples', flush=True)
    jobs = []
    for rep in range(REPS):
        for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=rep).split(df)):
            for v, n in itertools.product(only, SIZES):
                jobs.append((df, v, n, rep, fold, tr, te))
    with Pool(workers) as p:
        out = p.map(_job, jobs, chunksize=1)
    res = pd.DataFrame([r for r, _ in out])
    oof = pd.concat([o for _, o in out if o is not None])
    f_lc, f_oof = os.path.join(RES, 'learning_curves.csv'), os.path.join(RES, 'oof_predictions.csv')
    if set(only) != set(VARIANTS) and os.path.isfile(f_lc):     # partial run: replace those variants
        old_lc, old_oof = pd.read_csv(f_lc), pd.read_csv(f_oof)
        res = pd.concat([old_lc[~old_lc.variant.isin(only)], res])
        oof = pd.concat([old_oof[~old_oof.variant.isin(only)], oof])
    res.to_csv(f_lc, index=False)
    oof.to_csv(f_oof, index=False)
    cols = ['T0_mape', 'T6_r2', 'phi6_mae', 'ripple_r2', 'ripple_mae_pts', 'ripple_mae_full_pts']
    pd.set_option('display.width', 220)
    print(res.groupby(['size', 'variant'], sort=False)[cols].mean().round(3).to_string())


if __name__ == '__main__':
    main()
