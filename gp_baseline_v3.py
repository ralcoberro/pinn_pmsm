"""
Gaussian-process (Kriging) surrogates with the same protocol as paper_experiments_v3.py: dataset_v3,
5-fold CV repeated 3 times (KFold random_state=rep), the same training subsets (rng 1000*rep + fold)
and sizes, and the same metrics. Together with the NN variants it forms the factorial study
regressor {NN, GP} x use of the physics {none, inputs, output reference, both}:

  GP         inputs: design variables          targets: log T0, T6 cos phi6, T6 sin phi6
  GP-in      inputs: + I_ph, T_an, T_cog,an    targets: as GP
  GP-res     inputs: design variables          targets: T0/T_an, T6 cos phi6/T_an, T6 sin phi6/T_an
  GP-res-in  inputs: + I_ph, T_an, T_cog,an    targets: as GP-res
  GP-res-in-h12   as GP-res-in, plus the 12th-order harmonic (T12 cos phi12, T12 sin phi12)/T_an:
                  final surrogate (the 12th order dominates the ripple when the 6th cancels)
  GP-h12, GP-in-h12, GP-res-h12   the other variants with the 12th order (factorial study with T12)

One GP per target, anisotropic Matern-5/2 kernel + white noise, inputs and targets standardized on
the training subset. The ripple metrics compare the predicted ripple with that of the FEA
waveform reconstructed from the same harmonics (ripple_mae_pts) and with that of the full 36-point FEA
waveform (ripple_mae_full_pts). GPSurrogate is the final model of the Pareto study (pareto_gp_v3.py).
Requires dataset_v3/harmonics_fft.csv (fft_harmonics_v3.py) for the 12th order.

    python gp_baseline_v3.py [workers] [variant ...]
Outputs: results/v3/gp_baseline.csv (learning-curve rows), results/v3/gp_oof_predictions.csv
(out-of-fold predictions with the complete folds, incl. the predictive std of T0) and the table of
all the variants. With a list of variants only those are run and their rows are replaced.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')          # one BLAS thread per worker process
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import paper_experiments_v3 as E
from surrogate import ripple_from_harmonics

VARIANTS = {                 # inputs, residual (targets divided by T_an), harmonics besides T0
    'GP':           (E.GEOM, False, (6,)),
    'GP-in':        (E.PHYS, False, (6,)),
    'GP-res':       (E.GEOM, True, (6,)),
    'GP-res-in':    (E.PHYS, True, (6,)),
    'GP-res-in-h12': (E.PHYS, True, (6, 12)),     # final surrogate: + 12th order (2nd cogging harmonic)
    'GP-h12':       (E.GEOM, False, (6, 12)),     # factorial study with the outputs of the final surrogate
    'GP-in-h12':    (E.PHYS, False, (6, 12)),
    'GP-res-h12':   (E.GEOM, True, (6, 12)),
    'GP-raw':       (E.GEOM_RAW, False, (6,)),    # compression study: 12 raw geometric inputs
    'GP-raw-res':   (E.GEOM_RAW, True, (6,)),
}
SIZES = E.SIZES
OUT = os.path.join(E.RES, 'gp_baseline.csv')
OUT_OOF = os.path.join(E.RES, 'gp_oof_predictions.csv')


class GP1:
    """One standardized GP regressor (anisotropic Matern-5/2 + white noise)."""

    def __init__(self, X, y, seed=0, restarts=2):
        self.sx, self.sy = StandardScaler().fit(X), StandardScaler().fit(y[:, None])
        kernel = (ConstantKernel(1.0) * Matern(length_scale=np.ones(X.shape[1]), nu=2.5)
                  + WhiteKernel(1e-4))
        self.gp = GaussianProcessRegressor(kernel, n_restarts_optimizer=restarts, random_state=seed)
        self.gp.fit(self.sx.transform(X), self.sy.transform(y[:, None]).ravel())

    def predict(self, X):
        mu, sd = self.gp.predict(self.sx.transform(X), return_std=True)
        return (self.sy.inverse_transform(mu[:, None]).ravel(), sd * self.sy.scale_[0])


def phasor(d, k):
    """Complex amplitude T_k exp(j phi_k) of the k-th torque harmonic."""
    return d[f'h{k}_amp'].values * np.exp(1j * np.deg2rad(d[f'h{k}_phase'].values))


class GPSurrogate:
    """GP surrogate of T0 and the harmonics T_k (k = 6 or 6, 12) as Cartesian components;
    predict() has the interface of pareto5d.Ensemble."""

    def __init__(self, df, variant='GP-res-in', seed=0, restarts=2):
        self.variant = variant
        self.cols, self.res, self.harm = VARIANTS[variant]
        X, t0 = df[self.cols].values, df.h0_amp.values
        ref = df.torque.values if self.res else np.ones(len(df))
        ys = [t0 / ref if self.res else np.log(t0)]
        for k in self.harm:
            z = phasor(df, k) / ref
            ys += [z.real, z.imag]
        self.gps = [GP1(X, y, seed, restarts) for y in ys]

    def predict_all(self, d):
        """dict: 'T0', 'T0_std' (predictive std) and the complex harmonics k."""
        X = d[self.cols].values
        p = [g.predict(X) for g in self.gps]
        ref = d.torque.values if self.res else np.ones(len(d))
        if self.res:
            out = {'T0': ref * p[0][0], 'T0_std': ref * p[0][1]}
        else:
            t0 = np.exp(p[0][0])
            out = {'T0': t0, 'T0_std': t0 * p[0][1]}       # first-order std of exp()
        for i, k in enumerate(self.harm):
            out[k] = ref * (p[1 + 2 * i][0] + 1j * p[2 + 2 * i][0])
        return out

    def predict(self, d):
        p = self.predict_all(d)
        out = {0: (p['T0'], np.zeros(len(d)))}
        out.update({k: (np.abs(p[k]), np.rad2deg(np.angle(p[k]))) for k in self.harm})
        return out


def _job(args):
    warnings.filterwarnings('ignore')
    df, variant, n, rep, fold, tr, te = args
    rng = np.random.default_rng(1000 * rep + fold)                 # same subsets as the NN study
    tr = tr if n is None else rng.choice(tr, size=min(n, len(tr)), replace=False)
    d_te = df.iloc[te]
    m = GPSurrogate(df.iloc[tr], variant, seed=rep)
    p, pred = m.predict_all(d_te), m.predict(d_te)
    t0, s0 = d_te.h0_amp.values, p['T0_std']
    true = {0: (t0, np.zeros(len(d_te)))}
    true.update({k: (d_te[f'h{k}_amp'].values, d_te[f'h{k}_phase'].values) for k in m.harm})
    rp, rt = ripple_from_harmonics(pred), ripple_from_harmonics(true)   # same harmonics
    rf = d_te.ripple_pp.values                                      # full FEA waveform ripple
    z6 = phasor(d_te, 6)
    row = dict(variant=variant, size='all' if n is None else n, n_train=len(tr), rep=rep, fold=fold,
               T0_mape=np.mean(np.abs(p['T0'] - t0) / t0) * 100,
               T6_r2=E.r2(np.abs(z6), np.abs(p[6])),
               phi6_mae=np.mean(np.abs(np.rad2deg(np.angle(p[6] / z6)))),
               ripple_r2=E.r2(rt, rp), ripple_mae_pts=np.mean(np.abs(rp - rt)) * 100,
               ripple_mae_full_pts=np.mean(np.abs(rp - rf)) * 100,
               T0_cover95=np.mean(np.abs(p['T0'] - t0) <= 1.96 * s0) * 100)
    if 12 in m.harm:
        row['T12_r2'] = E.r2(d_te.h12_amp.values, np.abs(p[12]))
    oof = None
    if n is None:
        oof = pd.DataFrame({'sample_id': d_te.sample_id.values, 'variant': variant, 'rep': rep,
                            'T0_pred': p['T0'], 'T0_std': s0, 'T6_pred': np.abs(p[6]),
                            'phi6_pred': np.rad2deg(np.angle(p[6])), 'ripple_pred': rp})
        if 12 in m.harm:
            oof['T12_pred'], oof['phi12_pred'] = np.abs(p[12]), np.rad2deg(np.angle(p[12]))
    return row, oof


def table(sizes=('50', '100', '200', '300', 'all')):
    nn = pd.read_csv(os.path.join(E.RES, 'learning_curves.csv'))
    allr = pd.concat([nn, pd.read_csv(OUT)])
    allr['size'] = allr['size'].astype(str)
    cols = ['T0_mape', 'T6_r2', 'ripple_mae_pts', 'ripple_mae_full_pts']
    order = ['NN', 'raw', 'PANN-in', 'res-geom', 'raw-res', 'res-Tan', 'GP', 'GP-raw', 'GP-in', 'GP-res',
             'GP-raw-res', 'GP-res-in', 'GP-res-in-h12']
    tab = allr.groupby(['size', 'variant'])[cols].agg(['mean', 'std'])
    pd.set_option('display.width', 220)
    for size in sizes:
        print(f'\n--- training samples: {size} (mean / std over 15 test folds) ---')
        print(tab.loc[size].reindex(order).dropna(how='all').round(3).to_string())
    cov = allr[allr.T0_cover95.notna()].groupby(['size', 'variant']).T0_cover95.mean().unstack()
    print('\nGP: share of test designs with |T0 error| <= 1.96 std (%)')
    print(cov.round(1).to_string())


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    only = sys.argv[2:] or list(VARIANTS)
    df = E.load_v3()
    jobs = [(df, v, n, rep, fold, tr, te)
            for rep in range(E.REPS)
            for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=rep).split(df))
            for v in only for n in SIZES]
    jobs.sort(key=lambda j: j[2] is None, reverse=True)            # longest jobs (all samples) first
    with Pool(workers) as p:
        out = p.map(_job, jobs, chunksize=1)
    res = pd.DataFrame([r for r, _ in out])
    oof = pd.concat([o for _, o in out if o is not None])
    if set(only) != set(VARIANTS) and os.path.isfile(OUT) and os.path.isfile(OUT_OOF):
        old, old_oof = pd.read_csv(OUT), pd.read_csv(OUT_OOF)
        res = pd.concat([old[~old.variant.isin(only)], res])
        oof = pd.concat([old_oof[~old_oof.variant.isin(only)], oof])
    res.to_csv(OUT, index=False)
    oof.to_csv(OUT_OOF, index=False)
    table()
    print(f'\n-> {OUT}, {OUT_OOF}')


if __name__ == '__main__':
    main()
