"""
Calibrate the fringing parameter fringe_k of PMSMSegmented with the FEA
magnet-pitch sweeps (results/cogging_width_sweep_<design>.csv).

For each design the FEA optimum alpha_p* is the vertex of a parabola fitted to
T6_cog^2 around the minimum; the analytical optimum is the root of the
smoothed B^2 harmonic. fringe_k is chosen to minimize the RMS difference.

    python calibrate_fringe.py
"""
import glob
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/adari/arfemm/lib/python')
sys.path.insert(0, '/home/adari/arfemm/lib/examples')
sys.path.insert(0, '/home/adari/dolomites-python')

from pmsm_segmented import PMSMSegmented
from generate_pinn_dataset import create_motor_from_params, DEFAULT_FIXED_PARAMS


def fea_optimum(df):
    df = df[df.error == 0].sort_values('alpha_p')
    i = int(np.argmin(df.cog_T6.values))
    lo, hi = max(0, i - 2), min(len(df), i + 3)
    a, y = df.alpha_p.values[lo:hi], df.cog_T6.values[lo:hi] ** 2
    c = np.polyfit(a, y, 2)
    return float(-c[1] / (2 * c[0])), float(df.cog_T6.min())


def analytical_optimum(b, x, r_o, k):
    m = create_motor_from_params({'b': b, 'x': x, 'outer_radius': r_o}, DEFAULT_FIXED_PARAMS.copy())
    m.__class__ = PMSMSegmented
    m.glue_wedge = False
    m.fringe_k = k
    m.build()
    return m.spec.magnet.coverage


def main():
    rows = []
    for f in sorted(glob.glob('results/cogging_width_sweep_b*.csv')):
        b, x, r = map(float, re.findall(r'b([\d.]+)_l([\d.]+)_R(\d+)', f)[0])
        a_opt, t6_min = fea_optimum(pd.read_csv(f))
        rows.append({'b': b, 'l': x, 'R_o': r / 1000, 'alpha_fea': a_opt, 'T6_min': t6_min})
    d = pd.DataFrame(rows)
    ks = np.round(np.arange(0.0, 3.01, 0.1), 2)
    pred = np.array([[analytical_optimum(r.b, r.l, r.R_o, k) for k in ks] for r in d.itertuples()])
    rms = np.sqrt(np.mean((pred - d.alpha_fea.values[:, None]) ** 2, axis=0))
    best = int(np.argmin(rms))
    d['alpha_k0'] = pred[:, 0]
    d['alpha_best'] = pred[:, best]
    pd.set_option('display.width', 200)
    print(d.round(4).to_string(index=False))
    print(f'\nbest fringe_k = {ks[best]}  (RMS error {rms[best]:.4f};  without fringing {rms[0]:.4f})')
    print('RMS vs k:', ' '.join(f'{k:.1f}:{e:.4f}' for k, e in zip(ks, rms)))


if __name__ == '__main__':
    main()
