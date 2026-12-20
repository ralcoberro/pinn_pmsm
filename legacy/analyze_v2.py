"""
Physical diagnostics of the regenerated FEA dataset (dataset_v2).

  1. Analytical vs FEA mean torque (is the old discrepancy gone?)
  2. Commutation angle spread
  3. Harmonic relevance table (load torque)
  4. Cogging contribution to T6: the load and no-load sweeps share the same
     rotor positions, so T6_load = T6_cogging + T6_rest as phasors
  5. Zhu-Howe estimate vs FEA cogging
  6. Back-EMF harmonics (no-load flux linkage, e_n = n * psi_n)
  7. Phase balance of the no-load flux linkage (candidate origin of T2)

    python analyze_v2.py            -> prints report, writes results/v2_diagnostics.txt
"""
import os
import io
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from surrogate import load_dataframe, DATASET_V2_DIR


def phasor(amp, phase_deg):
    return amp * np.exp(1j * np.deg2rad(phase_deg))


def report(df):
    n = len(df)
    print(f'=== dataset_v2: {n} designs evaluated ===\n')

    # 1) analytical vs FEA
    err = (df['torque'] - df['h0_amp']) / df['h0_amp'] * 100
    print('1) Analytical T_an vs FEA T0 [%]:')
    print(f'   bias {err.mean():+.2f}  MAPE {err.abs().mean():.2f}  '
          f'min {err.min():+.2f}  max {err.max():+.2f}  '
          f'Pearson {pearsonr(df.torque, df.h0_amp)[0]:.4f}')
    for c in ('b', 'x', 'outer_radius', 'phase_current'):
        print(f'   Spearman(err, {c}) = {spearmanr(err, df[c])[0]:+.2f}')

    # 2) commutation angle
    a = df['iq_angle_optimo']
    print(f'\n2) Commutation angle [mech deg]: mean {a.mean():.3f}  std {a.std():.3f}  '
          f'min {a.min():.3f}  max {a.max():.3f}')

    # 3) harmonic relevance
    h0m = df['h0_amp'].mean()
    print('\n3) Load torque harmonics (mean, max, mean/mean(T0), mean of T_k/T0 per design):')
    for h in range(10):
        c = df[f'h{h}_amp']
        print(f'   T{h}: {c.mean():9.4f} {c.max():9.4f}  {100 * c.mean() / h0m:6.2f}%  '
              f'{100 * (c / df.h0_amp).mean():6.2f}%')
    print(f'   ripple p-p/T0: mean {100 * df.ripple_pp.mean():.2f}%  '
          f'min {100 * df.ripple_pp.min():.2f}%  max {100 * df.ripple_pp.max():.2f}%')

    # 4) cogging share of T6
    p_load = phasor(df.h6_amp, df.h6_phase)
    p_cog = phasor(df.c6_amp, df.c6_phase)
    p_rest = p_load - p_cog
    share = np.abs(p_cog) / np.abs(p_load)
    print('\n4) Cogging contribution to T6 (phasors at the same rotor positions):')
    print(f'   |T6_cog|/|T6_load|: median {np.median(share):.2f}  '
          f'p10 {np.percentile(share, 10):.2f}  p90 {np.percentile(share, 90):.2f}')
    print(f'   |T6_rest|/|T6_load|: median {np.median(np.abs(p_rest) / np.abs(p_load)):.2f}')
    print(f'   Pearson(|T6_cog|, |T6_load|) = {pearsonr(np.abs(p_cog), df.h6_amp)[0]:.3f}')
    print(f'   cogging p-p / T0: mean {100 * (df.cogging_pp / df.h0_amp).mean():.2f}%')
    print(f'   no-load harmonics c1..c9 mean/mean(c6): ' +
          ' '.join(f'{df[f"c{h}_amp"].mean() / df.c6_amp.mean():.2f}' for h in range(1, 10)))

    # 5) Zhu-Howe vs FEA cogging (peak ~ amplitude of the 6th if it dominates)
    for col in ('cogging_zhu', 'cogging_zhu_k0'):
        r = df[col] / df.c6_amp
        print(f'\n5) {col} vs FEA c6: ratio median {r.median():.3f} '
              f'Pearson {pearsonr(df[col], df.c6_amp)[0]:.3f} '
              f'Spearman {spearmanr(df[col], df.c6_amp)[0]:.3f}')

    # 6) back-EMF harmonics, phase a
    print('\n6) No-load back-EMF harmonics, phase a (e_n/e_1 = n psi_n / psi_1):')
    for h in (3, 5, 7):
        e = h * df[f'psi0_a{h}_amp'] / df['psi0_a1_amp'] * 100
        print(f'   e{h}/e1: mean {e.mean():.2f}%  max {e.max():.2f}%')
    e57 = np.hypot(5 * df.psi0_a5_amp, 7 * df.psi0_a7_amp) / df.psi0_a1_amp
    print(f'   Pearson(e5,7/e1 * T0, |T6_rest|) = '
          f'{pearsonr(e57 * df.h0_amp, np.abs(p_rest))[0]:.3f}')

    # 7) phase balance
    amps = df[['psi0_a1_amp', 'psi0_b1_amp', 'psi0_c1_amp']].values
    unbal = (amps.max(axis=1) - amps.min(axis=1)) / amps.mean(axis=1) * 100
    dab = (df.psi0_a1_phase - df.psi0_b1_phase) % 360
    dbc = (df.psi0_b1_phase - df.psi0_c1_phase) % 360
    print('\n7) No-load flux-linkage phase balance:')
    print(f'   amplitude unbalance [%]: mean {unbal.mean():.3f}  max {unbal.max():.3f}')
    print(f'   phase a-b [deg]: mean {dab.mean():.2f}  std {dab.std():.2f};  '
          f'b-c: mean {dbc.mean():.2f}  std {dbc.std():.2f}')
    print(f'   Spearman(T2/T0, unbalance) = {spearmanr(df.h2_amp / df.h0_amp, unbal)[0]:+.2f}')
    for c in ('b', 'x', 'outer_radius', 'phase_current'):
        print(f'   Spearman(T2/T0, {c}) = {spearmanr(df.h2_amp / df.h0_amp, df[c])[0]:+.2f}')


def main():
    df = load_dataframe(DATASET_V2_DIR)
    buf = io.StringIO()
    with redirect_stdout(buf):
        report(df)
    print(buf.getvalue())
    os.makedirs('results', exist_ok=True)
    with open(os.path.join('results', 'v2_diagnostics.txt'), 'w') as f:
        f.write(buf.getvalue())


if __name__ == '__main__':
    main()
