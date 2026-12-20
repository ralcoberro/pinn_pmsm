"""
Torque harmonics up to the Nyquist order (18) from the 36-point FEA waveforms of dataset_v3, under
load (h<k>) and at no load (c<k>), with the convention T(theta) = h0 + sum_k hk cos(k theta + phi_k).
torque_results.csv only stores k <= 9; the 12th order (second cogging harmonic, 2 x 6) is needed
when the 6th-order harmonic cancels.

    python fft_harmonics_v3.py      -> dataset_v3/harmonics_fft.csv (merged by load_v3 if present)
"""
import os

import numpy as np
import pandas as pd

DATA = 'dataset_v3'
KMAX = 18


def fft_row(w):
    out = {}
    for col, pre in (('torque', 'h'), ('torque_noload', 'c')):
        X = np.fft.rfft(w[col].values) / len(w)
        for k in range(KMAX + 1):
            out[f'{pre}{k}_amp'] = np.abs(X[k]) * (1 if k in (0, KMAX) else 2)
            out[f'{pre}{k}_phase'] = np.rad2deg(np.angle(X[k]))
    return out


def main():
    import paper_experiments_v3 as E
    d = E.load_v3()
    rows = []
    for sid, f in zip(d.sample_id, d.fem_file):
        w = pd.read_csv(os.path.join(DATA, 'waveforms', f.replace('.fem', '.csv')))
        rows.append({'sample_id': sid, **fft_row(w)})
    h = pd.DataFrame(rows)
    chk = d.merge(h, on='sample_id', suffixes=('', '_fft'))
    print('check vs torque_results (k=6): max |amp diff|',
          np.abs(chk.h6_amp - chk.h6_amp_fft).max())
    h.to_csv(os.path.join(DATA, 'harmonics_fft.csv'), index=False)
    r = h.filter(regex=r'^h\d+_amp$').div(h.h0_amp, axis=0) * 100
    print('mean / max T_k/T0 (%):')
    print(pd.DataFrame({'mean': r.mean(), 'max': r.max()}).T.round(3).to_string())


if __name__ == '__main__':
    main()
