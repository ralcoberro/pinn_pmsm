"""
2-D FEA sweep of magnet pitch (alpha_p) x slot opening (kso) for one design
with PMSMSegmented: no-load cogging torque and load mean torque.

Load torque: id = 0, commutation angle ANGLE0 (2.50 mech deg for every design
of this machine family), 12 rotor positions over one cogging period; since the
ripple is dominated by the 6th harmonic, the mean over that period is T0.

    python sweep2d.py [b] [l] [R_o]

Output: results/sweeps_v3/sweep2d_<design>.csv
"""
import math
import os
import sys
from multiprocessing import Pool, Manager

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/adari/arfemm/lib/python')
sys.path.insert(0, '/home/adari/arfemm/lib/examples')
sys.path.insert(0, '/home/adari/dolomites-python')

import regen_fea as R
from femm_utils import dq_to_abc
from cogging_width_sweep import _init

N_POS = 12
ANGLE0 = 2.50
ALPHAS = (0.65, 0.6875, 0.725, 0.7625, 0.80)
KSOS = (0.15, 0.2125, 0.275, 0.3375, 0.40)
OUT = None


def run(args):
    import femm
    from pmsm_segmented import PMSMSegmented
    from generate_pinn_dataset import create_motor_from_params, DEFAULT_FIXED_PARAMS
    b, x, r_o, a_p, kso, out = args
    m = create_motor_from_params({'b': b, 'x': x, 'outer_radius': r_o}, DEFAULT_FIXED_PARAMS.copy())
    m.__class__ = PMSMSegmented
    m.glue_wedge = False
    m.coverage_override = a_p
    m.kso_override = kso
    m.build()
    if m.error:
        return {'alpha_p': a_p, 'kso': kso, 'error': m.error}
    fem = os.path.abspath(os.path.join(out, f'ap{a_p:.4f}_kso{kso:.4f}.fem'))
    m.buildInFemm(femm_file=fem, current=0.0, copper_temp=70.0, create_mesh=True)
    femm.mi_close()
    femm.opendocument(fem)
    period = 360.0 / math.lcm(m.spec.slots, 2 * m.spec.pp)        # cogging period [mech deg]
    pos = np.arange(N_POS) * period / N_POS
    R._set_currents(femm, 0.0, 0.0, 0.0)
    t_nl = [R._solve_at(femm, p)[0] for p in pos]
    iq = m.perf.iabc
    t_ld = []
    for p in pos:
        R._set_currents(femm, *dq_to_abc(0.0, iq, np.radians(m.spec.pp * p)))
        t_ld.append(R._solve_at(femm, ANGLE0 + p)[0])
    femm.mi_close()
    return {'alpha_p': a_p, 'kso': kso, 'error': 0, 't_m_mm': 1e3 * m.spec.magnet.thickness,
            'w_t_mm': 1e3 * m.spec.stator.tooth, 't_bi_mm': 1e3 * m.spec.backiron.thickness,
            'coil_area_mm2': 1e6 * m.spec.coil.area, 'I_ph': iq, 'mass': m.spec.totalMass,
            'T_an': m.req.torque, 'T0_fea': float(np.mean(t_ld)),
            'cog_T6': 2 * abs(np.fft.rfft(t_nl)[1]) / N_POS, 'cog_pp': max(t_nl) - min(t_nl),
            'load_pp': max(t_ld) - min(t_ld)}


def main():
    b, x, r_o = (float(v) for v in sys.argv[1:4]) if len(sys.argv) > 3 else (0.66, 0.50, 0.06)
    tag = f'b{b:.2f}_l{x:.2f}_R{1000 * r_o:.0f}'
    out = os.path.join('dataset_v2', 'sweep2d', tag)
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join('results', 'sweeps_v3'), exist_ok=True)
    jobs = [(b, x, r_o, a, k, out) for a in ALPHAS for k in KSOS]
    q = Manager().Queue()
    for w in range(4):
        q.put(w)
    with Pool(4, initializer=_init, initargs=(q,)) as p:
        res = pd.DataFrame(p.map(run, jobs, chunksize=1))
    R.subprocess.run(['pkill', '-f', r'femm42_w[0-9]+/bin/femm.exe'], check=False)
    res.insert(0, 'design', tag)
    res['T_spec_fea'] = res.T0_fea / res.mass
    res['cog_pct'] = 100 * res.cog_pp / res.T0_fea
    res.to_csv(os.path.join('results', 'sweeps_v3', f'sweep2d_{tag}.csv'), index=False)
    pd.set_option('display.width', 220)
    print(res.round(4).to_string(index=False))
    for col in ('cog_pct', 'T0_fea', 'T_an'):
        print(f'\n{col} (rows alpha_p, columns kso):')
        print(res.pivot(index='alpha_p', columns='kso', values=col).round(3).to_string())


if __name__ == '__main__':
    main()
