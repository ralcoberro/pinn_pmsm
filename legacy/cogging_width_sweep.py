"""
FEA sweep of the magnet pitch (alpha_p = alpha_m / pole pitch) or of the slot
opening (kso = slot opening / slot pitch) for one design: no-load cogging
torque of PMSMSegmented (no glue wedge, tapered shoes) and the analytical B^2
harmonic.

    python cogging_width_sweep.py [b] [l] [R_o] [alpha|kso]

Output: results/cogging_width_sweep_<design>.csv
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

OUT = os.path.join('dataset_v2', 'cogging_sweep')
N_POS = 12                       # rotor positions over one cogging period


def _init(q):
    import femm
    wid = q.get()
    orig = femm.openfemm
    # PMSM.buildInFemm calls femm.openfemm() itself: force this worker's FEMM copy
    femm.openfemm = lambda *a, **k: orig(*a, femmpath=R.FEMM_WORKER_DIR.format(wid))
    femm.openfemm(1)


def run(args):
    import femm
    from pmsm_segmented import PMSMSegmented
    from generate_pinn_dataset import create_motor_from_params, DEFAULT_FIXED_PARAMS
    b, x, r_o, a_p, kso = args
    m = create_motor_from_params({'b': b, 'x': x, 'outer_radius': r_o}, DEFAULT_FIXED_PARAMS.copy())
    m.__class__ = PMSMSegmented
    m.glue_wedge = False
    m.coverage_override = a_p
    m.kso_override = kso
    m.build()
    if m.error:
        return {'alpha_p': a_p, 'kso': kso, 'error': m.error}
    fem = os.path.abspath(os.path.join(OUT, f'ap{m.spec.magnet.coverage:.4f}_kso{m.spec.stator.kso:.4f}.fem'))
    m.buildInFemm(femm_file=fem, current=0.0, copper_temp=70.0, create_mesh=True)
    femm.mi_close()
    femm.opendocument(fem)
    R._set_currents(femm, 0.0, 0.0, 0.0)
    period = 360.0 / math.lcm(m.spec.slots, 2 * m.spec.pp)   # cogging period [mech deg]
    t = [R._solve_at(femm, k * period / N_POS)[0] for k in range(N_POS)]
    femm.mi_close()
    F1 = 2 * abs(np.fft.rfft(t)[1]) / N_POS
    return {'alpha_p': m.spec.magnet.coverage, 'kso': m.spec.stator.kso, 'error': 0,
            'n_seg': m.spec.magnet.segments,
            't_m_mm': 1e3 * m.spec.magnet.thickness, 'T_an': m.req.torque,
            'cog_pp': max(t) - min(t), 'cog_T6': F1,
            'B2_harm': m._cogging_harmonic(m.geo)}


def main():
    b, x, r_o = (float(v) for v in sys.argv[1:4]) if len(sys.argv) > 3 else (0.66, 0.50, 0.06)
    var = sys.argv[4] if len(sys.argv) > 4 else 'alpha'
    tag = f'{var}_b{b:.2f}_l{x:.2f}_R{1000 * r_o:.0f}'
    global OUT
    OUT = os.path.join('dataset_v2', 'cogging_sweep_v3', tag)
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join('results', 'sweeps_v3'), exist_ok=True)
    if var == 'alpha':
        jobs = [(b, x, r_o, a, None) for a in np.round(np.arange(0.55, 0.851, 0.025), 4)]
    else:
        jobs = [(b, x, r_o, None, k) for k in np.round(np.arange(0.15, 0.401, 0.025), 4)]
    q = Manager().Queue()
    for w in range(4):
        q.put(w)
    with Pool(4, initializer=_init, initargs=(q,)) as p:
        res = pd.DataFrame(p.map(run, jobs, chunksize=1))
    R.subprocess.run(['pkill', '-f', r'femm42_w[0-9]+/bin/femm.exe'], check=False)
    res = res.sort_values(['alpha_p', 'kso'])
    res.insert(0, 'design', tag)
    res.to_csv(os.path.join('results', 'sweeps_v3', f'{tag}.csv'), index=False)
    pd.set_option('display.width', 200)
    print(res.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
