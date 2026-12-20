"""
Section VIII: FEA validation of the designs selected in pareto_surrogate.py.

Builds the FEMM model of each design in results/selected_designs.csv and
evaluates it with the same procedure as the dataset (regen_fea.evaluate_design).

    python validate_fea.py

Output: dataset_v2/validation/{sel2,sel3}.fem, .csv waveforms and
results/validation_fea.csv (FEA vs surrogate vs analytical).
"""
import os
import sys
from multiprocessing import Pool, Manager

import numpy as np
import pandas as pd

import regen_fea as R

sys.path.insert(0, '/home/adari/arfemm/lib/python')
sys.path.insert(0, '/home/adari/arfemm/lib/examples')
sys.path.insert(0, '/home/adari/dolomites-python')

VAL_DIR = os.path.join(R.OUT_DIR, 'validation')
# evaluate_design reads the model from DESIGNS_DIR and writes the waveform
# to WAVEFORM_DIR; point both to the validation folder (inherited by fork).
R.DESIGNS_DIR = VAL_DIR
R.WAVEFORM_DIR = VAL_DIR


def build(tag, b, x, r_o):
    import femm
    from generate_pinn_dataset import create_motor_from_params, DEFAULT_FIXED_PARAMS
    m = create_motor_from_params({'b': b, 'x': x, 'outer_radius': r_o},
                                 DEFAULT_FIXED_PARAMS.copy())
    m.build()
    assert m.error == 0, f'{tag}: infeasible design'
    fem = os.path.join(VAL_DIR, f'{tag}.fem')
    femm.openfemm(1)
    m.buildInFemm(femm_file=fem, current=0.0, copper_temp=70.0, create_mesh=True)
    femm.closefemm()
    return {'sample_id': 0, 'pp': m.spec.pp, 'phase_current': m.perf.iabc,
            'fem_file': f'{tag}.fem', 'total_mass': m.spec.totalMass,
            'total_losses': m.perf.totalLosses, 'rotation_speed': m.req.rotationSpeed}


def main():
    # python validate_fea.py                      -> 2D selections at R_o = 60 mm
    # python validate_fea.py 3d                   -> 3D selections (l, b, R_o)
    os.makedirs(VAL_DIR, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == '3d':
        sel = pd.read_csv(os.path.join('results', 'selected_designs_3d.csv')).iloc[1:]
        tags, out_csv = ['sel3d_eq', 'sel3d_minrip'], 'validation_fea_3d.csv'
    else:
        sel = pd.read_csv(os.path.join('results', 'selected_designs.csv'))
        sel['outer_radius'] = 0.06
        tags, out_csv = ['sel2', 'sel3'], 'validation_fea.csv'
    rows = [build(t, r.b, r.x, r.outer_radius) for t, r in zip(tags, sel.itertuples())]

    q = Manager().Queue()
    for w in range(len(rows)):
        q.put(w)
    with Pool(len(rows), initializer=R._worker_init, initargs=(q,)) as p:
        fea = p.map(R.evaluate_design, rows)
    R.subprocess.run(['pkill', '-f', r'femm42_w[0-9]+/bin/femm.exe'], check=False)

    out = []
    for t, s, row, f in zip(tags, sel.itertuples(), rows, fea):
        w = row['rotation_speed'] * 2 * np.pi / 60
        P = f['h0_amp'] * w
        out.append({
            'design': t, 'R_o': s.outer_radius, 'b': s.b, 'x': s.x,
            'T0_an': s.torque, 'T0_sur': s.T0_s, 'T0_fea': f['h0_amp'],
            'T6_sur': s.T6_s, 'T6_fea': f['h6_amp'], 'cog6_fea': f['c6_amp'],
            'T2_sur': s.T2_s, 'T2_fea': f['h2_amp'],
            'ripple_sur': s.ripple_s, 'ripple_fea': f['ripple_pp'],
            'Tspec_an': s.Tspec_an, 'Tspec_sur': s.Tspec_s, 'Tspec_fea': f['h0_amp'] / row['total_mass'],
            'eta_an': s.eta_an, 'eta_sur': s.eta_s, 'eta_fea': P / (P + row['total_losses']),
            'mass': row['total_mass'], 'phase_current': row['phase_current'],
            'angle': f['iq_angle_optimo'],
        })
    out = pd.DataFrame(out)
    out.to_csv(os.path.join('results', out_csv), index=False)
    pd.set_option('display.width', 200)
    print(out.T.to_string())


if __name__ == '__main__':
    main()
