"""
Build one design with PMSMSegmented (side-by-side winding, segmented flat
magnets, tapered pole shoes), save pictures of the geometry and run the full
FEA (angle search, load and no-load sweeps) with regen_fea.evaluate_design.

    python test_new_model.py b l R_o [alpha_p] [kso] [tag]

Output in dataset_v2/new_model_test/<tag>/: model .fem, geometry .png,
waveforms .csv and result.json.
"""
import json
import os
import sys

sys.path.insert(0, '/home/adari/arfemm/lib/python')
sys.path.insert(0, '/home/adari/arfemm/lib/examples')
sys.path.insert(0, '/home/adari/dolomites-python')

import femm
import regen_fea as R
from pmsm_segmented import PMSMSegmented
from generate_pinn_dataset import create_motor_from_params, DEFAULT_FIXED_PARAMS

WORKER = int(os.environ.get('FEMM_WORKER', 0))


def use_worker_femm(wid):
    """PMSM.buildInFemm calls femm.openfemm() itself: force the worker's FEMM copy."""
    orig = femm.openfemm
    femm.openfemm = lambda *a, **k: orig(*a, femmpath=R.FEMM_WORKER_DIR.format(wid))


def main():
    b, x, r_o = map(float, sys.argv[1:4])
    a_p = float(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != '-' else None
    kso = float(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] != '-' else None
    tag = sys.argv[6] if len(sys.argv) > 6 else f'b{b}_l{x}_R{int(1000 * r_o)}'
    out = os.path.abspath(os.path.join('dataset_v2', 'new_model_test', tag))
    os.makedirs(out, exist_ok=True)
    R.DESIGNS_DIR = R.WAVEFORM_DIR = out

    m = create_motor_from_params({'b': b, 'x': x, 'outer_radius': r_o}, DEFAULT_FIXED_PARAMS.copy())
    m.__class__ = PMSMSegmented
    m.glue_wedge = False
    m.coverage_override = a_p
    m.kso_override = kso
    m.build()
    if m.error:
        print('design error', m.error)
        return
    use_worker_femm(WORKER)
    fem = os.path.join(out, 'model.fem')
    m.buildInFemm(femm_file=fem, current=0.0, copper_temp=70.0, create_mesh=True)
    r = m.spec.outerRadius * 1000
    femm.mi_zoom(0, -1, r * 1.02, r * 0.56)
    femm.mi_savebitmap(os.path.join(out, 'geometry.bmp'))
    femm.mi_zoom(r * 0.72, 0, r * 1.0, r * 0.28)
    femm.mi_savebitmap(os.path.join(out, 'geometry_zoom.bmp'))
    femm.mi_close()
    res = R.evaluate_design({'sample_id': 0, 'pp': m.spec.pp, 'phase_current': m.perf.iabc,
                             'fem_file': 'model.fem'})
    femm.closefemm()
    res.update({'T_an': m.req.torque, 'alpha_p': m.spec.magnet.coverage, 'kso': m.spec.stator.kso,
                'mass': m.spec.totalMass, 'eta_an': m.perf.efficiency, 'coil_area': m.spec.coil.area,
                't_hh_root': m.spec.stator.hh.thickness, 'losses': m.perf.totalLosses,
                'speed_rpm': m.req.rotationSpeed})
    json.dump({k: float(v) for k, v in res.items()}, open(os.path.join(out, 'result.json'), 'w'), indent=1)
    print({k: round(float(res[k]), 4) for k in ('T_an', 'h0_amp', 'h2_amp', 'h6_amp', 'c6_amp',
                                                'ripple_pp', 'fea_seconds')})


if __name__ == '__main__':
    main()
