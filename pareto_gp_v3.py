"""
Multi-objective design with the final GP surrogate (same candidates, objectives and selection as
pareto5d.py, which does it with the NN ensemble), and FEA validation of the selected designs.

    python pareto_gp_v3.py [variant]   1. fit the GP surrogate on all dataset_v3 designs
                                          (default variant GP-res-in-h12) -> model/surrogate_gp_v3.pkl
                                       2. evaluate the Sobol candidates of pareto5d.py (run it first)
                                       3. Pareto sets and selections -> results/v3/gp/
                                       4. write results/v3/gp/run_fea.sh: FEA of the selections not
                                          evaluated before, FEA magnet losses and figures of the
                                          3-objective design at R_o = 60 mm, validation table
    bash results/v3/gp/run_fea.sh      (about 15 min with six FEMM workers)
    python pareto_gp_v3.py validate    validation table -> results/v3/gp/validation_fea.csv
"""
import io
import json
import os
import pickle
import sys
import warnings
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

import paper_experiments_v3 as E
import pareto5d as P
from gp_baseline_v3 import GPSurrogate

RES = os.path.join(E.RES, 'gp')
MODEL = os.path.join('model', 'surrogate_gp_v3.pkl')
FEA_DIR = os.path.join('dataset_v2', 'new_model_test')
TAGS = ['R60_2obj', 'R60_3obj', 'R60_minrip', 'free_2obj', 'free_3obj', 'free_minrip']
# FEA already computed for the selections of the NN surrogate (pareto5d.py)
NN_FEA = {'R60_2obj': 'v3g', 'R60_3obj': 'v3g', 'free_2obj': 'v3g',
          'R60_minrip': 'v3f', 'free_3obj': 'v3f', 'free_minrip': 'v3f'}
VARS = ['b', 'x', 'outer_radius', 'alpha_p', 'kso']
PREFIX = 'gp12'           # FEA directories of new selections (gp6_*: selections of GP-res-in, T0 + T6)
ANALYTICAL = VARS + ['phase_current', 'torque', 'mass', 'losses', 'eta_an', 'pc', 'wm', 'cogging_seg']


def load_final():
    return pickle.load(open(MODEL, 'rb'))


def evaluate(model, c):
    c = P.evaluate(model, c)
    p = model.predict_all(c)
    c['T0_std'] = p['T0_std']
    if 12 in p:
        c['T12_s'] = np.abs(p[12])
    return c


def fea_dirs(sel):
    """FEA directory of each selection: reuse the FEA of an identical NN selection, else gp12_<tag>."""
    nn = pd.read_csv(os.path.join(E.RES, 'selected_designs_v3.csv'))
    out = {}
    for t, r in zip(TAGS, sel.itertuples()):
        same = [u for u, q in zip(TAGS, nn.itertuples())
                if np.allclose([getattr(q, v) for v in VARS], [getattr(r, v) for v in VARS])]
        out[t] = f'{NN_FEA[same[0]]}_{same[0]}' if same else f'{PREFIX}_{t}'
    return out


def write_fea_script(dirs, sel):
    lines = ['#!/bin/bash', '# FEA of the GP selections (written by pareto_gp_v3.py)',
             'cd /home/adari/doctorado/pinn_pmsm']
    w = 0
    for t, r in zip(TAGS, sel.itertuples()):
        d = dirs[t]
        if os.path.isfile(os.path.join(FEA_DIR, d, 'result.json')):
            continue
        lines.append(f'FEMM_WORKER={w} nice -n 10 .venv/bin/python -u test_new_model.py {r.b:.6f} {r.x:.6f} '
                     f'{r.outer_radius:.6f} {r.alpha_p:.6f} {r.kso:.6f} {d} > {FEA_DIR}/{d}.log 2>&1 &')
        w += 1
    lines += ['wait', 'pkill -x femm.exe']
    w = 0
    for t in ('R60_3obj', 'R60_2obj'):                  # FEA magnet losses at R_o = 60 mm
        d = dirs[t]
        if not os.path.isfile(os.path.join(FEA_DIR, d, 'magnet_loss', 'result.json')):
            lines.append(f'FEMM_WORKER={w} nice -n 10 .venv/bin/python -u magnet_loss_fea.py {d} 72 '
                         f'> {RES}/magnet_fea_{t}.log 2>&1 &')
            w += 1
    lines += ['wait', 'pkill -x femm.exe',
              f'FEMM_WORKER=0 nice -n 10 .venv/bin/python -u fig_selected_design.py {dirs["R60_3obj"]} '
              f'> {RES}/fig_selected_design.log 2>&1',
              'pkill -x femm.exe',
              '.venv/bin/python pareto_gp_v3.py validate', '']
    f = os.path.join(RES, 'run_fea.sh')
    open(f, 'w').write('\n'.join(lines))
    print(f'-> {f}')


def pareto(variant):
    os.makedirs(RES, exist_ok=True)
    df = E.load_v3()
    model = GPSurrogate(df, variant, seed=0, restarts=5)
    pickle.dump(model, open(MODEL, 'wb'))
    for g, name in zip(model.gps, ('c0 / T0', 'T6 cos', 'T6 sin', 'T12 cos', 'T12 sin')):
        print(f'{variant} {name}: {g.gp.kernel_}')
    buf, out = io.StringIO(), []
    for tag, f in (('R_o=60mm', 'candidates_R60.csv'), ('free R_o', 'candidates_all.csv')):
        c_nn = pd.read_csv(os.path.join(E.RES, f))
        c = evaluate(model, c_nn[ANALYTICAL].copy())
        c['T0_nn'], c['ripple_nn'] = c_nn.T0_s, c_nn.ripple_s
        with redirect_stdout(buf):
            c = P.report(c, tag, out)
            out[-1]['T0_std'] = c.loc[out[-1].index, 'T0_std'].values
            f_ = c[c.pareto]
            print(f'GP vs NN on the {len(c)} candidates: |T0 diff| median '
                  f'{100 * np.median(np.abs(c.T0_s / c.T0_nn - 1)):.2f}%, '
                  f'ripple diff median {100 * np.median(np.abs(c.ripple_s - c.ripple_nn)):.2f} p.p.; '
                  f'T0 std/T0 on the Pareto set: median {100 * np.median(f_.T0_std / f_.T0_s):.2f}%, '
                  f'max {100 * np.max(f_.T0_std / f_.T0_s):.2f}%')
        c.to_csv(os.path.join(RES, f), index=False)
    sel = pd.concat(out)
    sel.to_csv(os.path.join(RES, 'selected_designs.csv'), index=False)
    print(buf.getvalue())
    open(os.path.join(RES, 'pareto_numbers.txt'), 'w').write(buf.getvalue())
    dirs = fea_dirs(sel)
    print('FEA directories:', dirs)
    write_fea_script(dirs, sel)


def validate():
    from analytical_v3 import motor_from_row
    model = load_final()
    sel = pd.read_csv(os.path.join(RES, 'selected_designs.csv'))
    dirs = fea_dirs(sel)
    ref = evaluate(model, pd.DataFrame([P._analytical([0.66, 0.50, 0.06, 0.6867, 0.25])])).iloc[0]

    def row(name, r, d):
        j = json.load(open(os.path.join(FEA_DIR, d, 'result.json')))
        m = motor_from_row({v: r[v] for v in VARS})
        assert abs(j['T_an'] - m.req.torque) < 1e-3, f'{d} is not the FEA of design {name}'
        p = j['h0_amp'] * 2 * np.pi * 3000 / 60
        g = r.get
        return {'design': name, 'fea_dir': d, 'R_o': g('outer_radius'), 'b': g('b'), 'l': g('x'),
                'alpha_p': g('alpha_p'), 'kso': g('kso'), 'T_an': g('torque'), 'T0_sur': g('T0_s'),
                'T0_std': g('T0_std'), 'T0_fea': j['h0_amp'], 'T6_sur': g('T6_s'), 'T6_fea': j['h6_amp'],
                'ripple_sur': 100 * g('ripple_s'), 'ripple_fea': 100 * j['ripple_pp'],
                'Tspec_sur': g('Tspec_s'), 'Tspec_fea': j['h0_amp'] / m.spec.totalMass,
                'eta_sur': 100 * g('eta_s'), 'eta_fea': 100 * p / (p + m.perf.totalLosses),
                'mass': m.spec.totalMass, 'P_cu': m.perf.windingLosses, 'P_core': m.perf.coreLosses,
                'P_mag': m.perf.magnetLosses}

    rows = [row('reference', ref, 'icecet')]
    rows += [row(t, r, dirs[t]) for t, (_, r) in zip(TAGS, sel.iterrows())]
    v = pd.DataFrame(rows).set_index('design')
    v.to_csv(os.path.join(RES, 'validation_fea.csv'))
    pd.set_option('display.width', 220)
    print(v.drop(columns='fea_dir').T.round(3).to_string())
    for t in ('R60_3obj', 'R60_2obj'):
        f = os.path.join(FEA_DIR, dirs[t], 'magnet_loss', 'result.json')
        if os.path.isfile(f):
            print(t, 'FEA magnet losses:', json.load(open(f)))


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    arg = sys.argv[1] if len(sys.argv) > 1 else 'GP-res-in-h12'
    validate() if arg == 'validate' else pareto(arg)
