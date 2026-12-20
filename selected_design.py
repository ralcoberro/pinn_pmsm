"""
Design variables of a validated design from the tag of its FEA directory
(dataset_v2/new_model_test/<prefix>_<selection>): prefixes v3*, selections of the NN surrogate
(results/v3/selected_designs_v3.csv); gp12, selections of the final GP surrogate
(results/v3/gp/selected_designs.csv). The analytical torque stored by test_new_model.py in
result.json is checked against the design, so a stale selection file raises an error.
"""
import json
import os

import pandas as pd

KEYS = {'R60_3obj': 'R_o=60mm: 3-obj', 'R60_2obj': 'R_o=60mm: 2-obj analytical',
        'R60_minrip': 'R_o=60mm: min ripple', 'free_3obj': 'free R_o: 3-obj',
        'free_2obj': 'free R_o: 2-obj analytical', 'free_minrip': 'free R_o: min ripple'}
SEL = {'gp12': os.path.join('results', 'v3', 'gp', 'selected_designs.csv')}
SEL_NN = os.path.join('results', 'v3', 'selected_designs_v3.csv')


def design_from_tag(tag):
    """Returns (row of design variables, motor) for the FEA directory <tag>."""
    from analytical_v3 import motor_from_row
    prefix, name = tag.split('_', 1)
    sel = pd.read_csv(SEL.get(prefix, SEL_NN))
    r = sel[sel.selection == KEYS[name]].iloc[0]
    row = {'b': r.b, 'x': r.x, 'outer_radius': r.outer_radius, 'alpha_p': r.alpha_p, 'kso': r.kso}
    m = motor_from_row(row)
    f = os.path.join('dataset_v2', 'new_model_test', tag, 'result.json')
    if os.path.isfile(f):
        t_an = json.load(open(f))['T_an']
        assert abs(t_an - m.req.torque) < 1e-3, f'{tag}: the selection file does not match the FEA design'
    return row, m
