"""
Design-space compression study, sampling part (no FEA).

The (l, b) parametrization (with R_o, alpha_p, k_so) builds every design with the sizing rules of
the parametric model: the rotor back iron, the teeth, the stator yoke and the pole-shoe roots carry
the magnet flux at B_hmax. A conventional parametrization samples the geometric dimensions
independently. This script samples such a raw space by LHS, in the bounding box of the 622 designs
of dataset_v3, and checks each design with the same model (segmented-magnet air-gap field, slot
geometry, flux sizing rules):

  geometry   magnets fit, slot length and slot-bottom width above the minimum, valid shoe/slot
  PC         permeance coefficient t_m / t_g in [1.5, 5] (as the dataset filter)
  no sat.    flux density <= (1 + TOL) B_hmax in back iron, teeth, yoke and shoe roots
  balanced   additionally >= LO B_hmax in back iron, teeth and yoke (iron not oversized)

Two raw spaces: absolute dimensions, and dimensions normalized by the natural scales (PC = t_m/t_g,
t_bi/R_o, and w_t, t_sy, t_hh over the slot pitch at R_o), which is the more favourable one.

    python compression_study_v3.py [n]      -> results/v3/compression_sampling.txt
"""
import io
import os
import sys
import warnings
from contextlib import redirect_stdout
from math import pi, sin
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import qmc

import paper_experiments_v3 as E
import regen_fea_v3 as R

TOL, LO = 0.05, 0.80
OUT = os.path.join(E.RES, 'compression_sampling.txt')
_M = None


def _motor():
    global _M
    if _M is None:
        _M = R.make_motor(0.65, 0.5, 0.06, 0.7, 0.3)        # constants and field model only
    return _M


def check(Ro, l, tm, tbi, wt, tsy, thh, ap, kso):
    """Checks of one raw design; returns dict of booleans and the iron flux ratios."""
    from pmsm_segmented import slot_geometry
    m = _motor()
    spec, req = m.spec, m.req
    tg, Q, p, bh = spec.airgap.thickness, spec.slots, spec.pp, m.const.bh
    t_tip, r_f = m.hh_tip_thickness, m.hh_fillet_radius
    out = {'geometry': False, 'pc': False, 'nosat': False, 'balanced': False}
    am = ap * pi / p
    if tm < req.min_magnet_thickness or tbi <= 0:
        return out
    lay = m._segment_layout(Ro - tbi, tm, am)
    if lay is None:
        return out
    Rs = lay['d_i'] - tg
    th, B = m._profile(lay, Rs, tm)
    beff = 2 * np.mean(B * np.cos(p * th)) / bh                 # b of this design
    wm = 2 * lay['d_i'] * sin(am / 2)
    so = 2 * pi * Rs / Q * kso
    whh = 2 * pi * ((Rs + tg / 2) / Q - tg / 2) - so
    wshoe = 2 * pi * Rs / Q - so
    ls = l * Ro - ((Ro - Rs) + thh + tsy)
    ok = ls >= req.min_tooth_len and thh > t_tip and wshoe > wt
    if ok:
        ok = bool(slot_geometry(Rs, Q, so, wt, thh, t_tip, r_f, ls)['valid'])
        ok = ok and (2 * pi * (Rs - thh - ls) / Q - wt) >= req.min_slot_bottom_len
    out['geometry'] = ok
    if not ok:
        return out
    out['pc'] = 1.5 <= tm / tg <= 5.0
    r = {'bi': beff * (Ro - 2 * tm) * sin(am / 2) / tbi,
         't': beff * min(whh, wm) / wt,
         'sy': beff * min(whh, wm) / (2 * tsy),
         'hh': beff * (wshoe - wt) / 2 / thh}
    out['nosat'] = out['pc'] and max(r.values()) <= 1 + TOL
    out['balanced'] = out['nosat'] and min(r['bi'], r['t'], r['sy']) >= LO
    out.update({f'r_{k}': v for k, v in r.items()})
    return out


def _check_row(v):
    warnings.filterwarnings('ignore')
    return check(*v)


def raw_table(df):
    """Raw variables of the dataset designs, absolute and normalized."""
    tau0 = 2 * pi * df.outer_radius / 18
    raw = pd.DataFrame({'Ro': df.outer_radius, 'l': df.x, 'tm': df.magnet_thickness,
                        'tbi': df.backiron_thickness, 'wt': df.tooth_width, 'tsy': df.yoke_thickness,
                        'thh': df.t_hh_root, 'ap': df.alpha_p, 'kso': df.kso})
    norm = pd.DataFrame({'Ro': raw.Ro, 'l': raw.l, 'pc': raw.tm / 0.8e-3, 'tbi_Ro': raw.tbi / raw.Ro,
                         'wt_tau': raw.wt / tau0, 'tsy_tau': raw.tsy / tau0, 'thh_tau': raw.thh / tau0,
                         'ap': raw.ap, 'kso': raw.kso})
    return raw, norm


def from_norm(N):
    tau0 = 2 * pi * N[:, 0] / 18
    return np.c_[N[:, 0], N[:, 1], N[:, 2] * 0.8e-3, N[:, 3] * N[:, 0], N[:, 4] * tau0,
                 N[:, 5] * tau0, N[:, 6] * tau0, N[:, 7], N[:, 8]]


def sample(box, n, seed):
    lo, hi = box.min().values, box.max().values
    return qmc.scale(qmc.LatinHypercube(d=len(lo), seed=seed).random(n), lo, hi)


def summary(name, res, n):
    r = pd.DataFrame(res)
    s = {k: 100 * r[k].mean() for k in ('geometry', 'pc', 'nosat', 'balanced')}
    print(f'{name:34s} n={n:6d}  geometry {s["geometry"]:5.1f}%  +PC {s["pc"]:5.1f}%  '
          f'+no saturation {s["nosat"]:5.1f}%  +balanced {s["balanced"]:5.2f}%')
    return r


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    df = E.load_v3()
    raw, norm = raw_table(df)
    buf = io.StringIO()
    with redirect_stdout(buf), Pool(14) as pool:
        print(f'Iron flux ratio limits: no saturation <= {1 + TOL:.2f} B_hmax, balanced >= {LO:.2f} '
              f'B_hmax (back iron, teeth, yoke)')
        print('\nChecker on the 622 dataset designs (built with the (l, b) rules):')
        r0 = summary('(l,b) dataset designs', pool.map(_check_row, raw.values), len(raw))
        print('   flux ratios: ' + ', '.join(f'{k} {r0[k].min():.3f}-{r0[k].max():.3f}'
                                             for k in ('r_bi', 'r_t', 'r_sy', 'r_hh')))
        print('\n(l, b) parametrization, LHS of 1160 designs (regen_fea_v3): 622 valid (53.6%): '
              '50 geometrically infeasible (4.3%), 488 with PC < 1.5 (42.1%); all valid designs '
              'are balanced by construction')
        print(f'\nRaw spaces, LHS in the bounding box of the 622 designs (9 variables):')
        res = {}
        for name, box, conv in (('absolute dimensions', raw, lambda X: X),
                                ('normalized dimensions', norm, from_norm)):
            X = conv(sample(box, n, seed=1))
            res[name] = summary(name, pool.map(_check_row, X, chunksize=200), n)
        b = res['normalized dimensions'].balanced.mean()
        print(f'\nWith normalized dimensions, {1 / max(b, 1e-9):.0f} raw samples are needed per '
              f'balanced design (vs 1.9 per valid design in the (l, b) space).')
    print(buf.getvalue())
    open(OUT, 'w').write(buf.getvalue())
    print(f'-> {OUT}')


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    main()
