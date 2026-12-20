"""
Analytical quantities for dataset_v3 (PMSMSegmented): rebuild the analytical
model of a design and estimate its cogging torque with the energy method,
using the air-gap flux density profile of the segmented magnets and the
conformal-mapping relative permeance of the actual slot opening.
"""
import sys
from math import pi

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/adari/arfemm/lib/python')
sys.path.insert(0, '/home/adari/arfemm/lib/examples')
sys.path.insert(0, '/home/adari/dolomites-python')

from femm_utils import conformal_beta

MU0 = 4e-7 * pi


def motor_from_row(row):
    """Rebuild the PMSMSegmented analytical model of a designs.csv row."""
    from pmsm_segmented import PMSMSegmented
    from generate_pinn_dataset import create_motor_from_params, DEFAULT_FIXED_PARAMS
    m = create_motor_from_params({'b': float(row['b']), 'x': float(row['x']),
                                  'outer_radius': float(row['outer_radius'])},
                                 DEFAULT_FIXED_PARAMS.copy())
    m.__class__ = PMSMSegmented
    m.glue_wedge = False
    m.coverage_override = float(row['alpha_p'])
    m.kso_override = float(row['kso'])
    m.build()
    return m


def cogging_segmented(m, n_alpha: int = 64, n_per_pole_pair: int = 1024) -> float:
    """
    Amplitude [N m] of the fundamental cogging component (energy method):
    W(alpha) = L R_s t_g / (2 mu0) * int (B_m(theta - alpha) * lambda(theta))^2 dtheta
    with B_m the segmented-magnet profile of the analytical model and lambda the
    conformal-mapping relative permeance of a slot opening of the actual width.
    The integral is evaluated over one symmetry sector (2 pi / GCD(Q, 2p)) and
    multiplied by the number of sectors. The fundamental of T = -dW/dalpha is
    taken from the FFT of W over one cogging period (|T_1| = N_L |W_1|), which
    avoids the error of a numerical derivative; W contains strong higher
    harmonics when the fundamental nearly cancels.
    """
    spec, geo = m.spec, m.geo
    Q, p = spec.slots, spec.pp
    R_s, t_g = geo['R_s'], spec.airgap.thickness
    g_eff = t_g + geo['t_m'] / spec.magnet.ur
    n_l = np.lcm(Q, 2 * p)
    n_sec = int(np.gcd(Q, 2 * p))
    sector = 2 * pi / n_sec

    # magnet field over one sector, resampled from the pole-pair profile
    th_pp, B_pp = geo['theta'], geo['B']                      # one pole pair from -tau/2
    n_th = n_per_pole_pair * p // n_sec
    theta = np.linspace(0, sector, n_th, endpoint=False)
    period_pp = 2 * pi / p
    B_of = lambda th: np.interp((th - th_pp[0]) % period_pp + th_pp[0], th_pp, B_pp,
                                period=period_pp)

    # conformal-mapping permeance; slot centres half a slot pitch from the teeth
    b_o = spec.stator.slotOpening
    beta = conformal_beta(b_o, g_eff, t_g / 2)
    th_o = b_o / R_s
    loc = theta % (2 * pi / Q) - pi / Q
    lam = np.ones_like(theta)
    msk = np.abs(loc) <= 0.8 * th_o
    lam[msk] = 1 - beta - beta * np.cos(pi * loc[msk] / (0.8 * th_o))

    alphas = np.linspace(0, 2 * pi / n_l, n_alpha, endpoint=False)
    W = np.array([np.sum((B_of(theta - a) * lam) ** 2) for a in alphas])
    W *= n_sec * spec.stator.length * R_s * t_g / (2 * MU0) * (sector / n_th)
    return float(n_l * 2 * abs(np.fft.rfft(W)[1]) / n_alpha)


def add_analytical_columns(designs: pd.DataFrame) -> pd.DataFrame:
    """Columns cogging_seg (cogging estimate) and b2_harm (N_L harmonic of B^2)."""
    cog, h = [], []
    for _, row in designs.iterrows():
        m = motor_from_row(row)
        cog.append(cogging_segmented(m) if m.error == 0 else np.nan)
        h.append(m._cogging_harmonic(m.geo) if m.error == 0 else np.nan)
    out = designs.copy()
    out['cogging_seg'], out['b2_harm'] = cog, h
    return out
