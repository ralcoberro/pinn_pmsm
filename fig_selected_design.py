"""
Figures of the FEA validation of the selected design (3-objective, R_o = 60 mm):
  (1) flux density |B| under load (rated current, MTPA position) with flux lines
  (2) efficiency map (torque vs speed), optionally with a quadratic (propeller/fan) load curve

    python fig_selected_design.py [tag] [--load-curve] [--resolve]      (default tag v3f_R60_3obj)

  --load-curve  draw the quadratic load curve and the design point on the efficiency map
                (off by default: the Engineering with Computers paper shows the efficiency only)
  --resolve     solve the FEA load case again even if model_load.ans exists

Efficiency map model:
  - torque constant k_t = T0_FEA / I_rated (FEA at rated current, id = 0)
  - copper losses 3/2 R_s I^2, core losses of the analytical model (~ f^1.6)
  - core losses (C_h w + C_e w^2) B^2 (PMSMSegmented.core_loss), magnet eddy
    losses from arfemm/lib/python/magnet_losses.py (~ w^2, armature part ~ I^2)
  - region 0..rated speed, 0..rated torque
  - quadratic load T = T_rated (n / n_rated)^2 (design point at rated speed), with --load-curve;
    the efficiency along it is printed in any case
"""
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/home/adari/arfemm/lib/python')
import paper_figures as pf
import regen_fea as R
from femm_utils import dq_to_abc
from femm_ans import read_femm_ans, plot_femm_ans
from analytical_v3 import motor_from_row

TAG = next((a for a in sys.argv[1:] if not a.startswith('--')), 'v3f_R60_3obj')
LOAD_CURVE = '--load-curve' in sys.argv
D = os.path.join('dataset_v2', 'new_model_test', TAG)
ANGLE0 = 2.50


def load_solution(iq):
    """Solve the model at rated current, MTPA position (theta_e = 0); returns the .ans path."""
    import femm
    src, fem = os.path.join(D, 'model.fem'), os.path.abspath(os.path.join(D, 'model_load.fem'))
    shutil.copy(src, fem)
    femm.openfemm(1, femmpath=R.FEMM_WORKER_DIR.format(int(os.environ.get('FEMM_WORKER', 0))))
    femm.opendocument(fem)
    R._set_currents(femm, *dq_to_abc(0.0, iq, 0.0))
    torque, _ = R._solve_at(femm, ANGLE0)
    femm.mi_close()
    femm.closefemm()
    print(f'load solution: torque {torque:.3f} Nm')
    return fem.replace('.fem', '.ans')


def fig_flux(ans, sector_deg=60):
    Rr = read_femm_ans(ans)
    fig, ax = plt.subplots(figsize=(pf.COL_W, 2.9))
    plot_femm_ans(Rr, ax=ax, cmap='turbo', vmax=2.0, flux_lines=14, copies=2,
                  sector_deg=sector_deg, cbar_label='$|B|$ (T)')
    print(f'|B|: 99th percentile of nodal values {np.percentile(Rr["Bmag_node"], 99):.2f} T, '
          f'max element {Rr["Bmag"].max():.2f} T')
    pf.save(fig, f'flux_load_{TAG}.pdf')


def flux_zones(ans, m):
    """95th percentile of |B| in the rotor back iron, stator yoke, tooth bodies and shoe tips."""
    A = read_femm_ans(ans)
    s, mm = m.spec, 1e3
    R_o, R_s, t_bi = s.outerRadius * mm, s.stator.outerRadius * mm, s.backiron.thickness * mm
    R_i, yoke = (1 - s.x) * s.outerRadius * mm, s.stator.yoke * mm
    t_hh, w_t = s.stator.hh.thickness * mm, s.stator.tooth * mm
    c = A['centroid']
    rr, B = np.hypot(c[:, 0], c[:, 1]), A['Bmag']
    th = np.degrees(np.arctan2(c[:, 1], c[:, 0])) % 20                # slot pitch 20 deg
    half = np.degrees(np.arcsin(np.clip(w_t / 2 / rr, 0, 1)))
    in_tooth = (th < 0.8 * half) | (th > 20 - 0.8 * half)
    zones = {'rotor back iron': (rr > R_o - t_bi + 0.2) & (rr < R_o - 0.2),
             'stator yoke': (rr > R_i + 0.2) & (rr < R_i + yoke - 0.2),
             'teeth': (rr > R_i + yoke + 1) & (rr < R_s - t_hh - 1) & in_tooth,
             'shoe tips': (rr > R_s - t_hh / 2) & (rr < R_s - 0.05) & ~in_tooth}
    for k, z in zones.items():
        print(f'|B| {k:16s} median {np.median(B[z]):.2f}  p95 {np.percentile(B[z], 95):.2f}  '
              f'max {B[z].max():.2f} T')


def fig_efficiency(row, res, load_curve=False):
    from magnet_losses import magnet_eddy_loss
    m = motor_from_row(row)
    s, p = m.spec, m.perf
    I_r, T_r = res['phase_current_fea'], res['T0_fea']
    kt = T_r / I_r                                   # Nm per A (peak), from FEA
    n_r = m.req.rotationSpeed
    Rs = p.phaseRes
    _, P_slot, P_arm = magnet_eddy_loss(m, n_r, I_r, detail=True)

    def losses(n, T):
        I = T / kt
        cu = 1.5 * Rs * I ** 2
        core, _, _ = m.core_loss(n)
        mag = (n / n_r) ** 2 * (P_slot + P_arm * (I / I_r) ** 2)   # eddy losses ~ w^2 (and I^2)
        return cu, core, mag

    n = np.linspace(30, n_r, 240)
    T = np.linspace(0.01 * T_r, T_r, 200)
    NN, TT = np.meshgrid(n, T)
    P = TT * 2 * np.pi * NN / 60
    cu, core, mag = losses(NN, TT)
    eta = P / (P + cu + core + mag)
    cu_r, core_r, mag_r = losses(n_r, T_r)
    P_r = T_r * 2 * np.pi * n_r / 60
    print(f'efficiency map: k_t {kt:.4f} Nm/A, R_s {Rs * 1e3:.2f} mOhm; rated losses: copper {cu_r:.1f} W, '
          f'core {float(core_r):.1f} W, magnets {mag_r:.2f} W; eta(rated) {100 * P_r / (P_r + cu_r + core_r + mag_r):.2f}%, '
          f'max eta {100 * np.nanmax(eta):.2f}%')
    for fr in (0.5, 0.7, 0.85, 1.0):
        nn, tt = fr * n_r, T_r * fr ** 2
        a, b_, c_ = losses(nn, tt)
        pp = tt * 2 * np.pi * nn / 60
        print(f'   load curve {fr:.2f} n_r: eta {100 * pp / (pp + a + float(b_) + c_):.2f}%')

    fig, ax = plt.subplots(figsize=(pf.COL_W, 2.6))
    levels = [70, 80, 85, 88, 90, 91, 92, 93, 94]
    bounds = [50] + levels + [95]
    # blue (low) to red (high), one distinct color per band of the non-uniform scale
    cmap = plt.get_cmap('RdYlBu_r', len(bounds))
    norm = matplotlib.colors.BoundaryNorm(bounds, cmap.N, extend='min')
    cf = ax.contourf(NN, TT, 100 * eta, levels=bounds, cmap=cmap, norm=norm, extend='min')
    cs = ax.contour(NN, TT, 100 * eta, levels=levels, colors='k', linewidths=0.4)
    ax.clabel(cs, fmt='%g', fontsize=6)
    cb = fig.colorbar(cf, ax=ax, ticks=levels, spacing='uniform')
    cb.set_label('Efficiency (%)')
    if load_curve:
        n_p = np.linspace(0, n_r, 100)
        ax.plot(n_p, T_r * (n_p / n_r) ** 2, color='k', lw=1.6, ls='--', label='Quadratic load')
        ax.plot(n_r, T_r, marker='o', mfc='white', mec='k', ms=5, ls='none', clip_on=False, label='Design point')
    ax.set_xlabel('Speed (rpm)')
    ax.set_ylabel('Torque (Nm)')
    ax.set_xlim(0, n_r)
    ax.set_ylim(0, T_r)
    ax.grid(False)
    if load_curve:
        fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc='lower center',
                   bbox_to_anchor=(0.45, 0.97), ncol=2, fontsize=6.5)
    pf.save(fig, f'efficiency_map_{TAG}.pdf')


def main():
    from selected_design import design_from_tag
    row, m = design_from_tag(TAG)
    j = json.load(open(os.path.join(D, 'result.json')))
    res = {'T0_fea': j['h0_amp'], 'phase_current_fea': m.perf.iabc}
    ans = os.path.abspath(os.path.join(D, 'model_load.ans'))
    if not os.path.isfile(ans) or '--resolve' in sys.argv:
        ans = load_solution(m.perf.iabc)
    fig_flux(ans)
    flux_zones(ans, m)
    fig_efficiency(row, res, load_curve=LOAD_CURVE)


if __name__ == '__main__':
    main()
