"""
Experiment 3 of the design-space compression study: does sampling the compressed (b, l, R_o,
alpha_p, k_so) space save FEA samples with respect to sampling the raw geometric dimensions?

A conventional parametrization samples the nine quantities R_o, l, t_m, t_bi, w_t, t_sy, t_hh,
alpha_p, k_so independently. PMSMRaw builds the same machine model as PMSMSegmented (segmented flat
magnets, tapered pole shoes, side-by-side winding) from those dimensions, instead of deriving them
from b with the flux sizing rules. The raw designs are sampled by LHS in the normalized bounding box
of the 622 designs of dataset_v3 (as in compression_study_v3.py) and filtered as a designer without
the (l, b) plane would do analytically: feasible geometry, permeance coefficient in [1.5, 5] and no
iron part above 1.05 B_hmax. They are evaluated by FEA with the procedure of dataset_v3.

Surrogates trained on n raw designs and on n (l, b) designs are compared on the same test designs:
the 15 test folds of dataset_v3 (5-fold CV x 3, as paper_experiments_v3.py), i.e. balanced designs,
where the optimum lies. Both use the same raw-dimension inputs (plus the physics quantities in the
-in-res variants), so only the sampling domain differs.

    python raw_space_v3.py designs [--n 600] [--seed 7]   analytical sampling -> dataset_raw/designs.csv
        (the run used --n 600 and kept the first 470 in designs.csv, the 600 in designs_600.csv)
    python raw_space_v3.py check                          PMSMRaw reproduces PMSMSegmented on dataset_v3
    python raw_space_v3.py fea [--workers 12] [--limit N] FEA (resumable) -> dataset_raw/torque_results.csv
        (bash run_raw_supervised.sh: FEA with restarts, nice 10 -- at nice 19 FEMM queries fail)
    python raw_space_v3.py study [workers]                learning curves -> results/v3/raw_space_curves.csv

No existing script is modified; dataset_v3 and its results are only read.
"""
import argparse
import csv
import os
import sys
import time
import warnings
from math import pi, sin, sqrt
from multiprocessing import Pool, Manager

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')          # one BLAS thread per worker process (set before numpy)

import numpy as np
import pandas as pd

import regen_fea_v3 as V3                      # sets the arfemm paths; its dataset_v3 paths are
import regen_fea as R                          # overridden below only inside the FEA stage
from pmsm_segmented import PMSMSegmented, slot_geometry

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'dataset_raw')
DESIGNS_CSV = os.path.join(OUT_DIR, 'designs.csv')
RESULTS_CSV = os.path.join(OUT_DIR, 'torque_results.csv')
CURVES_CSV = os.path.join(HERE, 'results', 'v3', 'raw_space_curves.csv')
RAW9 = ['outer_radius', 'x', 'magnet_thickness', 'backiron_thickness', 'tooth_width',
        'yoke_thickness', 't_hh_root', 'alpha_p', 'kso']
PHYS_IN = ['phase_current', 'torque', 'cogging_seg']
SIZES = (50, 100, 200, 300, 450)
SAT_MAX = 1.05


# ---------------------------------------------------------------------------
class PMSMRaw(PMSMSegmented):
    """PMSMSegmented built from raw dimensions (self.raw, metres) instead of the flux ratio b.
    The tooth, yoke and shoe-root sizing rules are replaced by the given w_t, t_sy, t_hh; spec.b is
    set to the equivalent flux ratio B_g1 / B_hmax of the resulting air-gap field."""

    raw = None          # dict: t_m, t_bi, w_t, t_sy, t_hh

    def build(self):
        const, spec, req, perf = self.const, self.spec, self.req, self.perf
        self.error = 0
        (spec.coggingStepsPerRev, spec.coggingFactor, spec.polePitch,
         alpha_pole, kso) = self._calc_cogging_params(
            spec.slots, spec.pp * 2, spec.stator.k1, spec.stator.k2)
        raw = self.raw
        tau = pi / spec.pp
        alpha_m = self.coverage_override * tau
        spec.magnet.coverage = self.coverage_override
        t_m, t_bi = raw['t_m'], raw['t_bi']
        if t_m < req.min_magnet_thickness:
            return self._fail(2)
        lay = self._segment_layout(spec.outerRadius - t_bi, t_m, alpha_m)
        if lay is None:
            return self._fail(1)
        R_s = lay['d_i'] - spec.airgap.thickness
        theta, B = self._profile(lay, R_s, t_m)
        bg1 = 2 * np.mean(B * np.cos(spec.pp * theta))
        self.geo = geo = {'t_m': t_m, 't_bi': t_bi, 'R_s': R_s, 'layout': lay, 'theta': theta,
                          'B': B, 'bg1': bg1, 'bg': float(np.max(np.abs(B)))}
        perf.bg1 = bg1
        spec.b = bg1 / const.bh
        spec.magnet.thickness = t_m
        spec.backiron.thickness = t_bi
        spec.magnet.segments = lay['n']
        spec.magnet.segmentWidth = lay['w_s']
        perf.bg = geo['bg']
        perf.kb = perf.bg1 / perf.bg
        depth = spec.outerRadius - R_s

        spec.stator.ro_ri = spec.x * spec.outerRadius
        spec.magnet.arc = spec.outerRadius * alpha_m
        spec.airgap.radius = R_s + spec.airgap.thickness / 2
        perf.lambda_m = ((pi / sqrt(3)) * (spec.slots / 3) * spec.coil.turns *
                         spec.airgap.radius * spec.stator.length *
                         spec.coil.windingFactor * perf.bg1 / spec.pp)
        perf.kt = (3 / 2) * spec.pp * perf.lambda_m
        perf.ktPhase = perf.kt / sqrt(3)
        spec.magnet.width = 2 * lay['d_i'] * sin(alpha_m / 2)

        kso = self.kso_override
        spec.stator.kso = kso
        spec.stator.slotOpening = 2 * pi * R_s / spec.slots * kso
        spec.stator.hh.width = (2 * pi * (spec.airgap.radius / spec.slots -
                                          spec.airgap.thickness / 2) - spec.stator.slotOpening)
        spec.stator.tooth = raw['w_t']
        spec.stator.yoke = raw['t_sy']
        t_tip = self.hh_tip_thickness
        t_root = raw['t_hh']
        if t_root <= t_tip:
            return self._fail(1)
        spec.stator.hh.thickness = t_root
        spec.stator.hh.radius = self.hh_fillet_radius
        spec.stator.hh.tipThickness = t_tip

        # from here on, as PMSMSegmented.build
        spec.stator.ls = spec.stator.ro_ri - (depth + t_root + spec.stator.yoke)
        if spec.stator.ls < req.min_tooth_len:
            return self._fail(1)
        sg = slot_geometry(R_s, spec.slots, spec.stator.slotOpening, spec.stator.tooth,
                           t_root, t_tip, self.hh_fillet_radius, spec.stator.ls)
        if not sg['valid']:
            return self._fail(1)
        self.slot = sg
        spec.stator.mean_slot_radius = R_s - t_root - spec.stator.ls / 2
        spec.stator.mean_slot_width = (2 * pi * spec.stator.mean_slot_radius / spec.slots -
                                       spec.stator.tooth)
        spec.coil.area = sg['half_area'] * spec.fillFactor
        spec.coil.wireArea = spec.coil.area / spec.coil.wireStrands / spec.coil.turns
        spec.coil.wireDiameter = 2 * sqrt(spec.coil.wireArea / pi)
        if req.driveByJabc:
            perf.iabc = spec.jabc * spec.coil.area
            perf.iq = perf.iabc
            req.torque = perf.iq * perf.kt
        else:
            perf.iq = req.torque / perf.kt
            perf.iabc = perf.iq
            perf.jabc = perf.iabc / spec.coil.area
        perf.magnAirgap = spec.magnet.thickness + spec.airgap.thickness
        perf.pc = spec.magnet.thickness / spec.airgap.thickness
        bottom_slot_radius = spec.stator.mean_slot_radius - spec.stator.ls / 2
        ws_bottom = 2 * pi * bottom_slot_radius / spec.slots - spec.stator.tooth
        if ws_bottom < req.min_slot_bottom_len:
            return self._fail(1)
        spec.stator.outerRadius = R_s
        spec.stator.volume = self._core_volume()
        (spec.backiron.volume, spec.magnet.totalVolume,
         perf.rotor.inertia) = self._calc_rotor()
        spec.backiron.mass = spec.backiron.volume * spec.backiron.density
        spec.magnet.totalMass = spec.magnet.totalVolume * spec.magnet.density
        perf.phaseRes, spec.coil.turnLength, spec.coil.phaseWireLen = self._phase_resistance()
        spec.coil.phaseMass = spec.coil.phaseWireLen * spec.coil.area * spec.coil.density
        spec.coil.totalMass = 3 * spec.coil.phaseMass
        perf.km = perf.kt / sqrt(perf.phaseRes)
        (perf.reluctanceGap, perf.reluctanceLeak,
         perf.inductanceGap, perf.inductanceLeak) = self._inductance()
        req.wm = 2 * pi * req.rotationSpeed / 60
        req.we = req.wm * spec.pp
        perf.phaseX = req.we * (perf.inductanceGap + perf.inductanceLeak)
        perf.bemf = perf.ktPhase * req.wm
        perf.phaseV = sqrt(perf.phaseRes ** 2 + perf.phaseX ** 2) * perf.iabc + perf.bemf
        perf.totalV = sqrt(3) * perf.phaseV
        spec.stator.mass = spec.stator.volume * const.coreDensity
        spec.totalMass = (spec.stator.mass + spec.backiron.mass +
                          spec.magnet.totalMass + spec.coil.totalMass)
        perf.windingLosses, perf.coreLosses = self._power_loss()
        perf.power = req.torque * req.wm
        from magnet_losses import magnet_eddy_loss
        perf.magnetLosses = magnet_eddy_loss(self, req.rotationSpeed, perf.iabc)
        perf.totalLosses = perf.windingLosses + perf.coreLosses + perf.magnetLosses
        perf.efficiency = perf.power / (perf.power + perf.totalLosses)
        perf.specTorque = req.torque / spec.totalMass
        return self


def make_raw_motor(Ro, l, tm, tbi, wt, tsy, thh, ap, kso):
    from generate_pinn_dataset import create_motor_from_params, DEFAULT_FIXED_PARAMS
    m = create_motor_from_params({'b': 0.65, 'x': l, 'outer_radius': Ro}, DEFAULT_FIXED_PARAMS.copy())
    m.__class__ = PMSMRaw
    m.glue_wedge = False
    m.coverage_override = ap
    m.kso_override = kso
    m.raw = {'t_m': tm, 't_bi': tbi, 'w_t': wt, 't_sy': tsy, 't_hh': thh}
    m.build()
    return m


def flux_ratios(m):
    """Iron flux densities / B_hmax with the sizing rules of the parametric model."""
    s = m.spec
    am = s.magnet.coverage * pi / s.pp
    R_s = m.geo['R_s']
    wshoe = 2 * pi * R_s / s.slots - s.stator.slotOpening
    f = min(s.stator.hh.width, s.magnet.width)
    return {'bi': s.b * (s.outerRadius - 2 * s.magnet.thickness) * sin(am / 2) / s.backiron.thickness,
            't': s.b * f / s.stator.tooth, 'sy': s.b * f / (2 * s.stator.yoke),
            'hh': s.b * max(wshoe - s.stator.tooth, 0) / 2 / s.stator.hh.thickness}


def _row(args):
    warnings.filterwarnings('ignore')
    sid, v = args
    from analytical_v3 import cogging_segmented
    m = make_raw_motor(*v)
    if m.error:
        return None
    pc = m.spec.magnet.thickness / m.spec.airgap.thickness
    r = flux_ratios(m)
    if not V3.PC_MIN <= pc <= V3.PC_MAX or max(r.values()) > SAT_MAX:
        return None
    s = m.spec
    return {'sample_id': sid, 'outer_radius': s.outerRadius, 'x': s.x,
            'magnet_thickness': s.magnet.thickness, 'backiron_thickness': s.backiron.thickness,
            'tooth_width': s.stator.tooth, 'yoke_thickness': s.stator.yoke,
            't_hh_root': s.stator.hh.thickness, 'alpha_p': s.magnet.coverage, 'kso': s.stator.kso,
            'b_eq': s.b, 'pc': pc, **{f'r_{k}': x for k, x in r.items()},
            'phase_current': m.perf.iabc, 'torque': m.req.torque, 'cogging_seg': cogging_segmented(m),
            'total_mass': s.totalMass, 'total_losses': m.perf.totalLosses, 'pp': s.pp,
            'fem_file': f'model{sid:04d}.fem'}


# ---------------------------------------------------------------------------
def stage_check():
    """PMSMRaw with the dimensions of the dataset_v3 designs must reproduce PMSMSegmented."""
    import paper_experiments_v3 as E
    d = E.load_v3().iloc[:40]
    err = []
    for _, r in d.iterrows():
        m = make_raw_motor(*(r[c] for c in RAW9))
        err.append([m.error, m.req.torque / r.torque - 1, m.spec.totalMass / r.total_mass - 1,
                    m.spec.b / r.b - 1] + list(flux_ratios(m).values()))
    e = np.array(err)
    print(f'errors {int(e[:, 0].sum())}; max rel. diff: T_an {np.abs(e[:, 1]).max():.2e}, '
          f'mass {np.abs(e[:, 2]).max():.2e}, b {np.abs(e[:, 3]).max():.2e}; flux ratios '
          f'{e[:, 4:].min():.4f}-{e[:, 4:].max():.4f}')


def stage_designs(n, seed):
    from scipy.stats import qmc
    import paper_experiments_v3 as E
    from compression_study_v3 import raw_table, from_norm
    _, norm = raw_table(E.load_v3())
    lo, hi = norm.min().values, norm.max().values
    X = from_norm(qmc.scale(qmc.LatinHypercube(d=len(lo), seed=seed).random(16 * n), lo, hi))
    with Pool(14) as p:
        rows = [r for r in p.map(_row, enumerate(X, 1), chunksize=64) if r is not None]
    print(f'{len(X)} raw LHS samples: {len(rows)} feasible, PC in range and not saturated '
          f'({100 * len(rows) / len(X):.1f}%); keeping the first {n}')
    rows = rows[:n]
    os.makedirs(OUT_DIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(DESIGNS_CSV, index=False)
    print(f'-> {DESIGNS_CSV}')


# ---------------------------------------------------------------------------
def _job(row):
    import femm
    import traceback
    try:
        t0 = time.time()
        m = make_raw_motor(*(float(row[k]) for k in RAW9))
        if m.error:
            return {'sample_id': int(row['sample_id']), 'error': f'build error {m.error}'}
        m.buildInFemm(femm_file=os.path.join(R.DESIGNS_DIR, row['fem_file']), current=0.0,
                      copper_temp=70.0, create_mesh=True)
        femm.mi_close()
        r = dict(row)
        r['fixed_angle'] = V3.FIXED_ANGLE
        res = R.evaluate_design(r)
        res['fea_seconds'] = time.time() - t0
        return res
    except Exception:
        return {'sample_id': int(row['sample_id']), 'error': traceback.format_exc()}


def stage_fea(workers, limit=None):
    R.OUT_DIR = OUT_DIR
    R.DESIGNS_DIR = os.path.join(OUT_DIR, 'designs')
    R.WAVEFORM_DIR = os.path.join(OUT_DIR, 'waveforms')
    os.makedirs(R.DESIGNS_DIR, exist_ok=True)
    os.makedirs(R.WAVEFORM_DIR, exist_ok=True)
    designs = pd.read_csv(DESIGNS_CSV).to_dict('records')
    done = set(pd.read_csv(RESULTS_CSV).sample_id) if os.path.isfile(RESULTS_CSV) else set()
    pending = [r for r in designs if int(r['sample_id']) not in done][:limit]
    print(f'{len(designs)} designs, {len(done)} done, {len(pending)} pending, {workers} workers',
          flush=True)
    q = Manager().Queue()
    for w in range(workers):
        q.put(w)
    t0, header = time.time(), os.path.isfile(RESULTS_CSV)
    with Pool(workers, initializer=V3._worker_init, initargs=(q,)) as pool:
        for k, res in enumerate(pool.imap_unordered(_job, pending), 1):
            if 'error' in res:
                print(f'  sample {res["sample_id"]}: ERROR {res["error"]}', flush=True)
                continue
            with open(RESULTS_CSV, 'a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(res))
                if not header:
                    w.writeheader()
                    header = True
                w.writerow(res)
            eta = (time.time() - t0) / k * (len(pending) - k)
            print(f'  [{k}/{len(pending)}] sample {res["sample_id"]}: T0={res["h0_amp"]:.3f} '
                  f'T6={res["h6_amp"]:.3f} ({res["fea_seconds"]:.0f}s) ETA {eta / 3600:.1f} h',
                  flush=True)
    R.subprocess.run(['pkill', '-f', r'femm42_w[0-9]+/bin/femm.exe'], check=False)
    print('done', flush=True)


# ---------------------------------------------------------------------------
def load_raw():
    d = pd.read_csv(DESIGNS_CSV)
    r = pd.read_csv(RESULTS_CSV)
    r = r[[c for c in r.columns if c not in d.columns or c == 'sample_id']]
    return d.merge(r, on='sample_id').sort_values('sample_id').reset_index(drop=True)


def _study_job(args):
    warnings.filterwarnings('ignore')
    import torch
    torch.set_num_threads(1)
    import paper_experiments_v3 as E
    import gp_baseline_v3 as G
    E.VARIANTS.update({'raw9': (RAW9, None, None), 'raw9-in-res': (RAW9 + PHYS_IN, 'torque', 'torque')})
    G.VARIANTS.update({'GP-raw9': (RAW9, False, (6,)), 'GP-raw9-in-res': (RAW9 + PHYS_IN, True, (6,))})
    df, raw, variant, source, n, rep, fold, tr, te = args
    rng = np.random.default_rng(1000 * rep + fold)
    if source == 'lb':
        d_tr = df.iloc[rng.choice(tr, size=n, replace=False)]
    else:
        d_tr = raw.iloc[rng.choice(len(raw), size=min(n, len(raw)), replace=False)]
    d_te = df.iloc[te]
    if variant.startswith('GP'):
        m = G.GPSurrogate(d_tr, variant, seed=rep)
        pred = m.predict(d_te)
    else:
        pred, _ = E.fit_predict(d_tr, d_te, variant, seed=rep)
    t0, t6 = d_te.h0_amp.values, d_te.h6_amp.values
    rp, rt = 2 * pred[6][0] / pred[0][0], 2 * t6 / t0
    return dict(variant=variant, source=source, size=n, rep=rep, fold=fold,
                T0_mape=np.mean(np.abs(pred[0][0] - t0) / t0) * 100,
                T6_r2=E.r2(t6, pred[6][0]), ripple_mae_pts=np.mean(np.abs(rp - rt)) * 100)


def stage_study(workers):
    import paper_experiments_v3 as E
    from sklearn.model_selection import KFold
    df, raw = E.load_v3(), load_raw()
    print(f'{len(df)} (l, b) designs, {len(raw)} raw designs with FEA', flush=True)
    jobs = [(df, raw, v, src, n, rep, fold, tr, te)
            for rep in range(E.REPS)
            for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=rep).split(df))
            for v in ('GP-raw9', 'GP-raw9-in-res', 'raw9', 'raw9-in-res')
            for src in ('lb', 'raw') for n in SIZES if n <= len(raw)]
    with Pool(workers) as p:
        res = pd.DataFrame(p.map(_study_job, jobs, chunksize=1))
    res.to_csv(CURVES_CSV, index=False)
    pd.set_option('display.width', 200)
    print(res.groupby(['variant', 'source', 'size'])[['T0_mape', 'T6_r2', 'ripple_mae_pts']]
          .mean().unstack('source').round(3).to_string())
    print(f'-> {CURVES_CSV}')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    d = sub.add_parser('designs')
    d.add_argument('--n', type=int, default=600)
    d.add_argument('--seed', type=int, default=7)
    sub.add_parser('check')
    f = sub.add_parser('fea')
    f.add_argument('--workers', type=int, default=12)
    f.add_argument('--limit', type=int, default=None)
    s = sub.add_parser('study')
    s.add_argument('workers', type=int, nargs='?', default=14)
    a = ap.parse_args()
    if a.stage == 'designs':
        stage_designs(a.n, a.seed)
    elif a.stage == 'check':
        stage_check()
    elif a.stage == 'fea':
        stage_fea(a.workers, a.limit)
    else:
        stage_study(a.workers)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    main()
