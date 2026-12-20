"""
Regenerate the FEA dataset (v2) with the corrected commutation angle search.

Stage 1 - designs:  LHS over (b, x, outer_radius), analytical model and
                    FEMM model for each design.
    python regen_fea.py designs --n 300 --seed 2026

Stage 2 - fea:      for each valid design, in parallel (one FEMM copy per
                    worker, see FEMM_WORKER_DIR):
      1. commutation angle from the fundamental of the static torque (24 solves)
      2. load sweep, id = 0, one electrical period (36 solves):
         torque + phase flux linkages
      3. no-load sweep, I = 0, same rotor positions (36 solves):
         cogging torque + phase flux linkages (back-EMF harmonics)
    python regen_fea.py fea --workers 8

Both stages are resumable: finished designs are skipped.

Output (dataset_v2/):
    designs.csv            analytical model (same columns as dataset/)
    designs/modelNNNN.fem  FEMM models
    torque_results.csv     load torque harmonics h0..h9 (amp, phase) + ripple,
                           no-load (cogging) harmonics c0..c9, flux harmonics
    waveforms/modelNNNN.csv  per-position load/no-load torque and flux linkages
"""
import os
import sys
import csv
import time
import argparse
import subprocess
from multiprocessing import Pool, Manager

import numpy as np

sys.path.insert(0, '/home/adari/arfemm/lib/python')
sys.path.insert(0, '/home/adari/arfemm/lib/examples')
sys.path.insert(0, '/home/adari/dolomites-python')

from femm_utils import dq_to_abc

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'dataset_v2')
DESIGNS_DIR = os.path.join(OUT_DIR, 'designs')
WAVEFORM_DIR = os.path.join(OUT_DIR, 'waveforms')
DESIGNS_CSV = os.path.join(OUT_DIR, 'designs.csv')
RESULTS_CSV = os.path.join(OUT_DIR, 'torque_results.csv')

FEMM_WORKER_DIR = os.path.expanduser('~/.wine/drive_c/femm42_w{}/bin')
BAND_NAME = 'SlidingBand'
PHASES = ('A', 'B', 'C')

ANGLE_STEPS = 24     # static sweep for the commutation angle
SWEEP_STEPS = 36     # points per electrical period (harmonics up to 17)
N_HARMONICS = 10

LHS_BOUNDS_X = (0.35, 0.70)
LHS_BOUNDS_R = (0.04, 0.10)


# ---------------------------------------------------------------------------
# Stage 1: designs
# ---------------------------------------------------------------------------
def stage_designs(n, seed):
    import femm
    from pmsm import latin_hypercube_sampling_scipy
    from generate_pinn_dataset import (create_motor_from_params, extract_results,
                                       calculate_b_bounds, DEFAULT_FIXED_PARAMS,
                                       OUTPUT_COLUMNS)

    os.makedirs(DESIGNS_DIR, exist_ok=True)
    fixed = DEFAULT_FIXED_PARAMS.copy()
    bounds = {'b': calculate_b_bounds(magnet_br=fixed['magnet_br']),
              'x': LHS_BOUNDS_X, 'outer_radius': LHS_BOUNDS_R}
    samples = latin_hypercube_sampling_scipy(bounds, n, seed=seed)

    femm.openfemm(1)
    rows = []
    for i in range(n):
        params = {p: samples[p][i] for p in bounds}
        motor = create_motor_from_params(params, fixed)
        motor.build()
        fem_file = ''
        if motor.error == 0:
            fem_file = f'model{i + 1:04d}.fem'
            fem_path = os.path.join(DESIGNS_DIR, fem_file)
            if not os.path.isfile(fem_path):
                try:
                    motor.buildInFemm(femm_file=fem_path, current=0.0,
                                      copper_temp=70.0, create_mesh=True)
                    femm.mi_close()
                except Exception as e:
                    print(f'  sample {i + 1}: FEM build failed: {e}')
                    motor.error, fem_file = 1, ''
        rows.append(extract_results(motor, i + 1, params, fem_file))
        print(f'  [{i + 1}/{n}] error={motor.error} {fem_file}', flush=True)
    femm.closefemm()

    with open(DESIGNS_CSV, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in OUTPUT_COLUMNS})
    n_ok = sum(1 for r in rows if r['fem_file'])
    print(f'{n_ok}/{n} valid designs -> {DESIGNS_CSV}')


# ---------------------------------------------------------------------------
# Stage 2: FEA
# ---------------------------------------------------------------------------
def _harmonics(x, n=N_HARMONICS):
    """Single-sided amplitude and phase [deg]: x ~ A0 + sum A_k cos(k th + phi_k)."""
    x = np.asarray(x, dtype=float)
    spec = np.fft.rfft(x)
    amp = np.abs(spec) / len(x)
    amp[1:] *= 2
    return amp[:n], np.angle(spec, deg=True)[:n]


def _worker_init(id_queue):
    # One private FEMM copy per worker: pyfemm talks to FEMM through
    # ifile.txt/ofile.txt in the FEMM directory, which cannot be shared.
    import femm
    wid = id_queue.get()
    print(f'  worker pid {os.getpid()} -> femm42_w{wid}', flush=True)
    femm.openfemm(1, femmpath=FEMM_WORKER_DIR.format(wid))


def _set_currents(femm, ia, ib, ic):
    for ph, i in zip(PHASES, (ia, ib, ic)):
        femm.mi_modifycircprop(ph, 1, i)


def _query(fn, validate, retries=10):
    """
    Repeat a read-only FEMM query until two consecutive answers are well formed
    and identical. Under load, pyfemm (wine) sometimes reads ofile.txt before
    FEMM has finished writing it and returns truncated lists or numbers; a
    truncated number can still look valid, hence the double read.
    """
    prev, x = None, None
    for _ in range(retries):
        try:
            x = fn()
        except Exception:
            x = None
        if x is not None and validate(x):
            if prev is not None and x == prev:
                return x
            prev = x
        else:
            time.sleep(0.2)
    raise RuntimeError(f'FEMM query failed after {retries} retries, last answer: {x!r}')


def _is_number(x):
    return isinstance(x, (int, float, complex, np.number))


def _solve_at(femm, band_pos):
    femm.mi_modifyboundprop(BAND_NAME, 11, band_pos)
    femm.mi_analyze(1)
    femm.mi_loadsolution()
    torque = _query(lambda: femm.mo_gapintegral(BAND_NAME, 0), _is_number)
    flux = []
    for ph in PHASES:
        props = _query(lambda: femm.mo_getcircuitproperties(ph),
                       lambda x: isinstance(x, list) and len(x) == 3 and _is_number(x[2]))
        flux.append(float(np.real(props[2])))
    return float(np.real(torque)), flux


def evaluate_design(row):
    """Angle search + load sweep + no-load sweep for one design."""
    import femm
    t_start = time.time()
    pp = int(row['pp'])
    iq = float(row['phase_current'])       # peak phase current, id = 0
    mech_period = 360.0 / pp
    fem_path = os.path.join(DESIGNS_DIR, row['fem_file'])
    femm.opendocument(fem_path)

    # 1) commutation angle: fundamental of the static torque (or a fixed angle)
    if row.get('fixed_angle') not in (None, ''):
        angle0, F1 = float(row['fixed_angle']), np.nan
    else:
        _set_currents(femm, *dq_to_abc(0.0, iq, 0.0))
        angles = np.arange(ANGLE_STEPS) * mech_period / ANGLE_STEPS
        t_static = [_solve_at(femm, a)[0] for a in angles]
        F1 = np.fft.rfft(t_static)[1]
        angle0 = (-np.angle(F1) / (2 * np.pi) * mech_period) % mech_period

    # 2) load and 3) no-load sweeps over one electrical period
    k = np.arange(SWEEP_STEPS)
    band = angle0 + k * mech_period / SWEEP_STEPS
    theta_e = k * 360.0 / SWEEP_STEPS
    t_load, psi_load, t_nl, psi_nl = [], [], [], []
    for b, th in zip(band, theta_e):
        _set_currents(femm, *dq_to_abc(0.0, iq, np.deg2rad(th)))
        t, psi = _solve_at(femm, b)
        t_load.append(t)
        psi_load.append(psi)
    _set_currents(femm, 0.0, 0.0, 0.0)
    for b in band:
        t, psi = _solve_at(femm, b)
        t_nl.append(t)
        psi_nl.append(psi)
    femm.mi_close()

    psi_load, psi_nl = np.array(psi_load), np.array(psi_nl)
    wf_path = os.path.join(WAVEFORM_DIR, row['fem_file'].replace('.fem', '.csv'))
    with open(wf_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['theta_e_deg', 'band_pos_deg', 'torque', 'psi_a', 'psi_b', 'psi_c',
                    'torque_noload', 'psi0_a', 'psi0_b', 'psi0_c'])
        for i in range(SWEEP_STEPS):
            w.writerow([theta_e[i], band[i], t_load[i], *psi_load[i], t_nl[i], *psi_nl[i]])

    res = {'sample_id': int(row['sample_id']), 'iq': iq, 'iq_angle_optimo': angle0,
           'static_T1': 2 * abs(F1) / ANGLE_STEPS if np.isfinite(F1) else np.nan}
    amp, ph = _harmonics(t_load)
    for h in range(N_HARMONICS):
        res[f'h{h}_amp'], res[f'h{h}_phase'] = amp[h], ph[h]
    res['torque_mean'] = amp[0]
    res['ripple_pp'] = (max(t_load) - min(t_load)) / np.mean(t_load)
    amp, ph = _harmonics(t_nl)
    for h in range(N_HARMONICS):
        res[f'c{h}_amp'], res[f'c{h}_phase'] = amp[h], ph[h]
    res['cogging_pp'] = max(t_nl) - min(t_nl)
    # no-load flux linkage harmonics per phase (back-EMF harmonic n = n * flux harmonic)
    for j, p in enumerate('abc'):
        amp, ph = _harmonics(psi_nl[:, j], n=8)
        for h in (1, 3, 5, 7):
            res[f'psi0_{p}{h}_amp'], res[f'psi0_{p}{h}_phase'] = amp[h], ph[h]
    res['fea_seconds'] = time.time() - t_start
    return res


def _evaluate_safe(row):
    try:
        return evaluate_design(row)
    except Exception:
        import traceback
        return {'sample_id': int(row['sample_id']), 'error': traceback.format_exc()}


def stage_fea(workers, limit=None):
    os.makedirs(WAVEFORM_DIR, exist_ok=True)
    with open(DESIGNS_CSV, newline='') as f:
        designs = [r for r in csv.DictReader(f)
                   if r['error_code'] in ('0', '0.0') and r['fem_file'].strip()]
    done = set()
    if os.path.isfile(RESULTS_CSV):
        with open(RESULTS_CSV, newline='') as f:
            done = {int(r['sample_id']) for r in csv.DictReader(f)}
    pending = [r for r in designs if int(r['sample_id']) not in done]
    if limit:
        pending = pending[:limit]
    print(f'{len(designs)} designs, {len(done)} done, {len(pending)} pending, '
          f'{workers} workers', flush=True)

    t0 = time.time()
    header_written = os.path.isfile(RESULTS_CSV)
    id_queue = Manager().Queue()
    for w in range(workers):
        id_queue.put(w)
    with Pool(workers, initializer=_worker_init, initargs=(id_queue,)) as pool:
        for n, res in enumerate(pool.imap_unordered(_evaluate_safe, pending), 1):
            if 'error' in res:
                print(f'  sample {res["sample_id"]}: ERROR {res["error"]}', flush=True)
                continue
            with open(RESULTS_CSV, 'a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(res))
                if not header_written:
                    w.writeheader()
                    header_written = True
                w.writerow(res)
            el = time.time() - t0
            eta = el / n * (len(pending) - n)
            print(f'  [{n}/{len(pending)}] sample {res["sample_id"]}: '
                  f'T0={res["h0_amp"]:.3f} T6={res["h6_amp"]:.3f} cog6={res["c6_amp"]:.3f} '
                  f'angle={res["iq_angle_optimo"]:.3f} ({res["fea_seconds"]:.0f}s) '
                  f'ETA {eta / 3600:.1f} h', flush=True)

    # Pool workers never call closefemm(); close the per-worker FEMM copies
    # (only those, not a FEMM the user may have open).
    subprocess.run(['pkill', '-f', r'femm42_w[0-9]+/bin/femm.exe'], check=False)
    print('done', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    d = sub.add_parser('designs')
    d.add_argument('--n', type=int, default=300)
    d.add_argument('--seed', type=int, default=2026)
    f = sub.add_parser('fea')
    f.add_argument('--workers', type=int, default=8)
    f.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()
    if args.stage == 'designs':
        stage_designs(args.n, args.seed)
    else:
        stage_fea(args.workers, args.limit)


if __name__ == '__main__':
    main()
