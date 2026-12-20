"""
FEA dataset v3: PMSMSegmented (side-by-side winding, segmented flat magnets
without glue wedge, tapered pole shoes) over five design variables.

Stage 1 - designs (analytical only, fast):
    LHS over b, l (x), R_o, alpha_p (magnet pitch / pole pitch) and kso
    (slot opening / slot pitch); infeasible designs and designs with a
    permeance coefficient t_m/t_g outside [PC_MIN, PC_MAX] are discarded.
        python regen_fea_v3.py designs --n 1160 --seed 2027

Stage 2 - fea (parallel, one FEMM copy per worker): each worker builds the
    FEMM model of its design and evaluates it with regen_fea.evaluate_design
    (load and no-load sweeps of 36 positions). The commutation angle is fixed
    to FIXED_ANGLE (2.50 mech deg for every design of dataset_v2); every
    CHECK_EVERY-th design runs the full angle search as a check.
        python regen_fea_v3.py fea --workers 12

Both stages are resumable. Output in dataset_v3/ (same layout as dataset_v2).
"""
import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool, Manager

import numpy as np

sys.path.insert(0, '/home/adari/arfemm/lib/python')
sys.path.insert(0, '/home/adari/arfemm/lib/examples')
sys.path.insert(0, '/home/adari/dolomites-python')

import regen_fea as R

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'dataset_v3')
R.OUT_DIR = OUT_DIR
R.DESIGNS_DIR = os.path.join(OUT_DIR, 'designs')
R.WAVEFORM_DIR = os.path.join(OUT_DIR, 'waveforms')
DESIGNS_CSV = os.path.join(OUT_DIR, 'designs.csv')
RESULTS_CSV = os.path.join(OUT_DIR, 'torque_results.csv')

BOUNDS = {'b': (0.50, 0.80), 'x': (0.35, 0.70), 'outer_radius': (0.04, 0.10),
          'alpha_p': (0.62, 0.82), 'kso': (0.15, 0.40)}
PC_MIN, PC_MAX = 1.5, 5.0
FIXED_ANGLE = 2.50
CHECK_EVERY = 25

EXTRA_COLUMNS = ['alpha_p', 'kso', 'segments', 'segment_width', 'pc', 't_hh_root',
                 'slot_opening', 'stator_radius']


def make_motor(b, x, r_o, alpha_p, kso):
    from pmsm_segmented import PMSMSegmented
    from generate_pinn_dataset import create_motor_from_params, DEFAULT_FIXED_PARAMS
    m = create_motor_from_params({'b': b, 'x': x, 'outer_radius': r_o}, DEFAULT_FIXED_PARAMS.copy())
    m.__class__ = PMSMSegmented
    m.glue_wedge = False
    m.coverage_override = alpha_p
    m.kso_override = kso
    m.build()
    return m


# ---------------------------------------------------------------------------
def stage_designs(n, seed):
    from scipy.stats import qmc
    from generate_pinn_dataset import extract_results, OUTPUT_COLUMNS
    os.makedirs(R.DESIGNS_DIR, exist_ok=True)
    names = list(BOUNDS)
    lo, hi = zip(*BOUNDS.values())
    X = qmc.scale(qmc.LatinHypercube(d=len(names), seed=seed).random(n), lo, hi)
    rows, n_err, n_pc = [], 0, 0
    for i, v in enumerate(X):
        p = dict(zip(names, v))
        m = make_motor(p['b'], p['x'], p['outer_radius'], p['alpha_p'], p['kso'])
        if m.error:
            n_err += 1
            continue
        pc = m.spec.magnet.thickness / m.spec.airgap.thickness
        if not PC_MIN <= pc <= PC_MAX:
            n_pc += 1
            continue
        r = extract_results(m, i + 1, p, f'model{i + 1:04d}.fem')
        r.update({'alpha_p': m.spec.magnet.coverage, 'kso': m.spec.stator.kso,
                  'segments': m.spec.magnet.segments, 'segment_width': m.spec.magnet.segmentWidth,
                  'pc': pc, 't_hh_root': m.spec.stator.hh.thickness,
                  'slot_opening': m.spec.stator.slotOpening, 'stator_radius': m.spec.stator.outerRadius})
        rows.append(r)
    cols = OUTPUT_COLUMNS + EXTRA_COLUMNS
    with open(DESIGNS_CSV, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in cols})
    print(f'{n} LHS samples: {len(rows)} valid, {n_err} infeasible, {n_pc} with PC outside '
          f'[{PC_MIN}, {PC_MAX}] -> {DESIGNS_CSV}')


# ---------------------------------------------------------------------------
def _worker_init(q):
    import femm
    wid = q.get()
    orig = femm.openfemm
    # PMSM.buildInFemm calls femm.openfemm() itself: force this worker's FEMM copy
    femm.openfemm = lambda *a, **k: orig(*a, femmpath=R.FEMM_WORKER_DIR.format(wid))
    femm.openfemm(1)
    print(f'  worker pid {os.getpid()} -> femm42_w{wid}', flush=True)


def _job(row):
    import femm
    import traceback
    try:
        t0 = time.time()
        m = make_motor(*(float(row[k]) for k in ('b', 'x', 'outer_radius', 'alpha_p', 'kso')))
        if m.error:
            return {'sample_id': int(row['sample_id']), 'error': f'build error {m.error}'}
        m.buildInFemm(femm_file=os.path.join(R.DESIGNS_DIR, row['fem_file']), current=0.0,
                      copper_temp=70.0, create_mesh=True)
        femm.mi_close()
        r = dict(row)
        if int(row['sample_id']) % CHECK_EVERY:
            r['fixed_angle'] = FIXED_ANGLE
        res = R.evaluate_design(r)
        res['fea_seconds'] = time.time() - t0
        res['angle_checked'] = int(int(row['sample_id']) % CHECK_EVERY == 0)
        return res
    except Exception:
        return {'sample_id': int(row['sample_id']), 'error': traceback.format_exc()}


def stage_fea(workers, limit=None):
    os.makedirs(R.WAVEFORM_DIR, exist_ok=True)
    with open(DESIGNS_CSV, newline='') as f:
        designs = list(csv.DictReader(f))
    done = set()
    if os.path.isfile(RESULTS_CSV):
        with open(RESULTS_CSV, newline='') as f:
            done = {int(r['sample_id']) for r in csv.DictReader(f)}
    pending = [r for r in designs if int(r['sample_id']) not in done]
    if limit:
        pending = pending[:limit]
    print(f'{len(designs)} designs, {len(done)} done, {len(pending)} pending, {workers} workers',
          flush=True)
    q = Manager().Queue()
    for w in range(workers):
        q.put(w)
    t0, header = time.time(), os.path.isfile(RESULTS_CSV)
    with Pool(workers, initializer=_worker_init, initargs=(q,)) as pool:
        for n, res in enumerate(pool.imap_unordered(_job, pending), 1):
            if 'error' in res:
                print(f'  sample {res["sample_id"]}: ERROR {res["error"]}', flush=True)
                continue
            with open(RESULTS_CSV, 'a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(res))
                if not header:
                    w.writeheader()
                    header = True
                w.writerow(res)
            eta = (time.time() - t0) / n * (len(pending) - n)
            chk = f' angle={res["iq_angle_optimo"]:.3f}' if res['angle_checked'] else ''
            print(f'  [{n}/{len(pending)}] sample {res["sample_id"]}: T0={res["h0_amp"]:.3f} '
                  f'T6={res["h6_amp"]:.3f} cog6={res["c6_amp"]:.3f} T2={res["h2_amp"]:.4f}{chk} '
                  f'({res["fea_seconds"]:.0f}s) ETA {eta / 3600:.1f} h', flush=True)
    R.subprocess.run(['pkill', '-f', r'femm42_w[0-9]+/bin/femm.exe'], check=False)
    print('done', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    d = sub.add_parser('designs')
    d.add_argument('--n', type=int, default=1160)
    d.add_argument('--seed', type=int, default=2027)
    f = sub.add_parser('fea')
    f.add_argument('--workers', type=int, default=12)
    f.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()
    if args.stage == 'designs':
        stage_designs(args.n, args.seed)
    else:
        stage_fea(args.workers, args.limit)


if __name__ == '__main__':
    main()
