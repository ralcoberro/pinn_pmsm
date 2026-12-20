"""
FEA magnet eddy-current losses (method of the FEMM PMSM loss example by
D. Meeker, as in arfemm's SwitchingLossesOuterRotor.m), for validating the
analytical model of arfemm/lib/python/magnet_losses.py.

The rotor is swept over two electrical periods (60 mech deg for 18s/24p, the
period of the relative slot-magnet position) with the currents synchronized;
the vector potential of every magnet element is read from the .ans file at
each position. In the rotor frame J = -sigma dA/dt + C(t), with C such that the
net current of each magnet segment is zero; the loss is
    P = sym * L * sum_k sum_e 1/2 sigma w_k^2 |A_ek - <A_k>_seg|^2 a_e.

    python magnet_loss_fea.py [tag] [n_pos]
"""
import json
import os
import re
import shutil
import sys

import numpy as np

sys.path.insert(0, '/home/adari/arfemm/lib/python')
import regen_fea as R
from femm_utils import dq_to_abc
from femm_ans import read_femm_ans

TAG = sys.argv[1] if len(sys.argv) > 1 else 'v3f_R60_3obj'
N_POS = int(sys.argv[2]) if len(sys.argv) > 2 else 72
D = os.path.join('dataset_v2', 'new_model_test', TAG)
OUT = os.path.join(D, 'magnet_loss')
ANGLE0, PP, SPEED, SYM = 2.50, 12, 3000.0, 6
SIGMA = 0.556e6


def magnet_labels(fem):
    """Indices (0-based) of the block labels whose material is the magnet, from the .fem file."""
    txt = open(fem, errors='replace').read()
    names = re.findall(r'<BlockName>\s*=\s*"([^"]*)"', txt)
    mag_mat = [i + 1 for i, n in enumerate(names) if n.upper().startswith('N')]   # e.g. N52
    blk = txt[txt.index('[NumBlockLabels]'):].splitlines()
    n = int(blk[0].split('=')[1])
    labels = [l.split() for l in blk[1:n + 1]]
    return [i for i, l in enumerate(labels) if int(float(l[2])) in mag_mat]


def sweep(fem, iq):
    import femm
    femm.opendocument(fem)
    mech = 2 * 360.0 / PP                       # two electrical periods
    A, n_el = [], None
    for k in range(N_POS):
        pos = k * mech / N_POS
        R._set_currents(femm, *dq_to_abc(0.0, iq, np.radians(PP * pos)))
        femm.mi_modifyboundprop(R.BAND_NAME, 11, ANGLE0 + pos)
        femm.mi_analyze(1)
        r = read_femm_ans(fem.replace('.fem', '.ans'))
        if n_el is None:
            n_el, tri, blk, xy = len(r['tri']), r['tri'], r['elem_block'], r['nodes']
        assert len(r['tri']) == n_el, 'mesh changed between positions'
        A.append(r['Az'][tri].mean(axis=1))
        print(f'  {k + 1}/{N_POS}', end='\r', flush=True)
    femm.mi_close()
    return np.array(A), tri, blk, xy


def loss(A, tri, blk, xy, labels, L):
    x, y = xy[:, 0] * 1e-3, xy[:, 1] * 1e-3
    i1, i2, i3 = tri.T
    area = 0.5 * np.abs((x[i2] - x[i1]) * (y[i3] - y[i1]) - (x[i3] - x[i1]) * (y[i2] - y[i1]))
    T_w = 2 / (PP * SPEED / 60)                 # window: two electrical periods [s]
    Ak = np.fft.rfft(A, axis=0) * 2 / A.shape[0]
    w = 2 * np.pi * np.arange(Ak.shape[0]) / T_w
    P = 0.0
    for lab in labels:
        e = np.where(blk == lab)[0]
        if len(e) == 0:
            continue
        a = area[e]
        Ae = Ak[1:, e]
        Ae = Ae - (Ae @ a / a.sum())[:, None]  # zero net current per segment
        P += np.sum(0.5 * SIGMA * w[1:, None] ** 2 * np.abs(Ae) ** 2 * a[None, :])
    return SYM * L * P


def main():
    import femm
    os.makedirs(OUT, exist_ok=True)
    fem = os.path.abspath(os.path.join(OUT, 'model.fem'))
    shutil.copy(os.path.join(D, 'model.fem'), fem)
    labels = magnet_labels(fem)
    from selected_design import design_from_tag
    _, m = design_from_tag(TAG)
    L = m.spec.stator.length
    femm.openfemm(1, femmpath=R.FEMM_WORKER_DIR.format(int(os.environ.get('FEMM_WORKER', 0))))
    res = {'labels': len(labels)}
    for tag, iq in (('no_load', 0.0), ('rated', m.perf.iabc)):
        A, tri, blk, xy = sweep(fem, iq)
        np.save(os.path.join(OUT, f'A_{tag}.npy'), A)
        res[tag] = loss(A, tri, blk, xy, labels, L)
        print(f'\n{tag}: magnet loss {res[tag]:.2f} W ({len(labels)} magnet segments in the model)')
    femm.closefemm()
    from magnet_losses import magnet_eddy_loss
    tot, ps, pa = magnet_eddy_loss(m, SPEED, m.perf.iabc, detail=True)
    res.update({'analytical_total': tot, 'analytical_slot': ps, 'analytical_arm': pa})
    json.dump(res, open(os.path.join(OUT, 'result.json'), 'w'), indent=1)
    print(f'FEA: no load {res["no_load"]:.2f} W, rated {res["rated"]:.2f} W | '
          f'analytical: slotting {ps:.2f} W, total at rated {tot:.2f} W')


if __name__ == '__main__':
    main()
