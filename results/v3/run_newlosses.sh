#!/bin/bash
# FEA for the selections that changed with the new loss model, magnet-loss FEA
# validation, and the figures of the selected design.
cd /home/adari/doctorado/pinn_pmsm
LOG=results/v3/newlosses.log
echo "=== start $(date)" > $LOG
.venv/bin/python - >> $LOG 2>&1 <<'PY'
import pandas as pd
s = pd.read_csv('results/v3/selected_designs_v3.csv')
tags = ['R60_2obj', 'R60_3obj', 'R60_minrip', 'free_2obj', 'free_3obj', 'free_minrip']
lines = []
for w, (t, r) in enumerate(zip(tags, s.itertuples())):
    if t in ('R60_2obj', 'R60_3obj', 'free_2obj'):
        lines.append(f'FEMM_WORKER={w} .venv/bin/python -u test_new_model.py {r.b:.6f} {r.x:.6f} {r.outer_radius:.6f} '
                     f'{r.alpha_p:.6f} {r.kso:.6f} v3g_{t} > dataset_v2/new_model_test/v3g_{t}.log 2>&1 &')
open('results/v3/run_validation_g.sh', 'w').write('#!/bin/bash\ncd /home/adari/doctorado/pinn_pmsm\n' + '\n'.join(lines) + '\nwait\n')
PY
bash results/v3/run_validation_g.sh
pkill -x femm.exe
echo "=== validation done $(date)" >> $LOG
FEMM_WORKER=0 .venv/bin/python -u magnet_loss_fea.py v3g_R60_3obj 72 > results/v3/magnet_fea_R60_3obj.log 2>&1 &
FEMM_WORKER=1 .venv/bin/python -u magnet_loss_fea.py v3g_R60_2obj 72 > results/v3/magnet_fea_R60_2obj.log 2>&1 &
wait
pkill -x femm.exe
echo "=== magnet FEA done $(date)" >> $LOG
FEMM_WORKER=0 .venv/bin/python -u fig_selected_design.py v3g_R60_3obj >> $LOG 2>&1
pkill -x femm.exe
echo "=== ALL DONE $(date)" >> $LOG
