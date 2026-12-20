#!/bin/bash
# Recompute the analytical cogging column with the fast estimator, then
# learning curves, final ensemble + Pareto, and FEA validation of the selections.
cd /home/adari/doctorado/pinn_pmsm
LOG=results/v3/pipeline.log
echo "=== start $(date)" > $LOG
.venv/bin/python - >> $LOG 2>&1 <<'PY'
import numpy as np, pandas as pd
from multiprocessing import Pool
from analytical_v3 import add_analytical_columns
d = pd.read_csv('dataset_v3/designs.csv')
with Pool(12) as p:
    a = pd.concat(p.map(add_analytical_columns, np.array_split(d, 48)))
a[['sample_id', 'cogging_seg', 'b2_harm']].to_csv('dataset_v3/analytical_cogging.csv', index=False)
print('analytical cogging recomputed', len(a))
PY
echo "=== learning curves $(date)" >> $LOG
.venv/bin/python -u paper_experiments_v3.py lc 12 2>&1 | grep -v "Warning\|return Variable\|return bound" > results/lc_v3.log
echo "=== pareto $(date)" >> $LOG
.venv/bin/python -u pareto5d.py 16 2>&1 | grep -v "Warning\|return Variable\|return bound" >> $LOG
echo "=== validation $(date)" >> $LOG
.venv/bin/python - >> $LOG 2>&1 <<'PY'
import pandas as pd
s = pd.read_csv('results/v3/selected_designs_v3.csv')
tags = ['R60_2obj', 'R60_3obj', 'R60_minrip', 'free_2obj', 'free_3obj', 'free_minrip']
lines = []
for w, (t, r) in enumerate(zip(tags, s.itertuples())):
    lines.append(f'FEMM_WORKER={w} .venv/bin/python -u test_new_model.py {r.b:.6f} {r.x:.6f} {r.outer_radius:.6f} '
                 f'{r.alpha_p:.6f} {r.kso:.6f} v3f_{t} > dataset_v2/new_model_test/v3f_{t}.log 2>&1 &')
open('results/v3/run_validation_final.sh', 'w').write('#!/bin/bash\ncd /home/adari/doctorado/pinn_pmsm\n'
                                                     + '\n'.join(lines) + '\nwait\n')
PY
bash results/v3/run_validation_final.sh
pkill -x femm.exe
echo "=== ALL DONE $(date)" >> $LOG
