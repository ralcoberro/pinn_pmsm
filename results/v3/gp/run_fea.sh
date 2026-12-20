#!/bin/bash
# FEA of the GP selections (written by pareto_gp_v3.py)
cd /home/adari/doctorado/pinn_pmsm
FEMM_WORKER=0 nice -n 10 .venv/bin/python -u test_new_model.py 0.719307 0.463049 0.060000 0.688279 0.396611 gp12_R60_3obj > dataset_v2/new_model_test/gp12_R60_3obj.log 2>&1 &
FEMM_WORKER=1 nice -n 10 .venv/bin/python -u test_new_model.py 0.658374 0.491633 0.060000 0.685434 0.399977 gp12_R60_minrip > dataset_v2/new_model_test/gp12_R60_minrip.log 2>&1 &
FEMM_WORKER=2 nice -n 10 .venv/bin/python -u test_new_model.py 0.699104 0.557075 0.041431 0.708254 0.390228 gp12_free_minrip > dataset_v2/new_model_test/gp12_free_minrip.log 2>&1 &
wait
pkill -x femm.exe
FEMM_WORKER=0 nice -n 10 .venv/bin/python -u magnet_loss_fea.py gp12_R60_3obj 72 > results/v3/gp/magnet_fea_R60_3obj.log 2>&1 &
wait
pkill -x femm.exe
FEMM_WORKER=0 nice -n 10 .venv/bin/python -u fig_selected_design.py gp12_R60_3obj > results/v3/gp/fig_selected_design.log 2>&1
pkill -x femm.exe
.venv/bin/python pareto_gp_v3.py validate
