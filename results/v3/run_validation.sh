#!/bin/bash
cd /home/adari/doctorado/pinn_pmsm
mkdir -p dataset_v2/new_model_test
FEMM_WORKER=0 nice -n 19 .venv/bin/python -u test_new_model.py 0.714595 0.519330 0.060000 0.622165 0.389147 v3_R60_2obj > dataset_v2/new_model_test/v3_R60_2obj.log 2>&1 &
FEMM_WORKER=1 nice -n 19 .venv/bin/python -u test_new_model.py 0.691243 0.474456 0.060000 0.701053 0.396270 v3_R60_3obj > dataset_v2/new_model_test/v3_R60_3obj.log 2>&1 &
FEMM_WORKER=2 nice -n 19 .venv/bin/python -u test_new_model.py 0.678891 0.580595 0.060000 0.679834 0.381145 v3_R60_minrip > dataset_v2/new_model_test/v3_R60_minrip.log 2>&1 &
FEMM_WORKER=4 nice -n 19 .venv/bin/python -u test_new_model.py 0.769668 0.392716 0.098400 0.641334 0.333506 v3_free_3obj > dataset_v2/new_model_test/v3_free_3obj.log 2>&1 &
wait
echo VALIDATION DONE
