#!/bin/bash
cd /home/adari/doctorado/pinn_pmsm
FEMM_WORKER=0 .venv/bin/python -u test_new_model.py 0.714595 0.519330 0.060000 0.622165 0.389147 v3f_R60_2obj > dataset_v2/new_model_test/v3f_R60_2obj.log 2>&1 &
FEMM_WORKER=1 .venv/bin/python -u test_new_model.py 0.684595 0.444574 0.060000 0.679288 0.392858 v3f_R60_3obj > dataset_v2/new_model_test/v3f_R60_3obj.log 2>&1 &
FEMM_WORKER=2 .venv/bin/python -u test_new_model.py 0.678891 0.580595 0.060000 0.679834 0.381145 v3f_R60_minrip > dataset_v2/new_model_test/v3f_R60_minrip.log 2>&1 &
FEMM_WORKER=3 .venv/bin/python -u test_new_model.py 0.781435 0.541121 0.099980 0.626840 0.395238 v3f_free_2obj > dataset_v2/new_model_test/v3f_free_2obj.log 2>&1 &
FEMM_WORKER=4 .venv/bin/python -u test_new_model.py 0.769668 0.392716 0.098400 0.641334 0.333506 v3f_free_3obj > dataset_v2/new_model_test/v3f_free_3obj.log 2>&1 &
FEMM_WORKER=5 .venv/bin/python -u test_new_model.py 0.699543 0.642256 0.045595 0.699599 0.380460 v3f_free_minrip > dataset_v2/new_model_test/v3f_free_minrip.log 2>&1 &
wait
