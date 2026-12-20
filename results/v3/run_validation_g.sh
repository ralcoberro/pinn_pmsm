#!/bin/bash
cd /home/adari/doctorado/pinn_pmsm
FEMM_WORKER=0 .venv/bin/python -u test_new_model.py 0.754517 0.490643 0.060000 0.620762 0.383221 v3g_R60_2obj > dataset_v2/new_model_test/v3g_R60_2obj.log 2>&1 &
FEMM_WORKER=1 .venv/bin/python -u test_new_model.py 0.697280 0.478316 0.060000 0.688817 0.389952 v3g_R60_3obj > dataset_v2/new_model_test/v3g_R60_3obj.log 2>&1 &
FEMM_WORKER=3 .venv/bin/python -u test_new_model.py 0.792222 0.467881 0.099621 0.623086 0.324970 v3g_free_2obj > dataset_v2/new_model_test/v3g_free_2obj.log 2>&1 &
wait
