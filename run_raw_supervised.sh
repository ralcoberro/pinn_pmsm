#!/bin/bash
# Experiment 3 (raw design space): FEA of dataset_raw until every design is done, then the
# learning-curve study. nice 10, not 19: at the lowest priority the FEMM answers under wine arrive
# late and every query fails. If torque_results.csv does not change for STALE_MIN minutes (a FEMM
# instance hangs), kill everything and restart; the FEA stage is resumable.
cd /home/adari/doctorado/pinn_pmsm
STALE_MIN=40
LOG=dataset_raw/fea_run.log
PATTERN='[r]aw_space_v3[.]py fea'

pending() {
  .venv/bin/python -c "
import pandas as pd
d = set(pd.read_csv('dataset_raw/designs.csv').sample_id)
try: r = set(pd.read_csv('dataset_raw/torque_results.csv').sample_id)
except FileNotFoundError: r = set()
print(len(d - r))"
}

for attempt in 1 2 3 4 5 6; do
  n=$(pending)
  echo "=== attempt $attempt $(date) pending=$n ===" >> $LOG
  [ "$n" -eq 0 ] && break
  touch dataset_raw/torque_results.csv
  nice -n 10 .venv/bin/python -u raw_space_v3.py fea --workers 12 2>&1 \
      | grep --line-buffered -v "^wine:\|already open\|Warning" >> $LOG &
  sleep 30
  while pgrep -f "$PATTERN" > /dev/null; do
    sleep 60
    age=$(( ($(date +%s) - $(stat -c %Y dataset_raw/torque_results.csv)) / 60 ))
    if [ $age -ge $STALE_MIN ]; then
      echo "=== no progress for $age min: restarting $(date) ===" >> $LOG
      pkill -f "$PATTERN"; sleep 5; pkill -x femm.exe; sleep 5
    fi
  done
  pkill -x femm.exe
done
echo "=== FEA done $(date) pending=$(pending)" >> $LOG
nice -n 10 .venv/bin/python -u raw_space_v3.py study 14 2>&1 \
    | grep -v "Warning\|return bound\|return Variable" > results/v3/raw_space_study.log
echo "=== ALL DONE $(date)" >> $LOG
