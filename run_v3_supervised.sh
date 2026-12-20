#!/bin/bash
# Run "regen_fea_v3.py fea" until every design is done. If torque_results.csv
# does not change for STALE_MIN minutes (a FEMM instance crashed under wine and
# its worker hangs), kill everything and restart; the run is resumable.
cd /home/adari/doctorado/pinn_pmsm
STALE_MIN=40
LOG=dataset_v3/fea_run.log
PATTERN='[r]egen_fea_v3[.]py fea'

pending() {
  .venv/bin/python - <<'PY'
import csv
d = {r['sample_id'] for r in csv.DictReader(open('dataset_v3/designs.csv'))}
try:
    done = {r['sample_id'] for r in csv.DictReader(open('dataset_v3/torque_results.csv'))}
except FileNotFoundError:
    done = set()
print(len(d - done))
PY
}

for attempt in 1 2 3 4 5 6; do
  n=$(pending)
  echo "=== attempt $attempt $(date) pending=$n ===" >> $LOG
  [ "$n" -eq 0 ] && break
  touch dataset_v3/torque_results.csv
  .venv/bin/python -u regen_fea_v3.py fea --workers 12 2>&1 \
      | grep --line-buffered -v "^wine:\|already open\|Warning" >> $LOG &
  sleep 30
  while pgrep -f "$PATTERN" > /dev/null; do
    sleep 60
    age=$(( ($(date +%s) - $(stat -c %Y dataset_v3/torque_results.csv)) / 60 ))
    if [ $age -ge $STALE_MIN ]; then
      echo "=== no progress for $age min: restarting $(date) ===" >> $LOG
      pkill -f "$PATTERN"; sleep 5; pkill -x femm.exe; sleep 5
    fi
  done
  pkill -x femm.exe
done
echo "ALL DONE $(date) pending=$(pending) femm: $(pgrep -c -x femm.exe)" >> $LOG
