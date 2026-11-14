#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/gpu7_env.sh
mkdir -p logs/matched-loss-v2 reports/matched-loss-v2
exec 9>logs/research/queue.lock
flock -n 9 || exit 1
exec 8>logs/distance-2048-v1/queue.lock
flock -n 8 || exit 1
exec 7>logs/matched-loss-v2/queue.lock
flock -n 7 || exit 1
trap 'printf "FAILED line=%s exit=%s\n" "$LINENO" "$?" > logs/matched-loss-v2/status' ERR
echo REGISTERING > logs/matched-loss-v2/status
python scripts/matched_loss_v2/prepare.py
while true; do
 read -r mem util < <(nvidia-smi -i 7 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
 if ((mem<1000 && util<10)); then break; fi
 echo WAITING_GPU7 > logs/matched-loss-v2/status
 sleep 30
done
for verify in 0 1; do
 export MATCHED_VERIFY="$verify"
 for name in evo2_7b_base 5m 10m 25m 50m 100m; do
  if [[ "$verify" == 0 ]]; then marker=result; resultpath="reports/matched-loss-v2/$name.json"; else marker=verification; resultpath="reports/matched-loss-v2/$name-verification.json"; fi
  if [[ -f "$resultpath" ]]; then continue; fi
  echo "EVALUATING $name verify=$verify" > logs/matched-loss-v2/status
  if [[ "$name" == evo2_7b_base ]]; then
   PYTHONPATH="$PWD/vendor/evo2:$PWD/vendor/vortex" .venv-evo2/bin/python -u scripts/matched_loss_v2/released.py >> "logs/matched-loss-v2/$name-$marker.log" 2>&1
  else
   (cd vendor/savanna; python launch.py ../../scripts/matched_loss_v2/small.py -d ../../configs "matched-loss-v2/$name.yml") >> "logs/matched-loss-v2/$name-$marker.log" 2>&1
  fi
 done
done
python scripts/matched_loss_v2/report.py > logs/matched-loss-v2/report.log 2>&1
echo VERIFIED_COMPLETE > logs/matched-loss-v2/status
