#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/gpu7_env.sh
mkdir -p logs/loss-budget-v1 reports/loss-budget-v1
exec 9>logs/research/queue.lock
flock -n 9 || exit 1
exec 8>logs/distance-2048-v1/queue.lock
flock -n 8 || exit 1
trap 'printf "FAILED line=%s exit=%s\n" "$LINENO" "$?" > logs/loss-budget-v1/status' ERR
python scripts/loss_budget/prepare.py
while true; do
 read -r mem util < <(nvidia-smi -i 7 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
 if ((mem<1000 && util<10)); then break; fi
 echo WAITING_GPU7 > logs/loss-budget-v1/status
 sleep 30
done
for name in 5m-low 100m-low 5m-high 100m-high; do
 if [[ -f "reports/loss-budget-v1/$name.json" ]]; then continue; fi
 echo "TRAINING $name" > logs/loss-budget-v1/status
 (cd vendor/savanna; python launch.py ../../scripts/loss_budget/run.py -d ../../configs "loss-budget-v1/$name.yml") >> "logs/loss-budget-v1/$name.log" 2>&1
done
echo FINISHED_REVIEW_PENDING > logs/loss-budget-v1/status
