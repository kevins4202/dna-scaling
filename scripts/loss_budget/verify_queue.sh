#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/gpu7_env.sh
exec 9>logs/research/queue.lock
flock 9
exec 8>logs/distance-2048-v1/queue.lock
flock 8
trap 'echo FAILED > logs/loss-budget-v1/verification-status' ERR
for name in 5m-low 100m-low 5m-high 100m-high; do test -f "reports/loss-budget-v1/$name.json"; done
while true; do
 read -r mem util < <(nvidia-smi -i 7 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
 if ((mem<1000 && util<10)); then break; fi
 echo WAITING_GPU7 > logs/loss-budget-v1/verification-status
 sleep 30
done
for name in 5m-low 100m-low 5m-high 100m-high; do
 echo "VERIFYING $name" > logs/loss-budget-v1/verification-status
 (cd vendor/savanna; python launch.py ../../scripts/loss_budget/verify.py -d ../../configs "loss-budget-v1/$name.yml") > "logs/loss-budget-v1/$name-verification.log" 2>&1
done
python scripts/loss_budget/report.py > logs/loss-budget-v1/report.log 2>&1
test -f reports/loss-budget-v1/verification-final.json
echo VERIFIED_COMPLETE > logs/loss-budget-v1/verification-status
echo VERIFIED_COMPLETE > logs/loss-budget-v1/status
