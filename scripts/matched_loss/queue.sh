#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/gpu7_env.sh
mkdir -p logs/matched-loss-v1 logs/research logs/distance-2048-v1
exec 7>logs/matched-loss-v1/queue.lock
flock -n 7 || exit 1
exec 9>logs/research/queue.lock
flock 9
exec 8>logs/distance-2048-v1/queue.lock
flock 8
trap 'echo "FAILED line=$LINENO exit=$?" > logs/matched-loss-v1/status' ERR
python scripts/matched_loss/prepare.py > logs/matched-loss-v1/registration.log 2>&1
while true; do
 read -r mem util < <(nvidia-smi -i 7 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
 if ((mem<1000 && util<10)); then break; fi
 echo WAITING_GPU7 > logs/matched-loss-v1/status
 sleep 30
done
for size in 5m 10m 25m 50m 100m; do
 echo "EVALUATING $size" > logs/matched-loss-v1/status
 (cd vendor/savanna; python launch.py ../../scripts/matched_loss/small.py -d ../../configs data100m.yml "matched-loss-v1/$size.yml") > "logs/matched-loss-v1/$size.log" 2>&1
done
echo EVALUATING_RELEASED_7B > logs/matched-loss-v1/status
PYTHONPATH="$PWD/vendor/evo2:$PWD/vendor/vortex" .venv-evo2/bin/python -u scripts/matched_loss/released.py > logs/matched-loss-v1/evo2_7b_base.log 2>&1
python scripts/matched_loss/report.py > logs/matched-loss-v1/report.log 2>&1
echo FINISHED_REVIEW_PENDING > logs/matched-loss-v1/status
