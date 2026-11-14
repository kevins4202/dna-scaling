#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/gpu7_env.sh
mkdir -p logs/training-checks-v1 reports/training-checks-v1
exec 9>logs/research/queue.lock
flock -n 9 || exit 1
exec 8>logs/distance-2048-v1/queue.lock
flock -n 8 || exit 1
trap 'printf "FAILED line=%s exit=%s\n" "$LINENO" "$?" > logs/training-checks-v1/status' ERR
python scripts/training_checks/prepare.py
while true; do
 read -r mem util < <(nvidia-smi -i 7 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
 if ((mem<1000 && util<10)); then break; fi
 printf 'WAITING_GPU7\n' > logs/training-checks-v1/status
 sleep 30
done
for phase in precision tiny; do
 for size in 5m 100m; do
  if [[ -f "reports/training-checks-v1/$phase-$size.json" ]]; then continue; fi
  printf '%s %s\n' "$phase" "$size" > logs/training-checks-v1/status
  (cd vendor/savanna; python launch.py "../../scripts/training_checks/$phase.py" -d ../../configs "training-checks-v1/$size.yml") > "logs/training-checks-v1/$phase-$size.log" 2>&1
 done
done
printf 'FINISHED_REVIEW_PENDING\n' > logs/training-checks-v1/status
