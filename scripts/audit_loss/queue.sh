#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/gpu7_env.sh
mkdir -p logs/training-audit-v1 reports/training-audit-v1 logs/research logs/distance-2048-v1
exec 9>logs/research/queue.lock
flock -n 9 || exit 1
exec 8>logs/distance-2048-v1/queue.lock
flock -n 8 || exit 1
trap 'printf "FAILED line=%s exit=%s\n" "$LINENO" "$?" > logs/training-audit-v1/status' ERR
printf 'PREPARING_VALIDATION_PANEL_AND_BASELINES\n' > logs/training-audit-v1/status
python -u scripts/audit_loss/prepare.py
printf 'WAITING_FOR_GPU7\n' > logs/training-audit-v1/status
while true; do
    read -r memory utilization < <(nvidia-smi -i 7 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
    if (( memory < 1000 && utilization < 10 )); then break; fi
    sleep 30
done
for size in 5m 100m 10m 25m 50m; do
    printf 'AUDITING %s\n' "$size" > logs/training-audit-v1/status
    (
        cd vendor/savanna
        python launch.py ../../scripts/audit_loss/model.py -d ../../configs data100m.yml "models/$size.yml"
    ) > "logs/training-audit-v1/$size.log" 2>&1
done
printf 'MODEL_AUDIT_FINISHED_REVIEW_PENDING\n' > logs/training-audit-v1/status
