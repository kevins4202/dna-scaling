#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/gpu7_env.sh
exec 9>logs/research/queue.lock
flock 9
exec 8>logs/distance-2048-v1/queue.lock
flock 8
trap 'echo FAILED > logs/training-checks-v1/supplement-status' ERR
for source in tiny original; do
 for size in 5m 100m; do
  if [[ "$source" == tiny ]]; then test -f "reports/training-checks-v1/tiny-$size.json"; fi
  printf '%s %s\n' "$source" "$size" > logs/training-checks-v1/supplement-status
  (export CIS6200_CHECK_SOURCE="$source"; cd vendor/savanna; python launch.py ../../scripts/training_checks/loss_precision.py -d ../../configs "training-checks-v1/$size.yml") > "logs/training-checks-v1/precision-loss-$source-$size.log" 2>&1
 done
done
echo FINISHED_REVIEW_PENDING > logs/training-checks-v1/supplement-status
