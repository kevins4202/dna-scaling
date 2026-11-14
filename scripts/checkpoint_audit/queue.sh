#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
export CUDA_HOME=/usr/local/cuda-12.6
source scripts/gpu7_env.sh
exec 9>logs/checkpoint-audit-v1/run.lock
flock -n 9
trap 'echo FAILED > logs/checkpoint-audit-v1/status' ERR
read mem util < <(nvidia-smi -i 7 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
((mem<1000 && util<10))
for name in 5m-low 100m-low 5m-high 100m-high; do
 echo "VERIFYING $name" > logs/checkpoint-audit-v1/status
 (cd vendor/savanna; python launch.py ../../scripts/checkpoint_audit/replay.py -d ../../configs "loss-budget-v1/$name.yml") > "logs/checkpoint-audit-v1/$name-verification.log" 2>&1
done
echo REPLAYS_PASSED > logs/checkpoint-audit-v1/status
