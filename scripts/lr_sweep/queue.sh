#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
export CUDA_HOME=/usr/local/cuda-12.6
source scripts/gpu7_env.sh
export OMP_NUM_THREADS=4
mkdir -p logs/lr-sweep-v1 reports/lr-sweep-v1 logs/research
exec 9>logs/lr-sweep-v1/queue.lock;flock -n 9
trap 'echo FAILED > logs/lr-sweep-v1/status' ERR
echo PREPARING_DATA > logs/lr-sweep-v1/status
python scripts/lr_sweep/register.py
python scripts/lr_sweep/prepare.py >> logs/lr-sweep-v1/preparation.log 2>&1
echo SMOKE_CHECKS > logs/lr-sweep-v1/status
exec 8>logs/research/gpu-6.lock;flock 8
# Check both model sizes and strict replay before production updates.
for size in 5m 100m;do
 if [[ -f "reports/lr-sweep-smoke-v1/$size-lr1e-4-verification.json" ]];then continue;fi
 while true;do
  read mem util < <(nvidia-smi -i 6 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
  if ((mem<1000 && util<10));then break;fi
  echo WAITING_SMOKE_GPU6 > logs/lr-sweep-v1/status;sleep 30
 done
 (cd vendor/savanna;CUDA_VISIBLE_DEVICES=6 CIS6200_SWEEP_SMOKE=1 python launch.py ../../scripts/lr_sweep/run.py -d ../../configs "lr-sweep-v1/$size-lr1e-4.yml") > "logs/lr-sweep-v1/$size-smoke.log" 2>&1
 (cd vendor/savanna;CUDA_VISIBLE_DEVICES=6 CIS6200_SWEEP_SMOKE=1 CIS6200_SWEEP_VERIFY=1 python launch.py ../../scripts/lr_sweep/run.py -d ../../configs "lr-sweep-v1/$size-lr1e-4.yml") > "logs/lr-sweep-v1/$size-smoke-verification.log" 2>&1
done
flock -u 8
exec 8>&-
python scripts/lr_sweep/check_ready.py
echo TRAINING > logs/lr-sweep-v1/status
names=(5m-lr1e-4 5m-lr3e-4 5m-lr6e-4 100m-lr1e-4 100m-lr3e-4 100m-lr6e-4)
pids=()
for gpu in 0 1 2 3 4 5;do
 bash scripts/lr_sweep/worker.sh "${names[$gpu]}" "$gpu" &
 pids+=("$!")
 printf '%s %s %s\n' "${names[$gpu]}" "$gpu" "$!" >> logs/lr-sweep-v1/workers.tsv
done
failed=0
for pid in "${pids[@]}";do if ! wait "$pid";then failed=1;fi;done
if ((failed));then echo FAILED_WORKERS > logs/lr-sweep-v1/status;exit 1;fi
python scripts/lr_sweep/report.py
test -f reports/lr-sweep-v1/complete.json
echo VERIFIED_COMPLETE > logs/lr-sweep-v1/status
