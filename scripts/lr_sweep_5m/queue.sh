#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
export CUDA_HOME=/usr/local/cuda-12.6
source scripts/gpu7_env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p logs/lr-sweep-5m-v1 logs/research
exec 9>logs/lr-sweep-5m-v1/queue.lock;flock -n 9
trap 'echo FAILED > logs/lr-sweep-5m-v1/status' ERR
python scripts/lr_sweep_5m/prepare.py
echo SMOKE_CHECK > logs/lr-sweep-5m-v1/status
(
 exec 8>logs/research/gpu-6.lock;flock 8
 while true;do
  read mem util < <(nvidia-smi -i 6 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
  if ((mem<1000 && util<10));then break;fi
  sleep 15
 done
 cd vendor/savanna
 CUDA_VISIBLE_DEVICES=6 CIS6200_SWEEP_SMOKE=1 python launch.py ../../scripts/lr_sweep_5m/run.py -d ../../configs lr-sweep-5m-v1/5m-lr1e-4.yml > ../../logs/lr-sweep-5m-v1/smoke.log 2>&1
 CUDA_VISIBLE_DEVICES=6 CIS6200_SWEEP_SMOKE=1 CIS6200_SWEEP_VERIFY=1 python launch.py ../../scripts/lr_sweep_5m/run.py -d ../../configs lr-sweep-5m-v1/5m-lr1e-4.yml > ../../logs/lr-sweep-5m-v1/smoke-verification.log 2>&1
)
echo TRAINING > logs/lr-sweep-5m-v1/status
worker(){
 local name=$1 gpu=$2
 (
  exec 8>"logs/research/gpu-$gpu.lock";flock 8
  while true;do
   read mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
   if ((mem<1000 && util<10));then break;fi
   echo WAITING_GPU > "logs/lr-sweep-5m-v1/$name.status";sleep 15
  done
  export CUDA_VISIBLE_DEVICES="$gpu"
  echo TRAINING > "logs/lr-sweep-5m-v1/$name.status"
  (cd vendor/savanna;python launch.py ../../scripts/lr_sweep_5m/run.py -d ../../configs "lr-sweep-5m-v1/$name.yml") >> "logs/lr-sweep-5m-v1/$name.log" 2>&1
  echo VERIFYING > "logs/lr-sweep-5m-v1/$name.status"
  (cd vendor/savanna;CIS6200_SWEEP_VERIFY=1 python launch.py ../../scripts/lr_sweep_5m/run.py -d ../../configs "lr-sweep-5m-v1/$name.yml") >> "logs/lr-sweep-5m-v1/$name-verification.log" 2>&1
  echo VERIFIED_COMPLETE > "logs/lr-sweep-5m-v1/$name.status"
 )
}
pids=();gpu=0
for label in lr1e-4 lr3e-4 lr6e-4;do worker "5m-$label" "$gpu" & pids+=("$!");gpu=$((gpu+1));done
failed=0
for pid in "${pids[@]}";do if ! wait "$pid";then failed=1;fi;done
if ((failed));then echo FAILED_WORKERS > logs/lr-sweep-5m-v1/status;exit 1;fi
python scripts/lr_sweep_5m/finish.py
echo VERIFIED_COMPLETE > logs/lr-sweep-5m-v1/status
