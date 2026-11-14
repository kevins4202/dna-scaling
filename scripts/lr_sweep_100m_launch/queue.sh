#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
export CUDA_HOME=/usr/local/cuda-12.6
source scripts/gpu7_env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exec 9>logs/lr-sweep-v1/100m-launch.lock;flock -n 9
trap 'echo FAILED_100M_LAUNCH > logs/lr-sweep-v1/status' ERR
echo WAITING_FOR_100M_DATA > logs/lr-sweep-v1/status
while ! [[ -f reports/lr-sweep-v1/protocol.json && "$(cat logs/lr-sweep-v1/preparation-status)" == DATA_READY ]];do
 if ! kill -0 2501102 2>/dev/null && ! kill -0 2686099 2>/dev/null;then echo DATA_PREPARATION_FAILED > logs/lr-sweep-v1/status;exit 1;fi
 sleep 15
done
python scripts/lr_sweep_100m_launch/guard.py
echo SMOKE_CHECK_100M > logs/lr-sweep-v1/status
(
 exec 8>logs/research/gpu-6.lock;flock 8
 while true;do
  read mem util < <(nvidia-smi -i 6 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
  if ((mem<1000 && util<10));then break;fi
  sleep 15
 done
 cd vendor/savanna
 CUDA_VISIBLE_DEVICES=6 CIS6200_SWEEP_SMOKE=1 python launch.py ../../scripts/lr_sweep/run.py -d ../../configs lr-sweep-100m-v1/100m-lr1e-4.yml > ../../logs/lr-sweep-v1/100m-smoke.log 2>&1
 CUDA_VISIBLE_DEVICES=6 CIS6200_SWEEP_SMOKE=1 CIS6200_SWEEP_VERIFY=1 python launch.py ../../scripts/lr_sweep/run.py -d ../../configs lr-sweep-100m-v1/100m-lr1e-4.yml > ../../logs/lr-sweep-v1/100m-smoke-verification.log 2>&1
)
python scripts/lr_sweep_100m_launch/guard.py --smoke
echo TRAINING_100M > logs/lr-sweep-v1/status
worker(){
 local name=$1 gpu=$2
 (
  exec 8>"logs/research/gpu-$gpu.lock";flock 8
  while true;do
   read mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
   if ((mem<1000 && util<10));then break;fi
   echo WAITING_GPU > "logs/lr-sweep-v1/$name.status";sleep 15
  done
  export CUDA_VISIBLE_DEVICES="$gpu"
  echo TRAINING > "logs/lr-sweep-v1/$name.status"
  (cd vendor/savanna;python launch.py ../../scripts/lr_sweep/run.py -d ../../configs "lr-sweep-100m-v1/$name.yml") >> "logs/lr-sweep-v1/$name.log" 2>&1
  echo VERIFYING > "logs/lr-sweep-v1/$name.status"
  (cd vendor/savanna;CIS6200_SWEEP_VERIFY=1 python launch.py ../../scripts/lr_sweep/run.py -d ../../configs "lr-sweep-100m-v1/$name.yml") >> "logs/lr-sweep-v1/$name-verification.log" 2>&1
  echo VERIFIED_COMPLETE > "logs/lr-sweep-v1/$name.status"
 )
}
pids=();gpu=3
for label in lr1e-4 lr3e-4 lr6e-4;do worker "100m-$label" "$gpu" & pids+=("$!");gpu=$((gpu+1));done
failed=0
for pid in "${pids[@]}";do if ! wait "$pid";then failed=1;fi;done
if ((failed));then echo FAILED_100M_WORKERS > logs/lr-sweep-v1/status;exit 1;fi
python scripts/lr_sweep_100m_launch/finish.py
echo VERIFIED_COMPLETE_100M > logs/lr-sweep-v1/status
