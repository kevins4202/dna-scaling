#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
source scripts/gpu7_env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p logs/gtdb-5m-midpoint-v1 logs/research logs/distance-2048-v1
exec 9>logs/research/queue.lock;flock -n 9
exec 8>logs/distance-2048-v1/queue.lock;flock -n 8
exec 7>logs/research/gpu-7.lock;flock -n 7
exec 6>logs/research/gpu-0.lock;flock -n 6
exec 5>logs/research/gpu-1.lock;flock -n 5
exec 4>logs/gtdb-5m-midpoint-v1/queue.lock;flock -n 4
trap 'echo FAILED > logs/gtdb-5m-midpoint-v1/status' ERR
for gpu in 0 1 7;do
 read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
 active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
 [[ -z "$active" ]] && ((mem<1000 && util<10))
done
echo REGISTERING > logs/gtdb-5m-midpoint-v1/status
python scripts/gtdb_5m_midpoint/prepare.py
names=(5m-lr1e-3 5m-lr1e-4 5m-lr3e-4);gpus=(0 1 7)
echo EVALUATING > logs/gtdb-5m-midpoint-v1/status
pids=()
for i in 0 1 2;do
 (
  export CUDA_VISIBLE_DEVICES="${gpus[$i]}"
  cd vendor/savanna
  if [[ ! -f "../../reports/gtdb-5m-midpoint-v1/${names[$i]}/result.json" ]];then
   python launch.py ../../scripts/gtdb_5m_midpoint/run.py -d ../../configs "gtdb-5m-midpoint-v1/${names[$i]}.yml"
  fi
  GTDB_MIDPOINT_VERIFY=1 python launch.py ../../scripts/gtdb_5m_midpoint/run.py -d ../../configs "gtdb-5m-midpoint-v1/${names[$i]}.yml"
 ) >> "logs/gtdb-5m-midpoint-v1/${names[$i]}.log" 2>&1 &
 pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
python scripts/gtdb_5m_midpoint/report.py
echo VERIFIED_COMPLETE > logs/gtdb-5m-midpoint-v1/status
