#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
model_id=${1:?}; gpu=${2:?}; study=depth-24l-bench-v1
mkdir -p "logs/$study" logs/research
exec 9>"logs/$study/$model_id.lock"; flock -n 9
status="logs/$study/$model_id.status"
trap 'echo FAILED > "$status"' ERR
exec 8>"logs/research/gpu-$gpu.lock"; flock 8
while true; do
  active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
  read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  if [[ -z "$active" ]] && ((mem < 1000 && util < 10)); then break; fi
  echo WAITING_FOR_GPU > "$status"; sleep 15
done
export CUDA_HOME=/usr/local/cuda-12.6
source scripts/gpu7_env.sh
export CUDA_VISIBLE_DEVICES="$gpu" DEPTH24L_MODEL_ID="$model_id" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_DIR=/home/ksong37/cis6200/logs/$study
unset WANDB_MODE
echo RUNNING_DEPTH24L_BENCH > "$status"
(cd vendor/savanna; python launch.py ../../scripts/depth_24l_bench/run.py -d ../../configs "$study/$model_id.yml") >"logs/$study/$model_id.log" 2>&1
echo DEPTH24L_BENCH_VERIFIED_COMPLETE > "$status"
