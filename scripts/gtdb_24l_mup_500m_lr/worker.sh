#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
name=${1:?}; gpu=${2:?}; study=gtdb-24l-mup-500m-lr-v1
mkdir -p "logs/$study/$name" logs/research
exec 9>"logs/$study/$name.lock"; flock -n 9
status="logs/$study/$name.status"
trap 'echo FAILED > "$status"' ERR
exec 8>"logs/research/gpu-$gpu.lock"; flock 8
while true; do
  active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
  read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  if [[ -z "$active" ]] && ((mem < 1000 && util < 10)); then break; fi
  echo WAITING_FOR_GPU > "$status"; sleep 15
done
if [[ -d /usr/local/cuda-12.6 ]]; then
  export CUDA_HOME=/usr/local/cuda-12.6
else
  export CUDA_HOME=/usr/local/cuda-12.4
fi
source scripts/gpu7_env.sh
export CUDA_VISIBLE_DEVICES="$gpu" MUP_500M_CELL="$name" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_DIR=/home/ksong37/cis6200/logs/$study
unset WANDB_MODE
if [[ ! -f "reports/$study/$name/step15258-checkpoint.json" ]]; then
  echo RUNNING_train > "$status"
  (cd vendor/savanna; GTDB_MUP_MODE=train python launch.py ../../scripts/gtdb_24l_mup_500m_lr/run.py -d ../../configs "$study/$name.yml") >"logs/$study/$name/train.log" 2>&1
fi
if [[ ! -f "reports/$study/$name/complete.json" ]]; then
  echo RUNNING_verify > "$status"
  (cd vendor/savanna; GTDB_MUP_MODE=verify python launch.py ../../scripts/gtdb_24l_mup_500m_lr/run.py -d ../../configs "$study/$name.yml") >"logs/$study/$name/verify.log" 2>&1
fi
echo VERIFIED_COMPLETE > "$status"
