#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
study=${1:?}; name=${2:?}; gpu=${3:?}; layers=${4:?}; width=${5:?}
lw="L${layers}-w${width}"
mkdir -p "logs/$study/$lw" logs/research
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
export CUDA_VISIBLE_DEVICES="$gpu" COMPLETEP_STUDY="$study" COMPLETEP_CELL="$name" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_DIR="/home/ksong37/cis6200/logs/$study"
unset WANDB_MODE
phase() {
  local mode=$1
  echo "RUNNING_$mode" > "$status"
  if python scripts/gtdb_completep/check_phase.py "$study" "$name" "$mode"; then
    :
  else
    code=$?
    if [[ "$code" == 3 ]]; then return 0; else return "$code"; fi
  fi
  (cd vendor/savanna; GTDB_COMPLETEP_MODE="$mode" python launch.py ../../scripts/gtdb_completep/run.py -d ../../configs "$study/$name.yml") >"logs/$study/$lw/$name-$mode.log" 2>&1
}
for mode in smoke smoke-verify train verify; do phase "$mode"; done
echo VERIFIED_COMPLETE > "$status"
