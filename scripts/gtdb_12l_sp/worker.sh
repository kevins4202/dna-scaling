#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
study=${1:?}; name=${2:?}; gpu=${3:?}
mkdir -p "logs/$study" logs/research
exec 9>"logs/$study/$name.lock"; flock -n 9
status="logs/$study/$name.status"
trap 'echo FAILED > "$status"' ERR
exec 8>"logs/research/gpu-$gpu.lock"; flock 8
if [[ -d /usr/local/cuda-12.6 ]]; then
  export CUDA_HOME=/usr/local/cuda-12.6
else
  export CUDA_HOME=/usr/local/cuda-12.4
fi
source scripts/gpu7_env.sh
export CUDA_VISIBLE_DEVICES="$gpu" SP12L_STUDY="$study" SP12L_CELL="$name" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_DIR="/home/ksong37/cis6200/logs/$study"
unset WANDB_MODE
for mode in smoke smoke-verify train verify; do
  echo "RUNNING_$mode" > "$status"
  (cd vendor/savanna; SP12L_MODE="$mode" python launch.py ../../scripts/gtdb_12l_sp/run.py -d ../../configs "$study/$name.yml") >"logs/$study/$name-$mode.log" 2>&1
done
echo VERIFIED_COMPLETE > "$status"
