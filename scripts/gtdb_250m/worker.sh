#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
[[ $(hostname -s) == vivace ]]
name=${1:?trial};gpu=${2:?physical GPU}
case "$name:$gpu" in 250m-lr3e-4:5|250m-lr1e-3:6|250m-lr3e-3:7) ;; *) exit 2;;esac
export CUDA_HOME=/usr/local/cuda-12.6
source scripts/gpu7_env.sh
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_DIR=/home/ksong37/cis6200/logs/gtdb-250m-v1
unset WANDB_MODE CIS6200_GTDB_VERIFY
mkdir -p logs/gtdb-250m-v1 logs/research
exec 9>"logs/gtdb-250m-v1/$name.lock";flock -n 9
exec 8>"logs/research/gpu-$gpu.lock";flock -n 8
status="logs/gtdb-250m-v1/$name.status"
trap 'echo FAILED > "$status"' ERR
trap 'echo STOPPED > "$status";exit 143' TERM INT
read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z "$active" ]] && ((mem<1000 && util<10))
echo "$gpu" > "logs/gtdb-250m-v1/$name.gpu"
echo TRAINING_TO_2_5B_SCREEN > "$status"
(cd vendor/savanna;GTDB250_SCREEN=1 python launch.py ../../scripts/gtdb_250m/run.py -d ../../configs "gtdb-250m-v1/$name.yml") >> "logs/gtdb-250m-v1/$name.log" 2>&1
echo SCREENED_AWAITING_SELECTION > "$status"
