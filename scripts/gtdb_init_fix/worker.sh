#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
name=${1:?trial}; gpu=${2:?physical GPU}
case "$name:$gpu" in 100m-lr3e-4:7|100m-lr1e-3:4) ;; *) exit 2;; esac
export CUDA_HOME=/home/ksong37/cis6200/toolchains/cuda-12.6
source scripts/gpu7_env.sh
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export WANDB_BASE_URL=https://api.forge.coreweave.com
export WANDB_DIR=/home/ksong37/cis6200/logs/gtdb-100m-v1
unset WANDB_MODE
exec 9>"logs/gtdb-100m-v1/$name.lock"
flock -n 9 || exit 0
status="logs/gtdb-100m-v1/$name.status"
trap 'echo FAILED > "$status"' ERR
trap 'echo STOPPED > "$status";exit 143' TERM INT
if [[ -f "reports/gtdb-100m-v1/$name/complete.json" ]];then echo VERIFIED_COMPLETE > "$status";exit 0;fi
exec 8>"logs/research/gpu-$gpu.lock"
flock -n 8
read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z "$active" ]] && ((mem<1000 && util<10))
export CUDA_VISIBLE_DEVICES="$gpu"
echo "$gpu" > "logs/gtdb-100m-v1/$name.gpu"
echo STARTING_CORRECTED_INITIALIZATION > "$status"
(cd vendor/savanna;python launch.py ../../scripts/gtdb_init_fix/run.py -d ../../configs "gtdb-100m-v1/$name.yml") >> "logs/gtdb-100m-v1/$name-corrected.log" 2>&1
echo VERIFYING_FINAL_CHECKPOINT > "$status"
(cd vendor/savanna;CIS6200_GTDB_VERIFY=1 python launch.py ../../scripts/gtdb_init_fix/run.py -d ../../configs "gtdb-100m-v1/$name.yml") >> "logs/gtdb-100m-v1/$name-corrected-verification.log" 2>&1
echo VERIFIED_COMPLETE > "$status"
