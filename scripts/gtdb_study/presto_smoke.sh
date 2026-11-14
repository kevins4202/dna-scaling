#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
export CUDA_HOME=/home/ksong37/cis6200/toolchains/cuda-12.6
source scripts/gpu7_env.sh
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export WANDB_BASE_URL=https://api.forge.coreweave.com
export WANDB_MODE=offline
export WANDB_DIR=/home/ksong37/cis6200/logs/gtdb-5m-lr-v1
mkdir -p logs/gtdb-5m-lr-v1 logs/research
exec 9>logs/gtdb-5m-lr-v1/presto-smoke.lock
flock -n 9
exec 8>logs/research/gpu-0.lock
flock -n 8
read -r mem util < <(nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
active=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z "$active" ]] && ((mem<1000 && util<10))
export CUDA_VISIBLE_DEVICES=0
trap 'echo FAILED_PRESTO_SMOKE > logs/gtdb-5m-lr-v1/status' ERR
echo SMOKE_CHECK_PRESTO_OFFLINE > logs/gtdb-5m-lr-v1/status
launch(){
 (cd vendor/savanna; python launch.py ../../scripts/gtdb_study/run.py -d ../../configs gtdb-5m-lr-v1/5m-lr1e-4.yml)
}
CIS6200_GTDB_SMOKE=1 launch > logs/gtdb-5m-lr-v1/smoke.log 2>&1
CIS6200_GTDB_SMOKE=1 CIS6200_GTDB_VERIFY=1 launch > logs/gtdb-5m-lr-v1/smoke-verification.log 2>&1
echo READY_PRESTO_AWAITING_WANDB_AUTHORIZATION > logs/gtdb-5m-lr-v1/status
