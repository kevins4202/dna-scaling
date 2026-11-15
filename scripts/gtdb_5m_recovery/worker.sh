#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
[[ $(hostname -s) == vivace ]]
export CUDA_HOME=/usr/local/cuda-12.6
source scripts/gpu7_env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_BASE_URL=https://api.forge.coreweave.com
export WANDB_DIR=/home/ksong37/cis6200/logs/gtdb-5m-lr-wd-v1
unset WANDB_MODE
mkdir -p logs/gtdb-5m-init-recovery-v1 logs/gtdb-5m-lr-wd-v1 logs/research
exec 9>logs/gtdb-5m-lr-wd-v1/queue.lock;flock -n 9
exec 8>logs/research/gpu-7.lock;flock -n 8
exec 7>logs/gtdb-5m-init-recovery-v1/worker.lock;flock -n 7
status=logs/gtdb-5m-init-recovery-v1/status
trap 'echo FAILED > "$status"' ERR
trap 'echo STOPPED > "$status";exit 143' TERM INT
read -r mem util < <(nvidia-smi -i 7 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
active=$(nvidia-smi -i 7 --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z "$active" ]] && ((mem<1000 && util<10))
python -c 'import wandb;assert wandb.Api().default_entity=="ksong_"'
echo TRAINING > "$status"
(cd vendor/savanna;python launch.py ../../scripts/gtdb_5m_recovery/run.py -d ../../configs gtdb-5m-lr-wd-v1/5m-lr3e-3-wd1e-1.yml) >> logs/gtdb-5m-init-recovery-v1/training.log 2>&1
echo VERIFYING_FINAL_CHECKPOINT > "$status"
(cd vendor/savanna;CIS6200_GTDB_VERIFY=1 python launch.py ../../scripts/gtdb_5m_recovery/run.py -d ../../configs gtdb-5m-lr-wd-v1/5m-lr3e-3-wd1e-1.yml) >> logs/gtdb-5m-init-recovery-v1/verification.log 2>&1
echo VERIFIED_COMPLETE > "$status"
