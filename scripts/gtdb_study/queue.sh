#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
export CUDA_HOME=/usr/local/cuda-12.6
source scripts/gpu7_env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export WANDB_BASE_URL=https://api.forge.coreweave.com
export WANDB_DIR=/home/ksong37/cis6200/logs/gtdb-5m-lr-v1
mkdir -p logs/gtdb-5m-lr-v1 logs/research reports/gtdb-5m-lr-v1
exec 9>logs/gtdb-5m-lr-v1/queue.lock
flock -n 9 || exit 0
trap 'echo FAILED > logs/gtdb-5m-lr-v1/status' ERR
trap 'echo STOPPED > logs/gtdb-5m-lr-v1/status; exit 143' TERM INT
echo PREPARING_DATA > logs/gtdb-5m-lr-v1/status
# The existing download owns its own lock. Do not start a duplicate transfer.
while true; do
 if [[ -f data/gtdb-study-v1/v220_update.tar ]] && [[ $(stat -c %s data/gtdb-study-v1/v220_update.tar) -eq 25597573120 ]]; then break; fi
 if ! flock -n logs/gtdb-5m-lr-v1/download.lock true; then sleep 15; continue; fi
 echo DOWNLOAD_INCOMPLETE > logs/gtdb-5m-lr-v1/status
 exit 1
done
python -u scripts/gtdb_study/prepare.py
python scripts/gtdb_study/freeze.py
echo WAITING_FOR_ONE_IDLE_GPU > logs/gtdb-5m-lr-v1/status
# A GPU lock coordinates our project jobs. Device memory/utilization and active
# compute processes protect workloads launched by other users or projects.
selected_gpu=""
while [[ -z "$selected_gpu" ]]; do
 for gpu in 0 1 2 3 4 5 6 7; do
  exec 8>"logs/research/gpu-$gpu.lock"
  if ! flock -n 8; then exec 8>&-; continue; fi
  read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
  if ((mem<1000 && util<10)) && [[ -z "$active" ]]; then
   selected_gpu=$gpu
   break
  fi
  flock -u 8; exec 8>&-
 done
 if [[ -z "$selected_gpu" ]]; then sleep 15; fi
done
export CUDA_VISIBLE_DEVICES="$selected_gpu"
echo "$selected_gpu" > logs/gtdb-5m-lr-v1/physical-gpu
launch(){
 local label=$1
 (cd vendor/savanna; python launch.py ../../scripts/gtdb_study/run.py -d ../../configs "gtdb-5m-lr-v1/5m-$label.yml")
}
echo SMOKE_CHECK > logs/gtdb-5m-lr-v1/status
if [[ ! -f reports/gtdb-5m-lr-v1/smoke-5m-lr1e-4/complete.json ]]; then
 CIS6200_GTDB_SMOKE=1 launch lr1e-4 > logs/gtdb-5m-lr-v1/smoke.log 2>&1
 CIS6200_GTDB_SMOKE=1 CIS6200_GTDB_VERIFY=1 launch lr1e-4 > logs/gtdb-5m-lr-v1/smoke-verification.log 2>&1
fi
for label in lr1e-4 lr3e-4 lr1e-3; do
 if [[ -f "reports/gtdb-5m-lr-v1/5m-$label/complete.json" ]]; then continue; fi
 echo "TRAINING_5M_$label" > logs/gtdb-5m-lr-v1/status
 launch "$label" >> "logs/gtdb-5m-lr-v1/5m-$label.log" 2>&1
 echo "VERIFYING_5M_$label" > logs/gtdb-5m-lr-v1/status
 CIS6200_GTDB_VERIFY=1 launch "$label" >> "logs/gtdb-5m-lr-v1/5m-$label-verification.log" 2>&1
done
python scripts/gtdb_study/finish.py
echo VERIFIED_COMPLETE > logs/gtdb-5m-lr-v1/status
