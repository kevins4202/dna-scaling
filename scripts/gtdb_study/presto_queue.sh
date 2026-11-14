#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
[[ $(hostname -s) == presto ]]
export CUDA_HOME=/home/ksong37/cis6200/toolchains/cuda-12.6
source scripts/gpu7_env.sh
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export WANDB_BASE_URL=https://api.forge.coreweave.com
export WANDB_DIR=/home/ksong37/cis6200/logs/gtdb-5m-lr-v1
mkdir -p logs/gtdb-5m-lr-v1 logs/research
exec 9>logs/gtdb-5m-lr-v1/presto-queue.lock
flock -n 9 || exit 0
trap 'echo FAILED_PRESTO > logs/gtdb-5m-lr-v1/status' ERR
trap 'echo STOPPED_PRESTO > logs/gtdb-5m-lr-v1/status; exit 143' TERM INT
# Reuse the frozen corpus and settings. No archive download or preparation.
python - <<'PY'
import hashlib,json,pathlib
root=pathlib.Path.cwd()
assert json.loads((root/'reports/gtdb-5m-lr-v1/vivace-cancelled.json').read_text())['process_group_exited']
for path in ['run-protocol.json','dataset.json']:
 for name,h in json.loads((root/'reports/gtdb-5m-lr-v1'/path).read_text())['files_sha256'].items():
  with (root/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,name
PY
# Full trials require online W&B authentication before acquiring a GPU.
python - <<'PY'
import wandb
assert wandb.Api().default_entity=='ksong_'
PY
exec 8>logs/research/gpu-0.lock
flock 8
while true;do
 read -r mem util < <(nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
 active=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)
 if ((mem<1000 && util<10)) && [[ -z "$active" ]]; then break; fi
 echo WAITING_FOR_PRESTO_GPU0 > logs/gtdb-5m-lr-v1/status
 sleep 15
done
export CUDA_VISIBLE_DEVICES=0
printf '0\n' > logs/gtdb-5m-lr-v1/physical-gpu
launch(){
 local label=$1
 (cd vendor/savanna; python launch.py ../../scripts/gtdb_study/run.py -d ../../configs "gtdb-5m-lr-v1/5m-$label.yml")
}
if [[ ! -f reports/gtdb-5m-lr-v1/smoke-5m-lr1e-4/complete.json ]]; then
 echo SMOKE_CHECK_PRESTO > logs/gtdb-5m-lr-v1/status
 CIS6200_GTDB_SMOKE=1 launch lr1e-4 > logs/gtdb-5m-lr-v1/smoke.log 2>&1
 CIS6200_GTDB_SMOKE=1 CIS6200_GTDB_VERIFY=1 launch lr1e-4 > logs/gtdb-5m-lr-v1/smoke-verification.log 2>&1
fi
for label in lr1e-4 lr3e-4 lr1e-3;do
 if [[ -f "reports/gtdb-5m-lr-v1/5m-$label/complete.json" ]];then continue;fi
 echo "TRAINING_PRESTO_5M_$label" > logs/gtdb-5m-lr-v1/status
 launch "$label" >> "logs/gtdb-5m-lr-v1/5m-$label.log" 2>&1
 echo "VERIFYING_PRESTO_5M_$label" > logs/gtdb-5m-lr-v1/status
 CIS6200_GTDB_VERIFY=1 launch "$label" >> "logs/gtdb-5m-lr-v1/5m-$label-verification.log" 2>&1
done
python scripts/gtdb_study/finish.py
echo VERIFIED_COMPLETE_PRESTO > logs/gtdb-5m-lr-v1/status
