#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
[[ $(hostname -s) == presto ]]
export CUDA_HOME=/home/ksong37/cis6200/toolchains/cuda-12.6
source scripts/gpu7_env.sh
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export WANDB_BASE_URL=https://api.forge.coreweave.com
export WANDB_DIR=/home/ksong37/cis6200/logs/gtdb-5m-lr-wd-v1
unset WANDB_MODE
mkdir -p logs/gtdb-5m-lr-wd-v1 logs/research reports/gtdb-5m-lr-wd-v1
exec 9>logs/gtdb-5m-lr-wd-v1/queue.lock
flock -n 9 || exit 0
trap 'echo FAILED_QUEUE > logs/gtdb-5m-lr-wd-v1/status' ERR
trap 'echo STOPPED > logs/gtdb-5m-lr-wd-v1/status; exit 143' TERM INT
python scripts/gtdb_lr_wd/register.py
python - <<'PY'
import wandb
assert wandb.Api().default_entity=='ksong_'
PY
echo WAITING_FOR_ONE_IDLE_PRESTO_GPU > logs/gtdb-5m-lr-wd-v1/status
selected_gpu=""
while [[ -z "$selected_gpu" ]];do
 for gpu in 0 1 2 3 4 5 6 7;do
  exec 8>"logs/research/gpu-$gpu.lock"
  if ! flock -n 8;then exec 8>&-;continue;fi
  read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
  if ((mem<1000 && util<10)) && [[ -z "$active" ]];then selected_gpu=$gpu;break;fi
  flock -u 8;exec 8>&-
 done
 if [[ -z "$selected_gpu" ]];then sleep 15;fi
done
export CUDA_VISIBLE_DEVICES="$selected_gpu"
echo "$selected_gpu" > logs/gtdb-5m-lr-wd-v1/physical-gpu
launch(){
 local name=$1
 (cd vendor/savanna;python launch.py ../../scripts/gtdb_lr_wd/run.py -d ../../configs "gtdb-5m-lr-wd-v1/$name.yml")
}
failed=0
for name in 5m-lr1e-3-wd1e-2 5m-lr3e-3-wd1e-1 5m-lr3e-3-wd1e-2;do
 mkdir -p "reports/gtdb-5m-lr-wd-v1/$name"
 if [[ -f "reports/gtdb-5m-lr-wd-v1/$name/complete.json" ]];then continue;fi
 if [[ -f "reports/gtdb-5m-lr-wd-v1/$name/failed.json" ]];then failed=1;continue;fi
 echo "TRAINING_$name" > logs/gtdb-5m-lr-wd-v1/status
 rc=0
 if launch "$name" >> "logs/gtdb-5m-lr-wd-v1/$name.log" 2>&1;then
  echo "VERIFYING_$name" > logs/gtdb-5m-lr-wd-v1/status
  if CIS6200_GTDB_VERIFY=1 launch "$name" >> "logs/gtdb-5m-lr-wd-v1/$name-verification.log" 2>&1;then continue;else rc=$?;fi
 else rc=$?;fi
 failed=1
 python - "$name" "$rc" <<'PY'
import json,pathlib,sys
name,code=sys.argv[1:]
p=pathlib.Path('reports/gtdb-5m-lr-wd-v1')/name/'failed.json'
p.write_text(json.dumps({'trial':name,'exit_code':int(code),'reason':'Training or strict replay exited unsuccessfully; logs and any checkpoints preserved; no automatic LR reduction or changed scientific conditions'},indent=2)+'\n')
PY
done
python scripts/gtdb_lr_wd/finish.py
if ((failed));then echo COMPLETED_WITH_FAILED_TRIALS > logs/gtdb-5m-lr-wd-v1/status;else echo VERIFIED_COMPLETE > logs/gtdb-5m-lr-wd-v1/status;fi
