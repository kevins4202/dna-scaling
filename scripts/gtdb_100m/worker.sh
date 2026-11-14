#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
name=${1:?pass one assigned 100M trial}
node=$(hostname -s)
case "$node:$name" in
 presto:100m-lr3e-4|presto:100m-lr6e-4|vivace:100m-lr1e-3) ;;
 *) echo "Trial is not assigned to this host" >&2;exit 2;;
esac
if [[ -d /usr/local/cuda-12.6 ]];then export CUDA_HOME=/usr/local/cuda-12.6;else export CUDA_HOME=/home/ksong37/cis6200/toolchains/cuda-12.6;fi
source scripts/gpu7_env.sh
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export WANDB_BASE_URL=https://api.forge.coreweave.com
export WANDB_DIR=/home/ksong37/cis6200/logs/gtdb-100m-v1
unset WANDB_MODE
mkdir -p logs/gtdb-100m-v1 logs/research
exec 9>"logs/gtdb-100m-v1/$name.lock"
flock -n 9 || exit 0
status="logs/gtdb-100m-v1/$name.status"
trap 'echo FAILED > "$status"' ERR
trap 'echo STOPPED > "$status";exit 143' TERM INT
if [[ -f "reports/gtdb-100m-v1/$name/complete.json" ]];then echo VERIFIED_COMPLETE > "$status";exit 0;fi
python - <<'PY'
import wandb
assert wandb.Api().default_entity=='ksong_'
PY
echo WAITING_FOR_IDLE_GPU > "$status"
selected=""
while [[ -z "$selected" ]];do
 for gpu in 0 1 2 3 4 5 6 7;do
  exec 8>"logs/research/gpu-$gpu.lock"
  if ! flock -n 8;then exec 8>&-;continue;fi
  read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
  if ((mem<1000 && util<10)) && [[ -z "$active" ]];then selected=$gpu;break;fi
  flock -u 8;exec 8>&-
 done
 if [[ -z "$selected" ]];then sleep 15;fi
done
export CUDA_VISIBLE_DEVICES="$selected"
echo "$selected" > "logs/gtdb-100m-v1/$name.gpu"
echo TRAINING > "$status"
(cd vendor/savanna;python launch.py ../../scripts/gtdb_100m/run.py -d ../../configs "gtdb-100m-v1/$name.yml") >> "logs/gtdb-100m-v1/$name.log" 2>&1
echo VERIFYING_FINAL_CHECKPOINT > "$status"
(cd vendor/savanna;CIS6200_GTDB_VERIFY=1 python launch.py ../../scripts/gtdb_100m/run.py -d ../../configs "gtdb-100m-v1/$name.yml") >> "logs/gtdb-100m-v1/$name-verification.log" 2>&1
echo VERIFIED_COMPLETE > "$status"
