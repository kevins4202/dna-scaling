#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
name=${1:?};gpu=${2:?};width=${3:?};study=gtdb-official-mup-grid-v1
mkdir -p "logs/$study/w$width" logs/research
exec 9>"logs/$study/$name.lock";flock -n 9
status="logs/$study/$name.status"
trap 'echo FAILED > "$status"' ERR
exec 8>"logs/research/gpu-$gpu.lock";flock 8
while true;do
 active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
 read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
 if [[ -z "$active" ]] && ((mem<1000 && util<10));then break;fi
 echo WAITING_FOR_GPU > "$status";sleep 15
done
if [[ $(hostname -s) == presto ]];then export CUDA_HOME=/home/ksong37/cis6200/toolchains/cuda-12.6;else export CUDA_HOME=/usr/local/cuda-12.6;fi
source scripts/gpu7_env.sh
export CUDA_VISIBLE_DEVICES="$gpu" MUP_GRID_WIDTH="$width" MUP_GRID_CELL="$name" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_DIR=/home/ksong37/cis6200/logs/$study
unset WANDB_MODE
phase(){
 local mode=$1
 echo "RUNNING_$mode" > "$status"
 if python scripts/gtdb_mup_grid/check_phase.py "$name" "$mode";then :;else code=$?;if [[ "$code" == 3 ]];then return 0;else return "$code";fi;fi
 (cd vendor/savanna;GTDB_MUP_MODE="$mode" python launch.py ../../scripts/gtdb_mup_grid/run.py -d ../../configs "$study/$name.yml") >"logs/$study/w$width/$name-$mode.log" 2>&1
}
# One canonical capture per width on its assigned host; all budgets share it.
( exec 7>"logs/$study/capture-w$width.lock";flock 7;phase capture )
for mode in smoke smoke-verify train verify;do phase "$mode";done
echo VERIFIED_COMPLETE > "$status"
