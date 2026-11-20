#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
[[ $(hostname -s) == presto ]]
name=${1:?};gpu=${2:?};study=gtdb-official-mup-lr-transfer-v2
case "$name:$gpu" in 5m-lr3e3:2)width=224;;26m-lr1e4:3|26m-lr1e3:4|26m-lr3e3:6)width=512;;*)exit 2;;esac
mkdir -p "logs/$study/w$width" logs/research
exec 9>"logs/$study/$name.lock";flock -n 9
status="logs/$study/$name.status"
trap 'echo FAILED > "$status"' ERR
trap 'touch "logs/'"$study"'/w'"$width"'/STOP";echo STOP_REQUESTED > "$status";exit 143' TERM INT
exec 8>"logs/research/gpu-$gpu.lock";flock 8
while true;do
 active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
 read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
 if [[ -z "$active" ]] && ((mem<1000 && util<10));then break;fi
 echo WAITING_FOR_GPU > "$status";sleep 15
done
export CUDA_HOME=/home/ksong37/cis6200/toolchains/cuda-12.6
source scripts/gpu7_env.sh
export CUDA_VISIBLE_DEVICES="$gpu" MUP_LR_TRANSFER_WIDTH="$width" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_DIR=/home/ksong37/cis6200/logs/$study
unset WANDB_MODE
for mode in smoke smoke-verify train verify;do
 echo "RUNNING_$mode" > "$status"
 if python scripts/gtdb_mup_lr_transfer/check_phase.py "$name" "$mode";then :;else code=$?;if [[ "$code" == 3 ]];then continue;else exit "$code";fi;fi
 (cd vendor/savanna;GTDB_MUP_MODE="$mode" python launch.py ../../scripts/gtdb_mup_lr_transfer/run.py -d ../../configs "$study/$name.yml") >"logs/$study/w$width/$name-$mode.log" 2>&1
done
echo VERIFIED_COMPLETE > "$status"
