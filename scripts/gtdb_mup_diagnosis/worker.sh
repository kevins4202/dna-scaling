#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
width=${1:?};gpu=${2:?}
case "$width:$gpu" in 224:2|384:3|512:4) ;; *) exit 2;;esac
mkdir -p logs/gtdb-mup-coordinate-diagnosis-v1 logs/research
exec 9>"logs/gtdb-mup-coordinate-diagnosis-v1/width-$width.lock";flock -n 9
exec 8>"logs/research/gpu-$gpu.lock";flock -n 8
[[ -z $(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits) ]]
export CUDA_HOME=/home/ksong37/cis6200/toolchains/cuda-12.6
source scripts/gpu7_env.sh
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_DIR=/home/ksong37/cis6200/logs/gtdb-mup-coordinate-diagnosis-v1 GTDB_MUP_MODE=coord
unset WANDB_MODE
if [[ $width == 384 ]];then
 (cd vendor/savanna; MUP_DIAG_VARIANT=cold3 GTDB_MUP_COORD_SEED=6201 python launch.py ../../scripts/gtdb_mup_diagnosis/run.py -d ../../configs "gtdb-5m-mup-v1/coord-w$width.yml") > "logs/gtdb-mup-coordinate-diagnosis-v1/cold3-w$width-s6201.log" 2>&1
fi
for seed in 6200 6201;do
 (cd vendor/savanna; MUP_DIAG_VARIANT=recipe33 GTDB_MUP_COORD_SEED="$seed" python launch.py ../../scripts/gtdb_mup_diagnosis/run.py -d ../../configs "gtdb-5m-mup-v1/coord-w$width.yml") > "logs/gtdb-mup-coordinate-diagnosis-v1/recipe33-w$width-s$seed.log" 2>&1
done
