#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
width=$1;gpu=$2
mkdir -p logs/gtdb-mup-initialization-audit-v1 logs/research
exec 9>logs/gtdb-mup-initialization-audit-v1/width-$width.lock;flock -n 9
exec 8>logs/research/gpu-$gpu.lock;flock -n 8
[[ -z $(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits) ]]
export CUDA_HOME=/home/ksong37/cis6200/toolchains/cuda-12.6
source scripts/gpu7_env.sh
export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_DIR=/home/ksong37/cis6200/logs/gtdb-mup-initialization-audit-v1 GTDB_MUP_MODE=coord
unset WANDB_MODE
run_case() {
 local variant=$1 seed=$2
 (cd vendor/savanna;MUP_AUDIT_VARIANT=$variant GTDB_MUP_COORD_SEED=$seed python launch.py ../../scripts/gtdb_mup_audit/run.py -d ../../configs gtdb-5m-mup-v1/coord-w$width.yml) >logs/gtdb-mup-initialization-audit-v1/$variant-w$width-s$seed.log 2>&1
}
if [[ $width == 384 ]];then
 run_case poison 6201
 run_case poison-zero 6201
 run_case baseline 6201
fi
for seed in 6200 6201;do run_case zero $seed;done
