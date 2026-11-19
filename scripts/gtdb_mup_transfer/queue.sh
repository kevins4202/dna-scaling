#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
[[ $(hostname -s) == presto ]]
mkdir -p logs/gtdb-25m-mup-transfer-v1 logs/research
export CUDA_HOME=/home/ksong37/cis6200/toolchains/cuda-12.6
source scripts/gpu7_env.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_DIR=/home/ksong37/cis6200/logs/gtdb-25m-mup-transfer-v1
export PYTHONPATH="/home/ksong37/cis6200/third_party/mup:$PYTHONPATH"
unset WANDB_MODE GTDB_MUP_MODE GTDB_MUP_COORD_SEED
exec python scripts/gtdb_mup_transfer/launcher.py
