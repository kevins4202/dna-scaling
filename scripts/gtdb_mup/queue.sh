#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
case $(hostname -s) in
 vivace) export CUDA_HOME=/usr/local/cuda-12.6;;
 presto) export CUDA_HOME=/home/ksong37/cis6200/toolchains/cuda-12.6;;
 *) exit 2;;
esac
mkdir -p logs/gtdb-5m-mup-v1 logs/research
source scripts/gpu7_env.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_DIR=/home/ksong37/cis6200/logs/gtdb-5m-mup-v1
export PYTHONPATH="/home/ksong37/cis6200/third_party/mup:$PYTHONPATH"
unset WANDB_MODE GTDB_MUP_MODE GTDB_MUP_COORD_SEED
exec python scripts/gtdb_mup/launcher.py
