#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
source scripts/gpu7_env.sh
mkdir -p logs/gtdb-7b-reference-v1 logs/research logs/distance-2048-v1
exec 9>logs/research/queue.lock;flock -n 9
exec 8>logs/distance-2048-v1/queue.lock;flock -n 8
exec 7>logs/research/gpu-7.lock;flock -n 7
exec 5>logs/research/gpu-0.lock;flock -n 5
exec 4>logs/research/gpu-1.lock;flock -n 4
exec 3>logs/research/gpu-2.lock;flock -n 3
exec 6>logs/gtdb-7b-reference-v1/queue.lock;flock -n 6
trap 'echo FAILED > logs/gtdb-7b-reference-v1/status' ERR
export PYTHONPATH="$PWD/vendor/evo2:$PWD/vendor/vortex"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for gpu in 0 1 2 7;do
 read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
 active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
 [[ -z "$active" ]] && ((mem<1000 && util<10))
done
echo REGISTERING > logs/gtdb-7b-reference-v1/status
.venv-evo2/bin/python scripts/gtdb_7b/prepare.py
if [[ ! -f reports/gtdb-7b-reference-v1/result.json ]];then
 echo PREFLIGHT > logs/gtdb-7b-reference-v1/status
 CUDA_VISIBLE_DEVICES=7 GTDB7B_SHARD=3 GTDB7B_PREFLIGHT=1 .venv-evo2/bin/python -u scripts/gtdb_7b/run.py >> logs/gtdb-7b-reference-v1/preflight.log 2>&1
 echo EVALUATING > logs/gtdb-7b-reference-v1/status
 pids=();gpus=(0 1 2 7)
 for shard in 0 1 2 3;do
  CUDA_VISIBLE_DEVICES="${gpus[$shard]}" GTDB7B_SHARD="$shard" .venv-evo2/bin/python -u scripts/gtdb_7b/run.py >> "logs/gtdb-7b-reference-v1/shard$shard.log" 2>&1 &
  pids+=("$!")
 done
 for pid in "${pids[@]}";do wait "$pid";done
 .venv-evo2/bin/python scripts/gtdb_7b/merge.py
fi
echo VERIFYING_FRESH_RELOAD > logs/gtdb-7b-reference-v1/status
CUDA_VISIBLE_DEVICES=7 GTDB7B_VERIFY=1 .venv-evo2/bin/python -u scripts/gtdb_7b/run.py >> logs/gtdb-7b-reference-v1/verification.log 2>&1
.venv-evo2/bin/python scripts/gtdb_7b/finish.py
echo VERIFIED_COMPLETE > logs/gtdb-7b-reference-v1/status
