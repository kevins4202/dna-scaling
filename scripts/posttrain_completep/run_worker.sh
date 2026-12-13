#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
script_rel=${1:?}; cfg_rel=${2:?}; gpu=${3:?}; log_name=${4:?}
study=${POSTTRAIN_STUDY:-posttrain-completep-12l-w1024-v1}
mkdir -p "logs/$study" logs/research
exec 8>"logs/research/gpu-$gpu.lock"; flock 8
if [[ -d /usr/local/cuda-12.6 ]]; then
  export CUDA_HOME=/usr/local/cuda-12.6
else
  export CUDA_HOME=/usr/local/cuda-12.4
fi
source scripts/gpu7_env.sh
export CUDA_VISIBLE_DEVICES="$gpu" POSTTRAIN_STUDY="$study" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
(cd vendor/savanna; python launch.py "../../$script_rel" -d ../../configs "$cfg_rel") >"logs/$study/$log_name.log" 2>&1
