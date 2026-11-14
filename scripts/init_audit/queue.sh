#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
export CUDA_HOME=/home/ksong37/cis6200/toolchains/cuda-12.6
source scripts/gpu7_env.sh
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p reports/gtdb-initialization-audit-v1 logs/gtdb-initialization-audit-v1 logs/research
exec 9>logs/gtdb-initialization-audit-v1/queue.lock;flock -n 9
exec 8>logs/research/gpu-7.lock;flock -n 8
read mem util < <(nvidia-smi -i 7 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
active=$(nvidia-smi -i 7 --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z "$active" ]] && ((mem<1000 && util<10))
export CUDA_VISIBLE_DEVICES=7
for item in lr3e-4:a lr6e-4:b lr6e-4:c;do
 rate=${item%:*};rep=${item#*:};export CIS6200_INIT_AUDIT_LABEL="$rate-$rep"
 [[ ! -f "reports/gtdb-initialization-audit-v1/$CIS6200_INIT_AUDIT_LABEL.json" ]] || continue
 export MASTER_PORT=29872
 (cd vendor/savanna;python launch.py ../../scripts/init_audit/capture.py -d ../../configs "gtdb-100m-v1/100m-$rate.yml") >> "logs/gtdb-initialization-audit-v1/$CIS6200_INIT_AUDIT_LABEL.log" 2>&1
done
