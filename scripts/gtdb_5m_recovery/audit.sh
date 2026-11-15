#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
export CUDA_HOME=/usr/local/cuda-12.6
source scripts/gpu7_env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MASTER_PORT=29885
mkdir -p logs/gtdb-5m-init-recovery-v1 logs/research
exec 9>logs/gtdb-5m-init-recovery-v1/audit.lock;flock -n 9
exec 8>logs/research/gpu-7.lock;flock -n 8
read -r mem util < <(nvidia-smi -i 7 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
active=$(nvidia-smi -i 7 --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z "$active" ]] && ((mem<1000 && util<10))
for item in missing-a:5m-lr3e-3-wd1e-1 control-b:5m-lr1e-3-wd1e-2 missing-c:5m-lr3e-3-wd1e-1;do
 export GTDB5M_CAPTURE_LABEL=${item%:*};name=${item#*:}
 (cd vendor/savanna;python launch.py ../../scripts/gtdb_5m_recovery/capture.py -d ../../configs "gtdb-5m-lr-wd-v1/$name.yml") > "logs/gtdb-5m-init-recovery-v1/$GTDB5M_CAPTURE_LABEL.log" 2>&1
done
