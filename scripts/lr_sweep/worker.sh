#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
name=${1:?trial};gpu=${2:?physical GPU}
export CUDA_HOME=/usr/local/cuda-12.6
source scripts/gpu7_env.sh
export CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
mkdir -p logs/lr-sweep-v1 logs/research
exec 9>"logs/lr-sweep-v1/$name.lock";flock -n 9
exec 8>"logs/research/gpu-$gpu.lock";flock 8
trap 'echo FAILED > "logs/lr-sweep-v1/$name.status"' ERR
if [[ -f "reports/lr-sweep-v1/$name-complete.json" ]]; then echo VERIFIED_COMPLETE > "logs/lr-sweep-v1/$name.status";exit 0;fi
while true; do
 read mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
 if ((mem<1000 && util<10));then break;fi
 echo "WAITING_GPU_$gpu" > "logs/lr-sweep-v1/$name.status";sleep 30
done
echo "TRAINING_GPU_$gpu" > "logs/lr-sweep-v1/$name.status"
(cd vendor/savanna;python launch.py ../../scripts/lr_sweep/run.py -d ../../configs "lr-sweep-v1/$name.yml") >> "logs/lr-sweep-v1/$name.log" 2>&1
echo VERIFYING > "logs/lr-sweep-v1/$name.status"
(cd vendor/savanna;CIS6200_SWEEP_VERIFY=1 python launch.py ../../scripts/lr_sweep/run.py -d ../../configs "lr-sweep-v1/$name.yml") >> "logs/lr-sweep-v1/$name-verification.log" 2>&1
echo VERIFIED_COMPLETE > "logs/lr-sweep-v1/$name.status"
(flock 7;python scripts/lr_sweep/report.py) 7>logs/lr-sweep-v1/report.lock
