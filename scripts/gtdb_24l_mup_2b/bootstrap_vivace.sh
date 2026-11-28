#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
mkdir -p logs/gtdb-24l-mup-2b-v1 logs/research
exec 7>"logs/gtdb-24l-mup-2b-v1/bootstrap-vivace.lock"; flock -n 7

# Wait until realism-distance-diag-v1 has no pending models (all 6 are running or complete),
# then claim the first idle GPU among 4,2,1,0 to capture w704, w544, w320 step-0 inits, register, and launch dispatch.py.
while true; do
  if [[ -f logs/gtdb-24l-mup-2b-v1/STOP ]]; then exit 0; fi
  pending=$(/home/ksong37/miniconda3/envs/cis6200/bin/python - << "EOF"
import json, fcntl
from pathlib import Path
ROOT = Path("/home/ksong37/cis6200")
mpath = ROOT / "reports/realism-distance-diag-v1/models.json"
if not mpath.exists():
    print(0)
else:
    models = json.loads(mpath.read_text())["models"]
    cnt = 0
    for mid in models:
        if (ROOT / "reports/realism-distance-diag-v1" / mid / "complete.json").exists():
            continue
        lp = ROOT / "logs/realism-distance-diag-v1" / f"{mid}.lock"
        lp.parent.mkdir(parents=True, exist_ok=True)
        held = False
        with lp.open("a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(f, fcntl.LOCK_UN)
            except BlockingIOError:
                held = True
        if not held:
            cnt += 1
    print(cnt)
EOF
)
  if [[ "$pending" == "0" ]]; then
    for g in 4 2 1 0; do
      if flock -n "logs/research/gpu-$g.lock" true 2>/dev/null; then
        active=$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader,nounits)
        read -r mem util < <(nvidia-smi -i "$g" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
        if [[ -z "$active" ]] && ((mem < 1000 && util < 10)); then
          echo "BOOTSTRAP_CAPTURING_ON_GPU_$g $(date -u +%FT%TZ)"
          export CUDA_HOME=/usr/local/cuda-12.6
          source scripts/gpu7_env.sh
          for w in 704 544 320; do
            CUDA_VISIBLE_DEVICES="$g" CAPTURE_WIDTH="$w" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
              flock "logs/research/gpu-$g.lock" bash -c "cd vendor/savanna && python launch.py ../../scripts/gtdb_24l_mup_2b/capture_zero.py -d ../../configs gtdb-24l-mup-2b-v1/capture-w$w.yml"
          done
          /home/ksong37/miniconda3/envs/cis6200/bin/python scripts/gtdb_24l_mup_2b/register.py
          /home/ksong37/miniconda3/envs/cis6200/bin/python -c 'import subprocess; f = open("logs/gtdb-24l-mup-2b-v1/dispatch-vivace.log", "ab"); subprocess.Popen(["/home/ksong37/miniconda3/envs/cis6200/bin/python", "-u", "scripts/gtdb_24l_mup_2b/dispatch.py"], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)'
          echo "BOOTSTRAP_DISPATCH_LAUNCHED $(date -u +%FT%TZ)"
          exit 0
        fi
      fi
    done
  fi
  sleep 20
done
