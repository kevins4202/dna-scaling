#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
mkdir -p logs/bench-evo2-7b-v1

run_gpu() {
  local gpu=$1; shift
  local logname=$1; shift
  nohup bash -c "
    set -euo pipefail
    cd '$ROOT'
    source scripts/gpu7_env.sh
    export CUDA_VISIBLE_DEVICES=$gpu
    export PYTHONPATH='$ROOT/scripts/bench_evo2_7b':\${PYTHONPATH:-}
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
    $*
    echo DONE_${logname}
  " > "logs/bench-evo2-7b-v1/${logname}.log" 2>&1 &
  echo "Launched GPU $gpu -> ${logname} (PID $!)"
}

# GPUs 0,1,2: GTDB Test NLL (4,096 windows / 3 shards)
run_gpu 0 test_nll_s0 "python scripts/bench_evo2_7b/run_suites.py --suite test_nll --shard 0 --num-shards 3"
run_gpu 1 test_nll_s1 "python scripts/bench_evo2_7b/run_suites.py --suite test_nll --shard 1 --num-shards 3"
run_gpu 2 test_nll_s2 "python scripts/bench_evo2_7b/run_suites.py --suite test_nll --shard 2 --num-shards 3"

# GPUs 3,4: Coding Mutations + Codon Pos NLL (256 ORFs / 2 shards)
run_gpu 3 coding_s0 "python scripts/bench_evo2_7b/run_suites.py --suite coding --shard 0 --num-shards 2"
run_gpu 4 coding_s1 "python scripts/bench_evo2_7b/run_suites.py --suite coding --shard 1 --num-shards 2"

# GPU 5: Periodicity (512 windows) then Regulatory shard 0/2
run_gpu 5 per_and_reg0 "python scripts/bench_evo2_7b/run_suites.py --suite periodicity && python scripts/bench_evo2_7b/run_suites.py --suite regulatory --shard 0 --num-shards 2 --batch-size 16"

# GPU 6: Regulatory shard 1/2 then Distance shard 0/2
run_gpu 6 reg1_and_dist0 "python scripts/bench_evo2_7b/run_suites.py --suite regulatory --shard 1 --num-shards 2 --batch-size 16 && python scripts/bench_evo2_7b/run_suites.py --suite distance --shard 0 --num-shards 2 --batch-size 8"

# GPU 7: Distance shard 1/2
run_gpu 7 dist1 "python scripts/bench_evo2_7b/run_suites.py --suite distance --shard 1 --num-shards 2 --batch-size 8"

echo "ALL_8_GPUS_LAUNCHED"
