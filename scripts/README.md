# Scripts Index

Only scripts directly used to train kept models, run the five white-box biological benchmark suites, or generate analysis/figures are kept here.

## Training Runners
* `gtdb_mup_grid/`, `gtdb_mup_ext/`, `gtdb_mup_cos/`, `gtdb_mup_2b_mid/`: 42-cell pure-cosine 12L official-$\mu$P grid (`5.2M–102.5M × 50M–2B`).
* `gtdb_mup_lr_transfer/`: 12L official-$\mu$P width LR-transfer verification.
* `gtdb_24l_mup_lr/`, `gtdb_24l_mup_transfer/`, `gtdb_24l_mup_2b/`, `gtdb_24l_mup_500m_lr/`: 24L official-$\mu$P LR sweeps (`100M` and `500M`) and 7-width `2B` series.
* `gtdb_100m/`, `gtdb_250m/`, `gtdb_7b/`: Pre-$\mu$P 24L SP reference runs and Evo2-7B GTDB validation reference.

## White-Box Benchmark Evaluators
* `regulatory_bench_full/`: Benchmark #1 (prokaryotic regulatory activity).
* `bio_bench_suite/`: Benchmarks #2 (coding mutations), #3 (3-bp codon periodicity), #4A (GTDB Test NLL), and #4B (`1 kb` free generation).
* `depth_24l_bench/`, `cos_bench_all/`, `cos_bench_2b_mid/`: Combined `#1–#4` runners for 24L SP and pure-cosine 12L checkpoints.
* `realism_distance_diag/`: Benchmark #5 (`3 kb` distance-from-prompt deterioration + 5-condition exposure-bias vs. context-memory diagnosis + repeat-perturbation control).
* `bench_24l_mup_2b/`: Unified `#1–#5` runner and idle-GPU dispatcher for `gtdb-24l-mup-2b-v1`.

## Shared Helpers & Analysis
* `gpu7_env.sh`: GPU environment setup sourced by worker scripts.
* `loss_budget/`, `lr_sweep/`, `gtdb_study/`, `baseline/`, `gtdb_mup/`: Minimal shared evaluation, checkpoint-replay, and compatibility helpers imported by the runners above.
* `analysis/`: Scaling-law fits and report-generation scripts.
