# Scripts Index

All training, benchmark, post-training, and analysis code used in the paper lives here.

## 1. Data Preparation
- `gtdb_study/create_splits.py` — Genome-disjoint GTDB v220 train/val/test split registry (`25,359 / 1,409 / 1,409` assemblies).
- `gtdb_study/prepare.py`, `gtdb_100m/prepare.py` — Materializes frozen `(kingdom, phylum)`-stratified `512`-genome validation/test panels (`4,096 × 4,096 bp`) and the genome-shuffled `2B`-token training stream.

## 2. Pretraining Runners
- **CompleteP ($\alpha=1$) + Bucket-1 (primary):** `gtdb_completep/` (`adapter.py`, `initialization.py`, `coord_check.py`, `setup_phase1.py`, `setup_phase2.py`, `setup_12l_grid.py`, `setup_12l_2b.py`, `setup_24l_2b.py`, `run.py`, `worker.sh`, `dispatch_gpus.py`).
- **12L SP reference:** `gtdb_12l_sp/` (`setup.py`, `run.py`, `worker.sh`).
- **12L Vanilla $\mu$P grid (42 cells) & LR transfer:** `gtdb_mup_grid/`, `gtdb_mup_ext/`, `gtdb_mup_cos/`, `gtdb_mup_2b_mid/`, `gtdb_mup_lr_transfer/`.
- **24L Vanilla $\mu$P series:** `gtdb_24l_mup_lr/`, `gtdb_24l_mup_transfer/`, `gtdb_24l_mup_500m_lr/`, `gtdb_24l_mup_2b/`.
- **24L SP & Evo2-7B references:** `gtdb_100m/`, `gtdb_250m/`, `gtdb_7b/`.

## 3. Five White-Box Biological Benchmark Suites
- **Unified CompleteP runner (`#1–#5` + strict reload check):** `bench_completep/` (`setup_12l_2b.py`, `setup_24l_2b.py`, `run.py`, `worker.sh`, `dispatch.py`).
- **External `Evo2-7B` frontier evaluator (`#1–#5`, multi-GPU sharded):** `bench_evo2_7b/` (`loader.py`, `run_suites.py`, `launch_8gpu.sh`).
- **Individual & vanilla-$\mu$P benchmark runners:**
  - `regulatory_bench_full/` — Suite #1 (*E. coli* Kosuri promoter+RBS expression).
  - `bio_bench_suite/`, `depth_24l_bench/`, `cos_bench_all/`, `cos_bench_2b_mid/` — Suites #2–#4 (coding mutations, codon-position NLL, GTDB Test NLL, short generation).
  - `realism_distance_diag/` — Suite #5 (`3,072 bp` W1–W6 drift, tandem-repeat control, 5-prefix causal exposure-bias test).
  - `bench_24l_mup_2b/` — Unified `#1–#5` runner for `24L` vanilla $\mu$P checkpoints.

## 4. Exposure-Bias Post-Training & Inference-Time Search
- `posttrain_completep/`:
  - `prepare_train_prompts.py` — Zero-leakage `256`-prompt GC-stratified GTDB train set + train-p95 repeat/homopolymer ceilings.
  - `rewards.py` — Deterministic prompt-local rewards (`R_full` and `R_gc_only`).
  - `setup_configs.py`, `queue_all.py`, `run_worker.sh` — Config generation and multi-GPU launcher.
  - `stage1_decoding.py` — `T=0.90`, `top_p=0.95`, sequence Best-of-$N$, and chunk-level Best-of-4.
  - `stage2_dpo.py` — Offline DPO (`R_full` and `R_gc_only`).
  - `stage3_grpo.py` — Online clipped GRPO with Schulman KL regularization.
  - `stage4_eval.py` — Full held-out biological + alignment-tax evaluation.

## 5. Analysis & Figure Generation (CPU-only, runs directly from `reports/`)
- `analysis/completep_scaling_audit.py` — Refits 30-cell CompleteP Chinchilla vs. Broken Power Law + held-out extrapolation (`reports/completep-scaling-audit-v1/summary.json`).
- `analysis/refit_all_scaling_laws.py` — Refits 42-cell vanilla $\mu$P loss scaling + Stage-2 loss-to-biology laws.
- `analysis/fit_chinchilla_grid.py` — Bootstrap robustness audit on the 30-cell vanilla $\mu$P grid.
- `analysis/build_arch_diagram.py`, `analysis/build_poster_figures.py`, `analysis/build_paper_figures.py` — Reproduces all 21 figures in `poster_and_paper/figures/`.

## 6. Shared Helpers
- `gpu7_env.sh` — CUDA / conda / `PYTHONPATH` activation sourced by worker scripts.
- `baseline/`, `gtdb_mup/`, `loss_budget/`, `lr_sweep/` — Shared Savanna compatibility, checkpoint-replay, and evaluation helpers imported by the runners above.
