# Scaling Laws for Biological Realism in Prokaryotic DNA Language Models

Controlled scaling, parameterization, and post-training study of `12L` and `24L` StripedHyena-2 prokaryotic DNA language models (`5.2M–102.5M` parameters, `50M–2B` tokens) on genome-disjoint GTDB v220 prokaryotes.

- **Final Report:** [report/report.pdf](report/report.pdf) ([report/report.tex](report/report.tex))
- **Poster & Paper Plans + All 21 Figures:** [poster_and_paper/](poster_and_paper/) ([poster-plan.md](poster_and_paper/poster-plan.md), [paper-plan.md](poster_and_paper/paper-plan.md), [figures/](poster_and_paper/figures/))
- **Original Proposal:** [proposal.pdf](proposal.pdf) ([proposal/main.tex](proposal/main.tex))

---

## Repository Layout

```text
.
├── configs/           # YAML configs for all pretraining, benchmark, and post-training runs
├── manifests/         # Frozen GTDB dataset manifest (gtdb-100m-v1)
├── poster_and_paper/  # Poster/paper plans and all 21 bare-bones 250-DPI figures
├── proposal/          # Original CIS 6200 project proposal
├── report/            # Self-contained ICLR 2027 LaTeX report + compiled report.pdf
├── reports/           # Verified compact JSON receipts & benchmark summaries for all studies
├── requirements/      # Python environment freeze (allegro-pip.txt, allegro-environment.json)
├── scripts/           # All data prep, training, benchmarking, post-training, and analysis code
├── third_party/mup/   # Upstream Microsoft muP
└── SAVANNA_COMMIT     # Pinned Savanna commit (7b819b8609ce0b29deff79358a294b59d8299d07)
```

---

## Quick Reproduction (CPU-Only — Scaling Laws, Figures, & PDF)

All verified JSON receipts are checked into [reports/](reports/), so you can reproduce every scaling-law fit, all 21 figures, and the compiled PDF without GPUs:

```bash
# 1. Refit scaling laws (CompleteP 30-cell + vanilla muP 42-cell + biological regimes)
python scripts/analysis/completep_scaling_audit.py
python scripts/analysis/refit_all_scaling_laws.py

# 2. Regenerate all 21 figures into poster_and_paper/figures/
python scripts/analysis/build_arch_diagram.py
python scripts/analysis/build_poster_figures.py
python scripts/analysis/build_paper_figures.py

# 3. Rebuild report/report.pdf (copy updated figures into report/figures/ if modified)
cd report && pdflatex report.tex && bibtex report && pdflatex report.tex && pdflatex report.tex
```

---

## Full GPU Reproduction

### 0. Environment & Savanna Setup

```bash
# Install Python dependencies (PyTorch + FlashAttention-2 + DeepSpeed + Savanna deps)
pip install -r requirements/allegro-pip.txt

# Clone unmodified Savanna at the exact pinned commit
mkdir -p vendor
git clone https://github.com/Zymrael/savanna.git vendor/savanna
git -C vendor/savanna checkout $(cat SAVANNA_COMMIT)

# Point worker scripts at your conda/venv bin directory (optional; defaults in scripts/gpu7_env.sh)
export CIS6200_ENV_BIN="$(dirname "$(which python)")"
```

Every worker script (`worker.sh` / `run_worker.sh`) resolves the repository root dynamically and sources `scripts/gpu7_env.sh`.

---

### 1. Data Preparation (GTDB v220 Genome-Disjoint Splits & 2B Token Stream)

```bash
# Create immutable genome-disjoint assembly splits (25,359 train / 1,409 val / 1,409 test)
python scripts/gtdb_study/create_splits.py \
  --metadata <path/to/gtdb_r220_metadata.tsv> \
  --inspection <path/to/gtdb_assembly_inspection.jsonl> \
  --output reports/gtdb-study-v1

# Materialize frozen 512-genome val/test panels (4,096 x 4,096 bp) and 2B genome-shuffled stream
python scripts/gtdb_study/prepare.py
python scripts/gtdb_100m/prepare.py
```

---

### 2. Pretraining: CompleteP ($\alpha=1$) + Bucket-1 & SP Reference

All CompleteP checkpoints run a 4-phase loop (`smoke` → `smoke-verify` → `train` → `verify`) enforcing `0.0` max window NLL diff on checkpoint reload.

```bash
# 2a. Coordinate check (width + depth activation/update stability)
python scripts/gtdb_completep/coord_check.py

# 2b. Phase 1: Base width LR sweep (12L w224 @ 250M)
python scripts/gtdb_completep/setup_phase1.py
python scripts/gtdb_completep/dispatch_gpus.py gtdb-completep-p1-lr-v1 --gpus 0,1,2,3,4

# 2c. Phase 2: Width & depth LR transfer (12L w512 & 24L w352 @ 250M) + 12L SP reference
python scripts/gtdb_completep/setup_phase2.py --base-lr 0.005
python scripts/gtdb_completep/dispatch_gpus.py gtdb-completep-p2-xfer-v1 --gpus 0,1,2,3,4,5,6,7

python scripts/gtdb_12l_sp/setup.py
for lr in 1e-3 2e-3 3e-3 5e-3; do
  bash scripts/gtdb_12l_sp/worker.sh gtdb-12l-sp-w512-v1 "L12-w512-sp-lr${lr}" 0
done

# 2d. Full 12L CompleteP scaling grid (5.2M–26.1M x 50M–2B) + held-out 12L 2B (57.8M, 102.5M)
python scripts/gtdb_completep/setup_12l_grid.py --base-lr 0.005
python scripts/gtdb_completep/dispatch_gpus.py gtdb-completep-12l-grid-v1 --gpus 0,1,2,3,4,5,6,7

python scripts/gtdb_completep/setup_12l_2b.py --base-lr 0.005
python scripts/gtdb_completep/dispatch_gpus.py gtdb-completep-12l-2b-v1 --gpus 0,1,2,3,4

# 2e. Full 24L CompleteP 2B depth ladder (5.4M–97.4M @ 2B)
python scripts/gtdb_completep/setup_24l_2b.py --base-lr 0.005
python scripts/gtdb_completep/dispatch_gpus.py gtdb-completep-24l-2b-v1 --gpus 0,1,2,3,4
```

<details>
<summary>Baseline vanilla-muP (42-cell 12L grid + 24L series) and 24L SP / Evo2-7B references</summary>

- **12L vanilla $\mu$P grid (`base_lr=3e-3`, 42 pure-cosine cells):** `scripts/gtdb_mup_grid/`, `scripts/gtdb_mup_ext/`, `scripts/gtdb_mup_cos/`, `scripts/gtdb_mup_2b_mid/`, `scripts/gtdb_mup_lr_transfer/`.
- **24L vanilla $\mu$P series (`base_lr=5e-3`):** `scripts/gtdb_24l_mup_lr/`, `scripts/gtdb_24l_mup_transfer/`, `scripts/gtdb_24l_mup_500m_lr/`, `scripts/gtdb_24l_mup_2b/`.
- **24L SP (`100M@2B = 1.1897`) & Evo2-7B (`E = 0.8434`) references:** `scripts/gtdb_100m/`, `scripts/gtdb_250m/`, `scripts/gtdb_7b/`.

</details>

---

### 3. Five White-Box Biological Benchmark Suites

Prepare frozen held-out benchmark fixtures once (coding mutations, regulatory assays, `3 kb` prompt set, and 5-prefix causal test):

```bash
python scripts/bio_bench_suite/prepare_data.py
python scripts/realism_distance_diag/prepare_data.py
```

Run the unified 5-suite evaluator (strict `0.0` reload check + GTDB Test NLL + coding mutations + codon-position NLL + Kosuri expression + `3,072 bp` W1–W6 drift + 5-prefix causal exposure-bias test) across all 12 CompleteP `2B` checkpoints:

```bash
# 12L CompleteP @ 2B (7 widths)
python scripts/bench_completep/setup_12l_2b.py
python scripts/bench_completep/dispatch.py bench-completep-12l-2b-v1 --gpus 0,1,2,3,4,5,6

# 24L CompleteP @ 2B (5 widths)
python scripts/bench_completep/setup_24l_2b.py
python scripts/bench_completep/dispatch.py bench-completep-24l-2b-v1 --gpus 0,1,2,3,4

# External Evo2-7B (6.48B) frontier reference across all 5 suites (8-GPU sharded)
bash scripts/bench_evo2_7b/launch_8gpu.sh
```

Vanilla-$\mu$P and `24L` SP checkpoints use the corresponding runners in `scripts/regulatory_bench_full/`, `scripts/bio_bench_suite/`, `scripts/cos_bench_all/`, `scripts/cos_bench_2b_mid/`, `scripts/depth_24l_bench/`, `scripts/realism_distance_diag/`, and `scripts/bench_24l_mup_2b/`.

---

### 4. Exposure-Bias Post-Training & Inference-Time Search (`12L CompleteP 102.5M`)

```bash
# 4a. Build zero-leakage 256-prompt GTDB train set + train-p95 repeat/homopolymer ceilings
python scripts/posttrain_completep/prepare_train_prompts.py

# 4b. Generate all 10 YAML configs (Stage 1 decoding/BoN, Stage 2 DPO, Stage 3 GRPO, Stage 4 eval)
python scripts/posttrain_completep/setup_configs.py

# 4c. Run the full dependency-ordered pipeline across GPUs
python scripts/posttrain_completep/queue_all.py --gpus 0,1,2,3,4,5,6,7
```

Or run individual stages directly via `scripts/posttrain_completep/run_worker.sh`:

```bash
# Stage 1: Tail trimming (T=0.90, top_p=0.95), Sequence Best-of-N (1..8), Chunk Best-of-4
bash scripts/posttrain_completep/run_worker.sh scripts/posttrain_completep/stage1_decoding.py posttrain-completep-12l-w1024-v1/stage1_temp09.yml 0 stage1_temp09
bash scripts/posttrain_completep/run_worker.sh scripts/posttrain_completep/stage1_decoding.py posttrain-completep-12l-w1024-v1/stage1_topp095.yml 0 stage1_topp095
bash scripts/posttrain_completep/run_worker.sh scripts/posttrain_completep/stage1_decoding.py posttrain-completep-12l-w1024-v1/stage1_bon_seq.yml 0 stage1_bon_seq
bash scripts/posttrain_completep/run_worker.sh scripts/posttrain_completep/stage1_decoding.py posttrain-completep-12l-w1024-v1/stage1_bon_chunk_full.yml 0 stage1_bon_chunk_full

# Stage 2: Offline DPO (R_full and R_gc_only)
bash scripts/posttrain_completep/run_worker.sh scripts/posttrain_completep/stage2_dpo.py posttrain-completep-12l-w1024-v1/stage2_dpo_full.yml 0 stage2_dpo_full
bash scripts/posttrain_completep/run_worker.sh scripts/posttrain_completep/stage2_dpo.py posttrain-completep-12l-w1024-v1/stage2_dpo_gc_only.yml 0 stage2_dpo_gc_only

# Stage 3: Online clipped GRPO (Schulman KL beta=0.1)
bash scripts/posttrain_completep/run_worker.sh scripts/posttrain_completep/stage3_grpo.py posttrain-completep-12l-w1024-v1/stage3_grpo_full.yml 0 stage3_grpo_full

# Stage 4: Held-out white-box & alignment-tax evaluation on post-trained checkpoints
bash scripts/posttrain_completep/run_worker.sh scripts/posttrain_completep/stage4_eval.py posttrain-completep-12l-w1024-v1/stage4_eval_dpo_full.yml 0 stage4_eval_dpo_full
bash scripts/posttrain_completep/run_worker.sh scripts/posttrain_completep/stage4_eval.py posttrain-completep-12l-w1024-v1/stage4_eval_dpo_gc_only.yml 0 stage4_eval_dpo_gc_only
bash scripts/posttrain_completep/run_worker.sh scripts/posttrain_completep/stage4_eval.py posttrain-completep-12l-w1024-v1/stage4_eval_grpo_full.yml 0 stage4_eval_grpo_full
```

---

See [scripts/README.md](scripts/README.md) and [reports/README.md](reports/README.md) for the complete module and artifact index.
