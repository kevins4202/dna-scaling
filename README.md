# Scaling Laws for Biological Realism in DNA Language Models

Controlled scaling study of prokaryotic (GTDB) StripedHyena-2 DNA language models trained with Savanna and official Microsoft $\mu$P, evaluated across five white-box biological benchmark suites and long-range (`3 kb`) generation diagnostics.

The original project proposal is in [proposal/main.tex](proposal/main.tex) ([proposal.pdf](proposal.pdf)). All poster and paper deliverables—plans, text, captions, glossary, and bare-bones figures—live together in [poster_and_paper/](poster_and_paper/) ([poster-plan.md](poster_and_paper/poster-plan.md), [paper-plan.md](poster_and_paper/paper-plan.md), [figures/](poster_and_paper/figures/)).

## Repository Layout

```text
.
├── configs/           # YAML training & frozen-evaluation configs for all kept studies
├── manifests/         # GTDB dataset manifest (gtdb-100m-v1)
├── poster_and_paper/  # Final poster plan, paper plan, all 15 bare-bones figures, and older drafts
├── proposal/          # Original CIS 6200 LaTeX proposal
├── reports/           # Verified experiment archives & active CompleteP JSON results
│   └── archive/       # Verified endpoint JSONs and benchmark summaries for every kept study
├── requirements/      # Environment freeze (allegro-environment.json, allegro-pip.txt)
├── scripts/           # Training runners, frozen white-box benchmark evaluators, and analysis scripts
├── third_party/       # Upstream Microsoft muP (third_party/mup)
└── vendor/            # Savanna training framework (gitignored; commit pinned in SAVANNA_COMMIT)
```

## Kept Studies & Code Map

### 1. Training Runs
| Study | Description | Code | Configs | Archived Results |
| :--- | :--- | :--- | :--- | :--- |
| **12L Official-$\mu$P Grid (42 cells)** | `7 widths (5.2M–102.5M) × 6 budgets (50M–2B)`, pure cosine, `base_lr = 3e-3` | `scripts/gtdb_mup_grid/`, `gtdb_mup_ext/`, `gtdb_mup_cos/`, `gtdb_mup_2b_mid/` | `configs/gtdb-official-mup-*/` | `reports/archive/gtdb-official-mup-*/` |
| **12L $\mu$P LR Transfer** | Verified zero-shot width LR transfer (`w224` $\to$ `w512`) | `scripts/gtdb_mup_lr_transfer/` | `configs/gtdb-official-mup-lr-transfer-v2/` | `reports/archive/gtdb-official-mup-lr-transfer-v2/` |
| **24L Official-$\mu$P LR & 2B Series** | 24-layer `5.4M–97.4M` LR sweeps (`100M` & `500M`) + 7-width `2B` series | `scripts/gtdb_24l_mup_lr/`, `gtdb_24l_mup_transfer/`, `gtdb_24l_mup_2b/`, `gtdb_24l_mup_500m_lr/` | `configs/gtdb-24l-mup-*/` | `reports/archive/gtdb-24l-mup-*/` |
| **24L SP & Evo2-7B References** | Pre-$\mu$P `24L 100M@2B` (`1.1897`), `24L 250M@1.25B`, and `Evo2-7B` (`0.8434`) GTDB val reference | `scripts/gtdb_100m/`, `gtdb_250m/`, `gtdb_7b/` | `configs/gtdb-100m-v1/`, `gtdb-250m-v1/` | `reports/archive/gtdb-100m-v1/`, `gtdb-250m-v1/`, `gtdb-7b-reference-v1/` |

### 2. Five White-Box Biological Benchmark Suites
| Suite | What It Measures | Code | Archived Results |
| :--- | :--- | :--- | :--- |
| **#1 Regulatory Activity** | Zero-shot ranking of prokaryotic promoter/RBS expression assays (Kosuri + synthetic promoters) | `scripts/regulatory_bench_full/` | `reports/archive/regulatory-bench-full-v1/` |
| **#2 Coding Mutations & #3 Periodicity & #4 Test NLL / Short Gen** | Synonymous vs. missense/nonsense/frameshift mutations, 3-bp codon periodicity, codon-position NLL, GTDB Test NLL, `1 kb` free generation | `scripts/bio_bench_suite/`, `depth_24l_bench/`, `cos_bench_all/`, `cos_bench_2b_mid/` | `reports/archive/bio-bench-suite-v1/`, `depth-24l-bench-v1/`, `cos-bench-*/` |
| **#5 Long-Range Distance & Diagnosis** | `3,072 bp` distance-from-prompt deterioration (`W1–W6`), composition-preserving repeat control, and 5-condition exposure-bias vs. context-memory diagnosis | `scripts/realism_distance_diag/` | `reports/archive/realism-distance-diag-v1/` |
| **Unified 24L $\mu$P Benchmark** | Runs all 5 suites (`#1–#5`) on every `24L` official-$\mu$P 2B checkpoint | `scripts/bench_24l_mup_2b/` | `reports/archive/bench-24l-mup-2b-v1/` |

### 3. Shared Runtime Helpers & Analysis
* `scripts/gpu7_env.sh`: Shared CUDA/conda environment activation for remote GPU workers.
* `scripts/gtdb_250m/run.py`, `scripts/loss_budget/`, `scripts/lr_sweep/`, `scripts/gtdb_study/`, `scripts/baseline/`, `scripts/gtdb_mup/`: Minimal shared evaluation/checkpoint/compatibility modules imported by the runners above.
* `scripts/analysis/`: Chinchilla grid fitting, scaling geometry audit, and report-generation scripts.
