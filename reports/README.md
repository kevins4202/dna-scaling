# Experiment Results

Verified, compact JSON receipts and benchmark summaries for every study in the report (per-step dumps and weights are omitted so all analysis and figure scripts run directly from a fresh clone).

- `archive/` — Baseline vanilla-$\mu$P (`12L` 42-cell grid, `24L` series), `24L` SP / `Evo2-7B` references, and all five white-box biological benchmark suites on those checkpoints.
- `gtdb-completep-coordcheck/` — CompleteP ($\alpha=1$) + Bucket-1 activation/update coordinate-check summary.
- `gtdb-completep-p1-lr-v1/` & `gtdb-completep-p2-xfer-v1/` — CompleteP width & depth LR-transfer sweeps (`250M` tokens).
- `gtdb-12l-sp-w512-v1/` — `12L 26.1M` Standard Parameterization (SP) LR-sweep reference (`250M` tokens).
- `gtdb-completep-12l-grid-v1/` & `gtdb-completep-12l-2b-v1/` — Full `12L` CompleteP scaling grid (`32` cells: `5.2M–102.5M × 50M–2B`).
- `gtdb-completep-24l-2b-v1/` — `24L` CompleteP `2B` depth ladder (`5.4M–97.4M`).
- `completep-scaling-audit-v1/` — Chinchilla vs. Broken Power Law refit & out-of-sample extrapolation summary (`summary.json`).
- `bench-completep-12l-2b-v1/` & `bench-completep-24l-2b-v1/` — Unified 5-suite white-box biological evaluations across all `12` CompleteP `2B` checkpoints (`0.0` reload diff).
- `bench-evo2-7b-v1/` — External `Evo2-7B` (`6.48B`, OpenGenome2 base checkpoint) full 5-suite white-box biological evaluation (`complete.json`, `gtdb-test-nll.json`, `coding-mutations.json`, `periodicity.json`, `regulatory-summary.json`, `distance-diagnosis.json`).
- `posttrain-completep-12l-w1024-v1/` — Exposure-bias post-training study (decoding controls, Best-of-$N$, offline DPO, online GRPO, and full held-out evaluation).
