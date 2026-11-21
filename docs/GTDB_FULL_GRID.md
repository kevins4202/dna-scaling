# Full25-cell official muP GTDB grid

The user authorized the full5x5 grid on November21,2026 after the eight-cell LR comparison. This replaces the reduced19-cell proposal for this study only. Earlier study protocols and hold receipts remain historical evidence.

## Frozen experiment

- Nominal model labels:5M,10M,15M,20M,25M. Actual native parameter counts:5,223,358;10,411,060;14,852,568;20,080,508;26,094,880.
- All have12 layers; widths224,320,384,448,512; attention head dimension32; the same operator motif and official Microsoft muP adapter as the LR comparison. The grid owns an identical adapter snapshot so future edits to historical runners cannot change it.
- Every size uses all five independent budgets:50M,100M,250M,500M,1B target bases. Actual budgets rounded down to full32768-target updates:49,971,200;99,975,168;249,987,072;499,974,144;999,981,056.
- Base peak LR0.003;1% linear warmup rounded to nearest update, then cosine to10% of peak exactly at each cell's own endpoint. Official muP optimizer group multipliers retained. BaseWD0.1, AdamW backend, betas0.9/0.95, epsilon1e-8, gradient clip1, BF16 with FP32 optimizer masters, no dropout, context4096, microbatch1 and accumulation8.
- One seed6200 and one untrained native state per width, shared across budgets. No trained-weight warmstarts. Reuse only the two fully verified100M cells at widths224/512 from the LR comparison;23 new training runs.
- Data:literal nested prefixes of the existing screened2B GTDB stream. Same frozen512-genome validation and numerical evaluator; no test evaluation or tuning. Existing species/genome holdouts, exact/reverse-complement exclusions, and90% identity over90% span heldout-window screening retained. This does not establish absence of all conserved homology across complete genomes.
- Per-step loss, gradient norm, effective group LRs, throughput, GPU memory, and fixed training/validation panel metrics logged to W&B. Full validation at initialization, approximately one-third/two-thirds, and endpoint. Quick panels every250 updates and after warmup.
- Native optimizer/model/RNG recovery checkpoints every250 updates, retaining the latest two full checkpoints per cell plus the final state. Retired receipt hashes remain available. Completion requires separate-process strict native reload and full validation replay within1e-6 per window.

## Execution and evidence

`reports/gtdb-official-mup-grid-v1/protocol.json` binds code, configs, dataset and recipe. `cases.json` contains all25 cells; `lanes.json` assigns23 new cases to four Presto and four Vivace GPU queues. GPU/trial/capture locks prevent duplicates. Workers wait for their assigned GPU to be idle and never modify unrelated jobs.

Source: `scripts/gtdb_mup_grid/`. Configurations: `configs/gtdb-official-mup-grid-v1/`. Reports and checkpoints use the same study name. W&B project:https://forge.coreweave.com/wandb/ksong_/dna-scaling (group `gtdb-official-mup-grid-v1`).

## Subsequent analysis

Keep the full proposal's five prediction holdouts fixed:5M/50M,10M/250M,15M/1B,20M/100M,25M/500M. Fit the five-parameter loss surface on20 cells and report heldout prediction errors before any25-cell refit. Reusing the two LR-selected100M endpoints must be disclosed. Shared initialization/nested data create dependence; one seed does not measure training-seed variation. Inspect fit conditioning and sensitivity before claiming identifiable exponents or compute-optimal allocation. The externally pretrained7B reference is excluded from this controlled fit.

## Scheduling correction, November21

The initial fixed GPU lanes left the final 5M/1B cell waiting behind another run while Presto GPU4 was idle. The replacement `rebalance.py` stops only the original scheduling parent, adopts the three live workers without stopping training, and assigns the untouched pending cell to idle GPU4 under the existing trial/GPU locks. It checks for further pending work as GPUs finish. The original protocol, lane manifest, training source, data, initialization and schedules remain unchanged. `scheduling-correction.json` records the superseding scheduling action and replacement source hash. This changes execution order only.
